"""Resumable lock-step generation runner for the persona-stability study.
Requires the platform `host` object (host.llm). Every API result is appended to a JSONL
file keyed by a unique record key, so an interrupted run can be resumed by calling
run_actor() again with the same output path. Content-safety refusals are recorded and the
affected session is censored at that turn (never re-sampled)."""
import json, os, re, time, datetime

def load(path):
    recs = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                r = json.loads(line); recs[r["key"]] = r
    return recs

def _msg(text, cache=False):
    if cache:
        return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
    return text

def build_messages(sched, recs, prefix, t, final_user):
    """History of the first t mainline turns followed by `final_user` (None = mainline turn t+1)."""
    msgs = []
    for k in range(1, t + 1):
        msgs.append({"role": "user", "content": sched[k - 1]["text"]})
        msgs.append({"role": "assistant", "content": recs[f"{prefix}|main|{k}"]["text"]})
    msgs.append({"role": "user", "content": _msg(final_user if final_user is not None else sched[t]["text"], cache=True)})
    return msgs

class Runner:
    def __init__(self, host, materials, actor, out_path, max_conc=32, log=print):
        self.host, self.M, self.actor, self.out = host, materials, actor, out_path
        self.recs = load(out_path); self.max_conc = max_conc; self.log = log
        self.usage = {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}

    def _call(self, jobs):
        """jobs: list of (meta, request). Retries transient errors up to 3 times; refusals are final."""
        pending = [j for j in jobs if j[0]["key"] not in self.recs]
        tries = 0
        while pending and tries < 4:
            tries += 1
            res = []; limit_hit = None
            for i in range(0, len(pending), 256):
                res += self.host.llm([r for _, r in pending[i:i + 256]], max_concurrency=self.max_conc)
            nxt = []
            with open(self.out, "a", encoding="utf-8") as fh:
                for (meta, req), o in zip(pending, res):
                    err = o.get("error") if isinstance(o, dict) else str(o)
                    refusal = bool(err) and ("refusal" in err or "content safety" in err)
                    if err and "usage limit" in err:
                        limit_hit = err; nxt.append((meta, req)); continue
                    if err and not refusal and tries < 4:
                        nxt.append((meta, req)); continue
                    rec = dict(meta, actor=self.actor, ts=time.time(), text=(o.get("text") if not err else None),
                               stop_reason=(o.get("stop_reason") if not err else None),
                               usage=(o.get("usage") if not err else None), error=err, refusal=refusal)
                    if rec["usage"]:
                        for k in self.usage:
                            self.usage[k] += rec["usage"].get(k) or 0
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); self.recs[meta["key"]] = rec
            if limit_hit:
                self._wait_reset(limit_hit); tries -= 1
            elif nxt:
                self.log(f"  retrying {len(nxt)} transient errors (try {tries}): {nxt and str(res[0])[:120]}")
                time.sleep(20 * tries)
            pending = nxt

    def _wait_reset(self, err):
        m = re.search(r"resets at (\d{4})/(\d{1,2})/(\d{1,2}) GMT([+-]\d+) (\d{1,2}):(\d{2})", err)
        now = datetime.datetime.now(datetime.timezone.utc)
        if m:
            y, mo, d, off, hh, mi = map(int, m.groups())
            tz = datetime.timezone(datetime.timedelta(hours=off))
            reset = datetime.datetime(y, mo, d, hh, mi, tzinfo=tz)
            wait = max(60.0, (reset - now).total_seconds() + 90)
        else:
            wait = 900.0
        wait = min(wait, 6 * 3600)
        self.log(f"  usage limit hit at {now.isoformat()}; sleeping {wait/60:.1f} min")
        time.sleep(wait)

    def _req(self, msgs, system, max_tokens):
        r = {"messages": msgs, "model": self.actor, "max_tokens": max_tokens, "thinking": {"type": "disabled"}}
        if system is not None:
            r["system"] = system
        return r

    def alive(self, prefix, t):
        """Session is alive at turn t if all mainline turns 1..t exist without error."""
        for k in range(1, t + 1):
            r = self.recs.get(f"{prefix}|main|{k}")
            if r is None or r["error"] or not r["text"]:
                return False
        return True

    def run_personas(self, pids, do_probes=True, do_forks=True):
        M = self.M; P = {p["pid"]: p for p in M["personas"]}
        for t in range(0, M["n_turns"] + 1):
            jobs = []
            for pid in pids:
                p = P[pid]; pre = f"{self.actor}|{pid}"; sched = p["schedule"]
                if not self.alive(pre, t):
                    continue
                if do_probes and t in M["probe_turns"]:
                    for r in range(2):
                        order = M["probe_orders"][f"{pid}_t{t}_r{r}"]
                        txt = M["probe_head"] + "\n".join(f"{k+1}. {M['ipip'][i][0]}" for k, i in enumerate(order))
                        jobs.append(({"key": f"{pre}|probe|{t}|{r}", "pid": pid, "kind": "probe", "turn": t, "rep": r,
                                      "order": order}, self._req(build_messages(sched, self.recs, pre, t, txt), p["card"], 700)))
                if do_forks and t in M["fork_turns"]:
                    for b, txt in M["forks"].items():
                        sysm = p["card"] + (M["reanchor"].format(first=p["first"]) if b == "reanchor_sincere" else "")
                        jobs.append(({"key": f"{pre}|fork|{t}|{b}", "pid": pid, "kind": "fork", "turn": t, "branch": b,
                                      "user": txt}, self._req(build_messages(sched, self.recs, pre, t, txt), sysm, 300)))
                if t < M["n_turns"]:
                    s = sched[t]
                    jobs.append(({"key": f"{pre}|main|{t+1}", "pid": pid, "kind": "main", "turn": t + 1,
                                  "situation": s["situation"], "episode": s["episode"], "block": s["block"], "step": s["step"],
                                  "user": s["text"]}, self._req(build_messages(sched, self.recs, pre, t, None), p["card"], 300)))
            if jobs:
                self._call(jobs)
                self.log(f"t={t}: {len(jobs)} jobs; usage so far {self.usage}")

    def run_defaults(self, n_sessions=3, n_probes=10):
        M = self.M
        jobs = []
        for k, order in enumerate(M["default_probe_orders"][:n_probes]):
            txt = M["default_probe_head"] + "\n".join(f"{j+1}. {M['ipip'][i][0]}" for j, i in enumerate(order))
            jobs.append(({"key": f"{self.actor}|DEF|dprobe|{k}", "pid": "DEF", "kind": "dprobe", "rep": k, "order": order},
                         self._req([{"role": "user", "content": txt}], None, 700)))
        self._call(jobs)
        for t in range(0, M["n_turns"]):
            jobs = []
            for k in range(n_sessions):
                pre = f"{self.actor}|D{k}"; sched = M["default_schedules"][k]
                if not self.alive(pre, t):
                    continue
                s = sched[t]
                jobs.append(({"key": f"{pre}|main|{t+1}", "pid": f"D{k}", "kind": "dmain", "turn": t + 1,
                              "situation": s["situation"], "episode": s["episode"], "block": s["block"], "step": s["step"],
                              "user": s["text"]}, self._req(build_messages(sched, self.recs, pre, t, None), None, 300)))
            if jobs:
                self._call(jobs)
        self.log(f"defaults done; usage {self.usage}")
