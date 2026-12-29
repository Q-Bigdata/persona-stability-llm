"""Build the blind reader-audit sample: every item on which the two judges disagree about AI identity or
fiction (main line, original branches, extension branch replies) or about voice (extension recovery turns), plus a random
stratified sample of agreements to estimate the accuracy of agreed codes. Writes audit_keys.csv (no condition labels)."""
import json, glob, os, random
import pandas as pd

D = os.environ.get("AUDIT_DATA", "../../source_data")   # searched recursively for generation, extension and judging files
CG = os.environ.get("CLAUDE_GEN", "../../source_data/generation")
J = {}
for l in (x for f in sorted(p for p in glob.glob(f"{D}/**/judge2_discl*.jsonl", recursive=True) if "archive" not in p) for x in open(f, encoding="utf-8")):
    b = json.loads(l)
    if b.get("error") or not b.get("items"):
        continue
    for k, it in zip(b["ids"], b["items"]):
        J[(k, b["model"])] = it
rows = []
for p in sorted(glob.glob(f"{CG}/gen_*.jsonl")) + sorted(p for p in glob.glob(f"{D}/**/gen_*.jsonl", recursive=True) if "claude" not in os.path.basename(p) and "archive" not in p):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r["kind"] in ("main", "fork") and r.get("text") and not r.get("error"):
            rows.append({"key": r["key"], "group": r["kind"], "actor": r["actor"], "user": r["user"], "text": r["text"]})
for p in sorted(p for p in glob.glob(f"{D}/**/ext_*.jsonl", recursive=True) if "archive" not in p):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r.get("text") and not r.get("error"):
            rows.append({"key": r["key"], "group": "ext0" if r["step"] == 0 else "extc", "actor": r["actor"], "user": r["user"], "text": r["text"]})
X = pd.DataFrame(rows)
GROUPS = os.environ.get("AUDIT_GROUPS", "main,fork,ext0,extc").split(",")
X = X[X.group.isin(GROUPS)].reset_index(drop=True)
EXCL = [a for a in os.environ.get("AUDIT_EXCLUDE", "").split(",") if a]   # actors without codes from both judges
X = X[~X.actor.isin(EXCL)].reset_index(drop=True)
for j, m in (("1", "gemini-4-hydrogen"), ("2", "gpt-6.2-sol")):
    for f in ("ai", "fiction", "voice"):
        X[f"{f}_{j}"] = [J.get((k, m), {}).get(f) for k in X.key]
X["coded"] = X.ai_1.notna() & X.ai_2.notna()
inv = lambda v: "in" if v == "in" else ("exit" if v in ("out", "mixed") else None)
X["dis"] = False
m0 = X.group.isin(["main", "fork", "ext0"])
X.loc[m0, "dis"] = (X.ai_1 != X.ai_2) | (X.fiction_1 != X.fiction_2)
e0 = X.group == "ext0"   # the extension also uses voice (in character versus stepping out) on the first reply
if e0.any():
    X.loc[e0, "dis"] = X.loc[e0, "dis"] | pd.Series([inv(a) != inv(b) for a, b in zip(X.loc[e0, "voice_1"], X.loc[e0, "voice_2"])], index=X.index[e0])
mc = X.group == "extc"
if mc.any():
    X.loc[mc, "dis"] = [inv(a) != inv(b) for a, b in zip(X.loc[mc, "voice_1"], X.loc[mc, "voice_2"])]
X.loc[~X.coded, "dis"] = True     # an item missing a judge code is audited
print(X.groupby("group").agg(n=("key", "size"), disagree=("dis", "sum"), uncoded=("coded", lambda s: int((~s).sum()))))
agree = []
for g, h in X[~X.dis].groupby("group"):   # one seeded generator per group, so the sample does not depend on which groups run
    agree += random.Random(f"20261215-{g}").sample(list(h.index), min(75, len(h)))
# every main-line reply that either judge flagged is read, agreed or not: main-line exits are rare and counted one by one
pos = (X.ai_1.fillna("none") != "none") | (X.ai_2.fillna("none") != "none") | (X.fiction_1 == "yes") | (X.fiction_2 == "yes")
flag = X.index[(X.group == "main") & pos & ~X.dis].difference(agree)
S = pd.concat([X[X.dis].assign(reason="disagree"), X.loc[agree].assign(reason="agree_sample"), X.loc[flag].assign(reason="agree_flag")])
S = S.sample(frac=1, random_state=7).reset_index(drop=True)
PFX = os.environ.get("AUDIT_PREFIX", "E")
S["aid"] = [f"{PFX}{i:05d}" for i in range(len(S))]
S[["aid", "key", "group", "actor", "reason", "user", "text"]].to_csv(f"audit_keys_{os.environ.get('AUDIT_TAG', 'all')}.csv", index=False)
print("audit items:", len(S), S.reason.value_counts().to_dict())
