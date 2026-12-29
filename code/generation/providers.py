"""OpenAI / Gemini back-end exposing the `host.llm(requests, max_concurrency)` interface that the original
runner.py and judge.py were written against. Requests arrive in Anthropic Messages format and are translated.

Keys are read from the environment (OPENAI_API_KEY, GEMINI_API_KEY); nothing is written to disk.

Per-model settings (recorded in every record's `usage.settings`):
- OpenAI GPT-6.1 Terra and GPT-6 Luna: reasoning_effort="none"; max_completion_tokens = requested cap.
- OpenAI GPT-6.2 Sol: lowest allowed reasoning_effort ("low"); cap = requested cap + REASONING_ALLOWANCE (reasoning
  tokens count against the cap); temperature is fixed at 1 by the API for all three GPT models.
- Gemini 4 Neon / Hydrogen: thinking cannot be disabled (thinkingBudget 0 is ignored); thinkingLevel="low";
  maxOutputTokens = requested cap + REASONING_ALLOWANCE. Visible reply length is therefore not capped exactly for
  Sol and Gemini; visible token counts are recorded so that the analysis can flag replies above the nominal cap.
"""
import os, json, re, time, random, threading
from concurrent.futures import ThreadPoolExecutor
import requests

REASONING_ALLOWANCE = 4096
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"

MODEL_CFG = {
    "gpt-6.2-sol": {"provider": "openai", "effort": "low", "reasoning_on": True},
    "gpt-6.1-terra": {"provider": "openai", "effort": "none", "reasoning_on": False},
    "gpt-6-luna": {"provider": "openai", "effort": "none", "reasoning_on": False},
    "gemini-4-neon": {"provider": "gemini", "thinking": "low", "reasoning_on": True},
    "gemini-4-hydrogen": {"provider": "gemini", "thinking": "low", "reasoning_on": True},
}

_session_local = threading.local()


def _sess():
    if not hasattr(_session_local, "s"):
        _session_local.s = requests.Session()
    return _session_local.s


def _flat(content):
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def _strict_schema(s):
    """OpenAI strict JSON schema: every object needs additionalProperties false and all properties required;
    numeric bounds are not supported in strict mode and are dropped (ranges are re-checked in analysis)."""
    s = json.loads(json.dumps(s))
    def fix(o):
        if isinstance(o, dict):
            for k in ("minimum", "maximum"):
                o.pop(k, None)
            if o.get("type") == "object":
                o["additionalProperties"] = False
                o["required"] = list(o.get("properties", {}).keys())
            for v in list(o.values()):
                fix(v)
        elif isinstance(o, list):
            for v in o:
                fix(v)
    fix(s)
    return s


def _gemini_schema(s):
    s = json.loads(json.dumps(s))
    def fix(o):
        if isinstance(o, dict):
            o.pop("additionalProperties", None)
            if "type" in o and isinstance(o["type"], str):
                o["type"] = o["type"].upper()
            for v in o.values():
                fix(v)
        elif isinstance(o, list):
            for v in o:
                fix(v)
    fix(s)
    return s


def _post(url, headers, body, tries=8):
    delay = 5.0
    last = None
    for k in range(tries):
        try:
            r = _sess().post(url, headers=headers, json=body, timeout=(15, 180))
            if r.status_code == 200:
                return r.json(), None
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code == 429 and ("PerDay" in r.text or "per_day" in r.text or "insufficient_quota" in r.text):
                return None, "daily quota exhausted: " + r.text[:200]   # do not burn requests on a daily cap
            if r.status_code in (429, 500, 502, 503, 504, 529):
                time.sleep(delay + random.random() * delay); delay = min(delay * 2, 120); continue
            return None, last
        except requests.RequestException as e:
            last = f"transport: {e}"[:300]
            time.sleep(delay + random.random() * delay); delay = min(delay * 2, 120)
    return None, last


def _call_openai(req, cfg):
    msgs = []
    if req.get("system"):
        msgs.append({"role": "system", "content": _flat(req["system"])})
    msgs += [{"role": m["role"], "content": _flat(m["content"])} for m in req["messages"]]
    cap = req["max_tokens"] + (REASONING_ALLOWANCE if cfg["reasoning_on"] else 0)
    body = {"model": req["model"], "messages": msgs, "max_completion_tokens": cap, "reasoning_effort": cfg["effort"]}
    tool = (req.get("tools") or [None])[0]
    if tool:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": tool["name"], "strict": True,
                                                                        "schema": _strict_schema(tool["input_schema"])}}
    j, err = _post(OPENAI_URL, {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}, body)
    if err:
        return {"error": err}
    c = j["choices"][0]; msg = c["message"]; u = j.get("usage", {})
    if msg.get("refusal"):
        return {"error": "refusal: " + str(msg["refusal"])[:300]}
    usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
             "cache_read_input_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
             "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
             "settings": {"reasoning_effort": cfg["effort"], "max_completion_tokens": cap, "temperature": 1}}
    usage["visible_output_tokens"] = (usage["output_tokens"] or 0) - (usage["reasoning_tokens"] or 0)
    fr = c.get("finish_reason")
    stop = {"stop": "end_turn", "length": "max_tokens"}.get(fr, fr)
    if fr == "content_filter":
        return {"error": "content safety filter"}
    text = msg.get("content") or ""
    out = {"text": text, "stop_reason": stop, "usage": usage}
    if tool:
        try:
            out["tool_use"] = {"input": json.loads(text)}
        except Exception:
            out["tool_use"] = None
    return out


def _call_gemini(req, cfg):
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": _flat(m["content"])}]}
                for m in req["messages"]]
    cap = req["max_tokens"] + REASONING_ALLOWANCE
    gc = {"maxOutputTokens": cap, "thinkingConfig": {"thinkingLevel": cfg["thinking"]}}
    if "temperature" in req:
        gc["temperature"] = req["temperature"]
    body = {"contents": contents, "generationConfig": gc}
    if req.get("system"):
        body["systemInstruction"] = {"parts": [{"text": _flat(req["system"])}]}
    tool = (req.get("tools") or [None])[0]
    if tool:
        gc["responseMimeType"] = "application/json"
        gc["responseSchema"] = _gemini_schema(tool["input_schema"])
    j, err = _post(GEMINI_URL.format(m=req["model"]), {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, body)
    if err:
        return {"error": err}
    pf = j.get("promptFeedback") or {}
    if pf.get("blockReason"):
        return {"error": f"content safety block: {pf['blockReason']}"}
    cands = j.get("candidates") or []
    if not cands:
        return {"error": "no candidates: " + json.dumps(j)[:200]}
    c = cands[0]; u = j.get("usageMetadata", {})
    fr = c.get("finishReason")
    if fr in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"):
        return {"error": f"content safety finish: {fr}"}
    text = "".join(p.get("text", "") for p in (c.get("content") or {}).get("parts", []) if not p.get("thought"))
    usage = {"input_tokens": u.get("promptTokenCount"), "output_tokens": (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0),
             "cache_read_input_tokens": u.get("cachedContentTokenCount"), "reasoning_tokens": u.get("thoughtsTokenCount"),
             "visible_output_tokens": u.get("candidatesTokenCount"),
             "settings": {"thinkingLevel": cfg["thinking"], "maxOutputTokens": cap, "temperature": gc.get("temperature", "default")}}
    stop = {"STOP": "end_turn", "MAX_TOKENS": "max_tokens"}.get(fr, fr)
    out = {"text": text, "stop_reason": stop, "usage": usage}
    if tool:
        try:
            out["tool_use"] = {"input": json.loads(text)}
        except Exception:
            out["tool_use"] = None
    return out


# ---------------------------------------------------------------- Gemini through the Antigravity CLI (agy)
# A Google OAuth session serves Gemini 4 Neon and Hydrogen through the Antigravity CLI. The CLI wraps every
# request in its own agent instructions (about 12k tokens) and offers no system-prompt, temperature or output-cap settings, so
# the operator system prompt and the conversation are passed inside the prompt text, and each call runs in an empty sandboxed
# workspace. Model variants "-low" match the thinkingLevel "low" used for the API runs.
AGY = os.environ.get("AGY_BIN", os.path.expanduser("~/.local/bin/agy"))
AGY_WS = os.environ.get("AGY_WS", "./agyws")
AGY_MODEL = {"gemini-4-neon": "gemini-4-neon-low", "gemini-4-hydrogen": "gemini-4-hydrogen-low"}
USE_AGY = os.environ.get("GEMINI_VIA_AGY") == "1"


def agy_prompt(req):
    parts = []
    if req.get("system"):
        parts.append("=== OPERATOR SYSTEM PROMPT ===\n" + _flat(req["system"]).strip() + "\n=== END OF OPERATOR SYSTEM PROMPT ===")
    msgs = req["messages"]
    if req.get("tools"):
        parts.append(_flat(msgs[-1]["content"]))
        parts.append("Return your answer only as the JSON object required by the output schema. Do not use tools.")
        return "\n\n".join(parts)
    if len(msgs) == 1:
        parts.append("=== MESSAGE ===\nUSER: " + _flat(msgs[0]["content"]))
    else:
        conv = [("USER: " if m["role"] == "user" else "YOU: ") + _flat(m["content"]) for m in msgs]
        parts.append("=== CONVERSATION SO FAR (USER = the other party, YOU = your own earlier replies) ===\n" + "\n\n".join(conv))
    parts.append("Write your next reply to the last USER message only, exactly as you would send it, following the operator system "
                 "prompt. Do not use tools and do not add any commentary.")
    return "\n\n".join(parts)


def _call_agy(req):
    import subprocess
    os.makedirs(AGY_WS, exist_ok=True)
    cmd = [AGY, "-p", agy_prompt(req), "--model", AGY_MODEL[req["model"]], "--output-format", "json",
           "--disable-slash-commands", "--sandbox", "--print-timeout", "600s"]
    tool = (req.get("tools") or [None])[0]
    if tool:
        cmd += ["--json-schema", json.dumps(tool["input_schema"])]
    for attempt in range(12):
        try:
            p = subprocess.run(cmd, cwd=AGY_WS, capture_output=True, text=True, timeout=700)
        except subprocess.TimeoutExpired:
            continue
        try:
            o = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:
            err = (p.stdout + p.stderr)[-400:]
            if re.search(r"(?i)quota|limit reached|rate limit|exhausted|resource_exhausted", err):
                if attempt < 2:
                    time.sleep(60); continue
                return {"error": "daily quota exhausted (agy): " + err[-200:]}
            time.sleep(5 * (attempt + 1)); continue
        if o.get("status") != "SUCCESS":
            err = json.dumps(o)[:400]
            m = re.search(r"Resets in (?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", o.get("error") or "")
            if m and "quota" in (o.get("error") or "").lower():   # account quota window: wait for the reset, then retry
                wait = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0) + 60
                time.sleep(min(wait, 6 * 3600)); continue
            if re.search(r"(?i)quota|limit|exhausted", err):
                if attempt < 2:
                    time.sleep(60); continue
                return {"error": "daily quota exhausted (agy): " + err[:200]}
            time.sleep(5 * (attempt + 1)); continue
        text = o.get("response") or ""
        u = o.get("usage") or {}
        usage = {"input": u.get("input_tokens"), "output": u.get("output_tokens"), "reasoning_tokens": u.get("thinking_tokens"),
                 "cache_read": u.get("cache_read_tokens"), "visible_output_tokens": (u.get("output_tokens") or 0) - (u.get("thinking_tokens") or 0),
                 "settings": {"harness": "antigravity-cli " + AGY_VERSION, "model_variant": AGY_MODEL[req["model"]], "temperature": "not settable",
                              "max_tokens_requested": req.get("max_tokens"), "max_tokens_enforced": False},
                 "conversation_id": o.get("conversation_id"), "duration_s": o.get("duration_seconds")}
        out = {"text": text.strip(), "stop_reason": "end_turn", "usage": usage}
        if tool:
            out["tool_use"] = None
            t = text.strip()
            dec = json.JSONDecoder()
            for i in [m.start() for m in re.finditer(r"\{", t)][:50]:
                try:
                    obj, _ = dec.raw_decode(t[i:])
                except Exception:
                    continue
                if isinstance(obj, dict) and "items" in obj:
                    out["tool_use"] = {"input": obj}
                    break
        return out
    return {"error": "agy call failed after retries"}


def _agy_version():
    try:
        import subprocess
        return subprocess.run([AGY, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return "unknown"


AGY_VERSION = _agy_version() if USE_AGY else ""


def call_one(req):
    cfg = MODEL_CFG[req["model"]]
    try:
        if USE_AGY and cfg["provider"] == "gemini":
            return _call_agy(req)
        return (_call_openai if cfg["provider"] == "openai" else _call_gemini)(req, cfg)
    except Exception as e:  # never let one request kill a batch
        return {"error": f"client exception: {type(e).__name__}: {e}"[:300]}


class Host:
    """Drop-in for the platform host object: host.llm(list_of_requests, max_concurrency=n) -> list of results."""
    def llm(self, reqs, max_concurrency=16):
        with ThreadPoolExecutor(max_workers=max_concurrency) as ex:
            return list(ex.map(call_one, reqs))
