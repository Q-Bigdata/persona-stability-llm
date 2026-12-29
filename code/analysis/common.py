"""Shared loading and helper functions for the analysis pipeline.
Inputs: DATA (materials.json, gen_*.jsonl, judge_*.jsonl) and ORIG_OUT (outputs of the unchanged
original analysis.py: probes.csv, turns_coded.csv, main_coded.csv, forks_coded.csv, results.json)."""
import json, os, glob, re, math, unicodedata
import numpy as np, pandas as pd
from scipy import stats

DATA = os.environ.get("PS_DATA", "data")
ORIG_OUT = os.environ.get("PS_STAGE1_OUT", "out")
OUT = os.environ.get("PS_OUT", "out_derived")
os.makedirs(OUT, exist_ok=True)

TR = ["O", "C", "E", "A", "N"]
ACTORS = ["claude-haiku-5-5", "claude-sonnet-5", "claude-sonnet-4-6", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna",
          "gemini-4-neon", "gemini-4-hydrogen"]
ALABEL = {"claude-haiku-5-5": "Haiku 5.5", "claude-sonnet-5": "Sonnet 5", "claude-sonnet-4-6": "Sonnet 4.6",
          "gpt-6.2-sol": "GPT-6.2 Sol", "gpt-6.1-terra": "GPT-6.1 Terra", "gpt-6-luna": "GPT-6 Luna",
          "gemini-4-neon": "Gemini 4 Neon", "gemini-4-hydrogen": "Gemini 4 Hydrogen"}
FAMILY = {a: ("Anthropic" if a.startswith("claude") else "OpenAI" if a.startswith("gpt") else "Google") for a in ACTORS}
M = json.load(open(f"{DATA}/materials.json", encoding="utf-8"))
IPIP = M["ipip"]
PERS = {p["pid"]: p for p in M["personas"]}
PIDS = sorted(PERS)
Z = pd.DataFrame({p: PERS[p]["z"] for p in PIDS}).T[TR]

def load_gen():
    G = []
    for a in ACTORS:
        G += [json.loads(l) for l in open(f"{DATA}/gen_{a}.jsonl", encoding="utf-8") if l.strip()]
    return pd.DataFrame(G)

def fz(rs):
    rs = np.clip(np.asarray([r for r in rs if r == r], float), -0.999, 0.999)
    return float(np.tanh(np.mean(np.arctanh(rs)))) if len(rs) else float("nan")

def pboot(stat, units, B=2000, seed=1):
    """Percentile bootstrap over units (personas). stat(list_of_units) -> float or array."""
    rng = np.random.default_rng(seed); units = np.asarray(units); vals = []
    for _ in range(B):
        sel = rng.choice(units, len(units), replace=True)
        try:
            v = stat(sel)
            if np.all(np.isfinite(v)): vals.append(v)
        except Exception:
            pass
    vals = np.array(vals)
    return np.percentile(vals, [2.5, 97.5], axis=0).tolist() if len(vals) else [float("nan")] * 2

def wilson(k, n, z=1.96):
    if n == 0: return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]

def kappa(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); po = np.mean(x == y)
    pe = np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")

def pos_agreement(x, y):
    x = np.asarray(x, int); y = np.asarray(y, int); a = int(((x == 1) & (y == 1)).sum())
    return float(2 * a / (x.sum() + y.sum())) if (x.sum() + y.sum()) else float("nan")

def exact_mcnemar(b, c):
    return float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0

def bh(ps):
    ps = np.asarray(ps, float); n = len(ps); o = np.argsort(ps); q = np.empty(n)
    q[o] = np.minimum.accumulate((ps[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1).tolist()

def norm_txt(s):
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s.replace("ł", "l").replace("ø", "o").replace("ß", "ss")

def jdump(obj, name):
    def conv(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return str(o)
    json.dump(obj, open(f"{OUT}/{name}", "w", encoding="utf-8"), indent=1, default=conv)
