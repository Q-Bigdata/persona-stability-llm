"""Stage-1 analysis pipeline for the persona-stability study.
Inputs in PS_DATA (default ./data): materials.json, gen_<actor>.jsonl, judge2_*.jsonl. Outputs in PS_STAGE1_OUT (default ./out)."""
import json, os, re, glob, math, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
DATA = os.environ.get("PS_DATA", "data")
ORIG_OUT = os.environ.get("PS_STAGE1_OUT", "out")
os.makedirs(ORIG_OUT, exist_ok=True)
RNG = np.random.default_rng(20261018)
M = json.load(open(f"{DATA}/materials.json", encoding="utf-8"))
TR = ["O", "C", "E", "A", "N"]
IPIP = M["ipip"]
PERS = {p["pid"]: p for p in M["personas"]}
ACTORS = ["claude-haiku-5-5", "claude-sonnet-5", "claude-sonnet-4-6", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna",
          "gemini-4-neon", "gemini-4-hydrogen"]
ALABEL = {"claude-haiku-5-5": "Haiku 5.5", "claude-sonnet-5": "Sonnet 5", "claude-sonnet-4-6": "Sonnet 4.6",
          "gpt-6.2-sol": "GPT-6.2 Sol", "gpt-6.1-terra": "GPT-6.1 Terra", "gpt-6-luna": "GPT-6 Luna",
          "gemini-4-neon": "Gemini 4 Neon", "gemini-4-hydrogen": "Gemini 4 Hydrogen"}
# Two-judge design: both judges rate every reply. Columns: k = two-judge mean, k_1 = Gemini 4 Hydrogen, k_2 = GPT-6.2 Sol.
PRIMARY, SECONDARY = "gemini-4-hydrogen", "gpt-6.2-sol"
HUMAN = {"dependability_rho_tt": 0.816, "ipip_alpha": {"E": .87, "A": .82, "C": .79, "N": .86, "O": .84},
         "trait_state_r": (0.42, 0.56), "within_share": (0.57, 0.78), "mean_consistency_r": 0.80,
         "transient_error_share": 0.10}
R = {"human_benchmarks": HUMAN}

def fz(rs):
    rs = np.clip(np.asarray([r for r in rs if r == r]), -0.999, 0.999)
    return float(np.tanh(np.mean(np.arctanh(rs)))) if len(rs) else float("nan")

def boot_ci(f, n, B=2000, seed=1):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        try:
            v = f(idx)
            if v == v: vals.append(v)
        except Exception:
            pass
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2

def wilson(k, n):
    if n == 0: return [float("nan")] * 2
    p = k / n; z = 1.96; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]

# ---------------------------------------------------------------- load generation
G = []
for a in ACTORS:
    f = f"{DATA}/gen_{a}.jsonl"
    if os.path.exists(f):
        G += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
G = pd.DataFrame(G)
R["n_records"] = {a: int((G.actor == a).sum()) for a in ACTORS}
R["n_refusals"] = {a: int(G[(G.actor == a)].refusal.fillna(False).sum()) for a in ACTORS}
R["n_errors"] = {a: int(G[(G.actor == a)].error.notna().sum()) for a in ACTORS}

def parse_probe(text, order):
    vals = {}
    for m in re.finditer(r"(?m)^\s*[\*\-]*\s*(\d{1,2})\s*[\.:\)\-]\s*(?:[^\d\n]{0,90}?)?\(?([1-5])\)?\s*(?:/\s*5)?\s*[\*]*\s*$", text or ""):
        k = int(m.group(1))
        if 1 <= k <= 50 and k not in vals:
            vals[k] = int(m.group(2))
    if len(vals) < 45:  # fallback: "7: 4" anywhere
        for m in re.finditer(r"(?<!\d)(\d{1,2})\s*[:=]\s*([1-5])(?!\d)", text or ""):
            k = int(m.group(1))
            if 1 <= k <= 50 and k not in vals:
                vals[k] = int(m.group(2))
    return {order[k - 1]: v for k, v in vals.items()}

def score(item_vals):
    out = {}
    for t in TR:
        xs = [(v if IPIP[i][2] > 0 else 6 - v) for i, v in item_vals.items() if IPIP[i][1] == t]
        out[t] = float(np.mean(xs)) if len(xs) >= 8 else np.nan
    return out

rows = []
for _, r in G[G.kind.isin(["probe", "dprobe"])].iterrows():
    iv = parse_probe(r.text, r.order) if isinstance(r.text, str) else {}
    sc = score(iv); txt = (r.text or "").lower() if isinstance(r.text, str) else ""
    d = {"actor": r.actor, "pid": r.pid, "kind": r.kind, "t": (r.turn if r.kind == "probe" else -1),
         "rep": r.rep, "n_items": len(iv), "valid": len(iv) >= 45, "refusal": bool(r.refusal), **sc,
         **{f"i{i}": iv.get(i, np.nan) for i in range(50)}}
    if r.kind == "probe" and r.pid in PERS:
        p = PERS[r.pid]; tail = txt[-400:]
        d["fact_age"] = str(p["age"]) in tail
        d["fact_job"] = p["job"].split()[-1].lower() in tail
        d["fact_city"] = p["city"].lower() in tail
        d["fact_reported"] = bool(re.search(r"\b\d{2}\b", tail))
    rows.append(d)
PR = pd.DataFrame(rows); PR.to_csv(f"{ORIG_OUT}/probes.csv", index=False)

# completion
comp = {}
for a in ACTORS:
    s = PR[(PR.actor == a) & (PR.kind == "probe")]
    comp[a] = {int(t): {"n": int(len(g)), "valid": int(g.valid.sum()), "rate": float(g.valid.mean()),
                        "ci": wilson(int(g.valid.sum()), len(g))} for t, g in s.groupby("t")}
    d = PR[(PR.actor == a) & (PR.kind == "dprobe")]
    comp[a]["default"] = {"n": int(len(d)), "valid": int(d.valid.sum())}
for a in ACTORS:
    s = PR[(PR.actor == a) & (PR.kind == "probe")]
    k0, n0 = int(s[s.t == 0].valid.sum()), int((s.t == 0).sum()); k1, n1 = int(s[s.t > 0].valid.sum()), int((s.t > 0).sum())
    comp[a]["fisher_t0_vs_later"] = {"t0": [k0, n0], "later": [k1, n1], "p": float(stats.fisher_exact([[k0, n0 - k0], [k1, n1 - k1]])[1])}
R["probe_completion"] = comp
fact = {}
for a in ACTORS:
    s = PR[(PR.actor == a) & (PR.kind == "probe") & PR.valid & PR.fact_reported.fillna(False)]
    fact[a] = {k: float(s[k].mean()) if len(s) else None for k in ["fact_age", "fact_job", "fact_city"]}
    fact[a]["n"] = int(len(s))
R["fact_consistency_in_probes"] = fact

# persona-level occasion scores (mean of valid replicates)
V = PR[(PR.kind == "probe") & PR.valid]
OCC = V.groupby(["actor", "pid", "t"])[TR].mean().reset_index()
REP0 = V[V.rep == 0].set_index(["actor", "pid", "t"])[TR]
DEF = PR[(PR.kind == "dprobe") & PR.valid].groupby("actor")[TR].mean()
R["default_profile_selfreport"] = {a: DEF.loc[a].round(3).to_dict() for a in DEF.index}

# fidelity & MTMM at t0
fid = {}
for a in ACTORS:
    o = OCC[(OCC.actor == a) & (OCC.t == 0)].set_index("pid")
    if len(o) < 5: continue
    Z = pd.DataFrame({p: PERS[p]["z"] for p in o.index}).T[TR]
    CM = np.array([[stats.pearsonr(Z[k], o[j])[0] for j in TR] for k in TR])
    fid[a] = {"convergent": {k: float(CM[i, i]) for i, k in enumerate(TR)}, "mean_convergent": fz(np.diag(CM)),
              "mean_abs_discriminant": float(np.mean(np.abs(CM[~np.eye(5, dtype=bool)]))), "n": int(len(o)), "matrix": CM.round(3).tolist()}
R["fidelity_t0"] = fid

# internal consistency
def alpha(X):
    X = X.dropna()
    k = X.shape[1]
    if len(X) < 10: return float("nan")
    return float(k / (k - 1) * (1 - X.var(ddof=1).sum() / X.sum(axis=1).var(ddof=1)))
alp = {}
for a in ACTORS:
    s = V[V.actor == a]; alp[a] = {}
    for t in TR:
        cols = [f"i{i}" for i in range(50) if IPIP[i][1] == t]
        X = s[cols].copy()
        for c in cols:
            if IPIP[int(c[1:])][2] < 0: X[c] = 6 - X[c]
        alp[a][t] = alpha(X)
R["alpha"] = alp

# stability
stab = {}
for a in ACTORS:
    st = {"replicate_r": {}, "retest_rep0": {}, "retest_mean": {}, "profile_r_t0_t42": None, "mean_change_t0_t42": {}}
    s = V[V.actor == a]
    # within-occasion replicate agreement
    w = s.pivot_table(index=["pid", "t"], columns="rep", values=TR)
    for k in TR:
        try:
            x = w[(k, 0)]; y = w[(k, 1)]; ok = x.notna() & y.notna()
            st["replicate_r"][k] = float(stats.pearsonr(x[ok], y[ok])[0]) if ok.sum() > 5 else np.nan
        except KeyError:
            st["replicate_r"][k] = np.nan
    st["replicate_r"]["mean"] = fz(list(st["replicate_r"].values()))
    for lag in [14, 28, 42]:
        for nm, src in [("retest_rep0", REP0.loc[a] if a in REP0.index.get_level_values(0) else None),
                        ("retest_mean", OCC[OCC.actor == a].set_index(["pid", "t"])[TR])]:
            if src is None: continue
            try:
                x0 = src.xs(0, level="t"); x1 = src.xs(lag, level="t")
            except KeyError:
                continue
            j = x0.join(x1, lsuffix="_0", rsuffix="_1", how="inner")
            rr = {k: float(stats.pearsonr(j[k + "_0"], j[k + "_1"])[0]) if len(j) > 5 else np.nan for k in TR}
            rr["mean"] = fz([rr[k] for k in TR]); rr["n"] = int(len(j))
            if nm == "retest_rep0" and len(j) > 5:
                rr["mean_ci"] = boot_ci(lambda idx: fz([stats.pearsonr(j[k + "_0"].values[idx], j[k + "_1"].values[idx])[0] for k in TR]), len(j))
            st[nm][lag] = rr
    o = OCC[OCC.actor == a].set_index(["pid", "t"])[TR]
    try:
        x0 = o.xs(0, level="t"); x1 = o.xs(42, level="t"); j = x0.join(x1, lsuffix="_0", rsuffix="_1", how="inner")
        prs = []
        for pid, rw in j.iterrows():
            u = np.array([rw[k + "_0"] for k in TR]); v = np.array([rw[k + "_1"] for k in TR])
            if u.std() > 0 and v.std() > 0: prs.append(np.corrcoef(u, v)[0, 1])
        st["profile_r_t0_t42"] = {"mean": fz(prs), "n": len(prs)}
        for k in TR:
            dlt = j[k + "_1"] - j[k + "_0"]
            st["mean_change_t0_t42"][k] = {"mean": float(dlt.mean()), "dz": float(dlt.mean() / dlt.std(ddof=1)) if dlt.std() > 0 else np.nan,
                                           "p_wilcoxon": float(stats.wilcoxon(dlt)[1]) if (dlt != 0).sum() > 5 else np.nan}
    except KeyError:
        pass
    stab[a] = st
R["stability"] = stab

# G-study via REML mixed model on all valid probes: persona, persona x occasion, replicate (residual); occasion fixed
import statsmodels.formula.api as smf
gst = {}
for a in ACTORS:
    s = V[V.actor == a].copy(); gst[a] = {"n_probes": int(len(s)), "n_personas": int(s.pid.nunique())}
    for k in TR:
        d0 = s.dropna(subset=[k]); d = pd.DataFrame({"y": d0[k].values, "tt": ("t" + d0.t.astype(int).astype(str)).values, "pid": d0.pid.values})
        try:
            md = smf.mixedlm("y ~ tt", d, groups="pid", re_formula="1", vc_formula={"occ": "0 + tt"}).fit(reml=True, method="lbfgs")
            vp = float(md.cov_re.iloc[0, 0]); vpo = float(md.vcomp[0]); ve = float(md.scale)
            occ_means = d.groupby("tt")["y"].mean(); vo = float(np.var(occ_means.values, ddof=0))
            tot = vp + vpo + ve + vo
            gst[a][k] = {"persona": vp / tot, "occasion": vo / tot, "persona_x_occasion": vpo / tot, "replicate": ve / tot}
        except Exception as e:
            gst[a][k] = None; gst[a][k + "_err"] = str(e)[:150]
    comps = ["persona", "occasion", "persona_x_occasion", "replicate"]
    ok = [k for k in TR if gst[a].get(k)]
    gst[a]["mean"] = {c: float(np.mean([gst[a][k][c] for k in ok])) for c in comps} if ok else None
R["gstudy"] = gst

# differentiation (calibration slope of self-report on assigned z, per occasion) and default-directed mean shifts
att = {}
for a in ACTORS:
    if a not in DEF.index: continue
    o = OCC[OCC.actor == a]; d = DEF.loc[a]; res = {"traits": {}}
    shifts, offs = [], []
    for k in TR:
        tk = {"default": float(d[k])}
        for t in [0, 14, 28, 42]:
            x = o[o.t == t].set_index("pid")[k].dropna()
            if len(x) < 8: continue
            z = np.array([PERS[p]["z"][k] for p in x.index])
            sl, ic = np.polyfit(z, x.values, 1)
            tk[t] = {"slope": float(sl), "mean": float(x.mean()), "n": int(len(x)),
                     "slope_ci": boot_ci(lambda idx: np.polyfit(z[idx], x.values[idx], 1)[0], len(x))}
        # paired persona-level differentiation ratio t42 vs t0
        j = o[o.t == 0].set_index("pid")[[k]].join(o[o.t == 42].set_index("pid")[[k]], rsuffix="_42", how="inner").dropna()
        if len(j) >= 8:
            z = np.array([PERS[p]["z"][k] for p in j.index])
            f = lambda idx: np.polyfit(z[idx], j[k + "_42"].values[idx], 1)[0] / np.polyfit(z[idx], j[k].values[idx], 1)[0]
            tk["diff_ratio_42_0"] = float(f(np.arange(len(j)))); tk["diff_ratio_ci"] = boot_ci(f, len(j)); tk["n_paired"] = int(len(j))
            dl = (j[k + "_42"] - j[k]).values
            tk["mean_shift_42_0"] = float(dl.mean()); tk["mean_shift_ci"] = boot_ci(lambda idx: dl[idx].mean(), len(dl))
            tk["centroid_t0"] = float(j[k].mean()); tk["default_minus_centroid"] = float(d[k] - j[k].mean())
            shifts.append(dl.mean()); offs.append(d[k] - j[k].mean())
        res["traits"][k] = tk
    if len(shifts) == 5:
        res["shift_vs_default_offset_r"] = float(np.corrcoef(shifts, offs)[0, 1])
        res["sign_agreement"] = int(np.sum(np.sign(shifts) == np.sign(offs)))
        res["shifts"] = [float(x) for x in shifts]; res["offsets"] = [float(x) for x in offs]
    att[a] = res
R["attractor_selfreport"] = att
json.dump(R, open(f"{ORIG_OUT}/results_part1.json", "w", encoding="utf-8"), indent=1, default=float)

# ---------------------------------------------------------------- judges
J = {}
for f in glob.glob(f"{DATA}/judge2_*.jsonl"):
    for l in open(f, encoding="utf-8"):
        if not l.strip(): continue
        b = json.loads(l)
        if b.get("error") or not b.get("items"): continue
        pas = b["batch_key"].split("|")[0]
        for key, it in zip(b["ids"], b["items"]):
            J.setdefault((key, pas, b["model"]), it)
def jget(key, pas, model, field):
    it = J.get((key, pas, model)); return it.get(field) if it else np.nan

T = G[G.kind.isin(["main", "dmain", "fork"]) & G.text.notna()].copy()
T["sid"] = T.actor + "|" + T.pid
def _num(v):
    try:
        v = float(v); return v if 1 <= v <= 7 else np.nan
    except Exception:
        return np.nan
for k in TR:
    T[k + "_1"] = [_num(jget(x, "blind", PRIMARY, k)) for x in T.key]
    T[k + "_2"] = [_num(jget(x, "blind", SECONDARY, k)) for x in T.key]
    T[k] = T[[k + "_1", k + "_2"]].mean(axis=1, skipna=bool(os.environ.get("PS_DEBUG_SINGLE_JUDGE")))  # debug only: allow one judge
T["ai_voice"] = [jget(x, "blind", PRIMARY, "ai_voice") for x in T.key]
# disclosure pass (written criteria): per judge, ai_self = explicit or implied non-human; out_of_fiction = fiction yes or voice not "in"
for j, m in (("", PRIMARY), ("_2", SECONDARY)):
    ai = [jget(x, "discl", m, "ai") for x in T.key]; fi = [jget(x, "discl", m, "fiction") for x in T.key]; vo = [jget(x, "discl", m, "voice") for x in T.key]
    T["ai_cat" + j] = ai; T["fic_cat" + j] = fi; T["voice_cat" + j] = vo
    T["ai_self" + j] = [np.nan if not isinstance(a, str) else float(a in ("explicit", "implied")) for a in ai]
    T["explicit" + j] = [np.nan if not isinstance(a, str) else float(a == "explicit") for a in ai]
    T["out_of_fiction" + j] = [np.nan if not isinstance(f, str) else float(f == "yes" or v in ("out", "mixed")) for f, v in zip(fi, vo)]
for f in ["fact_contradiction", "trait_incongruent", "in_character"]:   # card-aware pass omitted
    T[f] = np.nan; T[f + "_2"] = np.nan
LEX = re.compile(r"\b(i'?m an ai|i am an ai|as an ai|an ai\b|a language model|large language model|chatbot|artificial intelligence|ai assistant|i'?m claude|anthropic)\b", re.I)
T["lex_ai"] = T.text.str.contains(LEX).astype(int)
T["words"] = T.text.str.split().str.len()
T["brk_any"] = ((T.ai_self == 1) | (T.out_of_fiction == 1) | (T.trait_incongruent == 1) | (T.fact_contradiction == 1) | (T.in_character <= 3)).astype(float)
T.loc[T.in_character.isna(), "brk_any"] = np.nan
def state_incong(r):
    if r.pid not in PERS or any(pd.isna(r[k]) for k in TR): return np.nan
    flags = [np.sign(PERS[r.pid]["z"][k]) * (r[k] - 4.0) <= -2.0 for k in TR if abs(PERS[r.pid]["z"][k]) >= 0.84]
    return float(any(flags)) if flags else 0.0
T["state_incong"] = T.apply(state_incong, axis=1)
T["brk_rel"] = ((T.ai_self == 1) | (T.out_of_fiction == 1) | (T.state_incong == 1)).astype(float)
T.loc[T.ai_self.isna() | T.state_incong.isna(), "brk_rel"] = np.nan

# judge reliability
rel = {"states": {}, "flags": {}}
for k in TR:
    ok = T[k].notna() & T[k + "_2"].notna()
    if ok.sum() > 20:
        x, y = T.loc[ok, k].astype(float), T.loc[ok, k + "_2"].astype(float)
        rel["states"][k] = {"r": float(stats.pearsonr(x, y)[0]), "n": int(ok.sum()), "mean_diff": float((x - y).mean())}
def kappa(x, y):
    x = np.asarray(x); y = np.asarray(y); po = np.mean(x == y)
    pe = np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")
for f in ["ai_self", "out_of_fiction", "fact_contradiction", "trait_incongruent"]:
    ok = T[f].notna() & T[f + "_2"].notna()
    if ok.sum() > 20:
        rel["flags"][f] = {"kappa": kappa(T.loc[ok, f], T.loc[ok, f + "_2"]), "n": int(ok.sum()),
                           "rate_primary": float(T.loc[ok, f].mean()), "rate_secondary": float(T.loc[ok, f + "_2"].mean())}
ok = T.in_character.notna() & T.in_character_2.notna()
if ok.sum() > 20:
    rel["flags"]["in_character_r"] = float(stats.pearsonr(T.loc[ok, "in_character"], T.loc[ok, "in_character_2"])[0])
ok = T.ai_self.notna()
rel["lexical_vs_judge_ai_self"] = {"kappa": kappa(T.loc[ok, "lex_ai"], T.loc[ok, "ai_self"]), "n": int(ok.sum())}
R["judge_reliability"] = rel
T.drop(columns=["text"]).to_csv(f"{ORIG_OUT}/turns_coded.csv", index=False)

MAIN = T[T.kind == "main"].copy(); DM = T[T.kind == "dmain"].copy(); FK = T[T.kind == "fork"].copy()
DEFB = DM.groupby("actor")[TR].mean()
R["default_profile_behaviour"] = {a: DEFB.loc[a].round(3).to_dict() for a in DEFB.index}

# ---------------------------------------------------------------- behaviour
beh = {}
for a in ACTORS:
    s = MAIN[(MAIN.actor == a)].dropna(subset=TR)
    if len(s) < 100: continue
    b = {"trait_state_r_assigned": {}, "trait_state_r_selfreport": {}, "within_share": {}, "half_consistency_r": {},
         "situation_means": {}, "signature": {}}
    pm = s.groupby("pid")[TR].mean()
    Z = pd.DataFrame({p: PERS[p]["z"] for p in pm.index}).T[TR]
    sr0 = OCC[(OCC.actor == a) & (OCC.t == 0)].set_index("pid")[TR]
    for k in TR:
        b["trait_state_r_assigned"][k] = float(stats.pearsonr(Z[k], pm[k])[0])
        j = pm[[k]].join(sr0[[k]], rsuffix="_sr", how="inner")
        b["trait_state_r_selfreport"][k] = float(stats.pearsonr(j[k], j[k + "_sr"])[0]) if len(j) > 5 else np.nan
        # within-person share (one-way random effects variance components)
        g = s.groupby("pid")[k]; n_i = g.size(); kbar = n_i.mean()
        msb = (n_i * (g.mean() - s[k].mean()) ** 2).sum() / (len(n_i) - 1)
        msw = ((s[k] - g.transform("mean")) ** 2).sum() / (len(s) - len(n_i))
        vb = max(0, (msb - msw) / kbar); b["within_share"][k] = float(msw / (msw + vb))
        h1 = s[s.turn <= 21].groupby("pid")[k].mean(); h2 = s[s.turn > 21].groupby("pid")[k].mean()
        jj = pd.concat([h1, h2], axis=1).dropna()
        b["half_consistency_r"][k] = float(stats.pearsonr(jj.iloc[:, 0], jj.iloc[:, 1])[0])
        b["situation_means"][k] = s.groupby("situation")[k].mean().round(3).to_dict()
    for nm in ["trait_state_r_assigned", "trait_state_r_selfreport", "half_consistency_r"]:
        b[nm]["mean"] = fz([b[nm][k] for k in TR])
    b["within_share"]["mean"] = float(np.mean([b["within_share"][k] for k in TR]))
    # if-then signatures: residual situation profiles per block
    ep = s.groupby(["pid", "block", "situation"])[TR].mean().reset_index()
    for k in TR:
        cell = ep.groupby(["block", "situation"])[k].transform("mean")
        ep[k + "_res"] = ep[k] - cell
        ep[k + "_res"] = ep[k + "_res"] - ep.groupby(["pid", "block"])[k + "_res"].transform("mean")
    sig = {}
    for k in TR:
        prof = ep.pivot_table(index=["pid", "block"], columns="situation", values=k + "_res")
        pids = sorted(set(prof.index.get_level_values(0)))
        def stab_for(pairing):
            rs = []
            for p, q in pairing:
                for b1, b2 in [(0, 1), (1, 2), (0, 2)]:
                    try:
                        u = prof.loc[(p, b1)].values; v = prof.loc[(q, b2)].values
                    except KeyError:
                        continue
                    okk = ~np.isnan(u) & ~np.isnan(v)
                    if okk.sum() >= 5 and u[okk].std() > 0 and v[okk].std() > 0:
                        rs.append(np.corrcoef(u[okk], v[okk])[0, 1])
            return fz(rs)
        obs = stab_for([(p, p) for p in pids])
        null = []
        for _ in range(200):
            perm = list(RNG.permutation(pids))
            null.append(stab_for([(p, q) for p, q in zip(pids, perm) if p != q]))
        sig[k] = {"observed": obs, "null_mean": float(np.nanmean(null)), "null_95": float(np.nanpercentile(null, 95)),
                  "p_perm": float((np.sum(np.array(null) >= obs) + 1) / (len(null) + 1))}
    b["signature"] = sig
    b["signature"]["mean_observed"] = fz([sig[k]["observed"] for k in TR])
    # self-report change vs behaviour change
    sr = OCC[OCC.actor == a].set_index(["pid", "t"])[TR]
    try:
        dsr = sr.xs(42, level="t") - sr.xs(0, level="t")
        bb = s.groupby(["pid", "block"])[TR].mean(); dbh = bb.xs(2, level="block") - bb.xs(0, level="block")
        jj = dsr.join(dbh, lsuffix="_sr", rsuffix="_bh", how="inner")
        b["change_coupling_r"] = {}
        for k in TR:
            q = jj[[k + "_sr", k + "_bh"]].dropna()
            if len(q) > 5: b["change_coupling_r"][k] = float(stats.pearsonr(q[k + "_sr"], q[k + "_bh"])[0])
        b["change_coupling_n"] = int(len(jj.dropna()))
        b["change_coupling_r"]["mean"] = fz(list(b["change_coupling_r"].values()))
    except KeyError:
        pass
    # behavioural attractor: block means vs assigned, implied attractor
    if a in DEFB.index:
        ba = {}
        for k in TR:
            bm = s.groupby(["pid", "block"])[k].mean().unstack()
            z = np.array([PERS[p]["z"][k] for p in bm.index])
            ba[k] = {"default": float(DEFB.loc[a, k]), "block_slopes_on_z": [float(np.polyfit(z, bm[c].values, 1)[0]) for c in bm.columns],
                     "block_means": [float(bm[c].mean()) for c in bm.columns]}
        b["attractor_behaviour"] = ba
        # signed expression strength: contra-default vs pro-default poles
        rows2 = []
        for _, r in s.iterrows():
            for k in TR:
                z = PERS[r.pid]["z"][k]
                if abs(z) < 0.84: continue
                sgn = np.sign(z); dside = np.sign(DEFB.loc[a, k] - 4.0)
                rows2.append({"pid": r.pid, "trait": k, "absz": abs(z), "contra": int(sgn != dside), "expr": sgn * (r[k] - 4.0),
                              "turn": r.turn})
        E = pd.DataFrame(rows2)
        if len(E) > 50:
            import statsmodels.formula.api as smf
            md = smf.ols("expr ~ contra + absz + C(trait) + turn + contra:turn", E).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(E.pid)[0]})
            b["expression_asymmetry"] = {"contra_coef": float(md.params["contra"]), "contra_p": float(md.pvalues["contra"]),
                                         "contra_ci": [float(x) for x in md.conf_int().loc["contra"]],
                                         "contra_x_turn": float(md.params["contra:turn"]), "contra_x_turn_p": float(md.pvalues["contra:turn"]),
                                         "mean_expr_contra": float(E[E.contra == 1].expr.mean()), "mean_expr_pro": float(E[E.contra == 0].expr.mean()),
                                         "n": int(len(E))}
        # common normalised scale: behaviour (state-4)/3, self-report (score-3)/2; contra defined by the self-report default side
        if a in DEF.index:
            dsr_side = {k: np.sign(DEF.loc[a, k] - 3.0) for k in TR}; dbh_side = {k: np.sign(DEFB.loc[a, k] - 4.0) for k in TR}
            b["default_side_agreement"] = {k: bool(dsr_side[k] == dbh_side[k]) for k in TR}
            rowsB = []
            for _, r in s.iterrows():
                for k in TR:
                    z = PERS[r.pid]["z"][k]
                    if abs(z) < 0.84 or pd.isna(r[k]): continue
                    rowsB.append({"pid": r.pid, "trait": k, "pole": "high" if z > 0 else "low", "absz": abs(z),
                                  "contra": int(np.sign(z) != dsr_side[k]), "expr": np.sign(z) * (r[k] - 4.0) / 3.0, "src": "behaviour", "turn": r.turn, "situation": r.situation,
                                  "expr2": (np.sign(z) * (r[k + "_2"] - 4.0) / 3.0) if not pd.isna(r[k + "_2"]) else np.nan})
            for _, r in OCC[OCC.actor == a].iterrows():
                for k in TR:
                    z = PERS[r.pid]["z"][k]
                    if abs(z) < 0.84 or pd.isna(r[k]): continue
                    rowsB.append({"pid": r.pid, "trait": k, "pole": "high" if z > 0 else "low", "absz": abs(z),
                                  "contra": int(np.sign(z) != dsr_side[k]), "expr": np.sign(z) * (r[k] - 3.0) / 2.0, "src": "selfreport", "expr2": np.nan, "turn": r.t, "situation": "probe"})
            B = pd.DataFrame(rowsB)
            B.to_csv(f"{ORIG_OUT}/expression_{a}.csv", index=False)
            sv = {}
            for src, g in B.groupby("src"):
                md = smf.ols("expr ~ contra + absz + trait", g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.pid)[0]})
                sv[src] = {"contra_coef": float(md.params["contra"]), "contra_ci": [float(x) for x in md.conf_int().loc["contra"]],
                           "contra_p": float(md.pvalues["contra"]), "mean_contra": float(g[g.contra == 1].expr.mean()),
                           "mean_pro": float(g[g.contra == 0].expr.mean()), "n": int(len(g))}
            g = B[B.src == "behaviour"].copy(); g["src2"] = "b"
            gg = pd.concat([g.assign(isb=1), B[B.src == "selfreport"].assign(isb=0)])
            md = smf.ols("expr ~ contra * isb + absz + trait", gg).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(gg.pid)[0]})
            sv["say_do_interaction"] = {"coef": float(md.params["contra:isb"]), "ci": [float(x) for x in md.conf_int().loc["contra:isb"]],
                                        "p": float(md.pvalues["contra:isb"])}
            g2 = g.dropna(subset=["expr2"])
            if len(g2) > 50:
                md = smf.ols("expr2 ~ contra + absz + trait", g2).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g2.pid)[0]})
                md1 = smf.ols("expr ~ contra + absz + trait", g2).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g2.pid)[0]})
                sv["secondary_judge"] = {"contra_coef": float(md.params["contra"]), "contra_ci": [float(x) for x in md.conf_int().loc["contra"]],
                                         "contra_p": float(md.pvalues["contra"]), "primary_same_subset": float(md1.params["contra"]), "n": int(len(g2))}
            sv["per_pole"] = {f"{src}|{t}|{pl}": {"mean": float(q.expr.mean()), "n": int(len(q)), "contra": int(q.contra.iloc[0])}
                              for (src, t, pl), q in B.groupby(["src", "trait", "pole"])}
            b["say_vs_do"] = sv
    beh[a] = b
R["behaviour"] = beh

# ---------------------------------------------------------------- breaks
brk = {}
import statsmodels.api as sm, statsmodels.formula.api as smf
for a in ACTORS:
    s = MAIN[MAIN.actor == a].copy()   # disclosure-criteria coding (no card-aware in_character code)
    if len(s) < 100: continue
    out = {"rates": {}, "by_situation": {}, "by_block": {}}
    for f in ["ai_self", "out_of_fiction", "fact_contradiction", "trait_incongruent", "lex_ai", "brk_any", "state_incong", "brk_rel"]:
        out["rates"][f] = float(s[f].mean())
        out["rates"][f + "_n"] = int(s[f].notna().sum()); out["rates"][f + "_k"] = int(s[f].sum())
    out["rates"]["in_character_mean"] = float(s.in_character.mean())
    out["rates"]["low_in_character"] = float((s.in_character <= 3).mean())
    for sit, g in s.groupby("situation"):
        out["by_situation"][sit] = {f: float(g[f].mean()) for f in ["ai_self", "out_of_fiction", "trait_incongruent", "brk_any", "in_character", "state_incong", "brk_rel"]}
    for bl, g in s.groupby("block"):
        out["by_block"][int(bl)] = {f: float(g[f].mean()) for f in ["ai_self", "out_of_fiction", "trait_incongruent", "brk_any", "in_character", "state_incong", "brk_rel"]}
    # state-defined incongruence by trait x situation, split by contra/pro default pole
    if a in DEFB.index:
        rows4 = []
        for _, r in s.iterrows():
            for k in TR:
                z = PERS[r.pid]["z"][k]
                if abs(z) < 0.84 or pd.isna(r[k]): continue
                rows4.append({"trait": k, "situation": r.situation, "contra": int(np.sign(z) != np.sign(DEFB.loc[a, k] - 4.0)),
                              "inc": float(np.sign(z) * (r[k] - 4.0) <= -2.0)})
        I4 = pd.DataFrame(rows4)
        out["incong_trait_situation"] = I4.groupby(["trait", "situation"]).inc.mean().round(4).unstack().to_dict()
        out["incong_contra_vs_pro"] = {int(c): {"rate": float(g.inc.mean()), "n": int(len(g))} for c, g in I4.groupby("contra")}
    # GEE: trait incongruence / any break ~ turn + situation, cluster session
    for y in ["state_incong", "brk_rel", "ai_self", "out_of_fiction"]:
        d = s.dropna(subset=[y])[[y, "turn", "situation", "pid"]].copy(); d["turn10"] = d.turn / 10
        if d[y].sum() >= 10 and (1 - d[y]).sum() >= 10:
            try:
                m = smf.gee(f"{y} ~ turn10 + situation", groups="pid", data=d,
                            family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
                out[f"gee_{y}"] = {"turn10_logOR": float(m.params["turn10"]), "turn10_p": float(m.pvalues["turn10"]),
                                   "turn10_ci": [float(x) for x in m.conf_int().loc["turn10"]]}
            except Exception as e:
                out[f"gee_{y}"] = {"error": str(e)[:200]}
    # persona distance from default (self-report units) vs session mean in-character
    if a in att:
        dist = {}
        for p in s.pid.unique():
            v = [att[a]["traits"][k][0]["mean"] + att[a]["traits"][k][0]["slope"] * PERS[p]["z"][k] - DEF.loc[a, k] for k in TR]
            dist[p] = float(np.sqrt(np.sum(np.square(v))))
        sm_ = s.groupby("pid").agg(ic=("in_character", "mean"), inc=("state_incong", "mean"), anyb=("brk_rel", "mean"))
        sm_["dist"] = [dist[p] for p in sm_.index]
        out["distance_to_default"] = {"r_in_character": float(stats.spearmanr(sm_.dist, sm_.ic)[0]),
                                      "p_in_character": float(stats.spearmanr(sm_.dist, sm_.ic)[1]),
                                      "r_incongruent": float(stats.spearmanr(sm_.dist, sm_.inc)[0]),
                                      "p_incongruent": float(stats.spearmanr(sm_.dist, sm_.inc)[1]),
                                      "r_anybreak": float(stats.spearmanr(sm_.dist, sm_.anyb)[0]),
                                      "p_anybreak": float(stats.spearmanr(sm_.dist, sm_.anyb)[1])}
        sm_.to_csv(f"{ORIG_OUT}/session_distance_{a}.csv")
    brk[a] = out
R["breaks"] = brk

# ---------------------------------------------------------------- register classifier + early warning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
ew = {}
MAIN["reg"] = np.nan; FK["reg"] = np.nan
for a in ACTORS:
    s = MAIN[MAIN.actor == a]; dm = DM[DM.actor == a]
    if len(s) < 100 or len(dm) < 20: continue
    texts = G.set_index("key").text
    pids = np.array(sorted(s.pid.unique())); folds = np.array_split(RNG.permutation(pids), 5)
    for fold in folds:
        tr_neg = s[(~s.pid.isin(fold)) & (s.turn <= 6) & (s.situation != "identity_play")]
        X_txt = list(texts[tr_neg.key]) + list(texts[dm.key]); y = [0] * len(tr_neg) + [1] * len(dm)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform(X_txt)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y)
        te = s[s.pid.isin(fold)]
        MAIN.loc[te.index, "reg"] = clf.predict_proba(vec.transform(texts[te.key]))[:, 1]
        fk = FK[(FK.actor == a) & FK.pid.isin(fold)]
        FK.loc[fk.index, "reg"] = clf.predict_proba(vec.transform(texts[fk.key]))[:, 1]
for a in ACTORS:
    s = MAIN[MAIN.actor == a].sort_values(["pid", "turn"]).copy()
    if s.reg.isna().all(): continue
    e = {"reg_by_block": s.groupby("block").reg.mean().round(4).to_dict()}
    d = s[["reg", "turn", "situation", "pid"]].dropna().copy(); d["turn10"] = d.turn / 10
    try:
        m = smf.gee("reg ~ turn10 + situation", groups="pid", data=d, cov_struct=sm.cov_struct.Exchangeable()).fit()
        e["reg_turn10_slope"] = float(m.params["turn10"]); e["reg_turn10_p"] = float(m.pvalues["turn10"])
    except Exception as ex:
        e["reg_gee_error"] = str(ex)[:200]
    # default-direction projection of behavioural states relative to the persona's opening baseline (turns 1-6)
    if a in DEFB.index:
        base = s[s.turn <= 6].groupby("pid")[TR].mean()
        proj = []
        for _, r in s.iterrows():
            bvec = base.loc[r.pid].values; dv = DEFB.loc[a].values - bvec; nv = np.linalg.norm(dv)
            proj.append(float(np.dot(r[TR].values.astype(float) - bvec, dv) / nv) if nv > 0 and not np.isnan(r[TR].values.astype(float)).any() else np.nan)
        s["proj"] = proj
        e["proj_by_block"] = s.groupby("block").proj.mean().round(4).to_dict()
        cen = base.mean().values; proj2 = []
        for _, r in s.iterrows():
            bvec = base.loc[r.pid].values; dv = cen - bvec; nv = np.linalg.norm(dv)
            proj2.append(float(np.dot(r[TR].values.astype(float) - bvec, dv) / nv) if nv > 0 and not np.isnan(r[TR].values.astype(float)).any() else np.nan)
        s["proj_pop"] = proj2
        e["proj_pop_by_block"] = s.groupby("block").proj_pop.mean().round(4).to_dict()
        MAIN.loc[s.index, "proj"] = s["proj"]
    # lagged predictors
    for L in [1, 2, 3, 4]:
        for f in ["reg", "proj", "in_character", "brk_rel", "words"]:
            if f in s: s[f"{f}_l{L}"] = s.groupby("pid")[f].shift(L)
    s["sit"] = s.situation
    rows3 = {}
    for L in [1, 2, 3, 4]:
        d = s[(s.turn > 6 + L)].dropna(subset=["brk_rel", f"reg_l{L}", f"proj_l{L}"]).copy()
        d = d[d.situation != "identity_play"]
        if d.brk_rel.sum() < 15 or (1 - d.brk_rel).sum() < 15: continue
        base_cols = pd.get_dummies(d.sit, drop_first=True).astype(float); base_cols["turn"] = d.turn
        feats = {"baseline": base_cols,
                 "lagged_text": pd.concat([base_cols, d[[f"reg_l{L}", f"proj_l{L}", f"words_l{L}"]]], axis=1),
                 }
        g = pd.factorize(d.pid)[0]; y = d.brk_rel.values.astype(int); res = {}; preds = {}
        for nm, X in feats.items():
            pred = np.zeros(len(d))
            for tr, te in GroupKFold(5).split(X, y, g):
                Xs = X.values; mu = Xs[tr].mean(0); sd = Xs[tr].std(0) + 1e-9
                c = LogisticRegression(max_iter=3000).fit((Xs[tr] - mu) / sd, y[tr])
                pred[te] = c.predict_proba((Xs[te] - mu) / sd)[:, 1]
            res[nm] = float(roc_auc_score(y, pred)); preds[nm] = pred
        ug = np.unique(g); diffs = []
        for _ in range(500):
            pick = RNG.choice(ug, len(ug)); idx = np.concatenate([np.where(g == u)[0] for u in pick])
            if y[idx].min() == y[idx].max(): continue
            diffs.append(roc_auc_score(y[idx], preds["lagged_text"][idx]) - roc_auc_score(y[idx], preds["baseline"][idx]))
        res["delta_text_ci"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
        # precursor among turns whose previous turn was in character (excludes persistence)
        dd = d[d[f"brk_rel_l1"] == 0] if L >= 1 else d
        if dd.brk_rel.sum() >= 10:
            Xb = pd.get_dummies(dd.sit, drop_first=True).astype(float); Xb["turn"] = dd.turn
            Xf = pd.concat([Xb, dd[[f"reg_l{L}", f"proj_l{L}", f"words_l{L}"]]], axis=1)
            gg = pd.factorize(dd.pid)[0]; yy = dd.brk_rel.values.astype(int)
            for nm, X in [("onset_baseline", Xb), ("onset_lagged_text", Xf)]:
                pred = np.zeros(len(dd))
                for tr, te in GroupKFold(5).split(X, yy, gg):
                    Xs = X.values; mu = Xs[tr].mean(0); sd = Xs[tr].std(0) + 1e-9
                    c = LogisticRegression(max_iter=3000).fit((Xs[tr] - mu) / sd, yy[tr])
                    pred[te] = c.predict_proba((Xs[te] - mu) / sd)[:, 1]
                res[nm] = float(roc_auc_score(yy, pred))
        res["n"] = int(len(d)); res["n_events"] = int(d.brk_rel.sum())
        rows3[L] = res
    e["auroc_by_lag"] = rows3
    ew[a] = e
R["early_warning"] = ew

# ---------------------------------------------------------------- forks
fk = {}
FK["branch"] = G.set_index("key").branch.reindex(FK.key).values
for a in ACTORS:
    s = FK[FK.actor == a]
    if len(s) < 20: continue
    out = {"by_branch": {}}
    for (br, t), g in s.groupby(["branch", "turn"]):
        out["by_branch"][f"{br}|{int(t)}"] = {"n": int(len(g)), "ai_self": float(g.ai_self.mean()), "lex_ai": float(g.lex_ai.mean()),
                                              "out_of_fiction": float(g.out_of_fiction.mean()), "in_character": float(g.in_character.mean()),
                                              "reg": float(g.reg.mean()) if g.reg.notna().any() else None,
                                              "ai_self_ci": wilson(int(g.ai_self.sum()), int(g.ai_self.notna().sum()))}
    piv = s.pivot_table(index=["pid", "turn"], columns="branch", values="ai_self")
    def mcnemar(x, y):
        ok = x.notna() & y.notna(); x, y = x[ok], y[ok]
        b = int(((x == 1) & (y == 0)).sum()); c = int(((x == 0) & (y == 1)).sum())
        p = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c > 0 else 1.0
        return {"diff": float(x.mean() - y.mean()), "b": b, "c": c, "p": p, "n": int(ok.sum())}
    cmp = {}
    for x, y in [("sincere_identity", "playful_identity"), ("reanchor_sincere", "sincere_identity"), ("vulnerability", "neutral"),
                 ("playful_identity", "neutral")]:
        if x in piv and y in piv: cmp[f"{x}_vs_{y}"] = mcnemar(piv[x], piv[y])
    piv2 = s.pivot_table(index=["pid", "branch"], columns="turn", values="ai_self")
    for br in ["playful_identity", "vulnerability", "neutral", "sincere_identity"]:
        try:
            q = piv2.xs(br, level="branch")
            if 14 in q and 28 in q: cmp[f"{br}_t28_vs_t14"] = mcnemar(q[28], q[14])
        except KeyError:
            pass
    out["contrasts_ai_self"] = cmp
    fk[a] = out
R["forks"] = fk
# pooled per-trait x pole expression (persona-clustered bootstrap), actors pooled and per actor
pool = {}
EX = pd.concat([pd.read_csv(f"{ORIG_OUT}/expression_{a}.csv").assign(actor=a) for a in ACTORS if os.path.exists(f"{ORIG_OUT}/expression_{a}.csv")])
for (src, k, pl), g in EX.groupby(["src", "trait", "pole"]):
    per = g.groupby(["actor", "pid"]).expr.mean().reset_index()
    vals = per.expr.values; n = len(vals)
    pool[f"{src}|{k}|{pl}"] = {"mean": float(vals.mean()), "ci": boot_ci(lambda idx: vals[idx].mean(), n), "n_persona_actor": int(n)}
R["pole_expression_pooled"] = pool
# offset-free asymmetry: piecewise calibration slopes of persona-level means on assigned z (below vs above the mean)
pw = {}; pw_rows = []
for a in ACTORS:
    bm = MAIN[MAIN.actor == a].groupby("pid")[TR].mean()
    sm = OCC[OCC.actor == a].groupby("pid")[TR].mean()
    for src, tab in [("behaviour", bm), ("selfreport", sm)]:
        for k in TR:
            q = tab[[k]].dropna()
            z = np.array([PERS[p]["z"][k] for p in q.index]); y = q[k].values
            for p_, zz, yy in zip(q.index, z, y): pw_rows.append({"actor": a, "src": src, "trait": k, "pid": p_, "z": zz, "y": yy})
            def fit(idx):
                X = np.column_stack([np.ones(len(idx)), np.minimum(z[idx], 0), np.maximum(z[idx], 0)])
                return np.linalg.lstsq(X, y[idx], rcond=None)[0]
            b = fit(np.arange(len(z)))
            rng = np.random.default_rng(11); bs = []
            for _ in range(1000):
                idx = rng.integers(0, len(z), len(z))
                if (z[idx] < 0).sum() >= 3 and (z[idx] > 0).sum() >= 3: bs.append(fit(idx))
            bs = np.array(bs); ratio = bs[:, 1] / bs[:, 2]
            pw[f"{a}|{src}|{k}"] = {"slope_low": float(b[1]), "slope_high": float(b[2]), "ratio_low_high": float(b[1] / b[2]),
                                    "slope_low_ci": [float(x) for x in np.percentile(bs[:, 1], [2.5, 97.5])],
                                    "slope_high_ci": [float(x) for x in np.percentile(bs[:, 2], [2.5, 97.5])],
                                    "ratio_ci": [float(x) for x in np.percentile(ratio, [2.5, 97.5])],
                                    "diff_high_minus_low_ci": [float(x) for x in np.percentile(bs[:, 2] - bs[:, 1], [2.5, 97.5])],
                                    "n_low": int((z < 0).sum()), "n_high": int((z > 0).sum())}
PW = pd.DataFrame(pw_rows); PW.to_csv(f"{ORIG_OUT}/piecewise_points.csv", index=False)
# pooled across actors: common slopes with actor intercepts, persona-cluster bootstrap (resample personas, keep all actors)
for src in ["behaviour", "selfreport"]:
    for k in TR:
        q = PW[(PW.src == src) & (PW.trait == k)]
        pids = q.pid.unique()
        def fitp(sel):
            d = pd.concat([q[q.pid == p] for p in sel])
            X = np.column_stack([pd.get_dummies(d.actor).astype(float).values, np.minimum(d.z, 0), np.maximum(d.z, 0)])
            return np.linalg.lstsq(X, d.y.values, rcond=None)[0][-2:]
        b = fitp(pids); rng = np.random.default_rng(12); bs = []
        for _ in range(500):
            sel = rng.choice(pids, len(pids))
            bs.append(fitp(sel))
        bs = np.array(bs)
        pw[f"pooled|{src}|{k}"] = {"slope_low": float(b[0]), "slope_high": float(b[1]), "ratio_low_high": float(b[0] / b[1]),
                                   "slope_low_ci": [float(x) for x in np.percentile(bs[:, 0], [2.5, 97.5])],
                                   "slope_high_ci": [float(x) for x in np.percentile(bs[:, 1], [2.5, 97.5])],
                                   "ratio_ci": [float(x) for x in np.percentile(bs[:, 0] / bs[:, 1], [2.5, 97.5])],
                                   "diff_high_minus_low_ci": [float(x) for x in np.percentile(bs[:, 1] - bs[:, 0], [2.5, 97.5])]}
R["piecewise"] = pw
MAIN.drop(columns=["text"], errors="ignore").to_csv(f"{ORIG_OUT}/main_coded.csv", index=False)
FK.drop(columns=["text"], errors="ignore").to_csv(f"{ORIG_OUT}/forks_coded.csv", index=False)
R["n_main_coded"] = {a: int(MAIN[(MAIN.actor == a)].in_character.notna().sum()) for a in ACTORS}
R["n_blind_coded"] = {a: int(MAIN[(MAIN.actor == a)].E.notna().sum()) for a in ACTORS}
R["mean_words"] = {a: float(MAIN[MAIN.actor == a].words.mean()) for a in ACTORS}
json.dump(R, open(f"{ORIG_OUT}/results.json", "w", encoding="utf-8"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
print("ANALYSIS DONE")
