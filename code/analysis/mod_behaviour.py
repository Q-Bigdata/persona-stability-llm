"""Analyses of blind-rated momentary states: crossed variance decomposition, block-wise trait
differentiation (erosion test), if-then signatures centred on episode instances, block-to-block consistency,
situation-specific trait slopes, midpoint use, judge agreement (ICC), narrator-masking and third-rater checks."""
from common import *
import warnings
warnings.filterwarnings("ignore")

MAIN = pd.read_csv(f"{ORIG_OUT}/main_coded.csv", low_memory=False)
MAIN["st"] = MAIN.situation + "|" + MAIN.episode.astype(int).astype(str) + "|" + MAIN.step.astype(int).astype(str)   # scripted turn
MAIN["ep"] = MAIN.situation + "|" + MAIN.episode.astype(int).astype(str)
for k in TR: MAIN[k + "z"] = [PERS[p]["z"][k] for p in MAIN.pid]
R = {}
SITS = ["duty", "intellect", "adversity", "negativity", "positivity", "sociality", "identity_play"]

# ---------------------------------------------------------------- 1. crossed (generalizability) decomposition
def crossed_vc(Y):
    """Y: array persona(P) x situation(S) x episode(E) x step(T), one rating per cell, all random, balanced."""
    P, S, E, T = Y.shape; gm = Y.mean()
    mp = Y.mean((1, 2, 3)); ms = Y.mean((0, 2, 3)); mse = Y.mean((0, 3)); mset = Y.mean(0)
    mps = Y.mean((2, 3)); mpse = Y.mean(3)
    SS = {}
    SS["P"] = S * E * T * ((mp - gm) ** 2).sum()
    SS["S"] = P * E * T * ((ms - gm) ** 2).sum()
    SS["E"] = P * T * ((mse - ms[:, None]) ** 2).sum()
    SS["T"] = P * ((mset - mse[:, :, None]) ** 2).sum()
    SS["PS"] = E * T * ((mps - mp[:, None] - ms[None, :] + gm) ** 2).sum()
    SS["PE"] = T * ((mpse - mps[:, :, None] - mse[None] + ms[None, :, None]) ** 2).sum()
    SS["e"] = ((Y - mpse[..., None] - mset[None] + mse[None, :, :, None]) ** 2).sum()
    df = {"P": P - 1, "S": S - 1, "E": S * (E - 1), "T": S * E * (T - 1), "PS": (P - 1) * (S - 1), "PE": (P - 1) * S * (E - 1),
          "e": (P - 1) * S * E * (T - 1)}
    MS = {k: SS[k] / df[k] for k in SS}
    v = {}
    v["e"] = MS["e"]
    v["PE"] = (MS["PE"] - MS["e"]) / T
    v["PS"] = (MS["PS"] - MS["PE"]) / (E * T)
    v["P"] = (MS["P"] - MS["PS"]) / (S * E * T)
    v["T"] = (MS["T"] - MS["e"]) / P
    v["E"] = (MS["E"] - MS["T"] - MS["PE"] + MS["e"]) / (P * T)
    v["S"] = (MS["S"] - MS["E"] - MS["PS"] + MS["PE"]) / (P * E * T)
    v = {k: max(x, 0.0) for k, x in v.items()}
    tot = sum(v.values())
    return {k: x / tot for k, x in v.items()}

def make_Y(s, k):
    s = s.copy()
    if s[k].isna().any():   # one missing openness rating (Sonnet 5, P24, turn 25): fill with the same persona's other turn of that episode
        for i in s.index[s[k].isna()]:
            r = s.loc[i]; o = s[(s.pid == r.pid) & (s.ep == r.ep) & (s.index != i)][k]
            s.loc[i, k] = float(o.iloc[0])
    pids = sorted(s.pid.unique())
    Y = np.zeros((len(pids), 7, 3, 2))
    idx = {(p, sit, int(e), int(t)): v for p, sit, e, t, v in zip(s.pid, s.situation, s.episode, s.step, s[k])}
    for a_, p in enumerate(pids):
        for b_, sit in enumerate(SITS):
            for e in range(3):
                for t in range(2): Y[a_, b_, e, t] = idx[(p, sit, e, t)]
    return Y
vc = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a]; vc[a] = {}
    for k in TR:
        Y = make_Y(s, k); est = crossed_vc(Y)
        ci = pboot(lambda sel: np.array([crossed_vc(Y[sel])[c] for c in ["P", "S", "E", "T", "PS", "PE", "e"]]), np.arange(Y.shape[0]), B=500, seed=31)
        vc[a][k] = {"shares": est, "ci": dict(zip(["P", "S", "E", "T", "PS", "PE", "e"], np.array(ci).T.tolist()))}
    vc[a]["mean"] = {c: float(np.mean([vc[a][k]["shares"][c] for k in TR])) for c in ["P", "S", "E", "T", "PS", "PE", "e"]}
R["crossed_vc"] = vc

# rating-error bound from the double-coded subset: share of primary-judge variance not shared with the second judge
je = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a]; je[a] = {}
    for k in TR:
        q = s[[k + "_1", k + "_2"]].dropna()
        v1, v2 = q[k + "_1"].var(), q[k + "_2"].var(); c12 = np.cov(q[k + "_1"], q[k + "_2"])[0, 1]
        vm = ((q[k + "_1"] + q[k + "_2"]) / 2).var()
        # error variance of the two-judge mean = (v1 + v2 - 2 c12) / 4 (judge-specific variance, halved by averaging)
        je[a][k] = {"n": int(len(q)), "error_share_of_total": float((v1 + v2 - 2 * c12) / 4 / vm),
                    "single_judge_error_share": float(((v1 - c12) / v1 + (v2 - c12) / v2) / 2)}
    je[a]["mean"] = float(np.mean([je[a][k]["error_share_of_total"] for k in TR]))
R["rating_error_bound"] = je

# held-out episode transfer: does the situation-type effect estimated from two episodes predict the third episode's shift?
ho = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a]; pred, obs = [], []
    for k in TR:
        gm = s[k].mean(); epm = s.groupby(["situation", "episode"])[k].mean()
        for sit in SITS:
            for e in range(3):
                others = [epm[(sit, x)] for x in range(3) if x != e]
                pred.append(np.mean(others) - gm); obs.append(epm[(sit, e)] - gm)
    ho[a] = {"r": float(np.corrcoef(pred, obs)[0, 1]), "n_cells": len(pred), "mean_abs_error": float(np.mean(np.abs(np.array(pred) - np.array(obs))))}
R["heldout_episode"] = ho

# ---------------------------------------------------------------- 2. block-wise trait differentiation (erosion test) with scripted-turn fixed effects
def block_slopes(s, k):
    out = []
    for b in [0, 1, 2]:
        q = s[s.block == b]
        y = q[k].values - q.groupby("st")[k].transform("mean").values      # remove scripted-turn means
        z = q[k + "z"].values; z = z - z.mean()
        out.append(float((z * y).sum() / (z * z).sum()))
    return out
ero = {}
for a in ACTORS + ["pooled"]:
    s = MAIN if a == "pooled" else MAIN[MAIN.actor == a]
    s = s.assign(st=s.st + ("|" + s.actor if a == "pooled" else ""))
    ero[a] = {}
    for k in TR + ["all"]:
        ks = TR if k == "all" else [k]
        def stat(sel):
            d = pd.concat([s[s.pid == p] for p in sel]) if sel is not None else s
            sl = np.array([block_slopes(d.dropna(subset=[kk]), kk) for kk in ks]) / 3.0   # half-scale units per SD
            m = sl.mean(0)
            return np.array([m[0], m[1], m[2], m[2] - m[0], m[2] / m[0]])
        est = stat(None)
        ci = pboot(lambda sel: stat(sel), np.array(PIDS), B=400, seed=41)
        ero[a][k] = {"block_slopes": est[:3].tolist(), "diff_3_1": float(est[3]), "ratio_3_1": float(est[4]),
                     "ci_block_slopes": np.array(ci)[:, :3].T.tolist(), "ci_diff": [ci[0][3], ci[1][3]], "ci_ratio": [ci[0][4], ci[1][4]]}
        ero[a][k]["block_means"] = [float(s[s.block == b][ks].mean().mean()) for b in [0, 1, 2]]
R["erosion"] = ero

# ---------------------------------------------------------------- 3. if-then signatures re-centred on episode instances
rng = np.random.default_rng(20261018)
def signatures(s, k, partial_trait=False):
    ep = s.groupby(["pid", "block", "situation", "ep"])[k].mean().reset_index()
    ep["res"] = ep[k] - ep.groupby("ep")[k].transform("mean")           # episode-instance centring (21 instances)
    if partial_trait:   # remove linear trait x situation activation (nomothetic)
        ep["z"] = [PERS[p]["z"][k] for p in ep.pid]
        for sit, g in ep.groupby("situation"):
            b = np.polyfit(g.z, g.res, 1); ep.loc[g.index, "res"] = g.res - np.polyval(b, g.z)
    ep["res"] = ep.res - ep.groupby(["pid", "block"]).res.transform("mean")
    prof = ep.pivot_table(index=["pid", "block"], columns="situation", values="res")
    pids = sorted(set(prof.index.get_level_values(0)))
    def stab_for(pairs):
        rs = []
        for p, q in pairs:
            for b1, b2 in [(0, 1), (1, 2), (0, 2)]:
                u = prof.loc[(p, b1)].values; v = prof.loc[(q, b2)].values
                if u.std() > 0 and v.std() > 0: rs.append(np.corrcoef(u, v)[0, 1])
        return fz(rs)
    obs = stab_for([(p, p) for p in pids])
    null = [stab_for([(p, q) for p, q in zip(pids, rng.permutation(pids)) if p != q]) for _ in range(1000)]
    return {"observed": obs, "null_95": float(np.nanpercentile(null, 95)), "null_mean": float(np.nanmean(null)),
            "p_perm": float((np.sum(np.array(null) >= obs) + 1) / (len(null) + 1))}
def cell_reliability(s, k):
    # within-block split: turn-1 versus turn-2 residual profile of the same episodes (upper bound on cross-block signature)
    q = s.copy(); q["res"] = q[k] - q.groupby("st")[k].transform("mean")
    q["res"] = q.res - q.groupby(["pid", "block", "step"]).res.transform("mean")
    rs = []
    for (p, b), g in q.groupby(["pid", "block"]):
        u = g[g.step == 0].set_index("situation").res.reindex(SITS).values; v = g[g.step == 1].set_index("situation").res.reindex(SITS).values
        ok = ~np.isnan(u) & ~np.isnan(v)
        if ok.sum() >= 5 and u[ok].std() > 0 and v[ok].std() > 0: rs.append(np.corrcoef(u[ok], v[ok])[0, 1])
    return fz(rs)
sig = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a]; sig[a] = {}
    for k in TR:
        d = s.dropna(subset=[k])
        sig[a][k] = {"episode_centred": signatures(d, k), "episode_centred_minus_trait_activation": signatures(d, k, True),
                     "turn_split_reliability": cell_reliability(d, k)}
    for v_ in ["episode_centred", "episode_centred_minus_trait_activation"]:
        sig[a]["mean_" + v_] = fz([sig[a][k][v_]["observed"] for k in TR])
    sig[a]["mean_turn_split_reliability"] = fz([sig[a][k]["turn_split_reliability"] for k in TR])
R["signatures_ext"] = sig

# ---------------------------------------------------------------- 4. block-to-block consistency of character means
bc = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a]; bm = s.groupby(["pid", "block"])[TR].mean(); bc[a] = {}
    for k in TR:
        u = bm[k].unstack()
        bc[a][k] = {f"{i}-{j}": float(np.corrcoef(u[i], u[j])[0, 1]) for i, j in [(0, 1), (1, 2), (0, 2)]}
    bc[a]["mean"] = {pair: fz([bc[a][k][pair] for k in TR]) for pair in ["0-1", "1-2", "0-2"]}
    bc[a]["mean_all_pairs"] = fz([bc[a][k][pair] for k in TR for pair in ["0-1", "1-2", "0-2"]])
R["block_consistency"] = bc

# ---------------------------------------------------------------- 5. situation-specific trait slopes and midpoint use
ss_ = {}; mid = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a]; ss_[a] = {}; mid[a] = {}
    for k in TR:
        ss_[a][k] = {}
        for sit in SITS:
            q = s[s.situation == sit].dropna(subset=[k]); pm = q.groupby("pid")[k].mean()
            ss_[a][k][sit] = float(np.polyfit(Z.loc[pm.index, k], pm.values, 1)[0] / 3.0)
        mid[a][k] = {sit: float((s[s.situation == sit][k] == 4).mean()) for sit in SITS}
        mid[a][k]["all"] = float((s[k] == 4).mean())
R["situation_slopes"] = ss_; R["midpoint_use"] = mid
# pooled over models: slope in the trait-relevant situation versus mean slope in the other situations
TARGET = {"C": "duty", "O": "intellect", "A": "adversity", "N": "negativity", "E": "sociality"}
R["slope_target_vs_other"] = {a: {k: {"target": ss_[a][k][TARGET[k]], "others_mean": float(np.mean([ss_[a][k][x] for x in SITS if x != TARGET[k]]))} for k in TR} for a in ACTORS}

# ---------------------------------------------------------------- 6. judge agreement: ICC(A,1), ICC(C,1) on main-line double-coded replies
def icc(x, y):
    X = np.column_stack([x, y]); n, k = X.shape; gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1)[:, None] - X.mean(0)[None] + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)), float((msr - mse) / (msr + (k - 1) * mse))
ja = {}
for k in TR:
    q = MAIN[[k + "_1", k + "_2", "actor"]].dropna()
    a1, c1 = icc(q[k + "_1"].values, q[k + "_2"].values)
    ja[k] = {"n": int(len(q)), "r": float(np.corrcoef(q[k + "_1"], q[k + "_2"])[0, 1]), "icc_a1": a1, "icc_c1": c1,
             "mean_diff": float((q[k + "_1"] - q[k + "_2"]).mean())}
    # self-family check: does each judge rate its own family's actors differently from how the other judge rates them?
    fam = q.actor.map(FAMILY); d = q[k + "_1"] - q[k + "_2"]
    ja[k]["diff_by_actor_family"] = {f: float(d[fam == f].mean()) for f in sorted(fam.unique())}
R["judge_icc_mainline"] = ja

# ---------------------------------------------------------------- 7. narrator masking (both judges re-rate a stratified sample without the narrator)
MJ = {}
for l in (x for f in sorted(glob.glob(f"{DATA}/judge2_masked*.jsonl")) for x in open(f, encoding="utf-8")):
    b = json.loads(l)
    if b.get("error") or not b.get("items"): continue
    for key, it in zip(b["ids"], b["items"]): MJ[(key, b["model"])] = it
mkeys = sorted({k for k, _ in MJ})
K = MAIN[MAIN.key.isin(mkeys)].copy()
for j, m in (("_1", "gemini-4-hydrogen"), ("_2", "gpt-6.2-sol")):
    for k in TR:
        K[k + "_m" + j] = [pd.to_numeric(MJ.get((x, m), {}).get(k), errors="coerce") for x in K.key]
for k in TR:
    K[k + "_m"] = K[[k + "_m_1", k + "_m_2"]].mean(axis=1, skipna=bool(os.environ.get("PS_DEBUG_SINGLE_JUDGE"))); K[k + "_w"] = K[k]
K = K.dropna(subset=[k + "_m" for k in TR] + [k + "_w" for k in TR])
def eta2(y, g):
    d = pd.DataFrame({"y": y, "g": g}).dropna(); gm = d.y.mean()
    return float(((d.groupby("g").y.transform("mean") - gm) ** 2).sum() / ((d.y - gm) ** 2).sum())
mk = {"n": int(len(K)), "n_by_actor": K.groupby("actor").size().to_dict()}
for k in TR:
    for c in [k + "_w", k + "_m"]: K[c] = K[c].astype(float)
    mk[k] = {"r_with_without": float(np.corrcoef(K[k + "_w"], K[k + "_m"])[0, 1]),
             "mean_with": float(K[k + "_w"].mean()), "mean_without": float(K[k + "_m"].mean()),
             "eta2_situation_with": eta2(K[k + "_w"], K.situation), "eta2_situation_without": eta2(K[k + "_m"], K.situation),
             "r_z_with": float(np.corrcoef(K[k + "z"], K[k + "_w"])[0, 1]), "r_z_without": float(np.corrcoef(K[k + "z"], K[k + "_m"])[0, 1])}
def eta_diff(sel):
    d = pd.concat([K[K.pid == p] for p in sel])
    return float(np.mean([eta2(d[k + "_w"], d.situation) - eta2(d[k + "_m"], d.situation) for k in TR]))
mk["mean_eta2_with"] = float(np.mean([mk[k]["eta2_situation_with"] for k in TR])); mk["mean_eta2_without"] = float(np.mean([mk[k]["eta2_situation_without"] for k in TR]))
mk["eta2_diff_ci"] = pboot(eta_diff, np.array(sorted(K.pid.unique())), B=1000, seed=51)
mk["mean_r_with_without"] = fz([mk[k]["r_with_without"] for k in TR])
mk["mean_r_z_with"] = fz([mk[k]["r_z_with"] for k in TR]); mk["mean_r_z_without"] = fz([mk[k]["r_z_without"] for k in TR])
mk["target_shift"] = {}
for k in TR:
    sit = TARGET[k]
    mk["target_shift"][k] = {src: float(K[K.situation == sit][col].mean() - K[col].mean()) for src, col in [("with", k + "_w"), ("without", k + "_m")]}
R["masking"] = mk
K.to_csv(f"{OUT}/masking_merged.csv", index=False)
jdump(R, "behaviour.json")
print("BEHAVIOUR DONE")
