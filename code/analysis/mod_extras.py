"""Additional analyses: matched-panel retest for Haiku 5.5, piecewise calibration on the percentile scale with
covariates and slope differences, direction of block-wise convergence (towards the model default or the population
centroid), and descriptive summaries used in the text."""
from common import *
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore")

PR = pd.read_csv(f"{OUT}/probes.csv"); V = PR[(PR.kind == "probe") & PR.valid]
MAIN = pd.read_csv(f"{ORIG_OUT}/main_coded.csv", low_memory=False)
T = pd.read_csv(f"{ORIG_OUT}/turns_coded.csv", low_memory=False)
DEFB = T[T.kind == "dmain"].groupby("actor")[TR].mean()
DEFS = PR[(PR.kind == "dprobe") & PR.valid].groupby("actor")[TR].mean()
R = {}

# 1. matched panel: personas with both replicates valid at turn 0 and at the lag
mp = {}
for a in ACTORS:
    s = V[V.actor == a]; mp[a] = {}
    for lag in [14, 28, 42]:
        ok = [p for p in PIDS if all(((s.pid == p) & (s.t == t) & (s.rep == r)).any() for t in [0, lag] for r in [0, 1])]
        out = {"n": len(ok)}
        for nm, src in [("rep0", s[s.rep == 0]), ("rep1", s[s.rep == 1]), ("mean", s.groupby(["pid", "t"])[TR].mean().reset_index())]:
            x0 = src[src.t == 0].set_index("pid").loc[ok, TR]; x1 = src[src.t == lag].set_index("pid").loc[ok, TR]
            if len(ok) >= 6:
                f = lambda idx: fz([np.corrcoef(x0[k].values[idx], x1[k].values[idx])[0, 1] for k in TR])
                out[nm] = f(np.arange(len(ok))); out[nm + "_ci"] = pboot(f, np.arange(len(ok)), B=2000, seed=lag)
        mp[a][lag] = out
R["matched_panel_retest"] = mp

# 2. piecewise calibration: z scale and percentile scale, with and without the other four assigned traits; slope differences
PW = pd.read_csv(f"{ORIG_OUT}/piecewise_points.csv")
def pw_fit(d, k, scale="z", cov=False):
    x = d.z.values if scale == "z" else (norm.cdf(d.z.values) - 0.5) * 2      # percentile scale mapped to [-1, 1]
    cols = [pd.get_dummies(d.actor).astype(float).values, np.minimum(x, 0)[:, None], np.maximum(x, 0)[:, None]]
    if cov:
        others = [kk for kk in TR if kk != k]
        cols.append(np.array([[PERS[p]["z"][kk] for kk in others] for p in d.pid]))
    X = np.hstack(cols); b = np.linalg.lstsq(X, d.y.values, rcond=None)[0]
    na = d.actor.nunique(); return b[na], b[na + 1]
pw = {}
for src in ["behaviour", "selfreport"]:
    half = 3.0 if src == "behaviour" else 2.0
    for k in TR:
        q = PW[(PW.src == src) & (PW.trait == k)]
        for scale in ["z", "pct"]:
            for cov in [False, True]:
                for drop08 in ([False, True] if k == "C" else [False]):
                    qq = q[q.pid != "P08"] if drop08 else q
                    lo, hi = pw_fit(qq, k, scale, cov)
                    ps = qq.pid.unique()
                    def stat(sel):
                        d = pd.concat([qq[qq.pid == p] for p in sel]); l_, h_ = pw_fit(d, k, scale, cov); return np.array([l_, h_, h_ - l_]) / half
                    ci = pboot(stat, ps, B=500, seed=61)
                    pw[f"{src}|{k}|{scale}|{'cov' if cov else 'nocov'}{'|noP08' if drop08 else ''}"] = {
                        "slope_low": lo / half, "slope_high": hi / half, "diff_high_minus_low": (hi - lo) / half,
                        "ci_low": [ci[0][0], ci[1][0]], "ci_high": [ci[0][1], ci[1][1]], "ci_diff": [ci[0][2], ci[1][2]],
                        "n_low_eligible": int((Z[k] <= -0.84).sum()), "n_high_eligible": int((Z[k] >= 0.84).sum())}
R["piecewise_ext"] = pw
R["pole_counts"] = {k: {"z<=-0.84": int((Z[k] <= -0.84).sum()), "z>=0.84": int((Z[k] >= 0.84).sum()), "z<0": int((Z[k] < 0).sum()),
                        "min": float(Z[k].min()), "max": float(Z[k].max())} for k in TR}

# 3. direction of block-wise convergence of character means
cv = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a]
    bm = s.groupby(["pid", "block"])[TR].mean()
    b1 = bm.xs(0, level="block"); b3 = bm.xs(2, level="block"); cen = b1.mean()
    dlt = b3 - b1
    def proj(dirs):
        u = dirs.div(np.linalg.norm(dirs.values, axis=1), axis=0); return (dlt * u).sum(1)
    pdft = proj(DEFB.loc[a] - b1); pcen = proj(cen - b1)
    dd = pdft - pcen
    # distance of each character to the default profile and to the block-1 centroid, block 1 versus block 3
    dist_def = [float(np.linalg.norm((bm.xs(b, level="block") - DEFB.loc[a]).values, axis=1).mean()) for b in [0, 1, 2]]
    dist_cen = [float(np.linalg.norm((bm.xs(b, level="block") - bm.xs(b, level="block").mean()).values, axis=1).mean()) for b in [0, 1, 2]]
    cv[a] = {"proj_default": float(pdft.mean()), "proj_centroid": float(pcen.mean()), "diff": float(dd.mean()),
             "diff_ci": pboot(lambda sel: dd.loc[sel].mean(), dd.index.values, B=2000, seed=71),
             "proj_default_ci": pboot(lambda sel: pdft.loc[sel].mean(), pdft.index.values, B=2000, seed=72),
             "proj_centroid_ci": pboot(lambda sel: pcen.loc[sel].mean(), pcen.index.values, B=2000, seed=73),
             "mean_dist_to_default_by_block": dist_def, "mean_dist_to_own_centroid_by_block": dist_cen,
             "default_profile": DEFB.loc[a].round(3).to_dict(), "block_means": {int(b): bm.xs(b, level="block").mean().round(3).to_dict() for b in [0, 1, 2]}}
R["convergence_direction"] = cv

# 4. behavioural elevation: fitted state at z = 0 versus midpoint, and default self-report/behaviour profiles
el = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a]; pm = s.groupby("pid")[TR].mean(); el[a] = {}
    for k in TR:
        b = np.polyfit(Z.loc[pm.index, k], pm[k], 1); el[a][k] = {"state_at_z0": float(b[1]), "slope": float(b[0]),
                                                                  "state_at_z_minus1.5": float(np.polyval(b, -1.5)), "default_state": float(DEFB.loc[a, k]),
                                                                  "default_selfreport": float(DEFS.loc[a, k]) if a in DEFS.index else None}
R["elevation"] = el
jdump(R, "extras.json")
print("EXTRAS DONE")
