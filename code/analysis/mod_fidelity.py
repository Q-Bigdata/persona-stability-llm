"""Positive control for the differentiation (erosion) test:
replace a growing share of block-3 replies with the ratings of another persona's reply to the same scripted turn
(same actor) and check how the block-3/block-1 slope ratio responds and how often the persona-bootstrap interval
for the block-3 minus block-1 difference excludes zero."""
from common import *
import warnings
warnings.filterwarnings("ignore")

MAIN = pd.read_csv(f"{ORIG_OUT}/main_coded.csv", low_memory=False)
MAIN["st"] = MAIN.actor + "|" + MAIN.situation + "|" + MAIN.episode.astype(int).astype(str) + "|" + MAIN.step.astype(int).astype(str)
for k in TR:
    MAIN[k + "z"] = [PERS[p]["z"][k] for p in MAIN.pid]
    # the one missing rating (Sonnet 5, P24, turn 25, O): fill from the same persona's other turn of the episode, as in the crossed analysis
MAIN = MAIN.sort_values(["actor", "pid", "turn"]).reset_index(drop=True)
for k in TR:
    for i in MAIN.index[MAIN[k].isna()]:
        r = MAIN.loc[i]
        o = MAIN[(MAIN.actor == r.actor) & (MAIN.pid == r.pid) & (MAIN.situation == r.situation) & (MAIN.episode == r.episode) & (MAIN.index != i)][k]
        MAIN.loc[i, k] = float(o.iloc[0])

pids = sorted(MAIN.pid.unique()); pidx = {p: i for i, p in enumerate(pids)}
MAIN["pi"] = MAIN.pid.map(pidx)
sts = {s: i for i, s in enumerate(sorted(MAIN.st.unique()))}
MAIN["si"] = MAIN.st.map(sts)
Y0 = MAIN[TR].values.astype(float)
Z = MAIN[[k + "z" for k in TR]].values.astype(float)
blk = MAIN.block.values.astype(int); PI = MAIN.pi.values; SI = MAIN.si.values
nst = len(sts)
# donor lookup: for each row, the rows of other personas at the same scripted turn (same actor)
by_st = MAIN.groupby("si").indices


def slopes(Y, w):
    """w: per-row weights (persona bootstrap counts). Returns mean-over-traits slope per block (half-scale units per SD)."""
    out = np.zeros(3)
    for b in range(3):
        m = blk == b; ww = w[m]; sw = ww.sum()
        si = SI[m]
        den = np.bincount(si, weights=ww, minlength=nst)
        sl = []
        for j in range(5):
            y = Y[m, j]; z = Z[m, j]
            tm = np.bincount(si, weights=ww * y, minlength=nst) / np.where(den > 0, den, 1)
            yr = y - tm[si]
            zc = z - (ww * z).sum() / sw
            sl.append((ww * zc * yr).sum() / (ww * zc * zc).sum() / 3.0)
        out[b] = np.mean(sl)
    return out


def substitute(p, rng):
    Y = Y0.copy()
    rows = np.where(blk == 2)[0]
    pick = rows[rng.random(len(rows)) < p]
    for i in pick:
        cand = by_st[SI[i]]; cand = cand[PI[cand] != PI[i]]
        Y[i] = Y0[rng.choice(cand)]
    return Y


rng = np.random.default_rng(20261214)
NB, NREAL = 200, 20
boots = [np.bincount(rng.integers(0, 32, 32), minlength=32)[PI].astype(float) for _ in range(NB)]
ones = np.ones(len(MAIN))
res = {}
for p in [0.0, 0.1, 0.2, 0.3, 0.5]:
    ratios, diffs, excl = [], [], []
    for r in range(NREAL if p > 0 else 1):
        Y = substitute(p, rng) if p > 0 else Y0
        s = slopes(Y, ones); ratios.append(s[2] / s[0]); diffs.append(s[2] - s[0])
        bd = np.array([(lambda q: q[2] - q[0])(slopes(Y, w)) for w in boots])
        lo, hi = np.percentile(bd, [2.5, 97.5]); excl.append(hi < 0)
    res[str(p)] = {"mean_ratio": float(np.mean(ratios)), "sd_ratio": float(np.std(ratios)), "mean_diff": float(np.mean(diffs)),
                   "share_ci_excludes_zero": float(np.mean(excl)), "n_realizations": len(ratios)}
    print(p, res[str(p)])
jdump(res, "fidelity_control.json")
