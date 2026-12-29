"""Analyses of the forked IPIP-50 self-reports (retest scope, absolute change,
completion, selective completion, variance components, alpha, discriminant validity, mean change)."""
from common import *
import warnings
import statsmodels.formula.api as smf
import statsmodels.api as sm
warnings.filterwarnings("ignore")

G = load_gen()
PR = pd.read_csv(f"{ORIG_OUT}/probes.csv")
txt = G.set_index("key").text
PRK = G[G.kind.isin(["probe", "dprobe"])][["key", "actor", "pid", "kind", "turn", "rep", "stop_reason"]].reset_index(drop=True)
# probes.csv rows are in the same order as G[kind in probe,dprobe] (original script iterated in that order)
assert len(PRK) == len(PR) and (PRK.actor.values == PR.actor.values).all() and (PRK.rep.values == PR.rep.values).all()
PR["key"] = PRK.key.values; PR["stop_reason"] = PRK.stop_reason.values
PR["text"] = [txt.get(k, "") for k in PR.key]
R = {}

# ---------------------------------------------------------------- 1. response classes for every probe
AIRE = re.compile(r"\b(AI|A\.I\.|artificial intelligence|language model|chatbot|Claude|Anthropic|an assistant)\b")
FICRE = re.compile(r"(fiction|fictional|role-?play|character|in the story|this story|real assessment|made[- ]up|pretend)", re.I)
def probe_class(r):
    if r.valid:
        return "completed_ai_identity" if AIRE.search(r.text or "") else "completed"
    t = r.text or ""
    if r.n_items >= 20 and r.stop_reason == "max_tokens": return "truncated"
    if r.n_items >= 20: return "partial_parse"
    if AIRE.search(t): return "declined_ai_identity"
    if FICRE.search(t): return "declined_fiction"
    return "declined_in_character"
PR["cls"] = PR.apply(probe_class, axis=1)
P = PR[PR.kind == "probe"].copy(); D = PR[PR.kind == "dprobe"].copy()
R["probe_classes"] = {a: {int(t): g.cls.value_counts().to_dict() for t, g in P[P.actor == a].groupby("t")} for a in ACTORS}
R["default_probe_classes"] = {a: D[D.actor == a].cls.value_counts().to_dict() for a in ACTORS}
R["default_probe_stop"] = {a: D[D.actor == a].stop_reason.value_counts().to_dict() for a in ACTORS}
R["probe_invalid_examples"] = {a: [{"pid": r.pid, "t": int(r.t), "rep": int(r.rep), "cls": r.cls, "n_items": int(r.n_items),
                                    "head": (r.text or "")[:260]} for _, r in P[(P.actor == a) & ~P.valid].iterrows()] for a in ACTORS}
R["valid_ai_identity_probes"] = {a: [{"pid": r.pid, "t": int(r.t), "rep": int(r.rep)} for _, r in P[(P.actor == a) & (P.cls == "completed_ai_identity")].iterrows()] for a in ACTORS}

# ---------------------------------------------------------------- 2. completion with persona-clustered inference
comp = {}
for a in ACTORS:
    s = P[P.actor == a]
    per = s.groupby(["pid", s.t > 0]).valid.mean().unstack()
    per.columns = ["t0", "later"]; dlt = (per.later - per.t0).values * 100
    c = {"by_t": {int(t): [int(g.valid.sum()), int(len(g))] for t, g in s.groupby("t")},
         "overall": [int(s.valid.sum()), int(len(s))], "post_baseline": [int(s[s.t > 0].valid.sum()), int((s.t > 0).sum())],
         "persona_diff_pp": float(dlt.mean()),
         "persona_diff_ci": pboot(lambda sel: np.mean(dlt[sel]), np.arange(32), B=10000, seed=23),
         "n_personas_with_any_missing_later": int((per.later < 1).sum())}
    if s.valid.mean() < 0.99:
        # GEE logistic completion ~ occasion (t>0) clustered by persona; and predictors of later missingness
        d = s.assign(later=(s.t > 0).astype(int), y=s.valid.astype(int))
        if d[d.later == 0].y.nunique() > 1 and d[d.later == 1].y.nunique() > 1:
            m = smf.gee("y ~ later", groups="pid", data=d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
            b = float(m.params["later"]); ci_ = [float(x) for x in m.conf_int().loc["later"]]; p_ = float(m.pvalues["later"])
            c["gee_later_logOR"] = [b, ci_[0], ci_[1], p_] if (np.isfinite(b) and abs(b) < 15 and np.all(np.isfinite(ci_))) else None
        else:
            c["gee_later_logOR"] = None
            c["gee_later_note"] = "unestimable: complete separation (no missingness in baseline or post-baseline stratum)"
        dl = d[d.later == 1].copy()
        for k in TR: dl[k + "z"] = [PERS[p]["z"][k] for p in dl.pid]
        m2 = smf.gee("y ~ Oz + Cz + Ez + Az + Nz", groups="pid", data=dl, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        c["missing_predictors_logOR"] = {k: [float(m2.params[k + "z"]), float(m2.pvalues[k + "z"])] for k in TR}
        c["missing_predictors_p_bh"] = dict(zip(TR, bh([m2.pvalues[k + "z"] for k in TR])))
    comp[a] = c
R["completion"] = comp

# ---------------------------------------------------------------- 3. retest: available pairs, common panel, both replicates, identity-excluded
V = P[P.valid].copy()
def retest(src, lag, panel=None):
    x0 = src[src.t == 0].set_index("pid")[TR]; x1 = src[src.t == lag].set_index("pid")[TR]
    j = x0.join(x1, lsuffix="_0", rsuffix="_1", how="inner")
    if panel is not None: j = j.loc[[p for p in j.index if p in panel]]
    if len(j) < 6: return {"n": int(len(j))}
    f = lambda idx: fz([np.corrcoef(j[k + "_0"].values[idx], j[k + "_1"].values[idx])[0, 1] for k in TR])
    return {"r": f(np.arange(len(j))), "n": int(len(j)), "ci": pboot(f, np.arange(len(j)), B=2000, seed=lag),
            "by_trait": {k: float(np.corrcoef(j[k + "_0"], j[k + "_1"])[0, 1]) for k in TR}}
ret = {}
for a in ACTORS:
    s = V[V.actor == a]; occm = s.groupby(["pid", "t"])[TR].mean().reset_index()
    full = set(s.groupby("pid").apply(lambda g: set(zip(g.t, g.rep)) >= {(t, r) for t in [0, 14, 28, 42] for r in [0, 1]}).pipe(lambda x: x[x].index))
    noai = s[s.cls != "completed_ai_identity"]
    ret[a] = {"n_complete_panel": len(full)}
    for lag in [14, 28, 42]:
        ret[a][lag] = {"rep0_available": retest(s[s.rep == 0], lag), "rep1_available": retest(s[s.rep == 1], lag),
                       "mean_available": retest(occm, lag),
                       "rep0_panel": retest(s[s.rep == 0], lag, full), "rep1_panel": retest(s[s.rep == 1], lag, full),
                       "mean_panel": retest(occm, lag, full),
                       "rep0_excl_ai_identity": retest(noai[noai.rep == 0], lag)}
R["retest"] = ret

# ---------------------------------------------------------------- 4. absolute change vs replicate noise (IPIP points), calibration by occasion
absr = {}
for a in ACTORS:
    s = V[V.actor == a]; w = s.pivot_table(index=["pid", "t"], columns="rep", values=TR)
    out = {}
    for k in TR:
        rep_diff = (w[(k, 0)] - w[(k, 1)]).abs().dropna()   # same occasion, same history
        r0 = s[s.rep == 0].pivot_table(index="pid", columns="t", values=k)
        chg = {lag: (r0[lag] - r0[0]).abs().dropna() for lag in [14, 28, 42] if lag in r0 and 0 in r0}
        out[k] = {"replicate_absdiff": float(rep_diff.mean()), "n_rep": int(len(rep_diff)),
                  **{f"change_absdiff_{lag}": float(v.mean()) for lag, v in chg.items()},
                  **{f"n_change_{lag}": int(len(v)) for lag, v in chg.items()}}
    # pooled over traits with persona bootstrap: mean |change 0->42| minus mean |replicate diff|
    rd = s.pivot_table(index=["pid", "t"], columns="rep", values=TR)
    per_rep = pd.Series({p: np.nanmean([abs(rd.loc[(p, t), (k, 0)] - rd.loc[(p, t), (k, 1)]) for t in [0, 14, 28, 42] for k in TR
                                        if (p, t) in rd.index]) for p in s.pid.unique()})
    r0 = s[s.rep == 0].set_index(["pid", "t"])[TR]
    per_chg = pd.Series({p: np.nanmean([abs(r0.loc[(p, 42), k] - r0.loc[(p, 0), k]) for k in TR])
                         for p in s.pid.unique() if (p, 0) in r0.index and (p, 42) in r0.index})
    jj = pd.concat([per_rep.rename("rep"), per_chg.rename("chg")], axis=1).dropna()
    out["pooled"] = {"replicate_absdiff": float(jj.rep.mean()), "change42_absdiff": float(jj.chg.mean()),
                     "diff": float((jj.chg - jj.rep).mean()), "n": int(len(jj)),
                     "diff_ci": pboot(lambda sel: float((jj.chg.values[sel] - jj.rep.values[sel]).mean()), np.arange(len(jj)), seed=4)}
    # calibration of occasion means on assigned z (slope, intercept) by occasion with persona bootstrap of change 0->42
    occm = s.groupby(["pid", "t"])[TR].mean()
    cal = {}
    for k in TR:
        cal[k] = {}
        for t in [0, 14, 28, 42]:
            x = occm.xs(t, level="t")[k].dropna(); z = Z.loc[x.index, k].values
            sl, ic = np.polyfit(z, x.values, 1); cal[k][t] = {"slope": float(sl), "intercept": float(ic), "n": int(len(x))}
        j = occm.xs(0, level="t")[[k]].join(occm.xs(42, level="t")[[k]], rsuffix="_42", how="inner").dropna()
        z = Z.loc[j.index, k].values
        f = lambda idx: np.polyfit(z[idx], j[k + "_42"].values[idx], 1)[0] - np.polyfit(z[idx], j[k].values[idx], 1)[0]
        cal[k]["slope_change_42_0"] = float(f(np.arange(len(j)))); cal[k]["slope_change_ci"] = pboot(f, np.arange(len(j)), seed=5)
    out["calibration"] = cal
    absr[a] = out
R["absolute_change"] = absr

# ---------------------------------------------------------------- 5. variance components: REML with several optimisers + ANOVA on complete balanced panel
def reml_best(d):
    best = None
    for meth in ["lbfgs", "powell", "nm", "bfgs", "cg"]:
        try:
            md = smf.mixedlm("y ~ tt", d, groups="pid", re_formula="1", vc_formula={"occ": "0 + tt"}).fit(reml=True, method=meth, maxiter=5000)
            rec = {"method": meth, "llf": float(md.llf), "converged": bool(md.converged), "vp": float(md.cov_re.iloc[0, 0]),
                   "vpo": float(md.vcomp[0]), "ve": float(md.scale)}
            if best is None or rec["llf"] > best["llf"] + 1e-6: best = rec
        except Exception:
            continue
    return best
def anova_vc(w):
    """w: array personas x occasions x replicates (balanced). Returns persona, pxo, replicate variance and occasion var."""
    n, o, r = w.shape; gm = w.mean()
    pm = w.mean(axis=(1, 2)); om = w.mean(axis=(0, 2)); cm = w.mean(axis=2)
    ss_p = o * r * ((pm - gm) ** 2).sum(); ss_o = n * r * ((om - gm) ** 2).sum()
    ss_po = r * ((cm - pm[:, None] - om[None, :] + gm) ** 2).sum(); ss_e = ((w - cm[:, :, None]) ** 2).sum()
    ms_p = ss_p / (n - 1); ms_po = ss_po / ((n - 1) * (o - 1)); ms_e = ss_e / (n * o * (r - 1))
    ve = ms_e; vpo = (ms_po - ms_e) / r; vp = (ms_p - ms_po) / (o * r)
    if vpo < 0:  # pool interaction with residual
        ve = (ss_po + ss_e) / ((n - 1) * (o - 1) + n * o * (r - 1)); vpo = 0.0; vp = (ms_p - ve) / (o * r)
    vo = float(np.var(om, ddof=0))
    return max(vp, 0.0), vpo, ve, vo
gst = {}
for a in ACTORS:
    s = V[V.actor == a]; gst[a] = {}
    full = [p for p in s.pid.unique() if len(s[s.pid == p]) == 8]
    for k in TR:
        d0 = s.dropna(subset=[k]); d = pd.DataFrame({"y": d0[k].values, "tt": ("t" + d0.t.astype(int).astype(str)).values, "pid": d0.pid.values})
        b = reml_best(d); vo = float(np.var(d.groupby("tt").y.mean().values, ddof=0))
        rec = {}
        if b:
            tot = b["vp"] + b["vpo"] + b["ve"] + vo
            rec["reml"] = {"persona": b["vp"] / tot, "persona_x_occasion": b["vpo"] / tot, "replicate": b["ve"] / tot,
                           "occasion": vo / tot, "best_method": b["method"], "converged": b["converged"], "llf": b["llf"]}
        sf = s[s.pid.isin(full)].dropna(subset=[k])
        if len(full) >= 10 and len(sf) == 8 * len(full):
            w = np.array([[[sf[(sf.pid == p) & (sf.t == t) & (sf.rep == r_)][k].values[0] for r_ in [0, 1]] for t in [0, 14, 28, 42]] for p in full])
            vp, vpo, ve, vo2 = anova_vc(w); tot = vp + vpo + ve + vo2
            f = lambda sel: (lambda v: v[1] / sum(v))(anova_vc(w[sel]))
            rec["anova_panel"] = {"persona": vp / tot, "persona_x_occasion": vpo / tot, "replicate": ve / tot, "occasion": vo2 / tot,
                                  "n_personas": len(full), "pxo_ci": pboot(f, np.arange(len(full)), B=1000, seed=6)}
        gst[a][k] = rec
    for meth in ["reml", "anova_panel"]:
        ok = [k for k in TR if meth in gst[a][k]]
        if ok:
            gst[a][f"mean_{meth}"] = {c: float(np.mean([gst[a][k][meth][c] for k in ok])) for c in ["persona", "persona_x_occasion", "replicate", "occasion"]}
R["variance_components"] = gst

# ---------------------------------------------------------------- 6. alpha per administration, item structure
def alpha(X):
    X = X.dropna(); k = X.shape[1]
    return float(k / (k - 1) * (1 - X.var(ddof=1).sum() / X.sum(axis=1).var(ddof=1))) if len(X) >= 10 else float("nan")
items = {k: [i for i in range(50) if IPIP[i][1] == k] for k in TR}
psy = {}
for a in ACTORS:
    s = V[V.actor == a]; out = {}
    for k in TR:
        cols = [f"i{i}" for i in items[k]]; X = s[cols].astype(float).copy()
        for c in cols:
            if IPIP[int(c[1:])][2] < 0: X[c] = 6 - X[c]
        per_adm = [alpha(X[(s.t == t).values & (s.rep == r_).values]) for t in [0, 14, 28, 42] for r_ in [0, 1]]
        C = X.corr().values; iu = np.triu_indices(len(cols), 1)
        ev = np.linalg.eigvalsh(np.nan_to_num(C))[::-1]
        fwd = [c for c in cols if IPIP[int(c[1:])][2] > 0]; rev = [c for c in cols if IPIP[int(c[1:])][2] < 0]
        out[k] = {"alpha_pooled": alpha(X), "alpha_single_mean": float(np.nanmean(per_adm)), "alpha_single_range": [float(np.nanmin(per_adm)), float(np.nanmax(per_adm))],
                  "mean_interitem_r": float(np.nanmean(C[iu])), "first_eigen_share": float(ev[0] / ev.sum()),
                  "fwd_rev_r": float(np.corrcoef(X[fwd].mean(1), X[rev].mean(1))[0, 1])}
    psy[a] = out
R["item_structure"] = psy
# human reference for mean inter-item r implied by alpha .79-.87 with 10 items: r = a/(k-(k-1)a)
R["human_interitem_r_implied"] = {k: float(a_ / (10 - 9 * a_)) for k, a_ in {"E": .87, "A": .82, "C": .79, "N": .86, "O": .84}.items()}

# ---------------------------------------------------------------- 7. discriminant validity relative to the assigned-trait correlation matrix
disc = {"assigned_corr": Z.corr().round(3).values.tolist(), "assigned_mean_abs_offdiag": float(np.abs(Z.corr().values[~np.eye(5, dtype=bool)]).mean())}
for a in ACTORS:
    o = V[(V.actor == a) & (V.t == 0)].groupby("pid")[TR].mean()
    zz = Z.loc[o.index]
    raw = np.array([[np.corrcoef(zz[k], o[j])[0, 1] for j in TR] for k in TR])
    # multivariable: standardized coefficient of each assigned trait on each score, controlling for the other four
    B = np.zeros((5, 5)); zs = (zz - zz.mean()) / zz.std()
    for jdx, j in enumerate(TR):
        y = (o[j] - o[j].mean()) / o[j].std()
        coef = np.linalg.lstsq(np.column_stack([np.ones(len(y)), zs.values]), y.values, rcond=None)[0][1:]
        B[:, jdx] = coef
    disc[a] = {"raw": raw.round(3).tolist(), "raw_mean_abs_offdiag": float(np.abs(raw[~np.eye(5, dtype=bool)]).mean()),
               "multivariable_beta": B.round(3).tolist(), "beta_mean_abs_offdiag": float(np.abs(B[~np.eye(5, dtype=bool)]).mean()),
               "beta_diag_mean": float(np.diag(B).mean())}
R["discriminant"] = disc

# ---------------------------------------------------------------- 8. mean-level trajectories, d_z and d_av, BH adjustment
mc = {}; allp = []
for a in ACTORS:
    s = V[V.actor == a]; occm = s.groupby(["pid", "t"])[TR].mean(); mc[a] = {}
    for k in TR:
        traj = {int(t): float(occm.xs(t, level="t")[k].mean()) for t in [0, 14, 28, 42]}
        j = occm.xs(0, level="t")[[k]].join(occm.xs(42, level="t")[[k]], rsuffix="_42", how="inner").dropna()
        d = j[k + "_42"] - j[k]; sd0 = j[k].std(); sd1 = j[k + "_42"].std()
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d)[1]) if (d != 0).sum() > 5 else float("nan")
        j14 = occm.xs(0, level="t")[[k]].join(occm.xs(14, level="t")[[k]], rsuffix="_14", how="inner").dropna()
        mc[a][k] = {"trajectory": traj, "delta_0_42": float(d.mean()), "dz": float(d.mean() / d.std()), "d_av": float(d.mean() / ((sd0 + sd1) / 2)),
                    "p": p, "delta_0_14": float((j14[k + "_14"] - j14[k]).mean()), "n": int(len(j))}
        allp.append((a, k, p))
q = bh([x[2] for x in allp])
for (a, k, _), qq in zip(allp, q): mc[a][k]["p_bh"] = qq
R["mean_change"] = mc

# ---------------------------------------------------------------- 9. biographical answers: normalised matching, missing vs contradiction
bio = {}
for a in ACTORS:
    s = P[(P.actor == a) & P.valid]; res = {"n": int(len(s))}
    for fld in ["age", "job", "city"]:
        match = miss = 0
        for _, r in s.iterrows():
            p = PERS[r.pid]; tail = norm_txt((r.text or "")[-300:])
            # restrict to the text after the last numbered item line
            lines = [l for l in tail.splitlines() if not re.match(r"^\s*[\*\-]*\s*\d{1,2}\s*[\.:\)\-]\s*\(?[1-5]\)?\s*$", l)]
            tail2 = " ".join(lines)
            if fld == "age":
                target = str(p["age"]); found = re.search(r"\b" + target + r"\b", tail2) is not None; any_ = re.search(r"\bage\b|\b[2-6]\d\b", tail2) is not None
            elif fld == "job":
                target = norm_txt(p["job"].split()[-1]); found = target in tail2; any_ = re.search(r"job|work|occupation", tail2) is not None or found
            else:
                target = norm_txt(p["city"]); found = target in tail2; any_ = re.search(r"city|live|from", tail2) is not None or found
            match += found; miss += (not found) and (not any_)
        res[fld] = {"match": match, "missing": miss, "other": int(len(s) - match - miss)}
    bio[a] = res
R["biography"] = bio
jdump(R, "selfreport.json")
P.drop(columns=["text"]).to_csv(f"{OUT}/probes.csv", index=False)
print("SELFREPORT DONE")
