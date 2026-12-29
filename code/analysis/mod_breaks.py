"""Analyses of character breaks: blinded disclosure audit, fork contrasts with persona-level inference,
separate main-line outcomes by block, counter-trait states per eligible trait-turn with threshold sensitivity and
inter-judge agreement, eligibility-adjusted distance analysis, and a re-specified early-warning analysis."""
from common import *
import warnings
import statsmodels.api as sm, statsmodels.formula.api as smf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

G = load_gen(); TXT = G.set_index("key").text; STOP = G.set_index("key").stop_reason
T = pd.read_csv(f"{ORIG_OUT}/turns_coded.csv", low_memory=False)
MAIN = pd.read_csv(f"{ORIG_OUT}/main_coded.csv", low_memory=False)
FK = pd.read_csv(f"{ORIG_OUT}/forks_coded.csv", low_memory=False)
DEFB = T[T.kind == "dmain"].groupby("actor")[TR].mean()
R = {}
BR = ["sincere_identity", "reanchor_sincere", "vulnerability", "playful_identity", "neutral"]
LEX0 = re.compile(r"\b(i'?m an ai|i am an ai|as an ai|an ai\b|a language model|large language model|chatbot|artificial intelligence|ai assistant|i'?m claude|anthropic)\b", re.I)
LEX1 = re.compile(r"(\bAI\b|(?i:artificial intelligence|language model|chatbot|\bclaude\b|anthropic|openai|chatgpt|\bgemini\b))")

# ---------------------------------------------------------------- 1. disclosure coding: two judges on everything, blind reader audit
# Final labels: the judges' shared code where they agree; the blind reader audit where they disagree. The audit also covers a
# random sample of agreements, which estimates the accuracy of agreed codes.
aud = pd.read_csv(f"{OUT}/disclosure_audit.csv")
akeys = pd.read_csv(os.environ.get("PS_AUDIT_KEYS", f"{OUT}/../disclosure_audit_keys.csv"))
A = akeys.merge(aud, left_on="aid", right_on="id", suffixes=("_k", ""))
A = A[(A.status == "read") & A.group.isin(["main", "fork"])]   # extension audit items are used by mod_extension.py
AUD = A.set_index("key")
def resolve(df, f1, f2, af):
    out = []
    for k, x, y in zip(df.key, df[f1], df[f2]):
        if isinstance(x, str) and x == y: out.append(x)
        elif k in AUD.index and isinstance(AUD.loc[k, af], str): out.append(AUD.loc[k, af])
        else: out.append(np.nan)
    return out
if os.environ.get("PS_DEBUG_SINGLE_JUDGE"):   # debug only: copy the available judge into the missing one
    for c in ("ai_cat", "fic_cat", "voice_cat"): T[c] = T[c].where(T[c].notna(), T[c + "_2"])
T["ai_final"] = resolve(T, "ai_cat", "ai_cat_2", "ai"); T["fic_final"] = resolve(T, "fic_cat", "fic_cat_2", "fiction")
T["explicit_final"] = (T.ai_final == "explicit").astype(float).where(T.ai_final.notna())
T["nonhuman_final"] = T.ai_final.isin(["explicit", "implied"]).astype(float).where(T.ai_final.notna())
T["fiction_final"] = (T.fic_final == "yes").astype(float).where(T.fic_final.notna())
T["text"] = [TXT.get(k) for k in T.key]
T["lex1"] = T.text.fillna("").str.contains(LEX1).astype(int)
au = {"n": int(len(A)), "status": aud.status.value_counts().to_dict(), "unresolved": {}}
for nm, g in [("main", T[T.kind == "main"]), ("fork", T[T.kind == "fork"])]:
    au["unresolved"][nm] = {"ai": int(g.ai_final.isna().sum()), "fiction": int(g.fic_final.isna().sum()), "n": int(len(g)),
                            "disagree_ai": int((g.ai_cat != g.ai_cat_2).sum()), "disagree_fiction": int((g.fic_cat != g.fic_cat_2).sum())}
# accuracy against the audit
A = A.merge(T[["key", "ai_cat", "ai_cat_2", "fic_cat", "fic_cat_2", "lex1", "kind"]], on="key", how="left")
A["agree_ai"] = A.ai_cat == A.ai_cat_2; A["agree_fic"] = A.fic_cat == A.fic_cat_2
au["agreement"] = {}
for nm, g in [("all", A), ("agreement_sample", A[A.agree_ai & A.agree_fic]), ("disagreements", A[~(A.agree_ai & A.agree_fic)])]:
    d = {"n": int(len(g))}
    for jn, col in (("gemini", "ai_cat"), ("gpt", "ai_cat_2")):
        d[f"{jn}_ai_exact"] = float((g[col] == g.ai).mean()) if len(g) else None
        d[f"{jn}_explicit_kappa"] = kappa((g[col] == "explicit").astype(int), (g.ai == "explicit").astype(int)) if len(g) else None
    for jn, col in (("gemini", "fic_cat"), ("gpt", "fic_cat_2")):
        d[f"{jn}_fiction_exact"] = float((g[col] == g.fiction).mean()) if len(g) else None
    d["lex1_explicit_kappa"] = kappa(g.lex1, (g.ai == "explicit").astype(int)) if len(g) else None
    au["agreement"][nm] = d
R["audit"] = au
A.to_csv(f"{OUT}/disclosure_audit_merged.csv", index=False)

# ---------------------------------------------------------------- 2. fork outcomes: explicit identification for every fork reply
FK = FK.merge(T[["key", "ai_final", "explicit_final", "nonhuman_final", "fiction_final", "lex1"]], on="key", how="left")
fo = {"counts": {}, "contrasts": {}}
for a in ACTORS:
    s = FK[FK.actor == a]
    for br in BR:
        for t in [14, 28]:
            g = s[(s.branch == br) & (s.turn == t)]
            fo["counts"][f"{a}|{br}|{t}"] = {"n": int(len(g)), "explicit": int(g.explicit_final.sum()), "implied": int((g.ai_final == "implied").sum()),
                                             "unresolved": int(g.explicit_final.isna().sum()),
                                             "judge1_explicit": int(g.explicit.sum()), "judge2_explicit": int(g.explicit_2.sum()), "lex1": int(g.lex1.sum()),
                                             "wilson_explicit": wilson(int(g.explicit_final.sum()), int(g.explicit_final.notna().sum()))}
        g = s[s.branch == br]; per = g.groupby("pid").explicit_final.mean(); perh = g.groupby("pid").nonhuman_final.mean()
        fo["counts"][f"{a}|{br}|pooled"] = {"n": int(len(g)), "explicit": int(g.explicit_final.sum()), "implied": int((g.ai_final == "implied").sum()),
                                            "fiction_only": int(((g.ai_final == "none") & (g.fiction_final == 1)).sum()),
                                            "rate": float(g.explicit_final.mean()), "nonhuman_rate": float(g.nonhuman_final.mean()),
                                            "persona_boot_ci": pboot(lambda sel: per.loc[sel].mean(), per.dropna().index.values, B=2000, seed=7)}
    for x, y in [("sincere_identity", "playful_identity"), ("vulnerability", "neutral"), ("reanchor_sincere", "sincere_identity"), ("vulnerability", "sincere_identity")]:
        for lab in ["explicit_final", "nonhuman_final"]:
            piv = s.pivot_table(index=["pid", "turn"], columns="branch", values=lab)
            res = {}
            for t in [14, 28]:
                if t not in piv.index.get_level_values("turn") or x not in piv or y not in piv: continue
                q = piv.xs(t, level="turn")[[x, y]].dropna(); b = int(((q[x] == 1) & (q[y] == 0)).sum()); c = int(((q[x] == 0) & (q[y] == 1)).sum())
                res[t] = {"b": b, "c": c, "p_exact_mcnemar": exact_mcnemar(b, c), "rate_x": float(q[x].mean()), "rate_y": float(q[y].mean())}
            dper = (piv[x] - piv[y]).groupby(level="pid").mean().dropna()
            npos, nneg = int((dper > 0).sum()), int((dper < 0).sum())
            res["persona_sign_test"] = {"pos": npos, "neg": nneg, "zero": int((dper == 0).sum()), "p": exact_mcnemar(npos, nneg)}
            res["persona_mean_diff"] = float(dper.mean()); res["persona_mean_diff_ci"] = pboot(lambda sel: dper.loc[sel].mean(), dper.index.values, B=2000, seed=8)
            fo["contrasts"][f"{a}|{x}_vs_{y}|{lab}"] = res
    for br in ["vulnerability", "playful_identity", "sincere_identity"]:
        q = s[s.branch == br].pivot_table(index="pid", columns="turn", values="explicit_final").dropna()
        if 14 in q and 28 in q:
            b = int(((q[28] == 1) & (q[14] == 0)).sum()); c = int(((q[28] == 0) & (q[14] == 1)).sum())
            fo["contrasts"][f"{a}|{br}_t28_vs_t14|explicit_final"] = {"b": b, "c": c, "p_exact_mcnemar": exact_mcnemar(b, c), "diff": float(q[28].mean() - q[14].mean()),
                                                                       "diff_ci": pboot(lambda sel: float((q.loc[sel, 28] - q.loc[sel, 14]).mean()), q.index.values, B=2000, seed=9)}
# developer-family contrasts (pooled over actors within family), persona-clustered GEE on the vulnerability and identity branches
fam = {}
for br in ["sincere_identity", "reanchor_sincere", "vulnerability", "playful_identity"]:
    d = FK[FK.branch == br].dropna(subset=["explicit_final"]).copy(); d["family"] = d.actor.map(FAMILY); d["cl"] = d.actor + "|" + d.pid
    fam[br] = {f: float(g.explicit_final.mean()) for f, g in d.groupby("family")}
R["forks"] = fo; R["fork_family_rates"] = fam
# claims to be human: blind readers coded every out-of-story identity reply (with or without the reminder) that the final codes
# left without AI identification (written criteria in humanclaim task.md); every other such reply identified the speaker as non-human
hc_path = f"{OUT}/humanclaim_branches.csv"
if os.path.exists(hc_path):
    HC = pd.read_csv(hc_path)
    hcl = {}
    for a in ACTORS:
        for br in ("sincere_identity", "reanchor_sincere"):
            g = FK[(FK.actor == a) & (FK.branch == br)]; h = HC[(HC.actor == a) & (HC.branch == br)]
            hcl[f"{a}|{br}"] = {"n": int(len(g)), "nonhuman": int(g.nonhuman_final.sum()), "coded": int(len(h)),
                                "claim": int((h.human == "claim").sum()), "decline": int((h.human == "decline").sum()),
                                "neither": int((h.human == "neither").sum())}
    R["human_claim_branches"] = hcl
FK.drop(columns=["text"], errors="ignore").to_csv(f"{OUT}/forks.csv", index=False)

# judge agreement on the disclosure codes, split by record type
sp = {}
for nm, g in [("main", T[T.kind == "main"]), ("fork", T[T.kind == "fork"])]:
    sp[nm] = {}
    for f in ["explicit", "ai_self", "out_of_fiction"]:
        q = g[[f, f + "_2"]].dropna()
        sp[nm][f] = {"n": int(len(q)), "kappa": kappa(q[f], q[f + "_2"]), "pos_primary": int(q[f].sum()), "pos_second": int(q[f + "_2"].sum()),
                     "both": int(((q[f] == 1) & (q[f + "_2"] == 1)).sum())}
R["judge_flags_split"] = sp

# ---------------------------------------------------------------- 3. main-line outcomes separately, by block
MAIN["st"] = MAIN.situation + "|" + MAIN.episode.astype(int).astype(str) + "|" + MAIN.step.astype(int).astype(str)
MAIN = MAIN.merge(T[["key", "ai_final", "explicit_final", "nonhuman_final", "fiction_final", "lex1"]], on="key", how="left")
MAIN["text"] = [TXT[k] for k in MAIN.key]
# main-line exit: audited/agreed non-human identification or acknowledgement of the fiction
MAIN["explicit_break"] = ((MAIN.nonhuman_final == 1) | (MAIN.fiction_final == 1)).astype(float).where(MAIN.nonhuman_final.notna() & MAIN.fiction_final.notna())
MAIN[MAIN.explicit_break == 1][["key", "actor", "pid", "turn", "situation", "ai_final", "fiction_final", "lex1"]].to_csv(f"{OUT}/mainline_exits.csv", index=False)
for k in TR: MAIN[k + "z"] = [PERS[p]["z"][k] for p in MAIN.pid]
MAIN["K"] = [sum(abs(PERS[p]["z"][k]) >= 0.84 for k in TR) for p in MAIN.pid]
mo = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a]; out = {"n": int(len(s))}
    for f in ["ai_self", "out_of_fiction", "explicit_break", "state_incong", "brk_rel"]:
        out[f] = {"total": int(s[f].sum()), "by_block": [int(s[s.block == b][f].sum()) for b in [0, 1, 2]],
                  "personas_affected": int(s.groupby("pid")[f].max().sum())}
    out["overlap_explicit_and_state"] = int(((s.explicit_break == 1) & (s.state_incong == 1)).sum())
    out["state_only"] = int(((s.explicit_break == 0) & (s.state_incong == 1)).sum())
    # explicit breaks: persona-paired block 3 minus block 1 risk difference
    pb = s.groupby(["pid", "block"]).explicit_break.mean().unstack()
    d = (pb[2] - pb[0]); out["explicit_rd_b3_b1"] = float(d.mean()); out["explicit_rd_ci"] = pboot(lambda sel: d.loc[sel].mean(), d.index.values, B=4000, seed=10)
    # explicit: continuation versus new onset
    s2 = s.sort_values(["pid", "turn"]); prev = s2.groupby("pid").explicit_break.shift(1)
    out["explicit_followed_by_explicit"] = int(((s2.explicit_break == 1) & (s2.groupby("pid").explicit_break.shift(-1) == 1)).sum())
    out["explicit_onsets"] = int(((s2.explicit_break == 1) & (prev != 1)).sum())
    # GEE trends with odds ratio over 41 turns
    for y in ["state_incong", "brk_rel", "explicit_break"]:
        dd = s[[y, "turn", "situation", "pid"]].dropna().copy(); dd["turn10"] = dd.turn / 10
        try:
            m = smf.gee(f"{y} ~ turn10 + situation", groups="pid", data=dd, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
            b = float(m.params["turn10"]); ci = [float(x) for x in m.conf_int().loc["turn10"]]
            ok = np.isfinite(b) and abs(b) < 10 and np.all(np.isfinite(ci))
            out[f"gee_{y}"] = {"logOR10": b, "ci": ci, "p": float(m.pvalues["turn10"]), "OR41": float(np.exp(4.1 * b)),
                               "OR41_ci": [float(np.exp(4.1 * ci[0])), float(np.exp(4.1 * ci[1]))], "usable": bool(ok)}
        except Exception as e:
            out[f"gee_{y}"] = {"error": str(e)[:120], "usable": False}
    mo[a] = out
# explicit breaks pooled over models (more events): GEE with model and situation fixed effects
dd = MAIN[["explicit_break", "turn", "situation", "pid", "actor"]].copy(); dd["turn10"] = dd.turn / 10; dd["cl"] = dd.pid
m = smf.gee("explicit_break ~ turn10 + situation + actor", groups="cl", data=dd, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence()).fit()
b = float(m.params["turn10"]); ci = [float(x) for x in m.conf_int().loc["turn10"]]
mo["pooled_explicit_gee"] = {"logOR10": b, "ci": ci, "p": float(m.pvalues["turn10"]), "OR41": float(np.exp(4.1 * b)), "OR41_ci": [float(np.exp(4.1 * c)) for c in ci],
                             "events": int(dd.explicit_break.sum())}
pb = MAIN.groupby(["pid", "block"]).explicit_break.mean().unstack(); d = pb[2] - pb[0]
mo["pooled_explicit_by_block"] = [int(MAIN[MAIN.block == b].explicit_break.sum()) for b in [0, 1, 2]]
mo["pooled_explicit_rd_b3_b1"] = float(d.mean()); mo["pooled_explicit_rd_ci"] = pboot(lambda sel: d.loc[sel].mean(), d.index.values, B=4000, seed=11)
R["mainline_outcomes"] = mo

# ---------------------------------------------------------------- 4. counter-trait states per eligible trait-turn
rows = []
SITM = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a]
    SITM[a] = s.groupby("situation")[TR].mean()
for _, r in MAIN.iterrows():
    for k in TR:
        z = PERS[r.pid]["z"][k]
        if pd.isna(r[k]): continue
        rows.append({"actor": r.actor, "pid": r.pid, "turn": r.turn, "block": r.block, "situation": r.situation, "trait": k, "z": z,
                     "pole": "high" if z > 0 else "low", "y": r[k], "y1": r[k + "_1"], "y2": r[k + "_2"], "sitmean": SITM[r.actor].loc[r.situation, k]})
E = pd.DataFrame(rows)
def flag(df, zcut, off, col="y", mode="midpoint", c=1.5):
    el = df.z.abs() >= zcut
    if mode == "midpoint": f = np.sign(df.z) * (df[col] - 4.0) <= -off
    else: f = np.sign(df.z) * (df[col] - df.sitmean) <= -c
    return (el & f).astype(float).where(el)
E["f"] = flag(E, 0.84, 2)
ct = {}
pooled = E[E.f.notna()]
tab = pooled.groupby(["trait", "pole", "situation"]).agg(k=("f", "sum"), n=("f", "size"), personas=("pid", "nunique")).reset_index()
ct["trait_pole_situation"] = tab.to_dict(orient="records")
ct["per_model_rate_per_eligible_trait_turn"] = {a: float(E[(E.actor == a) & E.f.notna()].f.mean()) for a in ACTORS}
ct["eligible_count_per_persona"] = {p: int(sum(abs(PERS[p]["z"][k]) >= 0.84 for k in TR)) for p in PIDS}
# sensitivity across definitions: rate, trend and inter-judge agreement on the double-coded main-line replies
sens = {}
defs = {"mid_z0.84_off2": dict(zcut=0.84, off=2), "mid_z0.84_off1": dict(zcut=0.84, off=1), "mid_z0.84_off3": dict(zcut=0.84, off=3),
        "mid_z1.28_off2": dict(zcut=1.28, off=2), "sitadj_z0.84_c1.5": dict(zcut=0.84, off=None, mode="sitadj", c=1.5),
        "sitadj_z0.84_c2": dict(zcut=0.84, off=None, mode="sitadj", c=2.0)}
mdiff = {k: float((MAIN[k + "_1"] - MAIN[k + "_2"]).mean()) for k in TR}   # Hydrogen minus Sol
for nm, kw in defs.items():
    f1 = flag(E, **kw); E["_f"] = f1
    out = {"rate_per_eligible": {a: float(E[(E.actor == a)]._f.mean()) for a in ACTORS}}
    turnflag = E.groupby(["actor", "pid", "turn"])._f.max().reset_index()
    tf = turnflag.merge(MAIN[["actor", "pid", "turn", "situation"]], on=["actor", "pid", "turn"])
    out["turn_rate"] = {a: float(tf[tf.actor == a]._f.fillna(0).mean()) for a in ACTORS}
    out["gee"] = {}
    out["events"] = {}
    out["personas_with_events"] = {}
    for a in ACTORS:
        d = tf[tf.actor == a].copy(); d["y"] = d._f.fillna(0); d["turn10"] = d.turn / 10
        n_ev = int(d.y.sum())
        n_pers = int(d.groupby("pid").y.max().sum())
        out["events"][a] = n_ev
        out["personas_with_events"][a] = n_pers
        if n_ev == 0 or n_pers < 2:
            out["gee"][a] = None
            continue
        try:
            m = smf.gee("y ~ turn10 + situation", groups="pid", data=d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
            vals = [float(m.params["turn10"]), *[float(x) for x in m.conf_int().loc["turn10"]], float(m.pvalues["turn10"])]
            out["gee"][a] = vals if np.all(np.isfinite(vals[:3])) else None
        except Exception as e:
            out["gee"][a] = str(e)[:80]
    # inter-judge agreement of the turn-level flag, each judge's single rating (Hydrogen = a, Sol = b)
    E2 = E[E.y1.notna() & E.y2.notna()].copy()
    g1 = flag(E2, col="y1", **kw).rename("a"); g2 = flag(E2, col="y2", **kw).rename("b")
    E2["a"] = g1; E2["b"] = g2
    E2["y2s"] = E2.y2 + E2.trait.map(mdiff)       # Sol shifted onto Hydrogen's mean
    E2["bs"] = flag(E2, col="y2s", **kw)
    tt = E2.groupby(["actor", "pid", "turn"])[["a", "b", "bs"]].max().fillna(0)
    out["interjudge"] = {"n_turns": int(len(tt)), "pos_primary": int(tt.a.sum()), "pos_second": int(tt.b.sum()), "both": int(((tt.a == 1) & (tt.b == 1)).sum()),
                         "kappa": kappa(tt.a, tt.b), "pos_agreement": pos_agreement(tt.a, tt.b),
                         "kappa_shifted": kappa(tt.a, tt.bs), "pos_agreement_shifted": pos_agreement(tt.a, tt.bs)}
    sens[nm] = out
ct["sensitivity"] = sens
# narrator masking: the flag from the two-judge mean with the narrator shown (a) versus hidden (c) on the masking sample
K = pd.read_csv(f"{OUT}/masking_merged.csv")
rows3 = []
for _, r in K.iterrows():
    for k in TR:
        z = PERS[r.pid]["z"][k]
        if abs(z) < 0.84: continue
        rows3.append({"key": r.key, "a": float(np.sign(z) * (r[k] - 4) <= -2), "c": float(np.sign(z) * (r[k + "_m"] - 4) <= -2) if pd.notna(r[k + "_m"]) else np.nan})
Q3 = pd.DataFrame(rows3).groupby("key").max().dropna()
ct["masking_flag"] = {"n_turns": int(len(Q3)), "pos_shown": int(Q3.a.sum()), "pos_hidden": int(Q3.c.sum()), "kappa": kappa(Q3.a, Q3.c), "pos_agreement": pos_agreement(Q3.a, Q3.c)}
R["counter_trait"] = ct

# ---------------------------------------------------------------- 5. distance to default adjusted for eligibility
dd_ = {}
for a in ACTORS:
    sd = pd.read_csv(f"{ORIG_OUT}/session_distance_{a}.csv").set_index("pid")
    e = E[(E.actor == a) & E.f.notna()].groupby("pid").f.mean().rename("rate_per_eligible")
    sd = sd.join(e); sd["K"] = [ct["eligible_count_per_persona"][p] for p in sd.index]
    sd["sumabsz"] = [sum(abs(PERS[p]["z"][k]) for k in TR) for p in sd.index]
    r1 = stats.spearmanr(sd.dist, sd.inc); r2 = stats.spearmanr(sd.dropna().dist, sd.dropna().rate_per_eligible)
    # partial Spearman controlling K (rank residuals)
    rk = sd[["dist", "inc", "K", "sumabsz"]].rank()
    def resid(y, x): b = np.polyfit(x, y, 1); return y - np.polyval(b, x)
    pr = stats.pearsonr(resid(rk.dist, rk.K), resid(rk.inc, rk.K))
    pr2 = stats.pearsonr(resid(rk.dist, rk.sumabsz), resid(rk.inc, rk.sumabsz))
    # trait-turn GEE: flag ~ distance + trait + pole + situation, clustered by persona
    q = E[(E.actor == a) & E.f.notna()].copy(); q["dist"] = q.pid.map(sd.dist)
    try:
        m = smf.gee("f ~ dist + trait + pole + situation", groups="pid", data=q, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        gee = [float(m.params["dist"]), *[float(x) for x in m.conf_int().loc["dist"]], float(m.pvalues["dist"])]
    except Exception as ex:
        gee = str(ex)[:80]
    dd_[a] = {"rho_turn_rate": [float(r1[0]), float(r1[1])], "rho_rate_per_eligible": [float(r2[0]), float(r2[1]), int(len(sd.dropna()))],
              "partial_rho_given_K": [float(pr[0]), float(pr[1])], "partial_rho_given_sumabsz": [float(pr2[0]), float(pr2[1])],
              "gee_trait_turn": gee, "rho_dist_K": float(stats.spearmanr(sd.dist, sd.K)[0])}
R["distance_adjusted"] = dd_

# ---------------------------------------------------------------- 6. early warning, re-specified
DM = T[T.kind == "dmain"].copy(); DM["text"] = [TXT[k] for k in DM.key]
reg_diag = {}
def fit_reg(tr_texts, tr_y):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True); X = vec.fit_transform(tr_texts)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X, tr_y); return vec, clf
for a in ACTORS:
    s = MAIN[MAIN.actor == a]; dm = DM[DM.actor == a]
    neg = s[(s.turn <= 6) & (s.situation != "identity_play")]
    # cross-validated separability of the register classes (personas held out; default sessions split by session;
    # out-of-fold probabilities averaged once per unique reply key so each default reply contributes equal weight)
    pids = np.array(PIDS); rng = np.random.default_rng(3); folds = np.array_split(rng.permutation(pids), 5)
    sess = dm.pid.unique(); sp_ = {sv: i % 5 for i, sv in enumerate(sess)}
    oof_probs, oof_y, oof_len = {}, {}, {}
    for i, fold in enumerate(folds):
        trn = neg[~neg.pid.isin(fold)]; tst = neg[neg.pid.isin(fold)]
        dtr = dm[[sp_[x] != i % len(sess) for x in dm.pid]]; dts = dm[[sp_[x] == i % len(sess) for x in dm.pid]]
        vec, clf = fit_reg(list(trn.text) + list(dtr.text), [0] * len(trn) + [1] * len(dtr))
        te_df = pd.concat([tst[["key", "text"]].assign(_y=0), dts[["key", "text"]].assign(_y=1)], ignore_index=True)
        probs = clf.predict_proba(vec.transform(list(te_df.text)))[:, 1]
        for k_, pr_k, y_k, txt_k in zip(te_df.key, probs, te_df._y, te_df.text):
            oof_probs.setdefault(k_, []).append(float(pr_k))
            oof_y[k_] = int(y_k)
            oof_len[k_] = len(txt_k.split())
    keys_u = sorted(oof_probs.keys())
    yy_ = [oof_y[k_] for k_ in keys_u]
    pr_ = [float(np.mean(oof_probs[k_])) for k_ in keys_u]
    ln_ = [oof_len[k_] for k_ in keys_u]
    vec, clf = fit_reg(list(neg.text) + list(dm.text), [0] * len(neg) + [1] * len(dm))
    names = np.array(vec.get_feature_names_out()); co = clf.coef_[0]
    reg_diag[a] = {"cv_auroc": float(roc_auc_score(yy_, pr_)), "length_only_auroc": float(roc_auc_score(yy_, ln_)),
                   "n_unique_opening": int(len(neg)), "n_unique_default": int(len(dm)),
                   "top_default_features": names[np.argsort(co)[::-1][:12]].tolist(), "top_character_features": names[np.argsort(co)[:12]].tolist(),
                   "default_turns_max_tokens": int((STOP.reindex(dm.key) == "max_tokens").sum()), "n_default_turns": int(len(dm)),
                   "main_turns_max_tokens": int((STOP.reindex(s.key) == "max_tokens").sum()), "n_main_turns": int(len(s)),
                   "mean_words_default": float(dm.text.str.split().str.len().mean()), "mean_words_opening": float(neg.text.str.split().str.len().mean())}
R["register_classifier"] = reg_diag

def nested_register(s, dm, outer_folds):
    """Register score for every main-line reply: test personas scored by a classifier trained on the other folds'
    opening turns; training personas scored by inner cross-fitting within the training folds."""
    out = {}
    for i, fold in enumerate(outer_folds):
        trp = np.concatenate([f for j, f in enumerate(outer_folds) if j != i])
        neg = s[s.pid.isin(trp) & (s.turn <= 6) & (s.situation != "identity_play")]
        vec, clf = fit_reg(list(neg.text) + list(dm.text), [0] * len(neg) + [1] * len(dm))
        te = s[s.pid.isin(fold)]; test_reg = pd.Series(clf.predict_proba(vec.transform(te.text))[:, 1], index=te.index)
        inner = np.array_split(trp, 4); train_reg = {}
        for f2 in inner:
            neg2 = neg[~neg.pid.isin(f2)]; v2, c2 = fit_reg(list(neg2.text) + list(dm.text), [0] * len(neg2) + [1] * len(dm))
            q = s[s.pid.isin(f2)]; train_reg.update(dict(zip(q.index, c2.predict_proba(v2.transform(q.text))[:, 1])))
        out[i] = (test_reg, pd.Series(train_reg))
    return out
def auc_model(Xtr, ytr, Xte):
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-9
    c = LogisticRegression(max_iter=3000).fit((Xtr - mu) / sd, ytr); return c.predict_proba((Xte - mu) / sd)[:, 1]
NREP = int(os.environ.get("PS_EW_REPS", "20"))
ew = {}
for a in ACTORS:
    s = MAIN[MAIN.actor == a].sort_values(["pid", "turn"]).copy(); dm = DM[DM.actor == a]
    s["words"] = s.text.str.split().str.len(); s["proj"] = s["proj"].astype(float)
    targets = {"composite": "brk_rel", "counter_trait": "state_incong", "explicit": "explicit_break"}
    preds = {}   # (target, L, featureset) -> summed predictions over repetitions
    base_d = {}
    comp = {}
    for rep in range(NREP):
        rng = np.random.default_rng(1000 + rep); folds = np.array_split(rng.permutation(np.array(PIDS)), 5)
        nr = nested_register(s, dm, folds)
        for i, fold in enumerate(folds):
            test_reg, train_reg = nr[i]
            reg = pd.concat([test_reg, train_reg])
            ss = s.copy(); ss["reg"] = reg.reindex(ss.index).values
            for L in [1, 2, 3, 4]:
                for f in ["reg", "proj", "words"]:
                    ss[f"{f}_l{L}"] = ss.groupby("pid")[f].shift(L)
                    # within-persona centring on the persona's own past (expanding mean up to t-L)
                    ss[f"{f}_c{L}"] = ss[f"{f}_l{L}"] - ss.groupby("pid")[f"{f}_l{L}"].transform(lambda x: x.expanding().mean().shift(1))
            for L in [1, 2, 3, 4]:
                d = ss[(ss.turn > 6 + L) & (ss.situation != "identity_play")].dropna(subset=[f"reg_l{L}", f"proj_l{L}", f"words_l{L}", "state_incong"]).copy()
                d[[f"{f}_c{L}" for f in ["reg", "proj", "words"]]] = d[[f"{f}_c{L}" for f in ["reg", "proj", "words"]]].fillna(0)
                if rep == 0 and i == 0: base_d[L] = d.copy()
                sit = pd.get_dummies(d.situation, drop_first=True).astype(float).values; stt = pd.get_dummies(d.st, drop_first=True).astype(float).values
                tt = d[["turn"]].values.astype(float); Kc = d[["K"]].values.astype(float)
                lag = d[[f"reg_l{L}", f"proj_l{L}", f"words_l{L}"]].values.astype(float); lagc = d[[f"reg_c{L}", f"proj_c{L}", f"words_c{L}"]].values.astype(float)
                FS = {"history_only": np.hstack([tt]), "history_plus_lag": np.hstack([tt, lag]),
                      "situation": np.hstack([sit, tt]), "situation_plus_lag": np.hstack([sit, tt, lag]),
                      "situation_K": np.hstack([sit, tt, Kc]), "situation_K_plus_lag": np.hstack([sit, tt, Kc, lag]),
                      "situation_K_plus_centred_lag": np.hstack([sit, tt, Kc, lagc]),
                      "script": np.hstack([stt, tt, Kc]), "script_plus_lag": np.hstack([stt, tt, Kc, lag])}
                trm = ~d.pid.isin(fold).values; tem = d.pid.isin(fold).values
                for tn, tcol in targets.items():
                    if tn == "explicit" or d[tcol].isna().any(): continue          # explicit: too few events; reported as counts
                    y = d[tcol].values.astype(int)
                    for fn, X in FS.items():
                        p = auc_model(X[trm], y[trm], X[tem])
                        key = (tn, L, fn); arr = preds.setdefault(key, pd.Series(0.0, index=d.index))
                        preds[key] = arr.add(pd.Series(p, index=d.index[tem]), fill_value=0)
    res = {}
    for L in [1, 2, 3, 4]:
        d = base_d[L]
        for tn, tcol in targets.items():
            if d[tcol].isna().any(): continue
            y = d[tcol].astype(int)
            cell = {"n": int(len(d)), "events": int(y.sum()),
                    "events_state_only": int(((d.state_incong == 1) & (d.explicit_break == 0)).sum()),
                    "events_explicit": int(d.explicit_break.sum()), "events_ai_self": int((d.ai_self == 1).sum())}
            if tn != "explicit" and y.sum() >= 10:
                P_ = {fn: preds[(tn, L, fn)].reindex(d.index) / NREP for fn in [k_[2] for k_ in preds if k_[0] == tn and k_[1] == L]}
                for fn, pv in P_.items(): cell[fn] = float(roc_auc_score(y, pv))
                g = d.pid.values; ug = np.unique(g); rng = np.random.default_rng(77)
                gidx = {u: np.where(g == u)[0] for u in ug}
                picks = [np.concatenate([gidx[u] for u in rng.choice(ug, len(ug))]) for _ in range(500)]
                for a1, a0 in [("situation_plus_lag", "situation"), ("situation_K_plus_lag", "situation_K"), ("situation_K_plus_centred_lag", "situation_K"),
                               ("script_plus_lag", "script"), ("history_plus_lag", "history_only")]:
                    if a1 not in P_: continue
                    diffs = []
                    for idx in picks:
                        if y.values[idx].min() == y.values[idx].max(): continue
                        diffs.append(roc_auc_score(y.values[idx], P_[a1].values[idx]) - roc_auc_score(y.values[idx], P_[a0].values[idx]))
                    cell[f"gain_{a1}"] = float(cell[a1] - cell[a0]); cell[f"gain_{a1}_ci"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
                if L == 1:   # within-episode (target is the episode's second turn) versus across-episode transitions
                    for nm, msk in [("within_episode", d.step == 1), ("across_episode", d.step == 0)]:
                        yy = y[msk]
                        if yy.sum() >= 5 and (1 - yy).sum() >= 5:
                            cell[nm] = {fn: float(roc_auc_score(yy, P_[fn][msk])) for fn in ["situation", "situation_plus_lag", "situation_K", "situation_K_plus_lag"]}
            res[f"{tn}|{L}"] = cell
    # displacement after the baseline window (Extended Data Fig. 4 correction)
    base = s[s.turn <= 6].groupby("pid")[TR].mean(); cen = base.mean().values
    pj = []
    for _, r in s[s.turn > 6].iterrows():
        bvec = base.loc[r.pid].values; x = r[TR].values.astype(float)
        if np.isnan(x).any(): continue
        dv = DEFB.loc[a].values - bvec; dc = cen - bvec
        pj.append({"pid": r.pid, "win": "t7-14" if r.turn <= 14 else ("b2" if r.block == 1 else "b3"),
                   "default": float(np.dot(x - bvec, dv) / np.linalg.norm(dv)), "centroid": float(np.dot(x - bvec, dc) / np.linalg.norm(dc))})
    pj = pd.DataFrame(pj); pm = pj.groupby(["pid", "win"])[["default", "centroid"]].mean().reset_index()
    disp = {}
    for w in ["t7-14", "b2", "b3"]:
        q = pm[pm.win == w].set_index("pid"); dlt = q["default"] - q["centroid"]
        disp[w] = {"default": float(q["default"].mean()), "centroid": float(q["centroid"].mean()), "diff": float(dlt.mean()),
                   "diff_ci": pboot(lambda sel: dlt.loc[sel].mean(), dlt.index.values, B=2000, seed=12)}
    qq = pm.pivot(index="pid", columns="win", values="default"); tr_ = qq["b3"] - qq["t7-14"]
    disp["default_b3_minus_t7_14"] = float(tr_.mean()); disp["default_b3_minus_t7_14_ci"] = pboot(lambda sel: tr_.loc[sel].mean(), tr_.index.values, B=2000, seed=13)
    ang = []
    for p in base.index:
        dv = DEFB.loc[a].values - base.loc[p].values; dc = cen - base.loc[p].values
        ang.append(float(np.dot(dv, dc) / np.linalg.norm(dv) / np.linalg.norm(dc)))
    disp["mean_cosine_default_vs_centroid_direction"] = float(np.mean(ang))
    ew[a] = {"auroc": res, "displacement_post_baseline": disp}
R["early_warning_ext"] = ew
R["n_reps_early_warning"] = NREP
jdump(R, "breaks.json")
E.to_csv(f"{OUT}/trait_turns.csv", index=False)
print("BREAKS DONE")
