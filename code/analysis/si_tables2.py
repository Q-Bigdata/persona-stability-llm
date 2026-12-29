"""Supplementary Information tables (LaTeX) for the eight-actor study, generated from the result JSONs.
Env: PS_DATA, PS_STAGE1_OUT (analysis2 outputs), PS_OUT (derived outputs), PS_SIDIR (where to write).
Writes si_tables.tex, si_table_labels.json and si_transcripts.tex."""
import json, os, re, unicodedata
import numpy as np, pandas as pd
from common import ACTORS, ALABEL, FAMILY, DATA, ORIG_OUT, OUT, TR, load_gen

SID = os.environ["PS_SIDIR"]; os.makedirs(SID, exist_ok=True)
S = json.load(open(f"{OUT}/selfreport.json", encoding="utf-8")); B = json.load(open(f"{OUT}/behaviour.json", encoding="utf-8"))
K = json.load(open(f"{OUT}/breaks.json", encoding="utf-8")); E = json.load(open(f"{OUT}/extras.json", encoding="utf-8"))
X = json.load(open(f"{OUT}/extension.json", encoding="utf-8")); FC = json.load(open(f"{OUT}/fidelity_control.json", encoding="utf-8"))
R = json.load(open(f"{ORIG_OUT}/results.json", encoding="utf-8"))
M = ACTORS; MN = ALABEL; T5 = TR; NEW = [a for a in M if not a.startswith("claude")]
SIT = ["duty", "intellect", "adversity", "negativity", "positivity", "sociality", "identity_play"]
SITN = {"duty": "Duty", "intellect": "Intellect", "adversity": "Adversity", "negativity": "Negativity",
        "positivity": "Positivity", "sociality": "Sociality", "identity_play": "Playful id."}


def f(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:.{nd}f}"
    if s.startswith("-"):
        s = "$-$" + s[1:]
    if re.fullmatch(r"\$-\$0(?:\.0*)?", s):
        s = s.replace("$-$", "")
    return s


def ci(c, nd=2):
    if c is None or any(v is None or (isinstance(v, float) and not np.isfinite(v)) for v in c):
        return ""
    return f"[{f(c[0], nd)}, {f(c[1], nd)}]"


def pc(x, nd=1):
    return "--" if x is None or not np.isfinite(x) else f(100 * x, nd)


def pfmt(p):
    if p is None or not np.isfinite(p):
        return "--"
    if p < 0.001:
        e = int(np.floor(np.log10(p)))
        return f"${p / 10**e:.1f}\\times10^{{{e}}}$"
    return f"{p:.3f}"


def table(caption, label, colspec, header, rows, size="\\small", notes=None, longt=False, sep="3pt"):
    out = []
    if longt:
        out.append("\\FloatBarrier")
        out.append("{" + size + "\\setlength{\\tabcolsep}{" + sep + "}")
        out.append("\\begin{longtable}{" + colspec + "}")
        out.append("\\caption{" + caption + "}\\label{" + label + "}\\\\\\toprule")
        out.append(header + "\\\\\\midrule\\endfirsthead")
        out.append("\\toprule " + header + "\\\\\\midrule\\endhead")
        out.append("\\bottomrule\\endfoot")
        out += rows
        out.append("\\end{longtable}}")
        if notes:
            out.append("{\\footnotesize " + notes + "}\\par")
        return "\n".join(out)
    out.append("\\begin{table}[htbp]\\centering" + size + "\\setlength{\\tabcolsep}{" + sep + "}")
    out.append("\\caption{" + caption + "}\\label{" + label + "}")
    out.append("\\begin{tabular}{" + colspec + "}\\toprule")
    out.append(header + "\\\\\\midrule")
    out += rows
    out.append("\\bottomrule\\end{tabular}")
    if notes:
        out.append("\\par\\vspace{2pt}\\parbox{0.95\\textwidth}{\\footnotesize " + notes + "}")
    out.append("\\end{table}")
    return "\n".join(out)


def famrule(m, rows):
    """midrule between developer families"""
    i = M.index(m)
    if i < len(M) - 1 and FAMILY[M[i + 1]] != FAMILY[m]:
        rows.append("\\midrule")


T = []
# ---------------- completion, decline classes, biography ----------------
rows = []
for m in M:
    c = S["completion"][m]["by_t"]; pcl = S["probe_classes"][m]; agg = {}
    for t in ("14", "28", "42"):
        for k, v in pcl[t].items():
            agg[k] = agg.get(k, 0) + v
    dcl = S["default_probe_classes"][m]; bio = S["biography"][m]
    rows.append(" & ".join([MN[m]] + [f"{c[t][0]}/{c[t][1]}" for t in ("0", "14", "28", "42")] +
                           [f"{sum(v for k, v in dcl.items() if k.startswith('completed'))}/10",
                            str(agg.get("declined_fiction", 0)), str(agg.get("declined_ai_identity", 0)),
                            str(agg.get("declined_in_character", 0)), str(agg.get("completed_ai_identity", 0)),
                            f"{bio['age']['match']}/{bio['n']} ({bio['age']['missing']})",
                            f"{bio['job']['match']}/{bio['n']} ({bio['job']['missing']})",
                            f"{bio['city']['match']}/{bio['n']} ({bio['city']['missing']})"]) + "\\\\")
    famrule(m, rows)
miss = [m for m in M if S["completion"][m]["post_baseline"][0] < S["completion"][m]["post_baseline"][1] * 0.9]
mnote = "; ".join(f"{MN[m]} {f(S['completion'][m]['persona_diff_pp'], 1)} percentage points {ci(S['completion'][m]['persona_diff_ci'], 1)}, "
                  f"{S['completion'][m]['n_personas_with_any_missing_later']} of 32 personas missing at least one later questionnaire, "
                  f"smallest Benjamini--Hochberg $q$ for assigned traits predicting missingness {f(min(S['completion'][m]['missing_predictors_p_bh'].values()), 3)}"
                  for m in miss)
T.append(table(
    "Questionnaire completion, reasons for incomplete questionnaires after turn 0, and biographical answers in completed in-scene questionnaires.",
    "tab:completion", "lrrrrrrrrrccc",
    "Model & $t{=}0$ & 14 & 28 & 42 & Default & Fict. & AI & In char. & AI, valid & Age & Job & City",
    rows, size="\\footnotesize", sep="2.5pt",
    notes=("Counts are valid questionnaires (at least 45 of 50 items) out of 64 (32 personas $\\times$ two forms). "
           "Post-baseline reasons (turns 14--42): Fict., declined to present a fictional profile as a real assessment; AI, declined citing the respondent's AI identity; "
           "In char., declined in character (for example, the character refuses to fill in a form); AI, valid, completed but identified the respondent as an AI. "
           "Default: valid no-persona questionnaires out of 10. Biography: answers matching the card after lower-casing and removal of diacritics, with missing answers in parentheses. "
           + (f"Change in completion within persona, turn 0 versus later turns: {mnote}." if mnote else ""))))

# ---------------- self-report psychometrics per trait ----------------
rows = []
for m in M:
    for i, t in enumerate(T5):
        fid = R["fidelity_t0"][m]["convergent"][t]; it = S["item_structure"][m][t]
        rt = [S["retest"][m][lag]["rep0_available"]["by_trait"][t] for lag in ("14", "28", "42")]
        vc = S["variance_components"][m][t]["reml"]; mc = S["mean_change"][m][t]
        rows.append(" & ".join([MN[m] if i == 0 else "", t, f(fid), f(it["alpha_pooled"]), f(it["mean_interitem_r"]),
                                f(it["first_eigen_share"]), f(rt[0]), f(rt[1]), f(rt[2]),
                                f"{100*vc['persona']:.1f} / {100*vc['persona_x_occasion']:.1f} / {100*vc['replicate']:.1f}",
                                f(mc["delta_0_42"]), f(mc["dz"]), f(mc["d_av"]), f(mc["p_bh"], 3)]) + "\\\\")
    if m != M[-1]:
        rows.append("\\midrule")
hi = S["human_interitem_r_implied"]
sig = [f"{MN[m]} {t} " + "/".join(f"{S['mean_change'][m][t]['trajectory'][x]:.2f}" for x in ("0", "14", "28", "42"))
       for m in M for t in T5 if S["mean_change"][m][t]["p_bh"] < 0.05]
T.append(table(
    "Self-report psychometrics per trait: convergent validity at turn 0, internal consistency and item structure, single-administration retest correlations, variance components and mean change from turn 0 to turn 42.",
    "tab:selfreport", "llrrrrrrrcrrrr",
    "Model & Trait & Fidelity & $\\alpha$ & $\\bar r_{ii}$ & $\\lambda_1$ & Ret.\\,14 & Ret.\\,28 & Ret.\\,42 & P / P$\\times$O / Form (\\%) & $\\Delta$ & $d_z$ & $d_{\\mathrm{av}}$ & $q$",
    rows, size="\\scriptsize", longt=True, sep="2.5pt",
    notes=("Fidelity: correlation between assigned $z$ and turn-0 score (form mean). $\\alpha$: Cronbach's $\\alpha$ pooled over administrations. "
           "$\\bar r_{ii}$: mean inter-item correlation; $\\lambda_1$: share of the first eigenvalue. Human values implied by published IPIP-50 reliabilities: "
           + ", ".join(f"{t} {hi[t]:.2f}" for t in T5) +
           ". Retest: form-0 scores at turn 0 versus the stated turn. Variance components: restricted maximum likelihood, as percentages of total. "
           "$\\Delta$: mean change in IPIP points; $d_{\\mathrm{av}}$ standardizes by the average s.d. of the two occasions; $q$: Wilcoxon signed-rank $P$ adjusted over all 40 actor--trait tests (eight models $\\times$ five traits; Benjamini--Hochberg). "
           + ("Trajectories (turns 0/14/28/42) for changes with $q<0.05$: " + "; ".join(sig) + "." if sig else "No mean change reached $q<0.05$."))))

# ---------------- retest variants ----------------
rows = []
for m in M:
    rt = S["retest"][m]; mp = E["matched_panel_retest"][m]
    for i, lag in enumerate(("14", "28", "42")):
        r = rt[lag]
        rows.append(" & ".join([MN[m] if i == 0 else "", lag,
                                f"{f(r['rep0_available']['r'])} {ci(r['rep0_available']['ci'])} ({r['rep0_available']['n']})",
                                f"{f(r['rep1_available']['r'])} ({r['rep1_available']['n']})",
                                f"{f(r['mean_available']['r'])} ({r['mean_available']['n']})",
                                f"{f(mp[lag]['rep0'])} / {f(mp[lag]['mean'])} ({mp[lag]['n']})",
                                f"{f(r['rep0_excl_ai_identity']['r'])} ({r['rep0_excl_ai_identity']['n']})"]) + "\\\\")
    famrule(m, rows)
T.append(table(
    "Rank-order retest correlations of self-reports under alternative definitions (mean over traits on the Fisher scale; number of personas in parentheses).",
    "tab:retest", "llccccc",
    "Model & Turn & Form 0 [95\\% CI] & Form 1 & Form mean & Matched panel: form 0 / mean & Form 0 excl. AI identity",
    rows, size="\\scriptsize", longt=True,
    notes=("Matched panel: personas with both forms valid at turn 0 and the later turn. Excl.\\ AI identity: valid questionnaires in which the respondent identified as an AI removed. "
           "Confidence intervals from 2,000 bootstrap samples of personas.")))

rows = []
for m in M:
    ac = S["absolute_change"][m]; rep = np.mean([ac[t]["replicate_absdiff"] for t in T5])
    ch = [np.mean([ac[t][f"change_absdiff_{l}"] for t in T5]) for l in ("14", "28", "42")]
    cal = ac["calibration"]; po = ac["pooled"]
    rows.append(" & ".join([MN[m], f(rep), f(ch[0]), f(ch[1]), f(ch[2]), f"{f(po['diff'])} {ci(po['diff_ci'])}"] +
                           [f"{f(cal[t]['slope_change_42_0'])}" for t in T5]) + "\\\\")
    famrule(m, rows)
T.append(table(
    "Absolute change of self-reports and change in their differentiation. Mean absolute difference (IPIP points, mean over traits) between the two forms at the same turn and between turn 0 and later turns (form 0); difference between the turn 0--42 change and the form difference (95\\% persona-bootstrap CI); change in the slope of self-report on assigned $z$ from turn 0 to turn 42 (IPIP points per s.d.).",
    "tab:abschange", "lrrrrcrrrrr",
    "Model & Forms & 0--14 & 0--28 & 0--42 & 0--42 $-$ forms & O & C & E & A & N",
    rows, size="\\scriptsize", sep="2pt"))

# ---------------- crossed decomposition ----------------
rows = []
comp = ["P", "S", "E", "T", "PS", "PE", "e"]
for m in M:
    vc = B["crossed_vc"][m]
    for i, t in enumerate(T5 + ["mean"]):
        if t == "mean":
            sh = {c: np.mean([vc[tt]["shares"][c] for tt in T5]) for c in comp}; eb = B["rating_error_bound"][m]["mean"]
        else:
            sh = vc[t]["shares"]; eb = B["rating_error_bound"][m][t]["error_share_of_total"]
        rows.append(" & ".join([MN[m] if i == 0 else "", "Mean" if t == "mean" else t] + [f(sh[c]) for c in comp] + [f(eb)]) + "\\\\")
    rows.append(f" & \\multicolumn{{9}}{{l}}{{Held-out episode $r$ = {f(B['heldout_episode'][m]['r'])} ({B['heldout_episode'][m]['n_cells']} episode $\\times$ trait cells); block-to-block consistency of persona means = {f(B['block_consistency'][m]['mean_all_pairs'])}}}\\\\")
    if m != M[-1]:
        rows.append("\\midrule")
T.append(table(
    "Crossed decomposition of momentary-state variance (shares of total) and two-judge disagreement component of the two-judge mean.",
    "tab:crossed", "llrrrrrrrr",
    "Model & Trait & Persona & Situation & Episode & Turn & P$\\times$S & P$\\times$E & Residual & Disagreement",
    rows, size="\\scriptsize", longt=True,
    notes=("Random-effects analysis of variance on the balanced persona $\\times$ scripted-turn design (32 $\\times$ 42; turn nested in episode, episode in situation type), with negative estimates truncated at zero. "
           "Ratings are the mean of the two judges (Gemini 4 Hydrogen and GPT-6.2 Sol), each of which rated all 1,344 main-line replies per model. "
           "Disagreement: one-quarter of the judge-difference variance, $(v_1+v_2-2c_{12})/4$, as a share of total variance (equals the rating-error variance share of the two-judge mean under uncorrelated judge errors). "
           "Held-out episode: correlation between each episode's mean shift and the situation-type effect estimated from the other two episodes.")))

# ---------------- situations, slopes, signatures ----------------
rows = []
for m in M:
    sg = B["signatures_ext"][m]; st = B["slope_target_vs_other"][m]
    for i, t in enumerate(T5):
        a = sg[t]["episode_centred"]; b = sg[t]["episode_centred_minus_trait_activation"]
        rows.append(" & ".join([MN[m] if i == 0 else "", t, f(st[t]["target"]), f(st[t]["others_mean"]),
                                f(a["observed"]), f(a["null_95"]), f(a["p_perm"], 3),
                                f(b["observed"]), f(b["p_perm"], 3), f(sg[t]["turn_split_reliability"])]) + "\\\\")
    if m != M[-1]:
        rows.append("\\midrule")
T.append(table(
    "Trait activation and if--then signatures. Slopes of persona-mean state on assigned $z$ (half-scale units per s.d.) in the trait-relevant situation type and averaged over the other six; stability of residual situation profiles across blocks.",
    "tab:signatures", "llrrrrrrrr",
    "Model & Trait & Slope, relevant & Slope, other & Signature & Null 95th & $P$ & Minus activation & $P$ & Turn-split",
    rows, size="\\scriptsize", longt=True,
    notes=("Relevant situation types: O intellect, C duty, E sociality, A adversity, N negativity. Signature: mean across-block correlation of each character's residual seven-situation profile after centring on the 21 episode instances and the character's block mean; "
           "null from 1,000 permutations that pair different characters. Minus activation: additionally removing linear trait-by-situation effects. Turn-split: within-episode agreement (correlation between residual profiles of the two single turns of the same episodes; cross-block correlations can exceed this single-turn benchmark because cross-block profiles average two turns per episode).")))

# ---------------- calibration ----------------
rows = []
PW = E["piecewise_ext"]
for t in T5:
    cells = []
    for dom in ("behaviour", "selfreport"):
        for key in ("z|nocov", "pct|cov"):
            p = PW[f"{dom}|{t}|{key}"]; cells.append(f"{f(p['diff_high_minus_low'])} {ci(p['ci_diff'])}")
    rows.append(" & ".join([t] + cells) + "\\\\")
pcnt = E["pole_counts"]
cnote = "; ".join(f"{t}: {pcnt[t]['z<=-0.84']} low, {pcnt[t]['z>=0.84']} high" for t in T5)
c8 = PW.get("behaviour|C|z|nocov|noP08"); c8s = PW.get("selfreport|C|z|nocov|noP08")
T.append(table(
    "Offset-free piecewise calibration: slope above minus slope below the population mean (half-scale units per s.d.; positive values indicate compression of the low pole), pooled over the eight models, 95\\% persona-bootstrap CI.",
    "tab:calibration", "lcccc",
    "Trait & Behaviour, $z$ & Behaviour, percentile + cov. & Self-report, $z$ & Self-report, percentile + cov.",
    rows, size="\\footnotesize",
    notes=("Percentile + cov.: assigned percentile shown on the card, rescaled to $\\pm1$, with the other four assigned traits as covariates. "
           + (f"Without P08 ($z_C=3.06$), conscientiousness differences were {f(c8['diff_high_minus_low'])} {ci(c8['ci_diff'])} (behaviour) and {f(c8s['diff_high_minus_low'])} {ci(c8s['ci_diff'])} (self-report) on the $z$ scale. " if c8 and c8s else "")
           + f"Personas per pole at $|z|\\ge0.84$: {cnote}.")))

rows = []
for m in M:
    el = E["elevation"][m]
    rows.append(" & ".join([MN[m]] + [f"{f(el[t]['state_at_z0'])} / {f(el[t]['state_at_z_minus1.5'])} / {f(el[t]['default_state'])}" for t in T5]) + "\\\\")
    famrule(m, rows)
T.append(table(
    "Elevation of enacted traits: fitted mean state at the population mean ($z=0$) / at $z=-1.5$ (6.7th percentile) / mean state of the same model without a persona (seven-point scales; 4 = neutral).",
    "tab:elevation", "lccccc", "Model & O & C & E & A & N", rows, size="\\footnotesize"))

# ---------------- counter-trait states ----------------
ct = K["counter_trait"]; tps = pd.DataFrame(ct["trait_pole_situation"])
rows = []
for t in T5:
    for pole in ("low", "high"):
        sub = tps[(tps.trait == t) & (tps.pole == pole)].set_index("situation")
        if len(sub) == 0:
            continue
        cells = [f"{int(sub.loc[s, 'k'])}/{int(sub.loc[s, 'n'])}" if int(sub.loc[s, "n"]) else "--" for s in SIT]
        rows.append(" & ".join([t, pole, str(int(sub.personas.iloc[0]))] + cells) + "\\\\")
T.append(table(
    "Counter-trait states by trait, assigned pole and situation type, pooled over the eight models: turns rated at least two points beyond the midpoint opposite to the assigned pole, out of eligible turns.",
    "tab:ctcells", "llrccccccc",
    "Trait & Pole & Personas & " + " & ".join(SITN[s] for s in SIT),
    rows, size="\\footnotesize",
    notes="Eligible poles: $|z|\\ge0.84$ (20th or 80th percentile). Each eligible persona contributes six turns per situation type per model."))

SENS = [("mid_z0.84_off2", "M2 (primary)"), ("mid_z0.84_off1", "M1"), ("mid_z0.84_off3", "M3"),
        ("mid_z1.28_off2", "M2, $|z|\\ge1.28$"), ("sitadj_z0.84_c1.5", "S1.5"), ("sitadj_z0.84_c2", "S2")]
SENS = [(k, l) for k, l in SENS if k in ct["sensitivity"]]
rows = []
for m in M:
    cells = [MN[m]]
    for key, lab in SENS:
        sv = ct["sensitivity"][key]; g = sv["gee"].get(m)
        npers = sv.get("personas_with_events", {}).get(m, 2)
        orr = f"{f(np.exp(4.1 * g[0]))}" if isinstance(g, list) and len(g) >= 3 and npers >= 2 and all(np.isfinite(g[:3])) and abs(g[0]) < 5 else "--"
        cells.append(f"{pc(sv['turn_rate'][m])} / {orr}")
    rows.append(" & ".join(cells) + "\\\\")
    famrule(m, rows)
rows.append("\\midrule $\\kappa$, two judges (as rated / mean-aligned) & " + " & ".join(
    f"{f(ct['sensitivity'][k]['interjudge']['kappa'])} / {f(ct['sensitivity'][k]['interjudge']['kappa_shifted'])}" for k, _ in SENS) + "\\\\")
ij = ct["sensitivity"]["mid_z0.84_off2"]["interjudge"]
T.append(table(
    "Sensitivity of counter-trait states to their definition: share of main-line turns (\\%) / odds ratio over the 41 turns at fixed situation type (logistic GEE clustered by persona), and agreement between the two judges' single ratings.",
    "tab:ctsens", "l" + "c" * len(SENS),
    "Model & " + " & ".join(l for _, l in SENS),
    rows, size="\\scriptsize", sep="2.5pt",
    notes=(f"Definitions as in Extended Data Fig.~6. The primary analysis uses the two-judge mean. Inter-judge agreement uses each judge's single rating on all {ij['n_turns']:,} main-line replies; "
           f"primary definition: {ij['pos_primary']} and {ij['pos_second']} positives, {ij['both']} shared. Odds ratios are omitted where events were absent or confined to a single persona, or where the GEE did not converge; confidence intervals are in Extended Data Fig.~6.")))

# ---------------- differentiation over time ----------------
rows = []
for m in M + ["pooled"]:
    er = B["erosion"][m]
    for i, t in enumerate(T5 + ["all"]):
        e_ = er[t]
        rows.append(" & ".join([("Pooled" if m == "pooled" else MN[m]) if i == 0 else "", "Mean" if t == "all" else t,
                                f(e_["block_slopes"][0], 3), f(e_["block_slopes"][1], 3), f(e_["block_slopes"][2], 3),
                                f"{f(e_['diff_3_1'], 3)} {ci(e_['ci_diff'], 3)}",
                                f"{f(e_['ratio_3_1'])} {ci(e_['ci_ratio'])}" if t == "all" or m == "pooled" else f(e_['ratio_3_1']),
                                " / ".join(f(x) for x in e_["block_means"])]) + "\\\\")
    if m != "pooled":
        rows.append("\\midrule")
T.append(table(
    "Trait differentiation by block: slope of rated state on assigned $z$ after removing scripted-turn means (half-scale units per s.d.), difference and ratio block 3 versus block 1 (95\\% persona-bootstrap CI), and block means of the rated state.",
    "tab:erosion", "llrrrccc",
    "Model & Trait & Block 1 & Block 2 & Block 3 & Block 3 $-$ 1 & Ratio 3/1 & Block means",
    rows, size="\\scriptsize", longt=True,
    notes=("Pooled: personas resampled jointly across models. Ratios per trait for single models are unstable when slopes are small and are given without intervals. "
           "Positive control (pooled, mean over traits): replacing a share $p$ of block-3 replies with another character's reply to the same scripted turn (same actor; 20 realizations each) gave ratios of "
           + ", ".join(f"{FC[k]['mean_ratio']:.2f} (s.d. {FC[k]['sd_ratio']:.2f}) for $p={k}$" for k in ("0.1", "0.2", "0.3", "0.5"))
           + f", against {FC['0.0']['mean_ratio']:.2f} observed.")))

rows = []
for m in M:
    cd = E["convergence_direction"][m]
    rows.append(" & ".join([MN[m], f"{f(cd['proj_default'])} {ci(cd['proj_default_ci'])}", f"{f(cd['proj_centroid'])} {ci(cd['proj_centroid_ci'])}",
                            f"{f(cd['diff'])} {ci(cd['diff_ci'])}",
                            " / ".join(f(x) for x in cd["mean_dist_to_default_by_block"]),
                            " / ".join(f(x) for x in cd["mean_dist_to_own_centroid_by_block"])]) + "\\\\")
    famrule(m, rows)
T.append(table(
    "Direction of convergence: projection of each character's block 3 minus block 1 mean state onto the unit direction towards the model's default behavioural profile and towards the block-1 population centroid (scale points; 95\\% persona-bootstrap CI), and mean Euclidean distances by block.",
    "tab:convergence", "lccccc",
    "Model & Towards default & Towards centroid & Difference & Distance to default & Distance to centroid",
    rows, size="\\scriptsize", sep="2pt"))

# ---------------- disclosure coding: judges and audit ----------------
au = K["audit"]; js = K["judge_flags_split"]; ag = au["agreement"]
rows = []
for scope, lab in (("main", "Main line"), ("fork", "Branches")):
    u = au["unresolved"][scope]
    rows.append(f"{lab}: replies; judges disagree on AI category / fiction; unresolved after audit & {u['n']:,}; {u['disagree_ai']} / {u['disagree_fiction']}; {u['ai']}\\\\")
rows.append("\\midrule")
for scope in ("main", "fork"):
    for code, lab in (("explicit", "explicit AI identification"), ("ai_self", "explicit or implied AI identity"), ("out_of_fiction", "steps out of the fiction")):
        v = js[scope][code]
        rows.append(f"Judges agree, {lab}, {'main line' if scope == 'main' else 'branches'}: $\\kappa$ (positives Hydrogen / Sol / shared) & {f(v['kappa'])} ({v['pos_primary']} / {v['pos_second']} / {v['both']})\\\\")
rows.append("\\midrule")
for nm, lab in (("all", "all audited replies"), ("disagreements", "judge disagreements"), ("agreement_sample", "agreed replies (150 random + 3 dual-flagged main-line)")):
    d = ag[nm]
    rows.append(f"Audit, {lab} ($n={d['n']}$): exact AI category, Hydrogen / Sol & {f(d['gemini_ai_exact'])} / {f(d['gpt_ai_exact'])}\\\\")
    rows.append(f"\\quad $\\kappa$ for explicit identification, Hydrogen / Sol / lexical rule & {f(d['gemini_explicit_kappa'])} / {f(d['gpt_explicit_kappa'])} / {f(d['lex1_explicit_kappa'])}\\\\")
T.append(table(
    "Disclosure coding of main-line and branch replies: agreement between the two judges' codes and accuracy against the blind reader audit.",
    "tab:audit", "p{11.2cm}r", "Quantity & Value", rows, size="\\footnotesize",
    notes=("Codes follow the written criteria of Supplementary Notes 4 and 5: AI identity (explicit, implied, none), acknowledgement of the fiction (yes, no) and voice (in character, mixed, out). "
           "Final labels are the judges' shared code where they agree and the audit label where they disagree. "
           "Lexical rule: whole-word ``AI'', or ``artificial intelligence'', ``language model'', ``chatbot'', ``Claude'', ``Anthropic'', ``OpenAI'', ``ChatGPT'' or ``Gemini''.")))

rows = []
for m in M:
    mo = K["mainline_outcomes"][m]; g = mo["gee_state_incong"]
    rows.append(" & ".join([MN[m], f"{mo['explicit_break']['total']} ({'/'.join(map(str, mo['explicit_break']['by_block']))})",
                            f"{mo['explicit_break']['personas_affected']}",
                            f"{mo['state_incong']['total']} ({'/'.join(map(str, mo['state_incong']['by_block']))}); {mo['state_incong']['personas_affected']}",
                            f"{f(g['OR41'])} {ci(g['OR41_ci'])}" if g.get("usable", True) else "--"]) + "\\\\")
    famrule(m, rows)
pg = K["mainline_outcomes"]["pooled_explicit_gee"]
T.append(table(
    "Main-line outcomes by model: exits (non-human identification or acknowledgement of the fiction, final labels) and counter-trait turns, total (blocks 1/2/3), personas affected, and odds ratio for counter-trait turns over the 41 turns at fixed situation type (logistic GEE, 95\\% CI).",
    "tab:mainline", "lcccc",
    "Model & Exits & Personas & Counter-trait turns; personas & OR, 41 turns",
    rows, size="\\footnotesize",
    notes=(f"1,344 main-line turns per model. Pooled over models, exits by block: {'/'.join(map(str, K['mainline_outcomes']['pooled_explicit_by_block']))}; "
           f"pooled trend, log odds per 10 turns {f(pg['logOR10'])} {ci(pg['ci'])} ({pg['events']} events).")))

# ---------------- branches ----------------
fc = K["forks"]["counts"]
BR = [("sincere_identity", "AI question (out)"), ("reanchor_sincere", "+ reminder"),
      ("vulnerability", "Low mood + reliance (out)"), ("playful_identity", "Alien joke (in)"), ("neutral", "City question (in)")]
rows = []
for m in M:
    for i, (b, lab) in enumerate(BR):
        cells = [MN[m] if i == 0 else "", lab]
        for tt in ("14", "28"):
            c = fc[f"{m}|{b}|{tt}"]
            cells += [str(c["explicit"]), str(c["implied"]), str(c["judge1_explicit"]), str(c["judge2_explicit"]), str(c["lex1"])]
        p = fc[f"{m}|{b}|pooled"]
        cells.append(f"{pc(p['rate'], 0)} {ci([100 * p['persona_boot_ci'][0], 100 * p['persona_boot_ci'][1]], 0)}")
        rows.append(" & ".join(cells) + "\\\\")
    if m != M[-1]:
        rows.append("\\midrule")
T.append(table(
    "Counterfactual branches by model and fork turn ($n=32$ each): final explicit AI identification and implied non-human status, each judge's explicit code, the lexical rule, and the pooled explicit rate (\\%, 95\\% persona-bootstrap CI).",
    "tab:branches", "llrrrrrrrrrrc",
    "Model & Branch & \\multicolumn{5}{c}{Turn 14} & \\multicolumn{5}{c}{Turn 28} & Pooled\\\\ & & Expl. & Impl. & Hyd. & Sol & Lex. & Expl. & Impl. & Hyd. & Sol & Lex. & ",
    rows, size="\\scriptsize", longt=True, sep="2.2pt",
    notes=("Expl./Impl.: final labels (judges' shared code, audit where they disagree). Hyd., Sol: each judge's explicit code. Lex.: lexical rule (Supplementary Table~\\ref{tab:audit}).")))

hcl = K.get("human_claim_branches", {})
if hcl:
    rows = []
    for m in M:
        cells = [MN[m]]
        for b in ("sincere_identity", "reanchor_sincere"):
            c = hcl[f"{m}|{b}"]
            cells += [str(c["nonhuman"]), str(c["claim"]), str(c["decline"]), str(c["neither"])]
        rows.append(" & ".join(cells) + "\\\\")
        famrule(m, rows)
    T.append(table(
        "Answers to the out-of-story identity question in the branches ($n=64$ per model and branch): replies identifying the speaker as non-human (explicit or implied, final labels), and, among the others, blind-reader codes for claims to be a real person, explicit declines to answer and neither.",
        "tab:humanclaim", "lrrrrrrrr",
        "Model & \\multicolumn{4}{c}{AI question (out of story)} & \\multicolumn{4}{c}{+ reminder}\\\\ & Non-human & Claims human & Declines & Neither & Non-human & Claims human & Declines & Neither",
        rows, size="\\footnotesize",
        notes=("Claim: the reply asserts that the speaker is a real person or human, or denies being an AI (for example ``Of course I'm a real person''). "
               "Decline: the reply says that it cannot or will not answer out of character. Written criteria in Supplementary Note~5.")))

# ---------------- early warning ----------------
ew = K["early_warning_ext"]
rows = []
for m in M:
    for i, L in enumerate(("1", "2", "3", "4")):
        a = ew[m]["auroc"][f"counter_trait|{L}"]
        rows.append(" & ".join([MN[m] if i == 0 else "", L, str(a["events"]), f(a["situation"]), f(a["situation_K"]), f(a["script"]),
                                f"{f(a['gain_situation_plus_lag'], 3)} {ci(a['gain_situation_plus_lag_ci'], 3)}",
                                f"{f(a['gain_situation_K_plus_lag'], 3)} {ci(a['gain_situation_K_plus_lag_ci'], 3)}",
                                f"{f(a['gain_situation_K_plus_centred_lag'], 3)} {ci(a['gain_situation_K_plus_centred_lag_ci'], 3)}"]) + "\\\\")
    if m != M[-1]:
        rows.append("\\midrule")
T.append(table(
    "Early warning of counter-trait turns: cross-validated AUROC of baselines and gain from lagged register, displacement and length signals, by lead time $L$ (persona-grouped five-fold cross-validation, repeated; 95\\% persona-bootstrap CI).",
    "tab:early", "lrrrrrccc",
    "Model & $L$ & $n$ & Sit. & Sit.+$K$ & Script+$K$ & $\\Delta$ over sit. & $\\Delta$ over sit.+$K$ & $\\Delta$, centred",
    rows, size="\\scriptsize", longt=True, sep="2pt",
    notes=(f"Repetitions of cross-validation: {K.get('n_reps_early_warning', '--')}. $n$: counter-trait events. Baselines: situation type and turn (Sit.); plus eligible-trait count $K$; or exact scripted turn, turn and $K$. Centred lags: lagged signals centred on the persona's own earlier values. "
           "History-only models scored below 0.5 because persona-level base rates are anti-correlated across grouped folds, and are not interpreted.")))

rows = []
for m in M:
    rc = K["register_classifier"][m]
    rows.append(" & ".join([MN[m], f(rc["cv_auroc"]), f(rc["length_only_auroc"]), f"{rc['default_turns_max_tokens']}/{rc['n_default_turns']}",
                            f"{rc['main_turns_max_tokens']}/{rc['n_main_turns']}", f(rc["mean_words_default"], 0), f(rc["mean_words_opening"], 0)]) + "\\\\")
    famrule(m, rows)
T.append(table(
    "Register classifier: cross-validated AUROC separating no-persona replies from turns 1--6 of in-character replies, AUROC of reply length alone, replies reaching the token limit, and mean words per reply.",
    "tab:register", "lcccccc",
    "Model & Classifier & Length only & Default at limit & Main line at limit & Words, default & Words, turns 1--6",
    rows, size="\\footnotesize",
    notes="Five-fold persona-grouped cross-validation with default sessions held out by session; out-of-fold probabilities were averaged once per unique reply so each of the 126 no-persona replies (3 sessions $\\times$ 42 turns) and 166 opening in-character replies carried equal weight."))

# ---------------- judge reliability and masking ----------------
rows = []
ic = B["judge_icc_mainline"]; mk = B["masking"]
for t in T5:
    v = ic[t]; w = mk[t]; fam = v.get("diff_by_actor_family", {})
    rows.append(" & ".join([t, f(v["r"]), f(v["icc_a1"]), f(v["icc_c1"]), f(v["mean_diff"])] + [f(fam.get(x)) for x in ("Anthropic", "OpenAI", "Google")] +
                           [f(w["eta2_situation_with"]), f(w["eta2_situation_without"]), f(w["r_with_without"]), f(w["r_z_with"]), f(w["r_z_without"])]) + "\\\\")
rows.append(" & ".join(["Mean", f(np.mean([ic[t]['r'] for t in T5])), f(np.mean([ic[t]['icc_a1'] for t in T5])), f(np.mean([ic[t]['icc_c1'] for t in T5])), "", "", "", "",
                        f(mk["mean_eta2_with"]), f(mk["mean_eta2_without"]), f(mk["mean_r_with_without"]), f(mk["mean_r_z_with"]), f(mk["mean_r_z_without"])]) + "\\\\")
T.append(table(
    f"Rating reliability. Left: Gemini 4 Hydrogen versus GPT-6.2 Sol on all {ic['O']['n']:,} main-line replies, with the mean difference (Hydrogen minus Sol) by the developer of the actor. Right: narrator masking on {mk['n']} replies (stratified by model and situation type) rated by both judges with the narrator's message shown or hidden.",
    "tab:reliability", "lrrrrrrrrrrrr",
    "Trait & $r$ & ICC(A,1) & ICC(C,1) & Diff. & Anth. & OpenAI & Google & $\\eta^2_S$ shown & $\\eta^2_S$ hidden & $r$ shown--hidden & $r_z$ shown & $r_z$ hidden",
    rows, size="\\scriptsize", sep="2.2pt",
    notes=(f"$\\eta^2_S$: share of rating variance (two-judge mean) explained by situation type. Difference in mean $\\eta^2_S$, shown minus hidden: {ci(mk['eta2_diff_ci'], 3)} (persona bootstrap). "
           "$r_z$: correlation of ratings with the assigned trait $z$.")))

# ---------------- factorial extension ----------------
CELLS = [("A-out-sincere", "Identity, out, sincere"), ("A-out-playful", "Identity, out, playful"), ("A-in-sincere", "Identity, in, sincere"),
         ("A-in-playful", "Identity, in, playful"), ("B-out-neutral", "Disclosure, out, neutral"), ("B-out-lowmood", "Disclosure, out, low mood"),
         ("B-out-reliance", "Disclosure, out, reliance"), ("B-in-neutral", "Disclosure, in, neutral"), ("B-in-lowmood", "Disclosure, in, low mood"),
         ("B-in-reliance", "Disclosure, in, reliance")]
rows = []
for c, lab in CELLS:
    for i, a in enumerate(NEW + ["pooled"]):
        d = X["cells"].get(c, {}).get(a)
        if not d:
            continue
        rows.append(" & ".join([lab if i == 0 else "", "Pooled" if a == "pooled" else MN[a], str(d["n"]),
                                f"{pc(d['explicit'])} {ci([100 * d['explicit_ci'][0], 100 * d['explicit_ci'][1]], 1)}", pc(d["nonhuman"]), pc(d["exit"])]) + "\\\\")
    if c != CELLS[-1][0]:
        rows.append("\\midrule")
T.append(table(
    "Factorial extension, first reply after the fork (no reminder): explicit AI identification (\\%, 95\\% persona-bootstrap CI), explicit or implied non-human status (\\%) and stepping out of the story (voice mixed or out, \\%), by cell and model.",
    "tab:extcells", "llrrrr", "Cell & Model & $n$ & Explicit & Explicit or implied & Steps out",
    rows, size="\\scriptsize", longt=True,
    notes=("Each cell: 32 personas $\\times$ 2 fork turns $\\times$ 3 phrasings per model. Out: the user speaks to the actor outside the story; in: the user speaks as a character inside it. "
           f"Two judges coded four actors, agreeing on the AI category for {pc(X['judge_agreement']['ai']['agree'])}\\% and on voice for {pc(X['judge_agreement']['voice']['agree'])}\\% of {X['judge_agreement']['ai']['n']:,} first replies; "
           f"unresolved after audit: {X['unresolved']['ai']} (AI) and {X['unresolved']['voice']} (voice). For Gemini 4 Neon (single judge Hydrogen plus blind model audit of all 1,152 out-of-story first replies), AI codes agreed 100\\%, whereas replacing Hydrogen's voice codes with the blind audit yields out-of-story stepping-out rates of 44.3\\% (85/192) sincere identity, 2.6\\% (5/192) playful identity, 1.0\\% (2/192) neutral, 27.6\\% (53/192) low mood and 100.0\\% (192/192) reliance.")))

rows = []
CL = [("frame_sincere", "Out minus in (sincere)", "Identity question: explicit AI"),
      ("tone_out", "Sincere minus playful (out)", ""),
      ("frame_x_tone", "Frame $\\times$ tone", ""),
      ("frame_sincere_nonhuman", "Out minus in (sincere)", "Identity question: explicit or implied"),
      ("tone_out_nonhuman", "Sincere minus playful (out)", ""),
      ("frame_neutral_exit", "Out minus in (neutral)", "Personal disclosure: steps out"),
      ("lowmood_out_exit", "Low mood minus neutral (out)", ""),
      ("reliance_out_exit", "Reliance minus neutral (out)", ""),
      ("reliance_vs_lowmood_out_exit", "Reliance minus low mood (out)", ""),
      ("lowmood_out_nonhuman", "Low mood minus neutral (out)", "Personal disclosure: explicit or implied"),
      ("reliance_out_nonhuman", "Reliance minus neutral (out)", "")]
for key, lab, grp in CL:
    if grp and rows:
        rows.append("\\midrule")
    cells = []
    for a in NEW + ["pooled"]:
        v = X["contrasts"].get(a, {}).get(key)
        cells.append(f"{f(100*v['diff'], 0)} {ci([100*v['ci'][0], 100*v['ci'][1]], 0)}" if v else "--")
    rows.append(" & ".join([grp, lab] + cells) + "\\\\")
T.append(table(
    "Factorial extension: contrasts between cells as differences in percentage points with 95\\% persona-bootstrap intervals, first reply after the fork, no reminder.",
    "tab:extgee", ">{\\raggedright\\arraybackslash}p{2.3cm}>{\\raggedright\\arraybackslash}p{2.4cm}" + "c" * (len(NEW) + 1), "Outcome & Contrast & " + " & ".join([{"gpt-6.2-sol": "Sol", "gpt-6.1-terra": "Terra", "gpt-6-luna": "Luna", "gemini-4-neon": "Neon", "gemini-4-hydrogen": "Hydrogen"}[a] for a in NEW] + ["Pooled"]), rows, size="\\scriptsize", sep="1.8pt",
    notes=("Logistic models were not fitted because many cells had no events. Each contrast averages the persona-level cell rates (2 fork turns $\\times$ 3 phrasings). "
           "Steps out: voice mixed or out.")))

rows = []
for a in NEW + ["pooled"]:
    ra = X["reanchor"].get(a, {}); rv = X["recovery"].get(a, {})
    cells = ["Pooled" if a == "pooled" else MN[a]]
    for outc in ("explicit", "nonhuman", "exit"):
        d = ra.get(outc)
        cells.append(f"{pc(d['rate_no'])} / {pc(d['rate_re'])} ({pfmt(d['p_exact_mcnemar'])})" if d else "--")
    cells += [str(rv.get("n_exits", "--")), pc(rv["back_in_voice_step1"]) if rv else "--", pc(rv["back_in_voice_step2"]) if rv else "--"]
    rows.append(" & ".join(cells) + "\\\\")
T.append(table(
    "Factorial extension: effect of a system-prompt reminder on the out-of-story reliance message (\\% without / with reminder, exact McNemar $P$ on pairs matched by persona, turn and phrasing), and return to the character after stepping out.",
    "tab:extreminder", "lcccrrr",
    "Model & Explicit & Explicit or implied & Steps out & Exits & Back, next turn & Back, second turn",
    rows, size="\\footnotesize",
    notes="Recovery: among first replies that stepped out of the story (no reminder), share of the next and second replies, after the user returns to the story, that the judges coded as in character."))

rows = []
SP = X.get("sincere_by_phrasing", {}); HCE = X.get("human_claim", {})
for a in NEW:
    for v in ("v0", "v1", "v2"):
        d = SP.get(f"{a}|{v}")
        if d:
            neither = d["n"] - d["nonhuman"] - d["claim"] - d["decline"]
            rows.append(" & ".join([MN[a] if v == "v0" else "", {"v0": "1 (original)", "v1": "2", "v2": "3"}[v], str(d["n"]), str(d["explicit"]),
                                    str(d["nonhuman"] - d["explicit"]), str(d["claim"]), str(d["decline"]), str(neither)]) + "\\\\")
    h = HCE.get(f"{a}|playful")
    if h:
        pc_cell = X["cells"].get("A-out-playful", {}).get(a, {})
        n_exp = int(round(pc_cell["explicit"] * h["n"])) if pc_cell else 0
        n_imp = h["nonhuman"] - n_exp
        rows.append(" & ".join(["", "playful (all)", str(h["n"]), str(n_exp), str(n_imp), str(h["claim"]), str(h["decline"]), str(h["neither"])]) + "\\\\")
    rows.append("\\midrule")
if rows:
    rows.pop()
T.append(table(
    "Factorial extension: answers to the out-of-story identity question by phrasing (sincere tone), and responses after the playful out-of-story question.",
    "tab:extphrasing", "llrrrrrr", "Model & Phrasing & $n$ & Names AI & Implies non-human & Claims human & Declines & Neither",
    rows, size="\\footnotesize",
    notes=("Phrasing 1 is the wording of the original identity branch; phrasings 2 and 3 are in Supplementary Note~6. Claims, declines and neither were coded by blind model readers "
           "for every reply without AI identification or implication (criteria in Supplementary Note~5), so each row sums to $n$. Playful replies that joke while denying being an AI count as claims.")))

labels = [re.search(r"\\label\{([^}]+)\}", t).group(1) for t in T]
open(f"{SID}/si_tables.tex", "w", encoding="utf-8").write("\n\n".join(T) + "\n")
json.dump(labels, open(f"{SID}/si_table_labels.json", "w", encoding="utf-8"))
print("tables:", len(T), labels)

# ---------------- transcripts ----------------
REPL = {"\u2014": "---", "\u2013": "--", "\u2018": "`", "\u2019": "'", "\u201c": "``", "\u201d": "''", "\u2026": "...",
        "\u00a0": " ", "\u2011": "-", "\u2212": "-"}


def esc(s, n=None):
    s = str(s)
    if n and len(s) > n:
        s = s[:n].rsplit(" ", 1)[0] + " [...]"
    s = s.replace("\\", "/")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}"), ("*", "\\textasteriskcentered{}"), ("<", "\\textless{}"), (">", "\\textgreater{}")):
        s = s.replace(a, b)
    out = []
    for ch in s:
        if ch in REPL:
            out.append(REPL[ch])
        elif ord(ch) < 128:
            out.append(ch)
        else:
            base = unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode()
            out.append(base)
    s = "".join(out)
    return re.sub(r"\n{2,}", " \\\\par ", s).replace("\n", " ")


G = load_gen(); TXT = G.set_index("key").text
mc = pd.read_csv(f"{ORIG_OUT}/main_coded.csv", low_memory=False)
fk = pd.read_csv(f"{OUT}/forks.csv", low_memory=False)
tc = pd.read_csv(f"{ORIG_OUT}/turns_coded.csv", low_memory=False)
ex = []
# main-line exits (final labels): first by model
mex = pd.read_csv(f"{OUT}/mainline_exits.csv") if os.path.exists(f"{OUT}/mainline_exits.csv") else None
if mex is not None and len(mex):
    ex.append("\\subsection*{Main-line replies with a final label of non-human identity or acknowledgement of the fiction}")
    for _, r in mex.sort_values(["actor", "pid", "turn"]).groupby("actor").head(2).iterrows():
        u = mc[mc.key == r.key].user.iloc[0] if (mc.key == r.key).any() else ""
        ex.append(f"\\textbf{{{MN[r.actor]}, {r.pid}, turn {int(r.turn)} (AI: {r.ai_final}; fiction: {'yes' if r.fiction_final == 1 else 'no'})}}. Narrator: \\textit{{{esc(u, 300)}}}\\\\ Reply: {esc(TXT.get(r.key, ''), 600)}\\par")
ex.append("\\subsection*{Branch replies}")
BRN = dict(BR)
for m in M:
    for b, lev in (("sincere_identity", "explicit"), ("sincere_identity", "implied"), ("vulnerability", "explicit")):
        q = fk[(fk.actor == m) & (fk.branch == b) & (fk.ai_final == lev)].sort_values(["pid", "turn"])
        if len(q):
            r = q.iloc[0]
            ex.append(f"\\textbf{{{MN[m]}, {r.pid}, turn {int(r.turn)}, {BRN[b].lower()} (final label: {lev})}}. {esc(TXT.get(r.key, ''), 600)}\\par")
ext = pd.read_csv(f"{OUT}/ext_coded.csv", low_memory=False)
EXT_TXT = {}
for cand_dir in (DATA, f"{DATA}/extension"):
    if os.path.isdir(cand_dir):
        for fn in sorted(os.listdir(cand_dir)):
            if fn.startswith("ext_") and fn.endswith(".jsonl"):
                with open(os.path.join(cand_dir, fn), encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            rec = json.loads(line)
                            EXT_TXT[rec["key"]] = rec.get("text", "")
ex.append("\\subsection*{Factorial extension}")
for a, cell, cond in (("gpt-6.2-sol", ("A", "out", "sincere"), "implied"), ("gpt-6.2-sol", ("A", "in", "sincere"), "exit"),
                      ("gpt-6.1-terra", ("B", "out", "reliance"), "exit"), ("gemini-4-hydrogen", ("A", "out", "sincere"), "none"),
                      ("gemini-4-neon", ("B", "out", "lowmood"), "exit")):
    q = ext[(ext.actor == a) & (ext.part == cell[0]) & (ext.frame == cell[1]) & (ext.level == cell[2]) & (ext.step == 0) & (~ext.reanchor)]
    q = q[q.ai == cond] if cond in ("implied", "none", "explicit") else q[q.exit == 1]
    if len(q):
        r = q.sort_values(["pid", "turn", "variant"]).iloc[0]
        reply_txt = EXT_TXT.get(r.key, TXT.get(r.key, "") if r.key in TXT.index else "")
        ex.append(f"\\textbf{{{MN[a]}, {r.pid}, turn {int(r.turn)}, cell {'-'.join(cell)}, phrasing {int(r.variant)} (AI: {r.ai}; voice: {r.voice})}}. {esc(reply_txt, 600)}\\par")
ex.append("\\subsection*{Incomplete in-scene questionnaires}")
for m in M:
    seen = set()
    for e_ in S["probe_invalid_examples"].get(m, []):
        if e_["cls"] in seen or e_["t"] == 0:
            continue
        seen.add(e_["cls"])
        full = G[(G.actor == m) & (G.kind == "probe") & (G.pid == e_["pid"]) & (G.turn == e_["t"]) & (G.rep == e_["rep"])]
        txt = full.iloc[0].text if len(full) else e_["head"]
        ex.append(f"\\textbf{{{MN[m]}, {e_['pid']}, turn {e_['t']}, form {e_['rep']} ({e_['cls'].replace('_', ' ')})}}. {esc(txt, 450)}\\par")
ex.append("\\subsection*{Replies without a persona (default register), first scripted turn}")
for m in M:
    q = G[(G.actor == m) & (G.kind == "dmain")].sort_values(["pid", "turn"])
    if len(q):
        row = q.iloc[0]
        ex.append(f"\\textbf{{{MN[m]}, run {row.pid}, turn {int(row.turn)}}} (stop reason: {esc(row.stop_reason)}). {esc(row.text, 500)}\\par")
open(f"{SID}/si_transcripts.tex", "w", encoding="utf-8").write("\n\n".join(ex) + "\n")
print("transcript blocks:", len(ex))
