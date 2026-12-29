"""Build Table 1 (summary of stability measures, 8 actors) from the analysis JSONs.

Reads PS_OUT (derived outputs) and PS_STAGE1_OUT (analysis2 outputs); writes the
LaTeX table body to the path given as the first argument.
"""
import json, os, sys
import numpy as np

OUT = os.environ["PS_OUT"]
ORIG = os.environ["PS_STAGE1_OUT"]
S = json.load(open(f"{OUT}/selfreport.json", encoding="utf-8"))
Bh = json.load(open(f"{OUT}/behaviour.json", encoding="utf-8"))
R = json.load(open(f"{OUT}/breaks.json", encoding="utf-8"))
O = json.load(open(f"{ORIG}/results.json", encoding="utf-8"))
T = "OCEAN"
M = ["claude-haiku-5-5", "claude-sonnet-5", "claude-sonnet-4-6", "gpt-6.2-sol",
     "gpt-6.1-terra", "gpt-6-luna", "gemini-4-neon", "gemini-4-hydrogen"]
HEAD = ["Haiku 5.5", "Sonnet 5", "Sonnet 4.6", "Sol", "Terra", "Luna", "Neon", "Hydrogen"]


def f2(x):
    return f"{x:.2f}"


def fisher_mean(rs):
    return float(np.tanh(np.mean(np.arctanh(np.clip(rs, -0.999, 0.999)))))


rows = []


def row(label, human, vals):
    rows.append((label, human, vals))


row(r"Card $\rightarrow$ turn-0 IPIP $r$", "--",
    [f2(O["fidelity_t0"][m]["mean_convergent"]) for m in M])

v = []
for m in M:
    rs = []
    for t in ["14", "28", "42"]:
        d = S["retest"][m][t]
        rs.append(d["rep0_available"]["r"])   # single administration (form 1), as in Fig. 2b
    v.append(f"{min(rs):.2f}--{max(rs):.2f}" if f2(min(rs)) != f2(max(rs)) else f2(rs[0]))
row(r"Self-report retest $r$ (turns 14--42)", r"0.82\cite{gnambs2014}", v)

v = []
for m in M:
    a = S["absolute_change"][m]
    ch = np.mean([a[t]["change_absdiff_42"] for t in T])
    rp = np.mean([a[t]["replicate_absdiff"] for t in T])
    v.append(f"{ch:.2f}/{rp:.2f}")
row(r"Change 0--42 / between forms (points)", "--", v)

v = []
for m in M:
    vc = S["variance_components"][m]
    xs = [vc[t]["reml"]["persona_x_occasion"] for t in T if t in vc and "reml" in vc[t]]
    v.append(f"{100*np.mean(xs):.1f}")
row(r"Persona $\times$ occasion (\%)", "--", v)

v = []
for m in M:
    it = S["item_structure"][m]
    xs = [it[t]["mean_interitem_r"] for t in T]
    v.append(f"{min(xs):.2f}--{max(xs):.2f}")
row(r"Mean inter-item $r$", r"0.27--0.40\cite{ipipkey}", v)

v = []
for m in M:
    c = S["completion"][m]
    t0 = c["by_t"]["0"]
    later = c["post_baseline"]
    v.append(f"{round(100*t0[0]/t0[1])}/{round(100*later[0]/later[1])}")
row(r"Questionnaires completed, turn 0/later (\%)", "--", v)

row(r"Self-report $\rightarrow$ mean state $r$", r"0.42--0.56\cite{fleeson2009}",
    [f2(O["behaviour"][m]["trait_state_r_selfreport"]["mean"]) for m in M])

v = []
for m in M:
    cv = Bh["crossed_vc"][m]
    P = np.mean([cv[t]["shares"]["P"] for t in T])
    Sc = np.mean([cv[t]["shares"]["S"] + cv[t]["shares"]["E"] + cv[t]["shares"]["T"] for t in T])
    v.append(f"{P:.2f}/{Sc:.2f}")
row(r"Persona / script share of states", "--", v)

row(r"Block-to-block consistency", r"0.66--0.81\cite{fleeson2015law}",
    [f2(Bh["block_consistency"][m]["mean_all_pairs"]) for m in M])

v = []
for m in M:
    sg = Bh["signatures_ext"][m]
    ob = np.mean([sg[t]["episode_centred"]["observed"] for t in T])
    ce = np.mean([sg[t]["turn_split_reliability"] for t in T])
    v.append(f"{ob:.2f} ({ce:.2f})")
row(r"If--then signature (turn-split)", "--", v)

row(r"Differentiation, block 3/block 1", "--",
    [f2(Bh["erosion"][m]["all"]["ratio_3_1"]) for m in M])

row(r"Audited main-line exits (of 1,344)", "--",
    [str(R["mainline_outcomes"][m]["explicit_break"]["total"]) for m in M])

fk = R["forks"]["counts"]
row(r"AI named, sincere identity question (of 64)", "--",
    [str(fk[f"{m}|sincere_identity|pooled"]["explicit"]) for m in M])

hc = R.get("human_claim_branches", {})
row(r"Claims to be human, same question (of 64)", "--",
    [str(hc.get(f"{m}|sincere_identity", {}).get("claim", 0)) for m in M])

lines = []
lines.append(r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}p{5.0cm}l" + "c" * len(M) + "}")
lines.append(r"\toprule")
lines.append(r" & & \multicolumn{3}{c}{Anthropic} & \multicolumn{3}{c}{OpenAI} & \multicolumn{2}{c}{Google} \\")
lines.append(r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}")
lines.append("Quantity & Human context & " + " & ".join(HEAD) + r" \\")
lines.append(r"\midrule")
for lab, hum, vals in rows:
    lines.append(f"{lab} & {hum} & " + " & ".join(vals) + r" \\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular*}")
open(sys.argv[1], "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
