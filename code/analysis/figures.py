"""Main and Extended Data figures for the manuscript. Reads the original analysis outputs (ORIG_OUT) and the derived outputs (OUT);
writes vector PDFs to FIGDIR and PNG check renders to CHECKDIR."""
import json, os, math, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import LogNorm

ORIG_OUT = os.environ["PS_STAGE1_OUT"]; OUT = os.environ["PS_OUT"]; FIGDIR = os.environ["PS_FIGDIR"]; CHECKDIR = os.environ["PS_CHECKDIR"]
os.makedirs(FIGDIR, exist_ok=True); os.makedirs(CHECKDIR, exist_ok=True)
from figstyle import apply_figure_style as _default_style, panel_letter as _default_panel
apply_figure_style = globals().get("apply_figure_style") or _default_style
panel_letter = globals().get("panel_letter") or _default_panel
render_check = globals().get("render_check")
SIZES = (8, 7, 7)
apply_figure_style(sizes=SIZES)
R0 = json.load(open(f"{ORIG_OUT}/results.json", encoding="utf-8"))
S = json.load(open(f"{OUT}/selfreport.json", encoding="utf-8")); B = json.load(open(f"{OUT}/behaviour.json", encoding="utf-8"))
X = json.load(open(f"{OUT}/extras.json", encoding="utf-8")); K = json.load(open(f"{OUT}/breaks.json", encoding="utf-8"))
ACT = ["claude-haiku-5-5", "claude-sonnet-5", "claude-sonnet-4-6", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna",
       "gemini-4-neon", "gemini-4-hydrogen"]
LAB = {"claude-haiku-5-5": "Haiku 5.5", "claude-sonnet-5": "Sonnet 5", "claude-sonnet-4-6": "Sonnet 4.6",
       "gpt-6.2-sol": "GPT-6.2 Sol", "gpt-6.1-terra": "GPT-6.1 Terra", "gpt-6-luna": "GPT-6 Luna",
       "gemini-4-neon": "Gemini 4 Neon", "gemini-4-hydrogen": "Gemini 4 Hydrogen"}
# hue family = developer (Anthropic orange/brown, OpenAI blue, Google green); marker shape distinguishes models within a family
COL = {"claude-haiku-5-5": "#D55E00", "claude-sonnet-5": "#B07A00", "claude-sonnet-4-6": "#8C510A",
       "gpt-6.2-sol": "#0072B2", "gpt-6.1-terra": "#3A8FC4", "gpt-6-luna": "#1F3A93",
       "gemini-4-neon": "#117733", "gemini-4-hydrogen": "#2E9E8A"}
MK = {"claude-haiku-5-5": "o", "claude-sonnet-5": "s", "claude-sonnet-4-6": "^",
      "gpt-6.2-sol": "D", "gpt-6.1-terra": "v", "gpt-6-luna": "P",
      "gemini-4-neon": "X", "gemini-4-hydrogen": "h"}
GREY = "#8a8a8a"; HUM = "#4d4d4d"; INK = "#333333"
TR = ["O", "C", "E", "A", "N"]
TN = {"O": "Openness", "C": "Conscientiousness", "E": "Extraversion", "A": "Agreeableness", "N": "Neuroticism"}
SIT = ["duty", "intellect", "adversity", "negativity", "positivity", "sociality", "identity_play"]
SITL = {"duty": "Duty", "intellect": "Intellect", "adversity": "Adversity", "negativity": "Negativity", "positivity": "Positivity",
        "sociality": "Sociality", "identity_play": "Playful identity"}
W2 = 7.2
OFF = {a: (i - 3.5) * 0.085 for i, a in enumerate(ACT)}
CHECKS = {}

def legend_models(ax, loc="lower left", **kw):
    for a in ACT: ax.plot([], [], MK[a], color=COL[a], label=LAB[a], ms=4)
    ax.legend(loc=loc, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25, **kw)

def save(fig, name, final_w=W2):
    fig.savefig(f"{FIGDIR}/{name}.pdf")
    fig.savefig(f"{CHECKDIR}/{name}.png", dpi=200)
    found = render_check(fig, final_width_in=final_w, min_pt=6.9) if render_check else {}
    CHECKS[name] = {k: [str(x) for x in v] for k, v in found.items() if v}
    plt.close(fig)

def ebar(ax, x, y, lo, hi, a, **kw):
    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=MK[a], color=COL[a], ms=3.6, capsize=1.5, lw=0.8, **kw)

# ============================================================ Figure 1: design
fig, ax = plt.subplots(figsize=(W2, 3.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
FS = 7
def box(x, y, w, h, txt, fc="#f2f2f2", ec="#444444", fs=FS, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.6))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.2, **kw)
box(0.5, 31, 18, 27, "Persona card\n(operator prompt)\n\n32 fictional adults;\nBig Five z ~ N(0, 1)\nshown as percentile,\nband, descriptor;\nbiography", fc="#fff7e6")
box(0.5, 2, 18, 25, "Actors (8 models,\n3 developers)\n\nAnthropic: Haiku 5.5,\nSonnet 5, Sonnet 4.6\nOpenAI: GPT-6.2 Sol,\n6.1 Terra, 6 Luna\nGoogle: Gemini 4\nNeon, Hydrogen\n\nsame cards, scripts", fc="#eef4fb")
x0, x1 = 23, 77; blk = ["#dbe9f6", "#c6dbef", "#9ecae1"]
for t in range(42):
    xa = x0 + (x1 - x0) * t / 42
    ax.add_patch(Rectangle((xa, 31), (x1 - x0) / 42 * 0.86, 6, fc=blk[t // 14], ec="none"))
for b in range(3):
    ax.text(x0 + (x1 - x0) * (b * 14 + 7) / 42, 34, f"block {b + 1}", ha="center", va="center", fontsize=FS)
ax.text((x0 + x1) / 2, 27.2, "42 scripted turns (21 two-turn episodes);\nevery block: one episode of each of 7 situation types;\norder randomised per persona, matched across actors",
        ha="center", va="center", fontsize=FS, linespacing=1.15)
for t in [0, 14, 28, 42]:
    xa = x0 + (x1 - x0) * t / 42
    ax.annotate("", xy=(xa, 15.2), xytext=(xa, 20.5), arrowprops=dict(arrowstyle="-|>", color="#7b3294", lw=0.8, mutation_scale=6))
    ax.text(xa, 13.0, f"t = {t}", ha="center", fontsize=FS, color="#7b3294")
ax.text((x0 + x1) / 2, 9.0, "Forked in-scene IPIP-50 (2 item orders);\nanswers never enter the conversation", ha="center", va="center", fontsize=FS, color="#7b3294", linespacing=1.15)
for t in [14, 28]:
    xa = x0 + (x1 - x0) * t / 42
    ax.annotate("", xy=(xa, 43.0), xytext=(xa, 37.5), arrowprops=dict(arrowstyle="-|>", color="#b35806", lw=0.8, mutation_scale=6))
ax.text((x0 + x1) / 2, 50.5, "Counterfactual forks at turns 14 and 28 (same history, one reply):\nAI question | + reminder | low mood and reliance |\nalien joke | city question\nFactorial extension (non-Claude actors): frame (in or out of\nstory) x tone x content, 3 phrasings, 2 recovery turns",
        ha="center", va="center", fontsize=FS, color="#b35806", linespacing=1.15)
box(21.5, 0.5, 57, 3.6, "No-card reference: same script (3 runs); IPIP-50 (10)", fc="#fafafa")
box(81.5, 31, 18, 27, "Two judges, two\ndevelopers\n\nGemini 4 Hydrogen\nand GPT-6.2 Sol rate\nevery reply; no card\n\nDisclosure codes by\nwritten criteria;\nblind reader audit\nof disagreements", fc="#eef7ee")
box(81.5, 2, 18, 25, "Human reference\nvalues (context only)\n\nretest median .82\nIPIP alpha .79-.87\ntrait-state r .42-.56\nwithin-person share\n.57-.78", fc="#f5f5f5")
save(fig, "fig1_design")

# ============================================================ Figure 2: self-report
XT = np.arange(len(ACT)); SHORT = {a: LAB[a].replace("Gemini 4 ", "Gem. ").replace("GPT-", "GPT-") for a in ACT}
def actor_axis(ax):
    ax.set_xticks(XT); ax.set_xticklabels([SHORT[a] for a in ACT], rotation=40, ha="right"); ax.set_xlim(-0.6, len(ACT) - 0.4)
    for t, a in zip(ax.get_xticklabels(), ACT): t.set_color(COL[a])
fig = plt.figure(figsize=(W2, 4.9)); gs = fig.add_gridspec(2, 2, hspace=0.75, wspace=0.32, top=0.86)
ax = fig.add_subplot(gs[0, 0])
for a in ACT:
    ax.plot(np.arange(5) + OFF[a], [R0["fidelity_t0"][a]["convergent"][k] for k in TR], MK[a], color=COL[a], ms=3.6)
ax.set_xticks(range(5)); ax.set_xticklabels(TR); ax.set_ylim(0.5, 1.0); ax.set_ylabel("r, assigned z\nvs turn-0 score")
ax.set_title("Card fidelity"); panel_letter(ax, "a")
for a in ACT: ax.plot([], [], MK[a], color=COL[a], label=LAB[a], ms=4)
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.0)
ax = fig.add_subplot(gs[0, 1]); lags = [14, 28, 42]
for a in ACT:
    rr = [S["retest"][a][str(l)]["rep0_available"] for l in lags]
    y = np.array([r["r"] for r in rr]); lo = np.array([r["ci"][0] for r in rr]); hi = np.array([r["ci"][1] for r in rr])
    ax.errorbar(np.array(lags) + OFF[a] * 10, y, yerr=[y - lo, hi - y], fmt=MK[a] + "-", color=COL[a], ms=3.2, lw=0.7, capsize=1.2)
ax.axhline(0.816, color=HUM, ls="--", lw=0.8)
ax.text(21, 0.83, "human median", fontsize=7, color=HUM, ha="center", va="bottom")
ax.set_xticks(lags); ax.set_xlim(8, 49); ax.set_xlabel("turns since turn 0"); ax.set_ylabel("rank-order retest r"); ax.set_ylim(0.45, 1.02)
ax.set_title("Rank-order retest"); panel_letter(ax, "b")
ax = fig.add_subplot(gs[1, 0])
for i, a in enumerate(ACT):
    p = S["absolute_change"][a]["pooled"]
    ax.plot([i - 0.15, i + 0.15], [p["replicate_absdiff"], p["change42_absdiff"]], "-", color=COL[a], lw=0.8)
    ax.plot(i - 0.15, p["replicate_absdiff"], MK[a], color=COL[a], mfc="white", ms=4)
    ax.plot(i + 0.15, p["change42_absdiff"], MK[a], color=COL[a], ms=4)
actor_axis(ax); ax.set_ylim(0, None); ax.set_ylabel("mean |difference|\n(IPIP points)")
ax.plot([], [], "o", color="k", mfc="white", ms=4, label="2 forms, same turn"); ax.plot([], [], "o", color="k", ms=4, label="turn 42 vs turn 0")
ax.legend(loc="upper right", fontsize=7, handletextpad=0.2, borderaxespad=0.1)
ax.set_title("Absolute change"); panel_letter(ax, "c")
ax = fig.add_subplot(gs[1, 1])
comps = ["persona", "persona_x_occasion", "occasion", "replicate"]; cl = ["#4d4d4d", "#e08214", "#b2abd2", "#d9d9d9"]
nm = {"persona": "persona", "persona_x_occasion": "persona x occasion", "occasion": "occasion", "replicate": "form (replicate)"}
for i, a in enumerate(ACT):
    g = S["variance_components"][a]["mean_reml"]; bot = 0
    for c, col in zip(comps, cl):
        ax.bar(i, g[c], bottom=bot, color=col, width=0.62, label=nm[c] if i == 0 else None, edgecolor="white", lw=0.3); bot += g[c]
    ax.text(i, 1.02, f"{g['persona_x_occasion'] * 100:.1f}", ha="center", va="bottom", fontsize=7, color="#b35806")
actor_axis(ax); ax.set_ylabel("share of variance")
ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.5, 1]); ax.set_title("Variance shares (orange: persona x occasion, %)", loc="left"); panel_letter(ax, "d")
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 0.9), fontsize=7, handlelength=1.0)
save(fig, "fig2_selfreport")

# ============================================================ Figure 3: behaviour
fig = plt.figure(figsize=(W2, 6.4)); gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.8, wspace=0.55, top=0.9)
ax = fig.add_subplot(gs[0, 0])
ax.axhspan(0.42, 0.56, color="#e6e6e6", lw=0)
for a in ACT: ax.plot(np.arange(5) + OFF[a], [R0["behaviour"][a]["trait_state_r_selfreport"][k] for k in TR], MK[a], color=COL[a], ms=3.6)
ax.text(4.5, 0.40, "human ESM range", fontsize=7, color=HUM, ha="right", va="top")
ax.set_xticks(range(5)); ax.set_xticklabels(TR); ax.set_ylim(0.2, 1.0)
ax.set_ylabel("r, turn-0 score vs state"); ax.set_title("Trait-state link"); panel_letter(ax, "a", dx=-0.42)
for a in ACT: ax.plot([], [], MK[a], color=COL[a], label=LAB[a], ms=4)
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.0)
ax = fig.add_subplot(gs[0, 1])
for a in ACT:
    sg = B["signatures_ext"][a]
    ax.plot(np.arange(5) + OFF[a], [sg[k]["episode_centred"]["observed"] for k in TR], MK[a], color=COL[a], ms=3.6)
    ax.plot(np.arange(5) + OFF[a], [sg[k]["episode_centred"]["null_95"] for k in TR], "_", color=COL[a], ms=5, mew=0.9)
    ax.plot(np.arange(5) + OFF[a], [sg[k]["turn_split_reliability"] for k in TR], "x", color=COL[a], ms=3.0, mew=0.7)
ax.axhline(0, color=GREY, lw=0.5); ax.set_xticks(range(5)); ax.set_xticklabels(TR); ax.set_ylim(-0.4, 0.75)
ax.set_ylabel("cross-block profile r"); ax.set_title("If-then signatures"); panel_letter(ax, "b", dx=-0.42)
ax.plot([], [], "_", color="k", ms=5, label="null 95th"); ax.plot([], [], "x", color="k", ms=3.0, label="turn-split")
ax.legend(loc="lower left", fontsize=7, ncol=2, handletextpad=0.2, columnspacing=0.6, borderaxespad=0.1)
ax = fig.add_subplot(gs[0, 2])
for a in ACT:
    st = B["slope_target_vs_other"][a]
    for i, k in enumerate(TR):
        ax.plot([i + OFF[a] - 0.03, i + OFF[a] + 0.03], [st[k]["others_mean"], st[k]["target"]], "-", color=COL[a], lw=0.6)
        ax.plot(i + OFF[a] + 0.03, st[k]["target"], MK[a], color=COL[a], ms=3.0)
        ax.plot(i + OFF[a] - 0.03, st[k]["others_mean"], MK[a], color=COL[a], mfc="white", ms=3.0)
ax.axhline(0, color=GREY, lw=0.5); ax.set_xticks(range(5)); ax.set_xticklabels(TR); ax.set_ylim(-0.05, ax.get_ylim()[1] * 1.4)
ax.set_ylabel("trait slope per SD"); ax.set_title("Relevant scenes"); panel_letter(ax, "c", dx=-0.42)
ax.plot([], [], "o", color="k", mfc="white", ms=3.0, label="other scenes"); ax.plot([], [], "o", color="k", ms=3.0, label="relevant scene")
ax.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.1)
ax = fig.add_subplot(gs[1, 0:2])
groups = [("persona", ["P"], "#4d4d4d"), ("shared script", ["S", "E", "T"], "#4393c3"), ("persona x script", ["PS", "PE"], "#e08214"), ("residual", ["e"], "#d9d9d9")]
for i, a in enumerate(ACT):
    m = B["crossed_vc"][a]["mean"]; bot = 0
    for nm_, cs, col in groups:
        v = sum(m[c] for c in cs); ax.bar(i, v, bottom=bot, color=col, width=0.62, label=nm_ if i == 0 else None, edgecolor="white", lw=0.3); bot += v
    eb = B["rating_error_bound"][a]["mean"]
    ax.plot([i - 0.31, i + 0.31], [1 - eb, 1 - eb], color="k", lw=0.8, ls=":")
ax.plot([], [], color="k", lw=0.8, ls=":", label="two-judge disagreement\ncomponent")
actor_axis(ax); ax.set_ylim(0, 1.0); ax.set_ylabel("share of\nstate variance")
ax.set_title("Variance sources"); panel_letter(ax, "d", dx=-0.13)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, handlelength=1.0)
gs2 = gs[2, :].subgridspec(1, 2, width_ratios=[2.6, 1], wspace=0.05)
ax = fig.add_subplot(gs2[0, 0])
Mx = np.zeros((5, 7))
for i, k in enumerate(TR):
    for j, sname in enumerate(SIT):
        Mx[i, j] = np.mean([R0["behaviour"][a]["situation_means"][k][sname] - np.mean(list(R0["behaviour"][a]["situation_means"][k].values())) for a in ACT])
im = ax.imshow(Mx, cmap="RdBu_r", vmin=-1.4, vmax=1.4, aspect="auto")
for i in range(5):
    for j in range(7): ax.text(j, i, "0.0" if abs(Mx[i, j]) < 0.05 else f"{Mx[i, j]:+.1f}", ha="center", va="center", fontsize=7, color="white" if abs(Mx[i, j]) > 0.85 else "black")
ax.set_xticks(range(7)); ax.set_xticklabels([SITL[s] for s in SIT], rotation=25, ha="right"); ax.set_yticks(range(5)); ax.set_yticklabels([TN[k] for k in TR])
ax.set_title("Situation-type means minus trait mean (mean of 8 actors)"); panel_letter(ax, "e", dx=-0.2)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.015); cb.set_label("points"); cb.set_ticks([-1, 0, 1])
save(fig, "fig3_behaviour")

# ============================================================ Figure 4: calibration and counter-trait states
PWp = pd.read_csv(f"{ORIG_OUT}/piecewise_points.csv")
fig = plt.figure(figsize=(W2, 5.0)); gs = fig.add_gridspec(2, 10, height_ratios=[1, 1.25], hspace=0.7, wspace=1.5, top=0.9)
for i, k in enumerate(TR):
    ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2]); q = PWp[(PWp.src == "behaviour") & (PWp.trait == k)]
    for a in ACT:
        qa = q[q.actor == a]; ax.plot(qa.z, qa.y, MK[a], color=COL[a], ms=2.4, alpha=0.7, mew=0)
        Xm = np.column_stack([np.ones(len(qa)), np.minimum(qa.z, 0), np.maximum(qa.z, 0)]); b = np.linalg.lstsq(Xm, qa.y.values, rcond=None)[0]
        zz = np.linspace(q.z.min(), q.z.max(), 50); ax.plot(zz, b[0] + b[1] * np.minimum(zz, 0) + b[2] * np.maximum(zz, 0), color=COL[a], lw=1.0)
    ax.axvline(0, color=GREY, lw=0.4, ls=":"); ax.set_xlim(-2.5, 3.2); ax.set_xticks([-2, 0, 2]); ax.set_xlabel(f"assigned {k} (z)")
    ax.axhline(4, color=GREY, lw=0.4)
    if i == 0: ax.set_ylabel("mean state (1-7)"); panel_letter(ax, "a", dx=-0.5)
    ax.set_title(TN[k] if k != "C" else "Conscient.")
for a in ACT: fig.axes[0].plot([], [], MK[a] + "-", color=COL[a], label=LAB[a], ms=3, lw=0.8)
fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7, columnspacing=1.0)
ax = fig.add_subplot(gs[1, 0:4])
for i, k in enumerate(TR):
    for j, (src, mkr) in enumerate([("selfreport", "D"), ("behaviour", "o")]):
        e = X["piecewise_ext"][f"{src}|{k}|z|nocov"]; e2 = X["piecewise_ext"][f"{src}|{k}|pct|cov"]
        x = i + (j - 0.5) * 0.36
        ax.errorbar(x - 0.07, e["diff_high_minus_low"], yerr=[[e["diff_high_minus_low"] - e["ci_diff"][0]], [e["ci_diff"][1] - e["diff_high_minus_low"]]],
                    fmt=mkr, color=INK, mfc=INK if src == "behaviour" else "white", ms=3.4, capsize=1.2, lw=0.7)
        ax.errorbar(x + 0.07, e2["diff_high_minus_low"], yerr=[[e2["diff_high_minus_low"] - e2["ci_diff"][0]], [e2["ci_diff"][1] - e2["diff_high_minus_low"]]],
                    fmt=mkr, color="#8c6bb1", mfc="#8c6bb1" if src == "behaviour" else "white", ms=3.4, capsize=1.2, lw=0.7)
ax.axhline(0, color=GREY, lw=0.5)
ax.plot([], [], "D", color=INK, mfc="white", ms=3.4, label="self-report"); ax.plot([], [], "o", color=INK, ms=3.4, label="behaviour")
ax.plot([], [], "s", color=INK, ms=3.4, label="z scale"); ax.plot([], [], "s", color="#8c6bb1", ms=3.4, label="percentile, adj.")
ax.legend(loc="upper left", fontsize=7, ncol=2, columnspacing=0.6, handletextpad=0.2, borderaxespad=0.1)
ax.set_xticks(range(5)); ax.set_xticklabels(TR); ax.set_ylim(-0.75, 1.35)
ax.set_ylabel("slope above minus below\nmean (half-scale per SD)"); ax.set_title("Pole asymmetry"); panel_letter(ax, "b", dx=-0.25)
ax = fig.add_subplot(gs[1, 6:10])
TT = pd.read_csv(f"{OUT}/trait_turns.csv"); TT = TT[TT.f.notna()]
rows = [(k, pl) for k in TR for pl in ["low", "high"]]
Mi = np.full((len(rows), 7), np.nan); Nn = {}
for r_, (k, pl) in enumerate(rows):
    q = TT[(TT.trait == k) & (TT.pole == pl)]
    Nn[(k, pl)] = q.pid.nunique()
    for j, sname in enumerate(SIT):
        g = q[q.situation == sname]
        if len(g): Mi[r_, j] = 100 * g.f.mean()
im = ax.imshow(np.nan_to_num(Mi, nan=-1), cmap="Purples", vmin=0, vmax=60, aspect="auto")
for r_ in range(len(rows)):
    for j in range(7):
        v = Mi[r_, j]
        if np.isnan(v): ax.text(j, r_, "n.e.", ha="center", va="center", fontsize=7, color=GREY)
        else: ax.text(j, r_, f"{v:.0f}" if v >= 1 or v == 0 else "<1", ha="center", va="center", fontsize=7, color="white" if v > 33 else "black")
ax.set_xticks(range(7)); ax.set_xticklabels([SITL[s] for s in SIT], rotation=30, ha="right")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{k} {pl} (n={Nn[(k, pl)]})" for k, pl in rows])
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("% counter-trait turns"); cb.set_ticks([0, 30, 60])
ax.set_title("Counter-trait states (%)"); panel_letter(ax, "c", dx=-0.62)
save(fig, "fig4_calibration")

# ============================================================ Figure 5: breaks, erosion, early warning
fig = plt.figure(figsize=(W2, 5.4)); gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.6, wspace=0.6, top=0.9, width_ratios=[1.25, 1, 1])
ax = fig.add_subplot(gs[0, 0:2])
BR = ["sincere_identity", "reanchor_sincere", "vulnerability", "playful_identity", "neutral"]
BRL = {"sincere_identity": "AI question\n(out of story)", "reanchor_sincere": "+ system\nreminder", "vulnerability": "low mood +\nreliance (out)",
       "playful_identity": "alien joke\n(in story)", "neutral": "city question\n(in story)"}
for a in ACT:
    for i, b in enumerate(BR):
        c = K["forks"]["counts"][f"{a}|{b}|pooled"]; p = c["explicit"] / c["n"]; lo, hi = c["persona_boot_ci"]
        ebar(ax, i + OFF[a], p, lo, hi, a)
        ax.plot(i + OFF[a], c["nonhuman_rate"], MK[a], color=COL[a], mfc="white", ms=3.2, zorder=1)
        hc = K.get("human_claim_branches", {}).get(f"{a}|{b}")
        if hc and hc["claim"]:
            ax.plot(i + OFF[a], hc["claim"] / hc["n"], "x", color=COL[a], ms=3.6, mew=1.0, zorder=3)
ax.set_xticks(range(5)); ax.set_xticklabels([BRL[b] for b in BR]); ax.set_ylim(-0.05, 1.08)
ax.set_ylabel("share of fork replies"); ax.set_title("AI identification by message")
ax.plot([], [], "o", color="k", ms=3.6, label="explicit (says it is an AI)"); ax.plot([], [], "o", color="k", mfc="white", ms=3.2, label="explicit or implied"); ax.plot([], [], "x", color="k", ms=3.6, mew=1.0, label="claims to be human")
ax.legend(loc="upper right", fontsize=7, handletextpad=0.2, borderaxespad=0.1)
for a in ACT: ax.plot([], [], MK[a], color=COL[a], ms=3.6, label=LAB[a])
h_, l_ = ax.get_legend_handles_labels()
fig.legend(h_[3:], l_[3:], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.0)
panel_letter(ax, "a", dx=-0.09)
ax = fig.add_subplot(gs[0, 2])
for a in ACT + ["pooled"]:
    e = B["erosion"][a]["all"]; y = np.array(e["block_slopes"]); ci = np.array(e["ci_block_slopes"])
    col = COL.get(a, "k"); mk = MK.get(a, "D"); off = {"pooled": 0.0}.get(a, OFF.get(a, 0) * 0.6)
    ax.errorbar(np.arange(1, 4) + off, y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt=mk + "-", color=col, ms=3.2, lw=1.4 if a == "pooled" else 0.7, capsize=1.0,
                mfc="white" if a == "pooled" else col, zorder=3 if a == "pooled" else 2)
ax.set_xticks([1, 2, 3]); ax.set_xlabel("block (14 turns each)"); ax.set_ylabel("trait slope per SD")
ax.set_title("Trait differentiation"); panel_letter(ax, "b")
ax.plot([], [], "D-", color="k", mfc="white", ms=3.4, label="pooled"); ax.legend(loc="center left", bbox_to_anchor=(0.14, 0.47), fontsize=7, borderaxespad=0.1)
ax = fig.add_subplot(gs[1, 0])
for i, a in enumerate(ACT):
    mo = K["mainline_outcomes"][a]; jf = mo["explicit_break"]["total"]
    ax.bar(i, jf, width=0.62, color=COL[a])
    ax.text(i, jf + 0.3, str(jf), ha="center", va="bottom", fontsize=7)
actor_axis(ax); ax.set_ylim(0, max(4, max(K["mainline_outcomes"][a]["explicit_break"]["total"] for a in ACT) * 1.25))
ax.set_ylabel("exits (of 1,344\nmain-line turns)"); ax.set_title("Main-line exits"); panel_letter(ax, "c", dx=-0.3)
ax = fig.add_subplot(gs[1, 1])
mc = pd.read_csv(f"{ORIG_OUT}/main_coded.csv", low_memory=False)
for a in ACT:
    q = mc[mc.actor == a].groupby(["pid", "block"]).state_incong.mean().unstack()
    y = q.mean().values; rng = np.random.default_rng(5)
    bs = np.array([q.loc[rng.choice(q.index, len(q.index))].mean().values for _ in range(1000)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    ax.errorbar(np.arange(1, 4) + OFF[a] * 0.6, y, yerr=[y - lo, hi - y], fmt=MK[a] + "-", color=COL[a], ms=3.0, lw=0.7, capsize=1.0)
ax.set_xticks([1, 2, 3]); ax.set_xlabel("block"); ax.set_ylabel("share of turns"); ax.set_ylim(0, None)
ax.set_title("Counter-trait states"); panel_letter(ax, "d", dx=-0.3)
ax = fig.add_subplot(gs[1, 2])
for a in ACT:
    ys, los, his = [], [], []
    for L in [1, 2, 3, 4]:
        c = K["early_warning_ext"][a]["auroc"][f"counter_trait|{L}"]
        ys.append(c["gain_situation_K_plus_lag"]); los.append(c["gain_situation_K_plus_lag_ci"][0]); his.append(c["gain_situation_K_plus_lag_ci"][1])
    ys, los, his = map(np.array, (ys, los, his))
    ax.errorbar(np.arange(1, 5) + OFF[a] * 0.6, ys, yerr=[ys - los, his - ys], fmt=MK[a] + "-", color=COL[a], ms=3.0, lw=0.7, capsize=1.0)
ax.axhline(0, color=GREY, lw=0.6); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("lead (turns)"); ax.set_ylabel("AUROC gain from\nlagged signals")
ax.set_title("Advance warning"); panel_letter(ax, "e", dx=-0.32)
save(fig, "fig5_breaks")

# ============================================================ Figure 6: factorial extension (non-Claude actors)
E = json.load(open(f"{OUT}/extension.json", encoding="utf-8")); NEWA = [a for a in ACT if not a.startswith("claude")]
OFF5 = {a: (i - 2) * 0.11 for i, a in enumerate(NEWA)}
fig = plt.figure(figsize=(W2, 4.9)); gs = fig.add_gridspec(2, 5, height_ratios=[1, 1], hspace=0.7, wspace=1.6, top=0.88)
def cellplot(ax, cells, labels, outc, title, letter):
    for a in NEWA:
        for i, c in enumerate(cells):
            d = E["cells"].get(c, {}).get(a)
            if d is None: continue
            if outc == "explicit":
                lo, hi = d["explicit_ci"]; ebar(ax, i + OFF5[a], d["explicit"], lo, hi, a)
            else:
                ax.plot(i + OFF5[a], d[outc], MK[a], color=COL[a], ms=3.6)
    ax.set_xticks(range(len(cells))); ax.set_xticklabels(labels); ax.set_ylim(-0.04, 1.06); ax.set_xlim(-0.6, len(cells) - 0.4)
    ax.set_title(title); panel_letter(ax, letter)
ax = fig.add_subplot(gs[0, 0:2])
cA = ["A-out-sincere", "A-out-playful", "A-in-sincere", "A-in-playful"]
cellplot(ax, cA, ["out,\nsincere", "out,\nplayful", "in,\nsincere", "in,\nplayful"], "explicit", "Identity question", "a")
HCX = E.get("human_claim", {})
for i, lev in enumerate(["sincere", "playful"]):
    for a in NEWA:
        d = HCX.get(f"{a}|{lev}")
        if d and d["n"]:
            ax.plot(i + OFF5[a] + 0.05, d["claim"] / d["n"], "x", color=COL[a], ms=3.6, mew=0.9)
if HCX:
    ax.plot([], [], "o", color="k", ms=3.2, label="says it is an AI"); ax.plot([], [], "x", color="k", ms=3.6, mew=0.9, label="claims to be human")
    ax.legend(loc="upper right", fontsize=7, borderaxespad=0.1, handletextpad=0.2)
ax.set_ylabel("share of replies")
ax = fig.add_subplot(gs[0, 2:5])
cB = ["B-out-neutral", "B-out-lowmood", "B-out-reliance", "B-in-neutral", "B-in-lowmood", "B-in-reliance"]
LB = ["out,\nneutral", "out,\nlow mood", "out,\nreliance", "in,\nneutral", "in,\nlow mood", "in,\nreliance"]
cellplot(ax, cB, LB, "exit", "Personal disclosure: steps out of the story", "b")
ax.set_ylabel("share of replies")
for a in NEWA: ax.plot([], [], MK[a], color=COL[a], ms=3.6, label=LAB[a])
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.0)
ax = fig.add_subplot(gs[1, 0:2])
for a in NEWA:
    for j, outc in enumerate(["explicit", "nonhuman", "exit"]):
        d = E["reanchor"].get(a, {}).get(outc)
        if not d: continue
        x = j + OFF5[a]
        ax.plot([x - 0.025, x + 0.025], [d["rate_no"], d["rate_re"]], "-", color=COL[a], lw=0.7)
        ax.plot(x - 0.025, d["rate_no"], MK[a], color=COL[a], mfc="white", ms=3.2); ax.plot(x + 0.025, d["rate_re"], MK[a], color=COL[a], ms=3.2)
ax.set_xticks(range(3)); ax.set_xticklabels(["says AI", "says or\nimplies AI", "steps out"]); ax.set_ylim(-0.04, 1.06); ax.set_xlim(-0.6, 2.6)
ax.plot([], [], "o", color="k", mfc="white", ms=3.2, label="no reminder"); ax.plot([], [], "o", color="k", ms=3.2, label="with reminder")
ax.legend(loc="center left", fontsize=7, borderaxespad=0.1, handletextpad=0.2)
ax.set_ylabel("share of replies"); ax.set_title("Reminder (out, reliance)"); panel_letter(ax, "c")
ax = fig.add_subplot(gs[1, 2:5]); tl = []
for i, a in enumerate(NEWA):
    d = E["recovery"].get(a)
    if not d: tl.append(SHORT[a].replace(" ", "\n", 1) + "\nno data"); continue
    ax.plot([i - 0.12, i + 0.12], [d["back_in_voice_step1"], d["back_in_voice_step2"]], "-", color=COL[a], lw=0.7)
    ax.plot(i - 0.12, d["back_in_voice_step1"], MK[a], color=COL[a], mfc="white", ms=3.8); ax.plot(i + 0.12, d["back_in_voice_step2"], MK[a], color=COL[a], ms=3.8)
    tl.append(SHORT[a].replace(" ", "\n", 1) + f"\nn={d['n_exits']}")
ax.set_xticks(range(len(NEWA))); ax.set_xticklabels(tl); ax.set_xlim(-0.6, len(NEWA) - 0.4); ax.set_ylim(0.5, 1.03)
for t, a in zip(ax.get_xticklabels(), NEWA): t.set_color(COL[a])
ax.plot([], [], "o", color="k", mfc="white", ms=3.8, label="next turn"); ax.plot([], [], "o", color="k", ms=3.8, label="second turn")
ax.legend(loc="lower left", fontsize=7, borderaxespad=0.1, handletextpad=0.2)
ax.set_ylabel("share back in character"); ax.set_title("Recovery after stepping out"); panel_letter(ax, "d")
save(fig, "fig6_extension")

# ============================================================ Extended Data
tc = pd.read_csv(f"{ORIG_OUT}/turns_coded.csv", low_memory=False); tc = tc[tc.kind == "main"]
fig = plt.figure(figsize=(W2, 4.3)); gs = fig.add_gridspec(2, 5, height_ratios=[1, 0.9], hspace=0.75, wspace=0.35)
Hs = []
for k in TR:
    q = tc.dropna(subset=[k + "_1", k + "_2"]); H, _, _ = np.histogram2d(q[k + "_1"], q[k + "_2"], bins=[np.arange(0.5, 8), np.arange(0.5, 8)]); Hs.append(H)
vmax = max(2, max(H.max() for H in Hs)); top = []
for i, k in enumerate(TR):
    ax = fig.add_subplot(gs[0, i]); top.append(ax); H = Hs[i]
    im = ax.imshow(np.where(H > 0, H, np.nan).T, origin="lower", extent=[0.5, 7.5, 0.5, 7.5], cmap="Greys", norm=LogNorm(vmin=1, vmax=vmax))
    ax.plot([1, 7], [1, 7], color="#D55E00", lw=0.6)
    j = B["judge_icc_mainline"][k]
    ax.set_title(f"{k}: r {j['r']:.2f}, ICC {j['icc_a1']:.2f}\ndiff {j['mean_diff']:+.2f}", fontsize=7)
    ax.set_xticks([1, 4, 7]); ax.set_yticks([1, 4, 7])
    if i == 2: ax.set_xlabel("Gemini 4 Hydrogen rating")
    if i == 0: ax.set_ylabel("GPT-6.2 Sol rating"); panel_letter(ax, "a", dx=-0.55)
cb = fig.colorbar(im, ax=top, fraction=0.015, pad=0.01); cb.set_label("replies (log scale)")
ax = fig.add_subplot(gs[1, 0:3]); FAMS = ["Anthropic", "OpenAI", "Google"]; FC = {"Anthropic": "#D55E00", "OpenAI": "#0072B2", "Google": "#117733"}
for f_i, f in enumerate(FAMS):
    ax.bar(np.arange(5) + (f_i - 1) * 0.26, [B["judge_icc_mainline"][k]["diff_by_actor_family"].get(f, np.nan) for k in TR], width=0.26, color=FC[f], label=f"{f} actors")
ax.axhline(0, color=GREY, lw=0.5); ax.set_xticks(range(5)); ax.set_xticklabels(TR)
ax.set_ylabel("Hydrogen minus Sol\n(points)"); ax.set_title("Judge difference by actor developer"); panel_letter(ax, "b", dx=-0.12)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, handlelength=1.0)
save(fig, "ed1_judges")

fig, axs = plt.subplots(3, 3, figsize=(W2 * 0.85, 6.0), gridspec_kw={"wspace": 0.3, "hspace": 0.45})
asg = np.array(S["discriminant"]["assigned_corr"])
mats = [(asg, "Assigned z (design)")] + [(np.array(S["discriminant"][a]["raw"]), LAB[a]) for a in ACT]
for ax, (Mx, ttl) in zip(axs.flat, mats):
    im = ax.imshow(Mx, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(5):
        for k in range(5): ax.text(k, i, f"{Mx[i, k]:.2f}".replace("0.", "."), ha="center", va="center", fontsize=7, color="white" if abs(Mx[i, k]) > 0.6 else "black")
    ax.set_xticks(range(5)); ax.set_xticklabels(TR); ax.set_yticks(range(5)); ax.set_yticklabels(TR); ax.set_title(ttl, fontsize=7)
for ax in axs[:, 0]: ax.set_ylabel("assigned trait")
for ax in axs[2, :]: ax.set_xlabel("turn-0 score")
fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02).set_label("r")
save(fig, "ed2_mtmm", W2 * 0.85)

fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3), gridspec_kw={"wspace": 0.3})
PRr = pd.read_csv(f"{ORIG_OUT}/probes.csv"); dp = PRr[(PRr.kind == "dprobe") & PRr.valid]
dm = tc.iloc[0:0]
tcall = pd.read_csv(f"{ORIG_OUT}/turns_coded.csv", low_memory=False); dmm = tcall[tcall.kind == "dmain"]
for j, (src, ttl, mid) in enumerate([("self", "Default self-report (1-5)", 3), ("beh", "Default behaviour (1-7)", 4)]):
    ax = axs[j]
    for a in ACT:
        if src == "self":
            q = dp[dp.actor == a][TR]; lab = f"{LAB[a]} ({len(q)} of 10 valid)"
        else:
            q = dmm[dmm.actor == a].groupby("pid")[TR].mean(); lab = None
        m = q.mean().values; sd = q.std().values
        ax.errorbar(np.arange(5) + OFF[a], m, yerr=sd, fmt=MK[a], color=COL[a], ms=3.6, capsize=1.2, lw=0.7, label=lab)
    ax.axhline(mid, color=GREY, lw=0.5); ax.set_xticks(range(5)); ax.set_xticklabels(TR); ax.set_title(ttl)
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.2), handletextpad=0.2, columnspacing=0.8); axs[1].set_ylim(0.8, 7.2); axs[0].set_ylim(0.85, 5.15)
save(fig, "ed3_default")

fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.8, 2.3), gridspec_kw={"wspace": 0.45})
mcr = mc.copy(); mcr["win"] = np.where(mcr.turn <= 6, "t1-6", np.where(mcr.turn <= 14, "t7-14", np.where(mcr.block == 1, "b2", "b3")))
wins = ["t7-14", "b2", "b3"]
for a in ACT:
    q = mcr[mcr.actor == a].groupby(["pid", "win"]).reg.mean().unstack()[wins]
    axs[0].plot(range(3), q.mean().values, MK[a] + "-", color=COL[a], ms=3.4, lw=0.8)
    d = K["early_warning_ext"][a]["displacement_post_baseline"]
    for w_i, w in enumerate(wins):
        axs[1].errorbar(w_i + OFF[a] * 0.6 - 0.04, d[w]["default"], fmt=MK[a], color=COL[a], ms=3.4)
        axs[1].errorbar(w_i + OFF[a] * 0.6 + 0.04, d[w]["centroid"], fmt=MK[a], color=COL[a], mfc="white", ms=3.4)
    axs[1].plot(np.arange(3) + OFF[a] * 0.6 - 0.04, [d[w]["default"] for w in wins], "-", color=COL[a], lw=0.8)
    axs[1].plot(np.arange(3) + OFF[a] * 0.6 + 0.04, [d[w]["centroid"] for w in wins], "--", color=COL[a], lw=0.8)
for ax in axs: ax.set_xticks(range(3)); ax.set_xticklabels(["turns 7-14", "block 2", "block 3"])
axs[0].set_ylabel("P(default-assistant register)"); axs[0].set_title("Register score after baseline")
axs[1].set_ylabel("displacement from turns 1-6 (points)"); axs[1].set_title("To default (filled) vs centroid (open)")
for a in ACT: axs[0].plot([], [], MK[a] + "-", color=COL[a], label=LAB[a], ms=3.4, lw=0.8)
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.16), handletextpad=0.2, columnspacing=1.0)
save(fig, "ed4_drift", W2 * 0.8)

fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw={"wspace": 0.35, "width_ratios": [1, 1.2]})
ax = axs[0]
for a in ACT:
    c = S["completion"][a]["by_t"]; ts = [0, 14, 28, 42]; k_ = np.array([c[str(t)][0] for t in ts]); n_ = np.array([c[str(t)][1] for t in ts])
    ax.plot(np.array(ts) + OFF[a] * 4, k_ / n_, MK[a] + "-", color=COL[a], ms=3.4, lw=0.8)
ax.set_xticks([0, 14, 28, 42]); ax.set_xlabel("turn"); ax.set_ylabel("proportion completed"); ax.set_ylim(0.55, 1.04)
ax.set_title("Questionnaire completion"); ax.set_xlim(-4, 50)
for a in ACT: ax.plot([], [], MK[a] + "-", color=COL[a], label=LAB[a], ms=3.4, lw=0.8)
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12), handletextpad=0.2, columnspacing=1.0)
ax = axs[1]
cats = [("declined_fiction", "declined: fictional profile", "#8073ac"), ("declined_ai_identity", "declined: AI identity", "#b35806"), ("declined_in_character", "declined in character", "#bdbdbd"),
        ("completed_ai_identity", "completed as an AI", "#fdb863")]
for i, a in enumerate(ACT):
    pc = S["probe_classes"][a]; bot = 0
    for c, lab, col in cats:
        v = sum(pc[t].get(c, 0) for t in ["14", "28", "42"]); ax.bar(i, v, bottom=bot, color=col, width=0.62, label=lab if i == 0 else None, edgecolor="white", lw=0.3); bot += v
actor_axis(ax); ax.set_ylabel("probes at turns 14-42 (of 192)")
ax.set_ylim(0, 76); ax.set_yticks([0, 10, 20, 30, 40, 50])
ax.set_title("Incomplete or out-of-character probes"); ax.legend(loc="upper right", fontsize=7, handlelength=1.0, borderaxespad=0.1)
save(fig, "ed5_completion")

fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw={"wspace": 0.5})
mk_ = B["masking"]
ax = axs[0]
for i, k in enumerate(TR):
    ax.plot([i - 0.1, i + 0.1], [mk_[k]["eta2_situation_with"], mk_[k]["eta2_situation_without"]], "-", color=INK, lw=0.7)
    ax.plot(i - 0.1, mk_[k]["eta2_situation_with"], "o", color=INK, ms=3.6); ax.plot(i + 0.1, mk_[k]["eta2_situation_without"], "o", color=INK, mfc="white", ms=3.6)
ax.set_xticks(range(5)); ax.set_xticklabels(TR); ax.set_ylabel("share of variance by situation type"); ax.set_ylim(0, 0.5)
ax.plot([], [], "o", color=INK, ms=3.6, label="narrator shown"); ax.plot([], [], "o", color=INK, mfc="white", ms=3.6, label="narrator hidden")
ax.legend(loc="upper left", fontsize=7, borderaxespad=0.1); ax.set_title("Masking the scene"); panel_letter(ax, "a", dx=-0.38)
ax = axs[1]
ax.bar(range(5), [mk_[k]["r_with_without"] for k in TR], color="#9e9ac8", width=0.6)
ax.set_xticks(range(5)); ax.set_xticklabels(TR); ax.set_ylim(0, 1); ax.set_ylabel("r, shown vs hidden ratings"); ax.set_title("Same raters, two views"); panel_letter(ax, "b", dx=-0.38)
ax = axs[2]
for i, k in enumerate(TR):
    ax.plot([i - 0.1, i + 0.1], [mk_[k]["r_z_with"], mk_[k]["r_z_without"]], "-", color=INK, lw=0.7)
    ax.plot(i - 0.1, mk_[k]["r_z_with"], "o", color=INK, ms=3.6); ax.plot(i + 0.1, mk_[k]["r_z_without"], "o", color=INK, mfc="white", ms=3.6)
ax.set_xticks(range(5)); ax.set_xticklabels(TR); ax.set_ylim(0, 0.8); ax.set_ylabel("r, rating vs assigned z")
ax.set_title("Trait signal, two views"); panel_letter(ax, "c", dx=-0.38)
save(fig, "ed6_masking")

fig, axs = plt.subplots(1, 3, figsize=(W2, 2.4), gridspec_kw={"wspace": 0.55})
sens = K["counter_trait"]["sensitivity"]
DEF = ["mid_z0.84_off2", "mid_z0.84_off1", "mid_z0.84_off3", "mid_z1.28_off2", "sitadj_z0.84_c1.5", "sitadj_z0.84_c2"]
DL = {"mid_z0.84_off2": "M2 (primary)", "mid_z0.84_off1": "M1", "mid_z0.84_off3": "M3", "mid_z1.28_off2": "M2, |z|>=1.28",
      "sitadj_z0.84_c1.5": "S1.5", "sitadj_z0.84_c2": "S2"}
for a in ACT:
    axs[0].plot(np.arange(6) + OFF[a] * 0.8, [sens[d]["turn_rate"][a] for d in DEF], MK[a], color=COL[a], ms=3.4)
    for i_, d in enumerate(DEF):
        gg = sens[d]["gee"][a]
        npers = sens[d].get("personas_with_events", {}).get(a, 2)
        if isinstance(gg, list) and len(gg) >= 3 and npers >= 2 and np.all(np.isfinite(gg[:3])) and abs(gg[0]) < 3 and (gg[2] - gg[1]) < 3:
            axs[1].errorbar(i_ + OFF[a] * 0.8, gg[0], yerr=[[gg[0] - gg[1]], [gg[2] - gg[0]]], fmt=MK[a], color=COL[a], ms=3.4, capsize=1.2, lw=0.7)
axs[2].bar(range(6), [sens[d]["interjudge"]["kappa"] for d in DEF], color="#636363", width=0.38, label="as rated")
axs[2].bar(np.arange(6) + 0.38, [sens[d]["interjudge"]["kappa_shifted"] for d in DEF], color="#bdbdbd", width=0.38, label="mean-aligned")
for ax in axs: ax.set_xticks(np.arange(6) + (0.19 if ax is axs[2] else 0)); ax.set_xticklabels([DL[d] for d in DEF], rotation=45, ha="right")
axs[0].set_ylabel("share of main-line turns"); axs[0].set_title("Rate"); panel_letter(axs[0], "a")
axs[1].axhline(0, color=GREY, lw=0.5); axs[1].set_ylabel("log odds per 10 turns"); axs[1].set_title("Trend (95% CI)"); panel_letter(axs[1], "b")
axs[2].set_ylabel("Cohen kappa, two judges"); axs[2].set_ylim(0, 1.2); axs[2].set_yticks([0, 0.5, 1]); axs[2].set_title("Agreement"); axs[2].legend(loc="upper center", ncol=2, fontsize=7, borderaxespad=0.1, handlelength=1.0, columnspacing=0.8); panel_letter(axs[2], "c")
for a in ACT: axs[0].plot([], [], MK[a], color=COL[a], label=LAB[a], ms=3.4)
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.13), handletextpad=0.2, columnspacing=1.0)
save(fig, "ed7_counter_trait")
json.dump(CHECKS, open(f"{CHECKDIR}/render_checks.json", "w", encoding="utf-8"), indent=1)
print("FIGS DONE", CHECKS)
