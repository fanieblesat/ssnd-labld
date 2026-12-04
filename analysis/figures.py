"""All figures of the paper (except the framework diagram, drawn in TikZ) and the main table.

    python analysis/build_data.py && python analysis/figures.py      (from the repository root)

Figures are written to analysis/out/figures/ (PDF for the paper, PNG for viewing), the main table to
analysis/out/table_main.tex. File names match those included by the manuscript.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import FIG, GRID, INK, INPUTS, OUT, QUIET, clean, save

d = pd.read_csv(os.path.join(OUT, "merged.csv"))
l = pd.read_csv(os.path.join(OUT, "ld_decomp.csv"))
B = pd.read_csv(os.path.join(OUT, "bundling.csv"))
D = pd.read_csv(os.path.join(OUT, "learned_start.csv"))
I = pd.read_csv(os.path.join(OUT, "idsr.csv"))
H = pd.read_csv(INPUTS["history"])
T = pd.read_csv(INPUTS["tune"])
rng = np.random.default_rng(0)
PAPER = True

# ============================================================ gap vs N, LD bound, main table
COL = {"DE": "#257de0", "LD": "#f47230", "BD": "#00b894"}
NAME = {"DE": "Gurobi, extensive form", "LD": "Bundled LD", "BD": "Benders"}
MK = {"DE": "s", "LD": "o", "BD": "^"}
FLOOR = 0.01

# ---------------- Figure 1
b = d[d.config == "base"].copy()
b["g"] = b.gap.clip(lower=FLOOR)
Ns = [500, 1000, 2000, 5000]
off = {"DE": -0.06, "LD": 0.0, "BD": 0.06}
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for m in ["DE", "BD", "LD"]:
    s = b[b.method == m]
    xs = [np.log10(n) + off[m] for n in s.N]
    ax.scatter(xs, s.g, s=16, marker=MK[m], color=COL[m], alpha=0.45, linewidths=0, zorder=2)
    med = s.groupby("N").g.median().reindex(Ns)
    ax.plot([np.log10(n) + off[m] for n in Ns], med.values, color=COL[m], lw=2, marker=MK[m],
            ms=6, markeredgecolor="white", markeredgewidth=1, zorder=3, label=NAME[m])
    ax.annotate(NAME[m], (np.log10(5000) + off[m] + 0.05, med.values[-1]), color=INK, fontsize=8.5,
                va="center")
ax.set_yscale("log")
ax.set_ylim(0.006, 40)
ax.set_xlim(np.log10(500) - 0.15, np.log10(5000) + 0.55)
ax.set_xticks([np.log10(n) for n in Ns]); ax.set_xticklabels([f"{n:,}" for n in Ns])
ax.set_yticks([0.01, 0.1, 1, 10]); ax.set_yticklabels(["≤ 0.01", "0.1", "1", "10"])
ax.set_xlabel("Number of scenarios N"); ax.set_ylabel("Certified gap after 1,800 s (%)")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s_ in ["top", "right"]: ax.spines[s_].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=3)
if not PAPER:
    ax.set_title("LD keeps the smallest certified gap as the number of scenarios grows", loc="left", fontsize=10.5,
                 color=INK, fontweight="bold")
    fig.text(0.01, 0.005, "Base configuration (CV 0.3), seeds 1, 6–10; lines: median, dots: seeds; "
             "≤ 0.01% = solved.", fontsize=7.5, color=QUIET)
fig.tight_layout(rect=(0, 0.03 if not PAPER else 0, 1, 1))
save(fig, "fig_gap_vs_N_paper")

# ---------------- Figure 2: LD bound decomposition (gap at zero multipliers -> final gap)
grp = l.groupby(["config", "N"])[["gap0", "gapf"]].mean().reset_index()
grp["label"] = [("Stressed" if c == "stressed" else "Base") + f", N = {n:,}" for c, n in zip(grp.config, grp.N)]
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ys = np.arange(len(grp))[::-1]
for y, (_, r) in zip(ys, grp.iterrows()):
    ax.plot([r.gapf, r.gap0], [y, y], color=GRID, lw=3, solid_capstyle="round", zorder=1)
    ax.scatter([r.gap0], [y], s=40, color="white", edgecolor=COL["LD"], linewidth=1.6, zorder=2)
    ax.scatter([r.gapf], [y], s=40, color=COL["LD"], edgecolor="white", linewidth=1, zorder=3)
    closed = 100 * (r.gap0 - r.gapf) / r.gap0
    ax.annotate(f"{closed:.0f}% closed by the multipliers", (r.gap0 * 1.12, y), va="center",
                fontsize=8, color=QUIET)
ax.set_xscale("log"); ax.set_xlim(0.015, 40); ax.set_ylim(-0.7, len(grp) - 0.3)
ax.set_xticks([0.02, 0.1, 0.5, 2]); ax.set_xticklabels(["0.02", "0.1", "0.5", "2"])
ax.set_yticks(ys); ax.set_yticklabels(grp.label)
ax.set_xlabel("Gap of LD's lower bound to the best upper bound (%), mean over seeds")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s_ in ["top", "right", "left"]: ax.spines[s_].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.scatter([], [], s=40, color="white", edgecolor=COL["LD"], linewidth=1.6, label="bundle bound (zero multipliers)")
ax.scatter([], [], s=40, color=COL["LD"], label="after the multiplier iterations")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
if not PAPER:
    fig.suptitle("The multiplier iterations close less of the gap as N grows", x=0.02, ha="left",
                 fontsize=10.5, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93 if not PAPER else 0.97))
save(fig, "fig_ld_bound_paper")

# ---------------- Table 3 (LaTeX)
d["solved"] = (d.gap <= 0.01) | (d.proved == 1)
rows = []
for (c, n), g in d.groupby(["config", "N"], sort=False):
    cells = []
    for m in ["DE", "LD", "BD"]:
        s = g[g.method == m]
        cells += [f"{s.gap.mean():.2f}", f"{int(s.solved.sum())}/{len(s)}", f"{s.seconds.mean():,.0f}"]
    rows.append(("Stressed" if c == "stressed" else "Base") + f" & {n:,} & " + " & ".join(cells) + r" \\")
tex = r"""\begin{table}[t]
\centering\small
\caption{Certified gap (\%, mean over six seeds), instances solved (gap $\le 0.01\%$) and mean wall-clock time (s) per method, 1{,}800~s budget.}
\label{tab:main}
\begin{tabular}{llrrrrrrrrr}
\toprule
 & & \multicolumn{3}{c}{Extensive form (Gurobi)} & \multicolumn{3}{c}{Bundled LD} & \multicolumn{3}{c}{Benders} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}
Configuration & $N$ & gap & solved & time & gap & solved & time & gap & solved & time \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(OUT, "table_main.tex"), "w").write(tex)

# ============================================================ bundling, learned start
rng = np.random.default_rng(0)
# ---------------- bundling: gap at zero multipliers by rule
RULES = ["homog_feat", "homog_cost", "random", "strat_feat", "strat_cost"]
LAB = {"homog_feat": "Hom.\nfeat.", "homog_cost": "Hom.\nsign.", "random": "Rand.", "strat_feat": "Strat.\nfeat.",
       "strat_cost": "Strat.\nsign."}
COL = {"homog_feat": "#257de0", "homog_cost": "#7fb0ec", "random": "#8a8a8a", "strat_feat": "#00b894", "strat_cost": "#f47230"}
MK = {"homog_feat": "s", "homog_cost": "D", "random": "o", "strat_feat": "^", "strat_cost": "o"}
PAN = [("base500", "Base, N = 500 (9 instances)"), ("base2000", "Base, N = 2,000 (6)"), ("stressed500", "Stressed, N = 500 (6)")]
FLB = 3e-3
fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=True)
rng = np.random.default_rng(0)
for ax, (grp, title) in zip(axs, PAN):
    d = B[B.grp == grp]
    for i, r in enumerate(RULES):
        v = d[d.rule == r].gap0.clip(lower=FLB).values
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=14, marker=MK[r], color=COL[r], alpha=0.55, linewidths=0, zorder=2)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=INK, lw=1.6, zorder=3)
    ax.set_yscale("log"); ax.set_xticks(range(len(RULES))); ax.set_xticklabels([LAB[r] for r in RULES], fontsize=7.5)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Gap of the bound at zero multipliers\nto the best design (%)")
fig.tight_layout()
save(fig, "fig_bundling")

# ---------------- learned start
G = [("base", 500), ("base", 1000), ("base", 2000), ("base", 5000), ("stressed", 500)]
GL = ["Base\n500", "Base\n1,000", "Base\n2,000", "Base\n5,000", "Stressed\n500"]
S = {"ld_ws2": ("learned, guarded", "#f47230", "o", -0.15), "ld_wsng2": ("learned, unguarded", "#00b894", "^", 0.0),
     "ld_oracle": ("oracle", "#257de0", "s", 0.15)}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
for m, (lab, c, mk, off) in S.items():
    xs, ys = [], []
    for i, (cf, n) in enumerate(G):
        v = D[(D.method == m) & (D.config == cf) & (D.N == n)].clos.replace(-np.inf, np.nan).dropna().clip(-0.6, 1.0)
        xs += list(i + off + rng.uniform(-0.05, 0.05, len(v))); ys += list(v)
    a1.scatter(xs, ys, s=18, marker=mk, color=c, alpha=0.75, linewidths=0, label=lab, zorder=2)
a1.axhline(0, color=QUIET, lw=0.8)
a1.set_xticks(range(len(G))); a1.set_xticklabels(GL, fontsize=7.5)
a1.set_ylabel("Start closure"); a1.set_ylim(-0.65, 1.05)
a1.grid(axis="y", color=GRID, lw=0.8); a1.set_axisbelow(True)
a1.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=1)
a1.set_title("(a) Bound of the first round", fontsize=8.5, loc="left", color=INK)
FL = 0.004
for m in ("ld_ws2", "ld_wsng2"):
    lab, c, mk, _ = S[m]
    d = D[(D.method == m) & D.gap.notna()]
    a2.scatter(d.gap0.clip(lower=FL), d.gap.clip(lower=FL), s=18, marker=mk, color=c, alpha=0.75, linewidths=0, label=lab, zorder=2)
lim = [FL * 0.8, 5]
a2.plot(lim, lim, color=QUIET, lw=0.8, ls="--", zorder=1)
a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlim(lim); a2.set_ylim(lim)
a2.set_xlabel("Gap after 1,800 s, zero start (%)"); a2.set_ylabel("Gap after 1,800 s, learned start (%)")
a2.grid(color=GRID, lw=0.8); a2.set_axisbelow(True)
a2.set_title("(b) Certified gap after the budget", fontsize=8.5, loc="left", color=INK)
for ax in (a1, a2):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
save(fig, "fig_learned_start")

# ============================================================ tuning, trajectories, work
C = {"DE": "#8a8a8a", "LD": "#f47230", "BD": "#257de0"}
M = pd.read_csv(os.path.join(OUT, "merged.csv"))
rng = np.random.default_rng(1)
# ---------------- tuning
SET = [("ld_def", "default\n(10)"), ("ld_t05", "θ₀=0.5"), ("ld_cap60", "cap\n60 s"), ("ld_b20", "bundles\nof 20"), ("ld_b40", "bundles\nof 40"),
       ("bd_def", "default"), ("bd_p10", "phase 1\n10%"), ("bd_noev", "no mean-\ndemand")]
T["grp"] = np.where(T.instance.str.contains("cv0.8"), "stressed, 500", "base, " + T.N.astype(str))
GC = {"base, 500": ("#00b894", "o"), "base, 2000": ("#7a5195", "s"), "stressed, 500": ("#c0392b", "^")}
FL = 1e-3
fig, ax = plt.subplots(figsize=(7.0, 3.1))
rng = np.random.default_rng(1)
for i, (m, lab) in enumerate(SET):
    d = T[T.method == m]
    for g, (c, mk) in GC.items():
        v = d[d.grp == g].gap_pct.clip(lower=FL)
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=20, color=c, marker=mk, alpha=0.8, linewidths=0,
                   label=g.replace("base", "Base").replace("stressed", "Stressed") if i == 0 else None, zorder=2)
    mean = d.gap_pct.mean()
    ax.plot([i - 0.3, i + 0.3], [mean, mean], color=INK, lw=1.6, zorder=3)
    ax.text(i, 12, f"{mean:.2f}", ha="center", fontsize=7.5, color=INK, fontweight="bold" if m in ("ld_b20", "bd_noev") else "normal")
ax.axvline(4.5, color=QUIET, lw=0.8)
ax.text(2, 30, "LD", ha="center", fontsize=8.5, color=INK); ax.text(6, 30, "BD", ha="center", fontsize=8.5, color=INK)
ax.set_yscale("log"); ax.set_ylim(FL * 0.7, 50)
ax.set_xticks(range(len(SET))); ax.set_xticklabels([s[1] for s in SET], fontsize=7.5)
ax.set_ylabel("Certified gap after 1,800 s (%)"); clean(ax)
fig.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "fig_tuning")

# ---------------- trajectories
INST = [("snd_10_60_10_500_rho0.5_seed1", "Base, N = 500"), ("snd_10_60_10_2000_rho0.5_seed1", "Base, N = 2,000"),
        ("snd_10_60_10_5000_rho0.5_seed1", "Base, N = 5,000"), ("snd_10_60_10_500_rho0.5_cv0.8_pen10_cap8_fix2_seed6", "Stressed, N = 500")]
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True, sharey=True)
for ax, (inst, title) in zip(axs.flat, INST):
    for meth, key in (("LD", "ld_b20"), ("BD", "bd_noev")):
        d = H[(H.instance == inst) & (H.method == key)].dropna(subset=["UB"])
        g = (100 * (d.UB - d.LB) / d.UB).clip(lower=FL)
        ax.step(d.time, g, where="post", color=C[meth], lw=1.6, label=meth)
        f = M[(M.instance == inst) & (M.method == meth)].iloc[0]
        gf = max(FL, f.gap_pct)
        ax.plot([d.time.iloc[-1], f.seconds], [g.iloc[-1], gf], color=C[meth], lw=1.0, ls=":")
        ax.scatter([f.seconds], [gf], color=C[meth], s=22, zorder=3)
    f = M[(M.instance == inst) & (M.method == "DE")].iloc[0]
    ax.scatter([f.seconds], [f.gap_pct], color=C["DE"], marker="D", s=22, zorder=3, label="DE (final)")
    ax.set_yscale("log"); ax.set_title(title, fontsize=8.5, loc="left", color=INK); clean(ax, "both")
    ax.set_xlim(0, 1900); ax.set_ylim(FL * 0.7, 40)
for ax in axs[1]: ax.set_xlabel("Wall-clock time (s)")
for ax in axs[:, 0]: ax.set_ylabel("Certified gap (%)")
axs[0, 0].legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout(); save(fig, "fig_trajectories")

# ---------------- work within the budget (base configuration)
B = M[M.config == "base"].copy()
B["share"] = np.where(B.method == "LD", 100 * B.unproved_bundles / (B.bundles * B.iterations), np.nan)
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.7))
Ns = [500, 1000, 2000, 5000]; x = {n: i for i, n in enumerate(Ns)}
for ax, meth, col, lab, c in ((axs[0], "BD", "bundles", "(a) BD: designs\n     evaluated", C["BD"]),
                              (axs[1], "LD", "iterations", "(b) LD: rounds of bundle\n     problems completed", C["LD"]),
                              (axs[2], "LD", "share", "(c) LD: capped bundle\n     problems (%)", C["LD"])):
    d = B[B.method == meth]
    ax.scatter(d.N.map(x) + rng.uniform(-0.12, 0.12, len(d)), d[col], color=c, s=18, alpha=0.75, linewidths=0, zorder=2)
    med = d.groupby("N")[col].median()
    ax.plot([x[n] for n in med.index], med.values, color=c, lw=1.6, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels(["500", "1,000", "2,000", "5,000"], fontsize=7.5); ax.set_xlabel("Scenarios N")
    ax.set_title(lab, fontsize=8, loc="left", color=INK); clean(ax); ax.set_ylim(bottom=0)
fig.tight_layout(); save(fig, "fig_work")

# ============================================================ IDSR
Q = I.rename(columns={})
rng = np.random.default_rng(2)
Q["bd_vs_ld"] = 100 * (Q.bd_ub - Q.ld_ub) / Q.ld_ub
G = [("base", 500), ("base", 1000), ("base", 2000), ("base", 5000), ("stressed", 500)]
GL = ["Base\n500", "Base\n1,000", "Base\n2,000", "Base\n5,000", "Stressed\n500"]
rng = np.random.default_rng(2)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.1))
for col, lab, c, mk, off in (("vs_ld", "IDSR", "#7a5195", "o", -0.12), ("bd_vs_ld", "BD", "#257de0", "s", 0.12)):
    for i, g in enumerate(G):
        v = Q[(Q.cfg == g[0]) & (Q.N == g[1])][col]
        a1.scatter(i + off + rng.uniform(-0.05, 0.05, len(v)), v, s=18, color=c, marker=mk, alpha=0.8, linewidths=0,
                   label=lab if i == 0 else None, zorder=2)
a1.axhline(0, color=QUIET, lw=0.8)
a1.set_yscale("symlog", linthresh=0.05); a1.set_ylim(-3, 3)
a1.set_yticks([-2, -1, -0.1, 0, 0.1, 1, 2]); a1.set_yticklabels(["-2", "-1", "-0.1", "0", "0.1", "1", "2"])
a1.set_ylabel("Design cost relative to LD's design (%)")
a1.set_title("(a) Design quality (below 0: better than LD)", fontsize=8.5, loc="left", color=INK)
a1.legend(frameon=False, fontsize=7.5, loc="upper left")
FL = 0.004
for col, lab, c, mk, off in (("ld_cert_own", "LD's design", "#f47230", "o", -0.12),
                             ("cert_by_ld_eval", "IDSR's design", "#7a5195", "^", 0.12)):
    for i, g in enumerate(G):
        v = Q[(Q.cfg == g[0]) & (Q.N == g[1])][col].clip(lower=FL)
        a2.scatter(i + off + rng.uniform(-0.05, 0.05, len(v)), v, s=18, color=c, marker=mk, alpha=0.8, linewidths=0,
                   label=lab if i == 0 else None, zorder=2)
a2.set_yscale("log"); a2.set_ylabel("Gap to LD's lower bound (%)")
a2.set_title("(b) Certified with LD's bound after 1,800 s", fontsize=8.5, loc="left", color=INK)
a2.legend(frameon=False, fontsize=7.5, loc="upper left")
for ax in (a1, a2):
    ax.set_xticks(range(len(G))); ax.set_xticklabels(GL, fontsize=7.5)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); save(fig, "fig_idsr")
