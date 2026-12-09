"""Tables and figures for the evaluation on sets A and B.

    python eval/report.py --eval <folder with w0, w1, ...> --out <output folder> [--idsr idsr.csv]

Reads every worker's snd.csv and history.csv, and optionally IDSR results (CSV with columns
instance, ub, seconds; the instance label as in snd.csv). Writes to --out:
  per_instance.csv   one row per instance and method, plus the instance's best bound and best design
                     and the certified gap of the combination (best design of any method, best bound)
  structure.csv      mean gap, solved and mean time per network, variant, N and method
  tab_structure.tex  the same as a LaTeX table (booktabs)
  budget.csv         gap of every method at 60, 300, 900 and 1,800 s, per instance
  fig_budget.pdf     share of instances within 1% and solved against the time budget, per set and method
  fig_structure.pdf  LD's gap minus BD's gap against the instance's LP gap, by capacity and fixed cost
  failed.csv         runs that crashed (e.g. out of memory)
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = ["de", "ld", "bd"]
NAMES = {"de": "DE", "ld": "LD", "bd": "BD", "idsr": "IDSR", "comb": "Combined"}
COLORS = {"de": "#7f7f7f", "ld": "#1f5fa8", "bd": "#c4571b"}
MARKERS = {"de": "s", "ld": "o", "bd": "^"}
BUDGETS = [60, 300, 900, 1800]
SOLVED = 0.01          # certified gap in % at which an instance counts as solved
LABEL = re.compile(r"canad_(r\d+)\.(\d)_N(\d+)_.*_seed(\d+)")


def parse_label(name):
    m = LABEL.match(name)
    if not m:
        return dict(network=None, variant=None, N=None, seed=None, set=None)
    net, var, n, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    return dict(network=net, variant=var, N=n, seed=seed, set="A" if int(net[1:]) < 10 else "B",
                fixed="high" if var in (3, 9) else "low", capacity="tight" if var in (7, 9) else "loose")


def gap(ub, lb):
    if not np.isfinite(ub) or ub <= 0:
        return 100.0
    return max(0.0, 100.0 * (ub - lb) / ub)


def load(folder, name):
    frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(folder, "w*", name)))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def per_instance(snd, idsr):
    snd = snd.copy()
    snd["ub"] = pd.to_numeric(snd["ub"], errors="coerce")
    snd["lb"] = pd.to_numeric(snd["lb"], errors="coerce")
    best_lb = snd.groupby("instance")["lb"].max()
    ubs = [snd.groupby("instance")["ub"].min()]
    if idsr is not None:
        ubs.append(idsr.set_index("instance")["ub"])
    best_ub = pd.concat(ubs, axis=1).min(axis=1)
    rows = []
    for _, r in snd.iterrows():
        d = parse_label(r["instance"])
        d.update(instance=r["instance"], method=r["method"], lb=r["lb"], ub=r["ub"],
                 gap=gap(r["ub"], r["lb"]), solved=int(gap(r["ub"], r["lb"]) <= SOLVED),
                 seconds=float(r["seconds"]), lp_bound=r["lb0"] if r["method"] == "bd" else np.nan)
        rows.append(d)
    df = pd.DataFrame(rows)
    df["best_lb"] = df["instance"].map(best_lb)
    df["best_ub"] = df["instance"].map(best_ub)
    df["comb_gap"] = [gap(u, l) for u, l in zip(df["best_ub"], df["best_lb"])]
    # the LP gap of the instance: Benders' phase-1 bound against the best design found by any method
    lp = df[df["method"] == "bd"].set_index("instance")["lp_bound"].astype(float)
    df["lp_gap"] = [gap(u, lp.get(i, np.nan)) if i in lp.index else np.nan
                    for i, u in zip(df["instance"], df["best_ub"])]
    return df


def structure_table(df, out):
    g = (df.groupby(["set", "network", "variant", "N", "method"])
           .agg(gap=("gap", "mean"), solved=("solved", "sum"), runs=("solved", "size"), seconds=("seconds", "mean"))
           .reset_index())
    g.to_csv(os.path.join(out, "structure.csv"), index=False)
    wide = g.pivot_table(index=["set", "network", "variant", "N"], columns="method",
                         values=["gap", "solved", "seconds"]).reset_index()
    lines = [r"\begin{tabular}{llrrrrrrrrrr}", r"\toprule",
             r" & & & & \multicolumn{3}{c}{Certified gap (\%)} & \multicolumn{3}{c}{Solved} & \multicolumn{2}{c}{Time (s)} \\",
             r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
             r"Set & Network & Var. & \(N\) & DE & LD & BD & DE & LD & BD & LD & BD \\", r"\midrule"]
    for _, r in wide.iterrows():
        def v(k, m, fmt):
            x = r.get((k, m), np.nan)
            return "--" if pd.isna(x) else fmt.format(x)
        lines.append(f"{r[('set', '')]} & {r[('network', '')]} & .{int(r[('variant', '')])} & {int(r[('N', '')])} & "
                     + " & ".join(v("gap", m, "{:.2f}") for m in METHODS) + " & "
                     + " & ".join(v("solved", m, "{:.0f}") for m in METHODS) + " & "
                     + " & ".join(v("seconds", m, "{:.0f}") for m in ("ld", "bd")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_structure.tex"), "w").write("\n".join(lines) + "\n")


def budget_curves(hist, df, out):
    hist = hist.copy()
    hist["LB"] = pd.to_numeric(hist["LB"], errors="coerce").fillna(0.0)
    hist["UB"] = pd.to_numeric(hist["UB"], errors="coerce")
    rows = []
    for (inst, meth), h in hist.groupby(["instance", "method"]):
        for b in BUDGETS:
            hb = h[h["time"] <= b]
            lb = hb["LB"].max() if len(hb) else 0.0
            ub = hb["UB"].min() if len(hb) and hb["UB"].notna().any() else np.inf
            rows.append(dict(instance=inst, method=meth, budget=b, gap=gap(ub, lb), **parse_label(inst)))
    bud = pd.DataFrame(rows)
    bud.to_csv(os.path.join(out, "budget.csv"), index=False)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True, sharey=True)
    for i, s in enumerate(["A", "B"]):
        for j, (thr, title) in enumerate([(1.0, "certified gap at most 1%"), (SOLVED, "solved")]):
            ax = axes[i, j]
            for m in METHODS:
                sub = bud[(bud["set"] == s) & (bud["method"] == m)]
                if sub.empty:
                    continue
                share = sub.groupby("budget")["gap"].apply(lambda x: 100 * (x <= thr).mean())
                ax.plot(share.index, share.values, color=COLORS[m], marker=MARKERS[m], lw=2, ms=6, label=NAMES[m])
            ax.set_xscale("log")
            ax.set_xticks(BUDGETS)
            ax.set_xticklabels([str(b) for b in BUDGETS])
            ax.set_ylim(-3, 103)
            ax.grid(alpha=0.25, lw=0.6)
            ax.set_title(f"Set {s}: {title}", fontsize=9)
            if j == 0:
                ax.set_ylabel("Share of instances (%)")
            if i == 1:
                ax.set_xlabel("Time budget (s)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_budget.pdf"))
    plt.close(fig)


def structure_figure(df, out):
    w = df.pivot_table(index="instance", columns="method", values="gap")
    if not {"ld", "bd"} <= set(w.columns):
        return
    info = df.drop_duplicates("instance").set_index("instance")
    d = pd.DataFrame({"diff": w["ld"] - w["bd"]}).join(info[["lp_gap", "capacity", "fixed", "set"]]).dropna()
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    style = {("loose", "low"): ("#1f5fa8", "o"), ("loose", "high"): ("#1f5fa8", "^"),
             ("tight", "low"): ("#c4571b", "o"), ("tight", "high"): ("#c4571b", "^")}
    for (cap, fix), (c, mk) in style.items():
        sub = d[(d["capacity"] == cap) & (d["fixed"] == fix)]
        ax.scatter(sub["lp_gap"].clip(lower=1e-3), sub["diff"], c=c, marker=mk, s=28, alpha=0.8,
                   edgecolors="white", linewidths=0.5, label=f"{cap} capacity, {fix} fixed cost")
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("LP gap of the instance (%)")
    ax.set_ylabel("Gap of LD minus gap of BD (pp)")
    ax.text(0.99, 0.02, "below 0: LD better", transform=ax.transAxes, ha="right", fontsize=8, color="#444")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_structure.pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--idsr", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    snd, hist = load(a.eval, "snd.csv"), load(a.eval, "history.csv")
    failed = load(a.eval, "failed.csv")
    if not failed.empty:
        failed.to_csv(os.path.join(a.out, "failed.csv"), index=False)
    idsr = pd.read_csv(a.idsr) if a.idsr else None
    df = per_instance(snd, idsr)
    df.to_csv(os.path.join(a.out, "per_instance.csv"), index=False)
    structure_table(df, a.out)
    budget_curves(hist, df, a.out)
    structure_figure(df, a.out)
    s = df.groupby(["set", "method"]).agg(gap=("gap", "mean"), solved=("solved", "sum"), runs=("solved", "size"))
    print(s.to_string())
    comb = df.drop_duplicates("instance").groupby("set")["comb_gap"].mean()
    print("\ncombined strategy (best design, best bound), mean certified gap per set:\n" + comb.to_string())
    print(f"\n{len(failed)} failed runs" if not failed.empty else "\nno failed runs")
    print(f"outputs in {a.out}/")


if __name__ == "__main__":
    main()
