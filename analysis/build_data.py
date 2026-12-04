"""Derived tables of the paper and every number quoted in its text.

    python analysis/build_data.py            (from the repository root)

Writes analysis/out/{merged,ld_decomp,bundling,learned_start,idsr}.csv and prints the numbers
quoted in Sections 6.1-6.6, grouped by section.
"""
import os

import numpy as np
import pandas as pd

from common import INPUTS, METHOD, OUT, config_of, seed_of

pd.set_option("display.width", 200)


def section(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


# ------------------------------------------------------------------------------ evaluation (DE, LD, BD)
de = pd.read_csv(INPUTS["de"])
ldbd = pd.read_csv(INPUTS["ldbd"])
M = pd.concat([de[de.method == "de"], ldbd[ldbd.method.isin(["ld_b20", "bd_noev"])]])
M = M.drop_duplicates(["instance", "method"], keep="last")
M["method"] = M.method.map(METHOD)
M["config"], M["seed"] = M.instance.map(config_of), M.instance.map(seed_of)
M["gap"] = M.gap_pct
M["solved"] = (M.gap <= 0.01) | (M.proved == 1)
assert len(M) == 90, f"expected 90 runs (30 instances x 3 methods), found {len(M)}"
M.to_csv(os.path.join(OUT, "merged.csv"), index=False)

section("6.1 Comparison of the methods (Table: main)")
print(M.groupby(["config", "N", "method"]).agg(gap=("gap", "mean"), solved=("solved", "sum"),
                                                time=("seconds", "mean")).unstack().round(2))
w = M.pivot(index="instance", columns="method", values="gap")
w["N"] = [M[M.instance == i].N.iloc[0] for i in w.index]
w["config"] = [config_of(i) for i in w.index]
w["best"] = w[["DE", "LD", "BD"]].idxmin(axis=1)
print("best method per group (smallest certified gap):")
print(w.groupby(["config", "N"]).best.value_counts().unstack(fill_value=0))
print("largest wall-clock time per method:", M.groupby("method").seconds.max().to_dict())

# LD bound decomposition (bound at zero multipliers vs final bound, against the best design of DE/LD/BD)
best_ub = M.groupby("instance").ub.min()
L = M[M.method == "LD"].copy()
L["best_ub"] = L.instance.map(best_ub)
L["gap0"] = 100 * (L.best_ub - L.lb0) / L.best_ub
L["gapf"] = 100 * (L.best_ub - L.lb) / L.best_ub
L["closed"] = (L.gap0 - L.gapf) / L.gap0
L.to_csv(os.path.join(OUT, "ld_decomp.csv"), index=False)
section("6.5 Where the bound comes from")
g = L.groupby(["config", "N"])[["gap0", "gapf"]].mean()
g["closed_by_multipliers"] = (g.gap0 - g.gapf) / g.gap0
print(g.round(3))
print("LD iterations at N=5000:", sorted(L[L.N == 5000].iterations.astype(int).tolist()))
B_ = M[(M.method == "BD") & (M.config == "base")]
print("BD designs evaluated (mean) by N:", B_.groupby("N").bundles.mean().round(0).to_dict(),
      " cuts (mean):", B_.groupby("N").unproved_bundles.mean().round(0).to_dict())
Lb = L[L.config == "base"].copy()
Lb["capped_share"] = 100 * Lb.unproved_bundles / (Lb.bundles * Lb.iterations)
print("LD rounds (median) by N:", Lb.groupby("N").iterations.median().to_dict(),
      " capped bundle problems % (median):", Lb.groupby("N").capped_share.median().round(1).to_dict())

# ------------------------------------------------------------------------------ learning runs
LR = pd.read_csv(INPUTS["learn"])
LR["config"], LR["seed"] = LR.instance.map(config_of), LR.instance.map(seed_of)
all_ub = pd.concat([M[["instance", "ub"]], LR[["instance", "ub"]]]).dropna().groupby("instance").ub.min()
all_lb = pd.concat([M[["instance", "lb"]], LR[["instance", "lb"]]]).groupby("instance").lb.max()

# ------------------------------------------------------------------------------ bundling study
B = pd.read_csv(INPUTS["bundling"])
B["config"], B["seed"] = B.instance.map(config_of), B.instance.map(seed_of)
B["ubstar"] = B.instance.map(all_ub)
B["gap0"] = 100 * (B.ubstar - B.L0) / B.ubstar
B["grp"] = B.config + B.N.astype(str)
B["rule"] = B.partition.str.replace(r"random\d", "random", regex=True)
B["regret"] = 100 * (B.groupby("instance").L0.transform("max") - B.L0) / B.ubstar
B.to_csv(os.path.join(OUT, "bundling.csv"), index=False)
section("6.3 Bundling")
print("mean gap at zero multipliers (%) by rule:\n", B.groupby(["grp", "rule"]).gap0.mean().unstack().round(3))
print("mean seconds per round by rule:\n", B.groupby(["grp", "rule"]).seconds.mean().unstack().round(0))
wb = B.pivot(index="instance", columns="partition", values="L0")
rnd = wb[["random1", "random2", "random3"]]
for r in ("strat_feat", "strat_cost"):
    print(f"{r}: above mean of random on {(wb[r] > rnd.mean(axis=1)).sum()}/{len(wb)}, "
          f"above all three on {(wb[r] > rnd.max(axis=1)).sum()}")
print("best of the seven partitions:", wb.idxmax(axis=1).value_counts().to_dict())
print("regret of strat_cost (pp), mean / max:",
      B[B.partition == "strat_cost"].groupby("grp").regret.agg(["mean", "max"]).round(3).to_dict())

# ------------------------------------------------------------------------------ learned start, oracle
z = M[M.method == "LD"].set_index("instance")
rows = []
for _, r in LR[LR.method.isin(["ld_ws2", "ld_wsng2", "ld_oracle", "ld_long"])].iterrows():
    if r.instance not in z.index:
        continue
    q = z.loc[r.instance]
    rows.append(dict(method=r.method, instance=r.instance, config=r.config, N=r.N, seed=r.seed, gap=r.gap_pct,
                     gap0=q.gap_pct, lb=r.lb, lbz=q.lb, lb0=r.lb0, lb0z=q.lb0, ub=r.ub, ubz=q.ub, t=r.seconds,
                     tz=q.seconds, it=r.iterations, itz=q.iterations,
                     solved=bool(r.gap_pct <= 0.01) if r.gap_pct == r.gap_pct else False, solvedz=q.gap_pct <= 0.01))
W = pd.DataFrame(rows)
W["LBs"] = W.instance.map(all_lb)
W["clos"] = (W.lb0 - W.lb0z) / (W.LBs - W.lb0z)
W["rounds"] = W.it + (W.method == "ld_ws2").astype(int)     # the guard solves one extra round
W.to_csv(os.path.join(OUT, "learned_start.csv"), index=False)
section("6.4 Learned start and oracle diagnostic")
for (c, n), d in W[W.method == "ld_ws2"].groupby(["config", "N"]):
    u = W[(W.method == "ld_wsng2") & (W.config == c) & (W.N == n)]
    ok = d.clos.replace(-np.inf, np.nan).dropna()
    print(f"{c:8s} {n:5d} closure guarded mean {ok.mean():.2f} (positive {(d.clos > 0).sum()}/{len(d)})"
          + (f", unguarded mean {u.clos.mean():.2f} (positive {(u.clos > 0).sum()}/{len(u)})" if len(u) else "")
          + f" | gap zero {d.gap0.mean():.3f} guarded {d.gap.mean():.3f}"
          + (f" unguarded {u.gap.mean():.3f}" if len(u) else "")
          + f" | solved zero {d.solvedz.sum()} guarded {d.solved.sum()}" + (f" unguarded {u.solved.sum()}" if len(u) else ""))
for m in ("ld_ws2", "ld_wsng2"):
    d = W[(W.method == m) & W.solved & W.solvedz]
    print(f"{m}: rounds on instances certified by both: {list(zip(d.config, d.N, d.seed, d.rounds, d.itz.astype(int)))}")
o = W[W.method == "ld_oracle"]
print("oracle (N=1000): closure", o.clos.round(2).tolist())
for s in sorted(o.seed):
    T0 = int(z.loc[o[o.seed == s].instance.iloc[0]].iterations)
    To = int(o[o.seed == s].rounds.iloc[0])
    ws = W[(W.method == "ld_ws2") & (W.config == "base") & (W.N == 1000) & (W.seed == s)].iloc[0]
    if o[o.seed == s].solved.iloc[0] and ws.solved and ws.solvedz:
        H = (T0 - To) / T0
        print(f"  seed {s}: T(0)={T0} T(oracle)={To} T(learned)={int(ws.rounds)}  H={H:.2f}  OHC={(T0 - ws.rounds) / (T0 - To):.2f}")
    else:
        print(f"  seed {s}: not certified by all three; gaps zero {ws.gap0:.4f} oracle {o[o.seed == s].gap.iloc[0]:.4f}")
print("largest time of a learned-start run:", W[W.method.isin(["ld_ws2", "ld_wsng2"])].t.max())

# ------------------------------------------------------------------------------ IDSR
section("6.2 Designs from scenario reduction (IDSR)")
rows = []
for cfg in ("base", "stressed"):
    for _, r in pd.read_csv(INPUTS[f"idsr_{cfg}"]).iterrows():
        n, s = r.instance.split("_")[4], seed_of(r.instance)
        lab = f"snd_10_60_10_{n}_rho0.5_seed{s}" if cfg == "base" else f"snd_10_60_10_{n}_rho0.5_cv0.8_pen10_cap8_fix2_seed{s}"
        m = M[M.instance == lab].set_index("method")
        rows.append(dict(cfg=cfg, N=int(n), seed=s, instance=lab, idsr=r.full_set_cost, t=r.total_seconds,
                         ld_ub=m.loc["LD", "ub"], bd_ub=m.loc["BD", "ub"], ld_lb=m.loc["LD", "lb"],
                         best_other=m.ub.min()))
I = pd.DataFrame(rows)
I["vs_best_other"] = 100 * (I.idsr - I.best_other) / I.best_other
I["vs_ld"] = 100 * (I.idsr - I.ld_ub) / I.ld_ub
I["bd_vs_ld"] = 100 * (I.bd_ub - I.ld_ub) / I.ld_ub
I["ld_cert_own"] = 100 * (I.ld_ub - I.ld_lb) / I.ld_ub
I["cert_by_ld_eval"] = 100 * (I.idsr - I.ld_lb) / I.idsr
I.to_csv(os.path.join(OUT, "idsr.csv"), index=False)
tol = 1e-6
for (c, n), d in I.groupby(["cfg", "N"]):
    print(f"{c:8s} {n:5d} vs best of DE/LD/BD: better {(d.vs_best_other < -tol).sum()} equal "
          f"{(d.vs_best_other.abs() <= tol).sum()} worse {(d.vs_best_other > tol).sum()} | gap to LD bound: LD design "
          f"{d.ld_cert_own.mean():.2f} IDSR design {d.cert_by_ld_eval.mean():.2f} | IDSR time median "
          f"{d.t.median():.0f} ({d.t.min():.0f}-{d.t.max():.0f})")
print("IDSR vs LD's design: better", (I.vs_ld < -tol).sum(), "equal", (I.vs_ld.abs() <= tol).sum(),
      "worse", (I.vs_ld > tol).sum())
print("IDSR designs within 0.01% of LD's bound:", (I.cert_by_ld_eval <= 0.01).sum())
print("better/worse margins (%):", I[I.vs_best_other < -tol].vs_best_other.round(3).tolist(),
      I[I.vs_best_other > tol].vs_best_other.round(3).tolist())
