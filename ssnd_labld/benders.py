"""Multi-cut Benders decomposition for the SND / SSND model with continuous recourse (Gurobi).

Master:   min  F'y + sum_s p_s theta_s,   y binary,  theta_s >= 0,  Benders cuts
Cuts:     theta_s >= Q_s(y_bar) + g_s'(y - y_bar),
          where Q_s is the recourse LP value of scenario s at y_bar and g_s its subgradient in y.
          The recourse LPs are the persistent models of GurobiBackend with y fixed through its
          bounds; the reduced costs of y are a subgradient of the LP value function Q_s, which is
          convex in y, so every cut is valid for all y in [0,1]^n.

Two phases (as in the accelerated Benders literature, e.g. Rahmaniani et al. 2017):
  1. Kelley cutting planes on the LP relaxation of the master (fractional y) until the bound
     stalls or the phase-1 time share is used: cheap, strong cuts at the root.
  2. Branch-and-cut on the master with lazy constraints: at every integer candidate, all
     scenario LPs are solved (in parallel) and violated cuts are added. The full-set cost of each
     candidate is an upper bound, so the incumbent is tracked independently of the master's theta.

Optional "expected-value" strengthening (ev_block=True): the recourse block of the mean-demand
scenario is added to the master with sum_s p_s theta_s >= cost of that block. Valid because the
recourse value is convex in the demand (right-hand side), so Q(y, E d) <= E Q(y, d) (Jensen).
The lower bound is Gurobi's ObjBound of the master, valid also when the time limit stops the search.

Accelerations in the spirit of Rahmaniani, Crainic, Gendreau and Rei (2018, SIAM J. Optim. 28(1)),
both optional and both exact (they change the path of the algorithm, not its bounds):
  * partial decomposition (retain=R > 0): the recourse blocks of R real scenarios, chosen as the
    scenarios closest to the centres of R demand clusters, stay in the master with their own
    probability; their theta is fixed to 0 and they are never cut. The master then "sees" exact
    recourse on representative scenarios, which tightens its LP bound and steers branch-and-cut.
  * in-out stabilisation of phase 1 (inout_alpha in (0,1)): cuts are separated at
    alpha * y_in + (1 - alpha) * y_out, between a stability centre y_in (initially all arcs open) and
    the master LP solution y_out (Ben-Ameur and Neto, 2007; Fischetti, Ljubic and Sinnl, 2017). A cut
    from any point is valid because Q_s is convex in y; when the separated cuts do not cut off
    (y_out, theta_out), the centre moves to the separation point and plain Kelley cuts at y_out are used.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .grb_backend import GurobiBackend, _new_env
from .instance import Scenario, SSNDInstance

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:          # pragma: no cover
    gp = None


@dataclass
class BendersResult:
    lb: float
    ub: float
    y: Optional[Dict[int, float]]
    seconds: float
    proved_optimal: bool
    lp_bound: float                      # master LP bound after phase 1
    phase1_rounds: int
    cuts: int
    candidates: int                      # integer candidates evaluated in phase 2
    history: List[Dict] = field(default_factory=list)
    sub_seconds: float = 0.0             # wall-clock time spent in the scenario LPs (both phases)
    phase1_seconds: float = 0.0          # wall-clock time of phase 1 (master LPs + scenario LPs)

    @property
    def gap(self) -> float:
        return (self.ub - self.lb) / max(abs(self.ub), 1e-9) if np.isfinite(self.ub) else np.inf


def _recourse_and_subgradients(be: GurobiBackend, yv: np.ndarray):
    """Q_s(yv) and subgradients g_s (S x n) from the persistent recourse LPs (parallel threads)."""
    from concurrent.futures import ThreadPoolExecutor
    S, n = len(be.rmodels), len(yv)
    Q, G = np.zeros(S), np.zeros((S, n))

    def work(w):
        for i in range(w, S, be.P):
            m, yy, _, _ = be.rmodels[i]
            yy.LB = yv
            yy.UB = yv
            for attempt in range(3):                 # transient errors (e.g. licence token refresh): retry
                try:
                    m.optimize()
                    break
                except gp.GurobiError as e:
                    if attempt == 2:
                        raise RuntimeError(f"recourse LP {i}: GurobiError {e.errno}: {e.message}") from e
                    time.sleep(2.0 * (attempt + 1))
            if m.Status != GRB.OPTIMAL:
                raise RuntimeError(f"recourse LP {i}: status {m.Status}")
            Q[i] = m.ObjVal
            G[i] = yy.RC

    with ThreadPoolExecutor(max_workers=be.P) as ex:
        list(ex.map(work, range(be.P)))
    return Q, G


def retained_scenarios(inst: SSNDInstance, R: int, seed: int = 0) -> List[int]:
    """Indices of R representative scenarios: the scenario nearest to each centre of a k-means
    clustering of the standardised demand vectors (distinct scenarios)."""
    S = len(inst.scenarios)
    R = int(min(max(R, 0), S))
    if R == 0:
        return []
    D = np.array([[s.demand.get(k.id, 0.0) for k in inst.commodities] for s in inst.scenarios])
    Z = (D - D.mean(0)) / np.maximum(D.std(0), 1e-12)
    if R >= S:
        return list(range(S))
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=R, n_init=4, random_state=seed).fit(Z)
    chosen: List[int] = []
    for c in km.cluster_centers_:
        order = np.argsort(((Z - c) ** 2).sum(axis=1))
        nxt = next(int(i) for i in order if int(i) not in chosen)
        chosen.append(nxt)
    return sorted(chosen)


def solve_benders(inst: SSNDInstance, time_limit: float = 1800.0, threads: int = 8,
                  mip_gap: float = 1e-4, strong_linking: bool = True, ev_block: bool = True,
                  phase1_share: float = 0.25, phase1_max_rounds: int = 200, phase1_tol: float = 1e-5,
                  cut_tol: float = 1e-6, backend: Optional[GurobiBackend] = None,
                  retain: int = 0, inout_alpha: float = 0.0, seed: int = 0,
                  verbose: bool = False) -> BendersResult:
    if gp is None:
        raise ImportError("gurobipy is required")
    t0 = time.time()
    deadline = t0 + time_limit
    own_be = backend is None
    be = backend or GurobiBackend(inst, parallel=threads, strong_linking=strong_linking)
    T = be.T
    S, n = len(inst.scenarios), len(T.sids)
    p = np.array([s.prob for s in inst.scenarios])

    env = _new_env(threads)
    m = gp.Model(env=env)
    y = m.addMVar(n, lb=0.0, ub=1.0, obj=T.F)                 # continuous in phase 1
    th = m.addMVar(S, lb=0.0, obj=p)
    # partial decomposition: exact recourse blocks of R representative scenarios stay in the master
    R = retained_scenarios(inst, retain, seed) if retain > 0 else []
    cut_ok = np.ones(S, dtype=bool)
    kept_cost = []
    for i in R:
        q_i, u_i = T.add_scenario(m, inst.scenarios[i], y, float(p[i]))
        th[int(i)].UB = 0.0
        cut_ok[i] = False
        kept_cost.append(float(p[i]) * ((T.cost * q_i).sum() + T.pen @ u_i))
    if ev_block:
        dbar = {k.id: float(np.mean([s.demand.get(k.id, 0.0) for s in inst.scenarios]))
                for k in inst.commodities}
        sbar = Scenario(id=-1, prob=1.0, demand=dbar, xi={})
        q, u = T.add_scenario(m, sbar, y, 0.0)
        # Jensen on the whole expected recourse: cut scenarios (theta) plus the retained blocks
        m.addConstr(p @ th + gp.quicksum(kept_cost) >= (T.cost * q).sum() + T.pen @ u)
    m.update()

    ncuts = 0
    best_ub, best_y = np.inf, None
    history: List[Dict] = []

    ylist, thlist = y.tolist(), th.tolist()

    def add_cuts(yv, Q, G, theta_val, adder):
        nonlocal ncuts
        added = 0
        rhs0 = Q - G @ yv
        viol = theta_val < Q - cut_tol * np.maximum(1.0, np.abs(Q))
        for s in np.nonzero(viol & cut_ok)[0]:
            nz = np.nonzero(np.abs(G[s]) > 1e-12)[0]
            expr = gp.LinExpr([1.0] + [-float(G[s, j]) for j in nz], [thlist[s]] + [ylist[j] for j in nz])
            adder(expr >= float(rhs0[s]))
            added += 1
        ncuts += added
        return added

    # ---------------- phase 1: Kelley on the LP relaxation
    lp_bound, rounds, stall, p1_eval = -np.inf, 0, 0, 0.0
    t1_end = t0 + phase1_share * time_limit
    y_in = np.ones(n)                                     # stability centre: all arcs open
    sub_time = [0.0]
    while rounds < phase1_max_rounds and time.time() < t1_end:
        m.Params.TimeLimit = max(1.0, t1_end - time.time())
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            break
        rounds += 1
        yv, tv, val = y.X.copy(), th.X.copy(), m.ObjVal
        if time.time() + p1_eval > deadline:
            break
        t_ev = time.time()
        added, kelley = 0, True
        if 0.0 < inout_alpha < 1.0:
            ys = inout_alpha * y_in + (1.0 - inout_alpha) * yv
            Qs, Gs = _recourse_and_subgradients(be, ys)
            # value of the cuts from ys at the current master point yv
            added = add_cuts(yv, Qs + Gs @ (yv - ys), Gs, tv, m.addConstr)
            kelley = added == 0
            if added == 0:
                y_in = ys                                 # no progress from ys: move the centre
        if added == 0:
            Q, G = _recourse_and_subgradients(be, yv)
            added = add_cuts(yv, Q, G, tv, m.addConstr)
        p1_eval = max(p1_eval, time.time() - t_ev)
        sub_time[0] += time.time() - t_ev
        if added == 0:
            lp_bound = val
            break
        # the stall test applies to Kelley rounds only: a stabilised round may leave the LP value unchanged
        # while still moving the cuts towards the in-point, so it must not end phase 1 early
        if kelley:
            stall = stall + 1 if val <= lp_bound + phase1_tol * max(1.0, abs(val)) else 0
        lp_bound = max(lp_bound, val)
        history.append(dict(phase=1, round=rounds, lb=lp_bound, ub=best_ub, time=time.time() - t0))
        if verbose:
            print(f"  benders LP round {rounds}: bound {val:.2f}, cuts {ncuts}", flush=True)
        if stall >= 5:
            break
    if not np.isfinite(lp_bound):
        lp_bound = 0.0

    t_p1 = time.time() - t0
    # ---------------- phase 2: branch-and-cut with lazy cuts
    y.VType = GRB.BINARY
    m.Params.LazyConstraints = 1
    m.Params.MIPGap = mip_gap
    m.Params.TimeLimit = max(1.0, deadline - time.time())
    state = dict(cands=0, eval_s=p1_eval)

    def cb(model, where):
        if where == GRB.Callback.MIP and "error" not in state:   # bound samples for time-gap curves
            t = time.time() - t0
            if t - state.get("last_sample", -1e9) >= 5.0:
                state["last_sample"] = t
                history.append(dict(phase=2, round=state["cands"], lb=max(lp_bound, model.cbGet(GRB.Callback.MIP_OBJBND)),
                                    ub=best_ub, time=t))
            return
        if where != GRB.Callback.MIPSOL or "error" in state:
            return
        try:
            _on_solution(model)
        except Exception as e:                       # never let Gurobi swallow an error: stop and re-raise
            state["error"] = e
            model.terminate()

    def _on_solution(model):
        nonlocal best_ub, best_y
        # an evaluation started too close to the deadline would overrun it: stop the search instead
        if time.time() + state.get("eval_s", 0.0) > deadline:
            model.terminate()
            return
        t_eval = time.time()
        yv = np.round(np.array(model.cbGetSolution(ylist)))
        tv = np.array(model.cbGetSolution(thlist))
        Q, G = _recourse_and_subgradients(be, yv)
        state["eval_s"] = max(state.get("eval_s", 0.0), time.time() - t_eval)
        sub_time[0] += time.time() - t_eval
        state["cands"] += 1
        full = float(T.F @ yv + p @ Q)
        if full < best_ub:
            best_ub, best_y = full, yv.copy()
            history.append(dict(phase=2, round=state["cands"],
                                lb=max(lp_bound, model.cbGet(GRB.Callback.MIPSOL_OBJBND)), ub=best_ub,
                                time=time.time() - t0))
        add_cuts(yv, Q, G, tv, model.cbLazy)

    if verbose:
        m.Params.OutputFlag = 1
    m.optimize(cb)
    if "error" in state:
        m.dispose(); env.dispose()
        if own_be:
            be.close()
        raise state["error"]
    lb = float(m.ObjBound) if m.SolCount > 0 or m.Status == GRB.OPTIMAL else lp_bound
    lb = max(lb, lp_bound)
    proved = m.Status == GRB.OPTIMAL
    # every master incumbent passes the MIPSOL callback (lazy-constraint mode), where it is evaluated on
    # all scenarios, so no final re-evaluation is needed (it cost up to 50 s beyond the budget at N = 5,000)
    history.append(dict(phase=2, round=state["cands"], lb=lb, ub=best_ub, time=time.time() - t0))
    m.dispose(); env.dispose()
    if own_be:
        be.close()
    yd = {a: float(v) for a, v in zip(T.sids, best_y)} if best_y is not None else None
    return BendersResult(lb=lb, ub=best_ub, y=yd, seconds=time.time() - t0, proved_optimal=proved,
                         lp_bound=lp_bound, phase1_rounds=rounds, cuts=ncuts, candidates=state["cands"],
                         history=history, sub_seconds=sub_time[0], phase1_seconds=t_p1)
