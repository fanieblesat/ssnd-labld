import numpy as np
import pytest

from ssnd_labld import BundledLagrangian, get_solver, solve_deterministic_equivalent, stratified_bundles
from ssnd_labld.instance import Arc, Commodity, Scenario, SSNDInstance
from ssnd_labld.snd_io import read_snd, write_snd

gp = pytest.importorskip("gurobipy")


def _small_snd(N=6, seed=0):
    rng = np.random.default_rng(seed)
    nodes = [str(i) for i in range(4)]
    pairs = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (3, 0), (2, 0), (0, 3)]
    arcs = [Arc(id=i, tail=str(a), head=str(b), is_service=True, mode="arc", F=float(rng.uniform(50, 120)),
                U=float(rng.uniform(8, 15)), c=float(rng.uniform(1, 4))) for i, (a, b) in enumerate(pairs)]
    comms = [Commodity(id=0, origin="0", dest="3", penalty=40.0, nominal_demand=10.0),
             Commodity(id=1, origin="1", dest="0", penalty=30.0, nominal_demand=6.0)]
    scens = [Scenario(id=i, prob=1.0 / N, demand={0: float(rng.uniform(4, 16)), 1: float(rng.uniform(2, 10))}, xi={})
             for i in range(N)]
    return SSNDInstance(name="small_snd", nodes=nodes, arcs=arcs, commodities=comms, scenarios=scens)


def _gurobi_ok():
    try:
        e = gp.Env(); e.dispose(); return True
    except Exception:
        return False


def test_snd_roundtrip(tmp_path):
    inst = _small_snd()
    p = tmp_path / "snd_small.txt"
    write_snd(inst, str(p))
    back = read_snd(str(p))
    assert len(back.arcs) == 8 and len(back.scenarios) == 6
    assert abs(back.arcs[3].F - inst.arcs[3].F) < 1e-9
    assert abs(back.scenarios[5].demand[1] - inst.scenarios[5].demand[1]) < 1e-9


@pytest.mark.skipif(not _gurobi_ok(), reason="Gurobi not available")
def test_backend_matches_pulp_and_bounds_are_valid():
    from ssnd_labld.grb_backend import GurobiBackend, solve_de_gurobi
    inst = _small_snd()
    de_pulp = solve_deterministic_equivalent(inst, get_solver("HiGHS"))
    de_fast = solve_de_gurobi(inst, threads=1, mip_gap=1e-9)
    assert abs(de_pulp.objective - de_fast.objective) < 1e-4 * abs(de_pulp.objective)
    be = GurobiBackend(inst, parallel=2)
    # recourse evaluation equals the DE objective at the optimal design
    ev = be.evaluate_design(de_fast.y)
    assert abs(ev.expected_total_cost - de_fast.objective) < 1e-4 * abs(de_fast.objective)
    B = stratified_bundles(inst, 3, seed=0, evaluator=be.evaluate_design)
    be.set_bundles(B)
    ld = BundledLagrangian(inst, B, max_iter=15, parallel=2, verbose=False, backend=be)
    r = ld.run()
    tol = 1e-6 * abs(de_fast.objective)
    assert r.best_lb <= de_fast.objective + tol and de_fast.objective <= r.best_ub + tol
    be.close()


@pytest.mark.skipif(not _gurobi_ok(), reason="Gurobi not available")
def test_deadline_keeps_bounds_valid():
    """A deadline that expires inside an iteration discards that iteration; bounds stay valid."""
    import time
    from ssnd_labld.grb_backend import GurobiBackend, solve_de_gurobi
    inst = _small_snd(N=8, seed=1)
    de = solve_de_gurobi(inst, threads=1, mip_gap=1e-9)
    be = GurobiBackend(inst, parallel=2)
    B = stratified_bundles(inst, 4, seed=0, evaluator=be.evaluate_design)
    be.set_bundles(B)
    lam = np.zeros((4, len(inst.service_ids)))
    vals, ys, proved, complete = be.solve_bundles(lam, deadline=time.time() - 1.0)
    assert not complete
    ld = BundledLagrangian(inst, B, max_iter=10000, time_limit=0.3, parallel=2, backend=be)
    r = ld.run()
    tol = 1e-6 * abs(de.objective)
    assert r.best_lb <= de.objective + tol and de.objective <= r.best_ub + tol
    assert r.seconds < 5.0
    be.close()


@pytest.mark.skipif(not _gurobi_ok(), reason="Gurobi not available")
@pytest.mark.parametrize("ev_block", [False, True])
def test_benders_matches_de(ev_block):
    from ssnd_labld.benders import _recourse_and_subgradients, solve_benders
    from ssnd_labld.grb_backend import GurobiBackend, solve_de_gurobi
    inst = _small_snd(N=12, seed=2)
    de = solve_de_gurobi(inst, threads=1, mip_gap=1e-9)
    be = GurobiBackend(inst, parallel=2)
    # cuts are valid: Q_s(y') >= Q_s(y) + g_s'(y' - y) for random y, y' in [0,1]^n
    rng = np.random.default_rng(0)
    n = len(inst.service_ids)
    for _ in range(5):
        y0, y1 = rng.uniform(size=n), rng.uniform(size=n)
        Q0, G0 = _recourse_and_subgradients(be, y0)
        Q1, _ = _recourse_and_subgradients(be, y1)
        assert np.all(Q1 >= Q0 + G0 @ (y1 - y0) - 1e-6 * np.maximum(1, np.abs(Q1)))
    r = solve_benders(inst, time_limit=60, threads=2, mip_gap=1e-9, ev_block=ev_block, backend=be)
    tol = 1e-5 * abs(de.objective)
    assert r.proved_optimal
    assert abs(r.ub - de.objective) <= tol and r.lb <= de.objective + tol
    assert r.lp_bound <= de.objective + tol
    be.close()


@pytest.mark.skipif(not _gurobi_ok(), reason="Gurobi not available")
def test_resolve_bundles_keeps_valid_bounds():
    """More time for capped bundle MILPs: bounds stay valid lower bounds and the result is consistent."""
    from ssnd_labld.grb_backend import GurobiBackend, solve_de_gurobi
    inst = _small_snd(N=8, seed=4)
    de = solve_de_gurobi(inst, threads=1, mip_gap=1e-9)
    be = GurobiBackend(inst, parallel=2, bundle_time_limit=1e-3)
    B = stratified_bundles(inst, 2, seed=0, evaluator=be.evaluate_design)
    be.set_bundles(B)
    lam = np.zeros((2, len(inst.service_ids)))
    v0, _, _, _ = be.solve_bundles(lam)
    be.bundle_time_limit = 60
    v1, ys, proved = be.resolve_bundles([0, 1])
    tol = 1e-6 * abs(de.objective)
    assert np.maximum(v0, v1).sum() <= de.objective + tol
    assert proved.all() and ys.shape == (2, len(inst.service_ids))
    be.close()


@pytest.mark.skipif(not _gurobi_ok(), reason="Gurobi not available")
def test_start_from_given_multipliers():
    """Restarting from a run's final multipliers without the zero guard gives a valid bound at least as
    good as that run's (same bundles, exact bundle solves)."""
    from ssnd_labld.grb_backend import GurobiBackend, solve_de_gurobi
    inst = _small_snd(N=12, seed=5)
    de = solve_de_gurobi(inst, threads=1, mip_gap=1e-9)
    be = GurobiBackend(inst, parallel=2)
    B = stratified_bundles(inst, 4, seed=0, evaluator=be.evaluate_design)
    be.set_bundles(B)
    r1 = BundledLagrangian(inst, B, max_iter=15, parallel=2, backend=be).run()
    r2 = BundledLagrangian(inst, B, max_iter=1, parallel=2, backend=be).run(
        candidates=[r1.lam_final], candidate_names=["given"], include_zero=False)
    tol = 1e-6 * abs(de.objective)
    assert r2.start_source == "given"
    assert r2.best_lb >= r1.best_lb - tol and r2.best_lb <= de.objective + tol
    be.close()


@pytest.mark.skipif(not _gurobi_ok(), reason="Gurobi not available")
def test_bundle_lp_designs_are_relaxations():
    """Bundle LP values are lower bounds on the bundle MILP values; designs are fractional in [0, 1]."""
    from ssnd_labld.grb_backend import GurobiBackend
    inst = _small_snd(N=12, seed=6)
    be = GurobiBackend(inst, parallel=2)
    B = stratified_bundles(inst, 3, seed=0, evaluator=be.evaluate_design)
    be.set_bundles(B)
    lp, ys = be.bundle_lp_designs()
    lam = np.zeros((3, len(inst.service_ids)))
    milp, _, proved, _ = be.solve_bundles(lam)
    assert proved.all() and np.all(lp <= milp + 1e-6 * np.maximum(1, np.abs(milp)))
    assert ys.shape == (3, len(inst.service_ids)) and ys.min() >= -1e-9 and ys.max() <= 1 + 1e-9
    be.close()


@pytest.mark.skipif(not _gurobi_ok(), reason="Gurobi not available")
def test_train_one_backend_at_a_time(tmp_path, monkeypatch):
    """Policy training: skips cases without headroom, keeps at most one backend alive, saves a policy."""
    import csv
    import pickle
    import sys
    import snd_learning
    from ssnd_labld import grb_backend

    paths, rows = [], []
    for k, (seed, head) in enumerate([(0, 50.0), (1, 0.0)]):
        inst = _small_snd(N=8, seed=seed)
        inst.name = f"small_snd_{k}"
        p = tmp_path / f"snd_{k}.txt"
        write_snd(inst, str(p))
        name = read_snd(str(p)).meta.get("label")
        de = grb_backend.solve_de_gurobi(inst, mip_gap=0.0)
        be = grb_backend.GurobiBackend(inst, stratified_bundles(inst, 2, seed=0), parallel=2, bundle_gap=0.0)
        L0 = float(be.solve_bundles(np.zeros((2, len(inst.service_ids))))[0].sum())
        be.close()
        rows.append(dict(instance=name, method="ld_b20", lb0=L0, lb=L0 + head))
        paths.append(str(p))
    csvp = tmp_path / "long.csv"
    with open(csvp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    alive, peak = [0], [0]
    orig_init, orig_close = grb_backend.GurobiBackend.__init__, grb_backend.GurobiBackend.close

    def init(self, *a, **k):
        orig_init(self, *a, **k); alive[0] += 1; peak[0] = max(peak[0], alive[0])

    def close(self):
        orig_close(self); alive[0] -= 1

    monkeypatch.setattr(grb_backend.GurobiBackend, "__init__", init)
    monkeypatch.setattr(grb_backend.GurobiBackend, "close", close)
    out = tmp_path / "pol.pkl"
    monkeypatch.setattr(sys, "argv", ["snd_learning.py", "train", "--instances", *paths, "--long-csv", str(csvp),
                                      "--long-method", "ld_b20", "--bundle-size", "4", "--parallel", "2",
                                      "--bundle-time-limit", "10", "--max-evals", "4", "--out", str(out)])
    snd_learning.main()
    assert peak[0] == 1 and alive[0] == 0
    meta = pickle.load(open(out, "rb"))["meta"]["info"]
    assert meta["train_cases"] == 1 and meta["train_instances"] == ["small_snd_0"]


@pytest.mark.skipif(not _gurobi_ok(), reason="Gurobi not available")
@pytest.mark.parametrize("retain,inout,ev", [(2, 0.0, False), (0, 0.5, False), (3, 0.5, True)])
def test_accelerated_benders_matches_de(retain, inout, ev):
    """Partial decomposition and in-out stabilisation change the path, not the optimum or the bounds."""
    from ssnd_labld.benders import retained_scenarios, solve_benders
    from ssnd_labld.grb_backend import GurobiBackend, solve_de_gurobi
    inst = _small_snd(N=12, seed=2)
    de = solve_de_gurobi(inst, threads=1, mip_gap=1e-9)
    R = retained_scenarios(inst, retain, seed=0)
    assert len(R) == len(set(R)) == retain
    be = GurobiBackend(inst, parallel=2)
    r = solve_benders(inst, time_limit=60, threads=2, mip_gap=1e-9, ev_block=ev, backend=be,
                      retain=retain, inout_alpha=inout)
    be.close()
    tol = 1e-5 * abs(de.objective)
    assert r.proved_optimal
    assert abs(r.ub - de.objective) <= tol and r.lb <= de.objective + tol
    assert r.lp_bound <= de.objective + tol
