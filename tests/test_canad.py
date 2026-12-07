import math

import numpy as np
import pytest

from ssnd_labld.canad import cheapest_path_costs, read_canad, regions_of, sample_demands, write_stochastic_snd
from ssnd_labld.snd_io import read_snd


def _core(tmp_path):
    # 4 nodes, 6 arcs, 3 commodities, Canad format (1-based nodes, 7 numbers per arc line)
    txt = """ MULTIGEN.DAT:
      4       6       3
1 2 2 30 10 0 0
2 4 2 30 10 0 0
1 3 3 30 12 0 0
3 4 1 30 12 0 0
2 3 1 20 5 0 0
4 1 4 50 8 0 0
1 4 10
2 4 6
3 1 5
"""
    p = tmp_path / "toy.dow"
    p.write_text(txt)
    return str(p)


def test_read_and_paths(tmp_path):
    core = read_canad(_core(tmp_path))
    assert core.n_nodes == 4 and len(core.arcs) == 6 and len(core.commodities) == 3
    sp = cheapest_path_costs(core)
    assert sp[0][3] == pytest.approx(4.0)          # 1->2->4 costs 2+2 (1->3->4 costs 4 too)
    assert sp[2][0] == pytest.approx(5.0)          # 3->4->1 costs 1+4


def test_demand_model_moments():
    from ssnd_labld.canad import CanadCore
    core = CanadCore("x", 6, [(0, 1, 1, 1, 1)], [(0, 5, 10.0), (1, 5, 20.0), (5, 0, 5.0)])
    rng = np.random.default_rng(0)
    D = sample_demands(core, 200000, cv=0.3, rho=0.5, n_factors=2, rng=rng)
    base = np.array([10.0, 20.0, 5.0])
    assert np.allclose(D.mean(0) / base, 1.0, atol=0.01)
    assert np.allclose(D.std(0) / D.mean(0), 0.3, atol=0.01)
    reg = regions_of(core, 2)
    assert reg[0] == reg[1] != reg[2]
    L = np.log(D)
    assert np.corrcoef(L[:, 0], L[:, 1])[0, 1] == pytest.approx(0.5, abs=0.02)
    assert abs(np.corrcoef(L[:, 0], L[:, 2])[0, 1]) < 0.02


def test_write_and_read_snd(tmp_path):
    core = read_canad(_core(tmp_path))
    out = tmp_path / "inst.txt"
    lab = write_stochastic_snd(core, str(out), N=8, seed=3, cv=0.3, rho=0.5, n_factors=2, pen=5.0)
    inst = read_snd(str(out))
    assert inst.meta["label"] == lab and len(inst.scenarios) == 8 and len(inst.arcs) == 6
    assert inst.commodities[0].penalty == pytest.approx(5.0 * 4.0)
    assert inst.meta["cv"] == pytest.approx(0.3) and inst.meta["rho"] == pytest.approx(0.5)
    # same seed -> identical file
    out2 = tmp_path / "inst2.txt"
    write_stochastic_snd(core, str(out2), N=8, seed=3, cv=0.3, rho=0.5, n_factors=2, pen=5.0, label=lab)
    assert out.read_text() == out2.read_text()


def test_generated_instance_solves(tmp_path):
    gp = pytest.importorskip("gurobipy")
    from ssnd_labld.grb_backend import GurobiBackend, solve_de_gurobi
    from ssnd_labld.bundling import stratified_bundles
    core = read_canad(_core(tmp_path))
    out = tmp_path / "inst.txt"
    write_stochastic_snd(core, str(out), N=6, seed=1)
    inst = read_snd(str(out))
    de = solve_de_gurobi(inst, mip_gap=0.0)
    be = GurobiBackend(inst, stratified_bundles(inst, 2, seed=0), parallel=1, bundle_gap=0.0)
    vals = be.solve_bundles(np.zeros((2, len(inst.service_ids))))[0]
    be.close()
    assert vals.sum() <= de.objective + 1e-6


def test_reads_commalab_layout(tmp_path):
    # first lines of r04.5.dow as distributed by CommaLAB (title line, then sizes, then 7-number arc lines)
    p = tmp_path / "r.dow"
    p.write_text(" MULTIGEN.DAT:\n      2      2      1\n       1       2     100     613    3003       1       1\n"
                 "       2       1      54      59    1231       1      16\n       1       2      72\n")
    core = read_canad(str(p))
    assert core.arcs[0] == (0, 1, 100.0, 613.0, 3003.0) and core.commodities == [(0, 1, 72.0)]


def test_bundle_size_scales_with_network(tmp_path):
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("run_snd", "run_snd.py")
    rs = importlib.util.module_from_spec(spec); sys.argv = ["x"]; spec.loader.exec_module(rs)
    core = read_canad(_core(tmp_path))                        # 6 arcs x 3 commodities = 18 flow vars / scenario
    out = tmp_path / "i.txt"; write_stochastic_snd(core, str(out), N=10, seed=1)
    inst = read_snd(str(out))
    assert rs.bundle_size_for(inst, 20) == 20                 # fixed size unchanged
    assert rs.bundle_size_for(inst, 20, 180) == 10            # 180 / 18
    assert rs.bundle_size_for(inst, 20, 5) == 1               # never below one scenario
