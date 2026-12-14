"""Value of the stochastic solution (VSS) for the evaluation instances.

For every instance: solve the expected-value problem (one scenario with the mean demand of all
scenarios) with Gurobi, evaluate its design on all scenarios (EEV), and record both. The VSS of an
instance is EEV minus the cost of the best stochastic design found by any method, which eval/report.py
adds from the evaluation results.

    python eval/vss.py --instances /data/eval/A.txt /data/eval/B.txt --out /results/vss/vss.csv --threads 4

Designs are evaluated in chunks of scenarios, so that memory stays small even with 5,000 scenarios.
Finished instances are skipped, so the run can be restarted.
"""
import argparse
import csv
import dataclasses
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ssnd_labld.grb_backend import GurobiBackend, solve_de_gurobi  # noqa: E402
from ssnd_labld.instance import Scenario  # noqa: E402
from ssnd_labld.snd_io import read_snd  # noqa: E402

COLS = ["instance", "N", "ev_obj", "ev_bound", "ev_proved", "eev", "ev_open", "ev_seconds", "eval_seconds"]


def mean_scenario(inst):
    S = inst.scenarios
    dem = {k: sum(s.prob * s.demand.get(k, 0.0) for s in S) for k in S[0].demand}
    xi = {a: sum(s.prob * s.xi.get(a, 1.0) for s in S) for a in S[0].xi}
    return Scenario(id=0, prob=1.0, demand=dem, xi=xi, regime="mean")


def evaluate(inst, y, threads, chunk):
    """Expected total cost of design y over all scenarios, evaluated chunk by chunk."""
    fixed, rec = None, 0.0
    S = inst.scenarios
    for i in range(0, len(S), chunk):
        sub = dataclasses.replace(inst, scenarios=S[i:i + chunk])      # original probabilities kept
        be = GurobiBackend(sub, parallel=threads, build_recourse=True)
        ev = be.evaluate_design(y)
        be.close()
        rec += ev.expected_recourse
        fixed = ev.fixed_cost
    return fixed + rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+", required=True, help="files listing instance paths")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ev-time", type=float, default=600.0, help="time limit of the expected-value problem (s)")
    ap.add_argument("--chunk", type=int, default=250)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {r["instance"] for r in csv.DictReader(f)}
    paths = [l.strip() for f in a.instances for l in open(f) if l.strip().endswith(".txt")]
    print(f"{len(paths)} instances, {len(done)} done", flush=True)
    for k, path in enumerate(paths):
        name = os.path.basename(path)[:-4]
        if name in done:
            continue
        inst = read_snd(path)
        t0 = time.time()
        ev_inst = dataclasses.replace(inst, scenarios=[mean_scenario(inst)])
        r = solve_de_gurobi(ev_inst, time_limit=a.ev_time, threads=a.threads)
        t1 = time.time()
        eev = evaluate(inst, r.y, a.threads, a.chunk)
        t2 = time.time()
        row = dict(instance=name, N=len(inst.scenarios), ev_obj=round(r.objective, 4),
                   ev_bound=round(r.bound, 4) if r.bound is not None else "", ev_proved=int(r.proved_optimal),
                   eev=round(eev, 4), ev_open=sum(1 for v in r.y.values() if v > 0.5),
                   ev_seconds=round(t1 - t0, 1), eval_seconds=round(t2 - t1, 1))
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"[{k + 1}/{len(paths)}] {name}: EV {r.objective:.1f}  EEV {eev:.1f}  "
              f"({t1 - t0:.0f}s + {t2 - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
