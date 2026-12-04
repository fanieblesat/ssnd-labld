"""Evaluate IDSR designs with our model and evaluator.

IDSR's trace files store the selected scenarios and their weights, not the design. For every trace,
this script solves the reduced problem (the selected scenarios with IDSR's weights) with our extensive
form to the same gap as IDSR's final solve (1e-4), checks that its objective matches IDSR's reduced
objective, and evaluates the design on all scenarios with our evaluator.

    python eval_idsr.py --runs ~/ssnd_labld/idsr_runs --out results/idsr/idsr_eval.csv

Expects the layout of run_idsr_all.sh: <runs>/base/{idsr.csv,results/*.json} and <runs>/stressed/...
Instance files are located as in phase_eval.sh. Finished rows are skipped.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import glob
import json
import os
import time

from ssnd_labld.grb_backend import GurobiBackend, solve_de_gurobi
from ssnd_labld.snd_io import read_snd

COLS = ["config", "label", "idsr_instance", "N", "k", "scenario_offset", "idsr_reduced_obj", "our_reduced_obj",
        "reduced_rel_diff", "idsr_full_cost", "our_full_cost", "full_rel_diff", "idsr_seconds",
        "resolve_seconds", "eval_seconds"]


def find_instance(name: str, config: str, roots):
    sub = "scaling" if config == "base" else "main"
    for r in roots:
        hits = [p for p in glob.glob(os.path.join(r, "**", name + ".txt"), recursive=True) if f"/{sub}/" in p]
        if hits:
            return sorted(hits)[0]
    raise SystemExit(f"instance {name} ({config}) not found under {roots}")


def idsr_seconds(folder: str, name: str):
    path = os.path.join(folder, "idsr.csv")
    if not os.path.exists(path):
        return ""
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["instance"] == name and r["method"] == "IDSR"]
    return rows[-1]["total_seconds"] if rows else ""


def reduced_instance(inst, idx, weights):
    tot = float(sum(weights))
    scen = [dataclasses.replace(inst.scenarios[i], prob=float(w) / tot) for i, w in zip(idx, weights)]
    return dataclasses.replace(inst, scenarios=scen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--roots", nargs="+", default=[os.path.expanduser("~/ssnd_labld/snd_extra"),
                                                    os.path.expanduser("~/ssnd_labld/idsr/instances/snd")])
    ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(r["config"], r["idsr_instance"]) for r in csv.DictReader(f)}
    for config in ("base", "stressed"):
        folder = os.path.join(a.runs, config)
        for tr in sorted(glob.glob(os.path.join(folder, "results", "idsr_trace_snd_*.json"))):
            d = json.load(open(tr))
            name = d["instance"]
            if (config, name) in done:
                continue
            inst = read_snd(find_instance(name, config, a.roots))
            sel, w = list(d["selected_scenarios"]), list(d["selected_weights"])
            target = float(d["final_reduced_objective"])
            # scenario numbering: try 0-based first, then 1-based; keep the one that reproduces IDSR's objective
            best = None
            for off in (0, 1):
                idx = [int(s) - off for s in sel]
                if min(idx) < 0 or max(idx) >= len(inst.scenarios):
                    continue
                t0 = time.time()
                r = solve_de_gurobi(reduced_instance(inst, idx, w), threads=a.threads, mip_gap=1e-4)
                diff = abs(r.objective - target) / abs(target)
                cand = (diff, off, r, time.time() - t0)
                if best is None or diff < best[0]:
                    best = cand
                if diff < 1e-3:
                    break
            diff, off, r, t_res = best
            t0 = time.time()
            be = GurobiBackend(inst, parallel=a.threads, verbose=False)
            ev = be.evaluate_design(r.y)
            be.close()
            full = float(ev.expected_total_cost)
            row = dict(config=config, label=inst.meta.get("label"), idsr_instance=name, N=len(inst.scenarios),
                       k=d["k"], scenario_offset=off, idsr_reduced_obj=round(target, 4),
                       our_reduced_obj=round(r.objective, 4), reduced_rel_diff=f"{diff:.2e}",
                       idsr_full_cost=round(float(d["final_full_set_cost"]), 4), our_full_cost=round(full, 4),
                       full_rel_diff=f"{abs(full - d['final_full_set_cost']) / abs(full):.2e}",
                       idsr_seconds=idsr_seconds(folder, name), resolve_seconds=round(t_res, 1),
                       eval_seconds=round(time.time() - t0, 1))
            new = not os.path.exists(a.out)
            with open(a.out, "a", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=COLS)
                if new:
                    wr.writeheader()
                wr.writerow(row)
            print(f"{config:8s} {row['label']}: reduced diff {row['reduced_rel_diff']}  "
                  f"full IDSR {row['idsr_full_cost']:.2f} ours {row['our_full_cost']:.2f} "
                  f"(diff {row['full_rel_diff']})", flush=True)


if __name__ == "__main__":
    main()
