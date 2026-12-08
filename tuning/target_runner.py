#!/usr/bin/env python3
"""irace target runner for LD and BD (one run of run_snd.py on one instance).

irace calls:  target_runner.py <config_id> <instance_id> <seed> <instance_file> <param switches...>
The method (ld or bd), the budget and the thread count come from the environment:
    TUNE_METHOD=ld|bd   TUNE_BUDGET=600   TUNE_THREADS=10   TUNE_OUT=tuning/runs
Prints one number, the cost to minimise:
    certified gap in % if the instance is not solved (gap > 0.01%),
    0.01 * seconds / budget if it is solved (always below the gap of any unsolved run),
    100 if no design was found.
"""
import csv
import os
import subprocess
import sys


def main():
    cfg, inst_id, seed, inst = sys.argv[1:5]
    params = sys.argv[5:]
    # "--ev on|off" (BD mean-demand block) is translated to run_snd's flag
    if "--ev" in params:
        i = params.index("--ev")
        val = params[i + 1]
        params = params[:i] + params[i + 2:] + (["--bd-no-ev"] if val == "off" else [])
    method = os.environ.get("TUNE_METHOD", "ld")
    budget = float(os.environ.get("TUNE_BUDGET", "600"))
    threads = os.environ.get("TUNE_THREADS", "10")
    root = os.environ.get("TUNE_OUT", os.path.join("tuning", "runs"))
    out = os.path.join(root, method, f"c{cfg}_i{inst_id}_s{seed}")
    os.makedirs(out, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, "..", "run_snd.py"), "--instances", inst, "--methods", method,
           "--time-limit", str(budget), "--parallel", threads, "--bundle-gap", "1e-4",
           "--seed", str(int(seed) % 100000), "--out", out] + params
    with open(os.path.join(out, "log.txt"), "w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    rows = []
    path = os.path.join(out, "snd.csv")
    if os.path.exists(path):
        with open(path) as f:
            rows = [x for x in csv.DictReader(f) if x["method"].startswith(method)]
    if r.returncode != 0 or not rows:
        print(f"run failed (exit {r.returncode}); see {out}/log.txt", file=sys.stderr)
        sys.exit(1)
    row = rows[-1]
    if row["ub"] == "" or row["gap_pct"] == "":
        print(100.0)
        return
    gap, secs = float(row["gap_pct"]), float(row["seconds"])
    print(0.01 * min(secs, budget) / budget if gap <= 0.01 else gap)


if __name__ == "__main__":
    main()
