"""One evaluation worker: runs every K-th job of the job list with run_snd.py.

    python eval/worker.py --jobs /data/eval/jobs.txt --k 0 --K 3 --threads 4 --out /results/eval
Each worker writes to <out>/w<k>/ (snd.csv, history.csv, designs.json, bd_stats.csv, logs/) and can be
restarted: jobs already in its snd.csv or in its failed.csv are skipped. A job that crashes (e.g. out of
memory) is recorded in failed.csv with its exit code and is not retried.
Method settings: DE has none; LD and BD read their flags from eval/config_ld.txt and eval/config_bd.txt
(the configurations selected by irace).
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = ["--time-limit", os.environ.get("EVAL_BUDGET", "1800"), "--bundle-gap", "1e-4", "--seed", "0"]


def done_pairs(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["instance"], r["method"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config-dir", default=HERE, help="folder with config_ld.txt and config_bd.txt")
    a = ap.parse_args()
    out = os.path.join(a.out, f"w{a.k}")
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    cfg = {m: open(os.path.join(a.config_dir, f"config_{m}.txt")).read().split() for m in ("ld", "bd")}
    cfg["de"] = []
    jobs = [l.split() for l in open(a.jobs) if l.strip()]
    mine = jobs[a.k::a.K]
    failed_csv = os.path.join(out, "failed.csv")
    print(f"worker {a.k}/{a.K}: {len(mine)} jobs, {a.threads} threads", flush=True)
    for i, (path, meth) in enumerate(mine):
        name = os.path.basename(path)[:-4]
        # skip jobs finished or failed in ANY worker folder, so that the number of workers can change
        finished = set()
        for w in glob.glob(os.path.join(a.out, "w*")):
            finished |= done_pairs(os.path.join(w, "snd.csv")) | done_pairs(os.path.join(w, "failed.csv"))
        if (name, meth) in finished:
            continue
        t0 = time.time()
        cmd = [sys.executable, os.path.join(HERE, "..", "run_snd.py"), "--instances", path, "--methods", meth,
               "--parallel", str(a.threads), "--out", out] + COMMON + cfg[meth]
        with open(os.path.join(out, "logs", f"{name}_{meth}.log"), "w") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        status = "ok" if r.returncode == 0 else f"FAILED exit {r.returncode}"
        print(f"[{i + 1}/{len(mine)}] {name} {meth}: {status} ({time.time() - t0:.0f}s)", flush=True)
        if r.returncode != 0:
            new = not os.path.exists(failed_csv)
            with open(failed_csv, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["instance", "method", "exit_code", "seconds"])
                w.writerow([name, meth, r.returncode, round(time.time() - t0, 1)])


if __name__ == "__main__":
    main()
