#!/bin/sh
# Start K evaluation workers, each in its own container on its own block of cores, with the TUM licence.
#   sh docker/eval.sh <first core> <K workers> <threads per worker> [memory per worker]
#   e.g. sh docker/eval.sh 4 3 4 36g     -> workers on cores 4-7, 8-11, 12-15
# Needs /data/eval/jobs.txt (eval/make_sets.sh) and eval/config_ld.txt, eval/config_bd.txt.
# Restart after an interruption with the same command: finished jobs are skipped.
set -e
FIRST=$1; K=$2; T=$3; MEM=${4:-36g}
export GRB_LIC=${GRB_LIC:-$HOME/ssnd/gurobi_tum.lic}
for f in eval/config_ld.txt eval/config_bd.txt; do
  [ -s "$f" ] || { echo "missing or empty $f: run eval/best_config.py after the tuning has finished"; exit 1; }
done
if docker ps --format "{{.Names}}" | grep -q "^fnatencio_ssnd_tune_"; then
  echo "a tuning container is still running: wait until it has finished"; exit 1
fi
[ -s "${SSND_DATA:-$HOME/ssnd/data}/eval/jobs.txt" ] || { echo "no jobs.txt: run eval/make_sets.sh first"; exit 1; }
k=0
while [ $k -lt "$K" ]; do
  A=$((FIRST + k * T)); B=$((A + T - 1))
  docker rm "fnatencio_ssnd_eval_w${k}_cpu${A}-${B}" >/dev/null 2>&1 || true
  sh docker/run.sh "eval_w${k}" "${A}-${B}" "$MEM" \
    python eval/worker.py --jobs /data/eval/jobs.txt --k $k --K "$K" --threads "$T" --out /results/eval
  k=$((k + 1))
done
