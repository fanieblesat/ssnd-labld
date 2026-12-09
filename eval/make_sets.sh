#!/bin/sh
# Generate the evaluation sets A and B (inside the container) and the job list.
#   sh docker/run.sh mkeval 4 8g sh eval/make_sets.sh
# Set A: r04 r05 r07 r08 (10 nodes) x variants .1 .3 .7 .9 x N 500 2000 5000 x seeds 1 2   (96)
# Set B: r10 r13 r16 (20 nodes)      x variants .1 .3 .7 .9 x N 100 200 500   x seeds 1 2   (72)
set -e
R=${CANAD_DIR:-/data/canad}
OUT=${EVAL_DIR:-/data/eval}
mkdir -p "$OUT/A" "$OUT/B"
files() { for c in $1; do for v in 1 3 7 9; do printf '%s/%s.%s.dow ' "$R" "$c" "$v"; done; done; }
python make_canad_snd.py --cores $(files "r04 r05 r07 r08") --N 500 2000 5000 --seeds 1 2 --out "$OUT/A" > "$OUT/A.txt"
python make_canad_snd.py --cores $(files "r10 r13 r16") --N 100 200 500 --seeds 1 2 --out "$OUT/B" > "$OUT/B.txt"
python eval/jobs.py "$OUT/A.txt" "$OUT/B.txt" > "$OUT/jobs.txt"
echo "$(wc -l < "$OUT/A.txt") instances in A, $(wc -l < "$OUT/B.txt") in B, $(wc -l < "$OUT/jobs.txt") jobs in $OUT/jobs.txt"
