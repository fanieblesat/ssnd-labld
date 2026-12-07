#!/bin/sh
# Second probe: all three methods (LD with bundles sized by network size, BD, DE) under the full
# budget of 1,800 s on six Canad cores (variant .5). 10-node cores with 500 scenarios, 20-node cores
# with 200 (memory of this machine). About 9-10 hours on a 6-core laptop. Finished runs are skipped.
#   nohup sh probe2_canad.sh ~/ssnd_labld/canad > logs/probe2.log 2>&1 &
R=$1
INST=$HOME/ssnd_labld/instances_probe
OUT=results/probe2
mkdir -p "$INST" "$OUT" logs
run() {   # $1 core, $2 N
  f="$R/r$1.5.dow"
  i=$(python make_canad_snd.py --cores "$f" --N "$2" --seeds 1 --out "$INST" | tail -1)
  echo "##### r$1.5 N=$2  $(sed -n 2p "$f" | tr -s ' ')  $(date +%H:%M)"
  /usr/bin/time -f "MEM r$1 %M KB  WALL %e s" python run_snd.py --instances "$i" --methods ld bd de \
      --parallel 10 --bundle-flowvars 12000 --bundle-gap 1e-4 --bd-no-ev --time-limit 1800 \
      --out "$OUT" --tag p2 2>&1 | grep -E "^  (LD|BD|DE)|MEM|Error|Traceback|Killed"
}
for X in 04 05 07 08; do run $X 500; done
for X in 10 13; do run $X 200; done
echo "done $(date +%H:%M)"
