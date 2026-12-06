#!/bin/sh
# Size probe for the Canad R family: one stochastic instance per core size (variant .5: fixed-cost
# level 5, capacity level 2) with 200 scenarios, LD for 300 s. Records peak memory and the time of
# the first round, which decide which network sizes and scenario numbers fit on this machine.
#   sh probe_canad.sh ~/ssnd_labld/canad/R > logs/probe.log 2>&1 &
R=$1
INST=$HOME/ssnd_labld/instances_probe
OUT=results/probe
mkdir -p "$INST" "$OUT" logs
for X in 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18; do
  f=$(ls "$R"/r$X.5* 2>/dev/null | head -1)
  [ -z "$f" ] && { echo "no core r$X.5"; continue; }
  i=$(python make_canad_snd.py --cores "$f" --N 200 --seeds 1 --out "$INST" | tail -1)
  echo "##### r$X.5 $(date +%H:%M)"
  /usr/bin/time -f "MEM r$X %M KB  WALL %e s" python run_snd.py --instances "$i" --methods ld --parallel 10 \
      --bundle-size 20 --bundle-gap 1e-4 --out "$OUT" --time-limit 300 --tag probe 2>&1 | grep -E "MEM|Error|Traceback"
done
echo "done $(date +%H:%M)"
