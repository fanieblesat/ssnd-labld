#!/bin/sh
# Ablation of the Benders accelerations on two probe instances (r05 with 500 scenarios, r10 with 200):
# partial decomposition alone (R=5), in-out alone (alpha=0.5, corrected stall rule), both. Compare with
# bd_p2 (plain) and bd_acc (both, before the correction). About 3 hours. Finished runs are skipped.
#   nohup sh probe4_bd.sh > logs/probe4.log 2>&1 &
INST=$HOME/ssnd_labld/instances_probe
OUT=results/probe2
for f in canad_r05.5_N500 canad_r10.5_N200; do
  i="$INST/${f}_cv0.3_rho0.5_pen5_seed1.txt"
  for v in "ret 5 0.0" "io 0 0.5" "both 5 0.5"; do
    set -- $v
    echo "##### $f $1  $(date +%H:%M)"
    python run_snd.py --instances "$i" --methods bd --parallel 10 --bd-no-ev --bd-retain $2 --bd-inout $3 \
        --time-limit 1800 --out "$OUT" --tag $1 2>&1 | grep -E "^  BD|Error|Traceback|Killed"
  done
done
echo "done $(date +%H:%M)"
