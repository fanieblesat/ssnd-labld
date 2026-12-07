#!/bin/sh
# Accelerated Benders (partial decomposition with 5 retained scenarios + in-out stabilisation) on the
# instances of the second probe; compare with the bd_p2 rows of results/probe2/snd.csv.
# About 2 hours on a 6-core laptop. Finished runs are skipped.
#   nohup sh probe3_bd.sh > logs/probe3.log 2>&1 &
INST=$HOME/ssnd_labld/instances_probe
OUT=results/probe2
for f in canad_r05.5_N500 canad_r08.5_N500 canad_r10.5_N200 canad_r13.5_N200; do
  i="$INST/${f}_cv0.3_rho0.5_pen5_seed1.txt"
  echo "##### $f  $(date +%H:%M)"
  python run_snd.py --instances "$i" --methods bd --parallel 10 --bd-no-ev --bd-retain 5 --bd-inout 0.5 \
      --time-limit 1800 --out "$OUT" --tag acc 2>&1 | grep -E "^  BD|Error|Traceback|Killed"
done
echo "done $(date +%H:%M)"
