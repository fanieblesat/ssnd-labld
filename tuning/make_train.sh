#!/bin/sh
# Training instances for the automatic configuration (never used in the evaluation):
#   Canad cores r04, r05, r07, r08 (10 nodes, 500 and 1,000 scenarios) and r10, r13 (20 nodes, 100 and
#   200 scenarios), variants .1, .3, .7, .9 (fixed cost low/high x capacity loose/tight), seed 101;
#   plus the six tuning instances of Wang et al.'s benchmark (seeds 3 and 4).
#   sh tuning/make_train.sh ~/ssnd_labld/canad ~/ssnd_labld/snd_extra
R=$1; X=$2
INST=${TRAIN_DIR:-$HOME/ssnd_labld/instances_train}
mkdir -p "$INST"
: > tuning/train_instances.txt
for c in 04 05 07 08; do for v in 1 3 7 9; do
  python make_canad_snd.py --cores "$R/r$c.$v.dow" --N 500 1000 --seeds 101 --out "$INST" >> tuning/train_instances.txt
done; done
for c in 10 13; do for v in 1 3 7 9; do
  python make_canad_snd.py --cores "$R/r$c.$v.dow" --N 100 200 --seeds 101 --out "$INST" >> tuning/train_instances.txt
done; done
for s in 3 4; do
  for n in 500 2000; do find "$X" -path "*scaling*" -name "snd_10_60_10_${n}_seed$s.txt" | head -1 >> tuning/train_instances.txt; done
  find "$X" -path "*main*" -name "snd_10_60_10_500_seed$s.txt" | head -1 >> tuning/train_instances.txt
done
sed -i '/^$/d' tuning/train_instances.txt
echo "$(wc -l < tuning/train_instances.txt) training instances in tuning/train_instances.txt"
