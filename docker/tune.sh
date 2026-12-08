#!/bin/sh
# irace tuning of LD or BD inside one container.
#   sh docker/tune.sh <ld|bd> <cpuset> <parallel runs> <threads per run> [memory]
#   e.g. sh docker/tune.sh ld 4-15 3 4 60g      (3 simultaneous runs x 4 threads on cores 4-15)
# parallel x threads must not exceed the number of CPUs in the set, and parallel must not
# exceed the number of Gurobi licence sessions available to you.
set -e
M=$1; CPUS=$2; PAR=$3; THR=$4; MEM=${5:-60g}
sh docker/run.sh "tune_$M" "$CPUS" "$MEM" sh -c "
  mkdir -p /results/tuning/$M &&
  TUNE_METHOD=$M TUNE_BUDGET=600 TUNE_THREADS=$THR TUNE_OUT=/results/tuning/runs \
  irace --scenario tuning/$M/scenario.txt --parallel $PAR --log-file /results/tuning/$M/irace.Rdata \
    > /results/tuning/$M/irace.log 2>&1"
