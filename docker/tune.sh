#!/bin/sh
# irace tuning of LD or BD inside one container. All paths are given as absolute container paths,
# because irace 4 resolves relative paths in a scenario file against the scenario file's folder.
#   sh docker/tune.sh <ld|bd> check                                         validate only, runs nothing
#   sh docker/tune.sh <ld|bd> <cpuset> <parallel runs> <threads per run> [memory]
#   e.g. sh docker/tune.sh ld 4-11 2 4 60g
# parallel x threads must not exceed the CPUs in the set; parallel must not exceed the Gurobi sessions.
set -e
M=$1
ARGS="--scenario /code/tuning/$M/scenario.txt --parameter-file /code/tuning/$M/parameters.txt \
 --train-instances-dir / --train-instances-file /code/tuning/train_instances.txt \
 --target-runner /code/tuning/target_runner.py --exec-dir /code"
if [ "$2" = "check" ]; then
  docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/code -v "${SSND_DATA:-$HOME/ssnd/data}":/data \
    fnatencio/ssnd:py312-grb14 sh -c "irace $ARGS --check 2>&1 | tail -n 6"
  exit 0
fi
CPUS=$2; PAR=$3; THR=$4; MEM=${5:-60g}
sh docker/run.sh "tune_$M" "$CPUS" "$MEM" sh -c "
  mkdir -p /results/tuning/$M &&
  TUNE_METHOD=$M TUNE_BUDGET=600 TUNE_THREADS=$THR TUNE_OUT=/results/tuning/runs \
  irace $ARGS --parallel $PAR --log-file /results/tuning/$M/irace.Rdata \
    > /results/tuning/$M/irace.log 2>&1"
