# Automatic configuration of LD and BD with irace

Both decompositions are configured with irace (López-Ibáñez et al., 2016) on training instances that are
never used in the evaluation, with the same budget for both methods.

| Method | Parameters (values) |
|---|---|
| LD | flow variables per bundle problem (3,000 / 6,000 / 12,000 / 24,000), time cap per bundle problem (60 / 120 / 300 s), Polyak factor (0.5 / 1 / 2), design recovery every (1 / 3 / 5) rounds, local-search evaluations (0 / 8 / 16), basis of the stratification (cost signatures / demand features), partition (stratified / random) |
| BD | budget share of the LP phase (0.1 / 0.25 / 0.5), retained scenarios (0 / 2 / 5 / 10), in-out stabilisation (0 / 0.3 / 0.5 / 0.8), mean-demand block (on / off) |

Cost of a run (minimised): the certified gap in % if the instance is not solved; 0.01 x time / budget if
it is solved (below any unsolved run); 100 if no design was found.

## Setup (once per machine)

```
sudo apt install -y r-base
Rscript -e 'install.packages("irace", repos = "https://cloud.r-project.org")'
IRACE=$(Rscript -e 'cat(system.file(package = "irace", "bin", "irace"))')
sh tuning/make_train.sh ~/ssnd_labld/canad ~/ssnd_labld/snd_extra
```

## Run (from the repository root, virtual environment active)

```
TUNE_METHOD=ld TUNE_BUDGET=600 TUNE_THREADS=10 TUNE_OUT=$PWD/tuning/runs \
  $IRACE --scenario tuning/ld/scenario.txt --parallel 8 > tuning/ld/irace.log 2>&1
TUNE_METHOD=bd TUNE_BUDGET=600 TUNE_THREADS=10 TUNE_OUT=$PWD/tuning/runs \
  $IRACE --scenario tuning/bd/scenario.txt --parallel 8 > tuning/bd/irace.log 2>&1
```

`--parallel` is the number of simultaneous runs; each run uses `TUNE_THREADS` threads, so their product
should not exceed the cores of the machine. 300 experiments of 600 s are 50 hours of sequential run time
per method: about 6 hours with 8 parallel runs on a server, too long for a laptop. The best configurations
are printed at the end of `irace.log` ("Final best configurations").
