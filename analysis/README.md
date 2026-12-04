# Analysis: tables, figures and quoted numbers of the paper

Run from the repository root, with the virtual environment active:

```
python analysis/build_data.py     # derived tables in analysis/out/, prints every number quoted in Section 6
python analysis/figures.py        # all figures in analysis/out/figures/, main table in analysis/out/table_main.tex
```

Inputs (all produced by the run scripts of this repository, except IDSR):

| File | Content | Produced by |
|---|---|---|
| `results/eval/snd.csv` | DE runs (method `de`) | `phase_eval.sh` |
| `results/eval2/snd.csv`, `results/eval2/history.csv` | LD (`ld_b20`) and BD (`bd_noev`) runs | `phase_eval.sh` (rerun with v17) |
| `results/tune/snd.csv` | tuning runs | `phase_tune.sh`, `phase_b40.sh` |
| `results/learn/snd.csv`, `results/learn/bundling.csv` | learned start, oracle diagnostic, bundling study | `phase_learn.sh` |
| `results/idsr/idsr_base.csv`, `results/idsr/idsr_stressed.csv` | IDSR designs and times | the code of Wang et al. (not part of this repository), K = 30, default settings |

The benchmark instances and the IDSR code are not part of this repository; they are available from the
authors of Wang et al. (2026).
