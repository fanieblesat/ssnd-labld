"""Generate stochastic SND_V1 instances from Canad cores (see ssnd_labld/canad.py).

    python make_canad_snd.py --cores ~/ssnd_labld/canad/R/r04.1.dow ... --N 500 1000 --seeds 1 2 3 \
        --cv 0.3 --rho 0.5 --pen 5 --out ~/ssnd_labld/instances_canad

Existing files are kept, so the command can be repeated after adding cores, sizes or seeds.
"""
import argparse

from ssnd_labld.canad import generate_set

ap = argparse.ArgumentParser()
ap.add_argument("--cores", nargs="+", required=True)
ap.add_argument("--N", nargs="+", type=int, required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[1])
ap.add_argument("--cv", type=float, default=0.3)
ap.add_argument("--rho", type=float, default=0.5)
ap.add_argument("--factors", type=int, default=3)
ap.add_argument("--pen", type=float, default=5.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
for f in generate_set(a.cores, a.out, a.N, a.seeds, a.cv, a.rho, a.factors, a.pen):
    print(f)
