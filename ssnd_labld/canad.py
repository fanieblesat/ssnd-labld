"""Stochastic SND instances from the deterministic Canad cores (R, C and C+ families).

The Canad instances (Crainic, Frangioni and Gendron, 2001; available from the CommaLAB data sets)
are the standard deterministic cores for multicommodity capacitated fixed-charge network design.
The R family varies the network size (10-20 nodes, 35-318 arcs, 10-200 commodities) and, through the
suffix .1-.9, the weight of fixed versus variable costs (fixed cost level 1, 5, 10) and the tightness of
the capacities (capacity level 1, 2, 8). This module turns such a core into a two-stage stochastic
instance in the SND_V1 format (the format of the IDSR benchmark), so that every method of this
repository, and IDSR, can read it unchanged:

* first stage: open arcs (fixed cost f_a, capacity u_a, unit cost c_a from the core);
* second stage: multicommodity flow with a penalty pi_k per unit of unmet demand;
* demand scenarios from a factor model: commodities are grouped into G regions by their origin node,
  and the demand of commodity k in scenario w is

      d_k^w = dbar_k * exp(sigma * X_k^w - sigma^2 / 2),   X_k^w = sqrt(rho) Z_g(k)^w + sqrt(1-rho) E_k^w,

  with Z, E independent standard normals and sigma^2 = ln(1 + cv^2). The demand is lognormal with mean
  dbar_k (the core's demand) and coefficient of variation exactly cv, and the log-demands of two
  commodities of the same region have correlation rho (independent across regions);
* penalty: pi_k = pen * (length of the cheapest o_k-d_k path under the unit costs c_a), i.e. not serving a
  unit costs pen times routing it on its cheapest path through a fully open network.

Canad file format (CommaLAB): a title line ("MULTIGEN.DAT:"), then "nodes arcs commodities"; one line per arc
"from to unit_cost capacity fixed_cost (two further numbers)"; one line per commodity
"from to demand"; node indices start at 1.
"""
from __future__ import annotations

import heapq
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class CanadCore:
    name: str
    n_nodes: int
    arcs: List[Tuple[int, int, float, float, float]]   # (tail, head, unit cost, capacity, fixed cost), 0-based
    commodities: List[Tuple[int, int, float]]          # (origin, destination, demand), 0-based


def read_canad(path: str) -> CanadCore:
    with open(path) as f:
        tok = f.read().split()
    # the CommaLAB files start with a title line ("MULTIGEN.DAT:"); skip leading non-numeric tokens
    while tok and not tok[0].lstrip("-").isdigit():
        tok = tok[1:]
    V, A, K = int(tok[0]), int(tok[1]), int(tok[2])
    # arc lines have 7 numbers, commodity lines 3
    need = 3 + 7 * A + 3 * K
    if len(tok) < need:
        raise ValueError(f"{path}: expected at least {need} numbers, found {len(tok)}")
    pos = 3
    arcs = []
    for _ in range(A):
        i, j, c, u, fc = int(tok[pos]), int(tok[pos + 1]), float(tok[pos + 2]), float(tok[pos + 3]), float(tok[pos + 4])
        pos += 7
        arcs.append((i - 1, j - 1, c, u, fc))
    comms = []
    for _ in range(K):
        o, d, q = int(tok[pos]), int(tok[pos + 1]), float(tok[pos + 2])
        pos += 3
        if q <= 0:
            raise ValueError(f"{path}: non-positive demand {q}")
        comms.append((o - 1, d - 1, q))
    for (i, j, *_r) in arcs:
        if not (0 <= i < V and 0 <= j < V):
            raise ValueError(f"{path}: arc ({i + 1},{j + 1}) outside 1..{V}")
    return CanadCore(name=os.path.splitext(os.path.basename(path))[0], n_nodes=V, arcs=arcs, commodities=comms)


def cheapest_path_costs(core: CanadCore) -> Dict[int, Dict[int, float]]:
    """Dijkstra from every origin that occurs, with the unit costs as lengths."""
    out_arcs: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(core.n_nodes)}
    for (i, j, c, _u, _f) in core.arcs:
        out_arcs[i].append((j, c))
    dist = {}
    for o in sorted({o for (o, _d, _q) in core.commodities}):
        d = {o: 0.0}
        heap = [(0.0, o)]
        while heap:
            dv, v = heapq.heappop(heap)
            if dv > d.get(v, math.inf):
                continue
            for (w, c) in out_arcs[v]:
                nd = dv + c
                if nd < d.get(w, math.inf):
                    d[w] = nd
                    heapq.heappush(heap, (nd, w))
        dist[o] = d
    return dist


def regions_of(core: CanadCore, n_factors: int) -> List[int]:
    """Region (demand factor) of each commodity: nodes are split into n_factors contiguous blocks and a
    commodity belongs to the block of its origin."""
    g = max(1, n_factors)
    return [min(g - 1, (o * g) // core.n_nodes) for (o, _d, _q) in core.commodities]


def sample_demands(core: CanadCore, N: int, cv: float, rho: float, n_factors: int,
                   rng: np.random.Generator) -> np.ndarray:
    """N x K matrix of scenario demands (lognormal factor model, mean = core demand, CV = cv)."""
    K = len(core.commodities)
    base = np.array([q for (_o, _d, q) in core.commodities])
    if cv <= 0:
        return np.tile(base, (N, 1))
    reg = np.array(regions_of(core, n_factors))
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    Z = rng.standard_normal((N, max(1, n_factors)))
    E = rng.standard_normal((N, K))
    X = math.sqrt(rho) * Z[:, reg] + math.sqrt(1.0 - rho) * E
    return base[None, :] * np.exp(sigma * X - sigma2 / 2.0)


def write_stochastic_snd(core: CanadCore, path: str, N: int, seed: int, cv: float = 0.3, rho: float = 0.5,
                         n_factors: int = 3, pen: float = 5.0, label: str | None = None) -> str:
    """Write a stochastic SND_V1 instance built from `core`; returns its label."""
    rng = np.random.default_rng(seed)
    dem = sample_demands(core, N, cv, rho, n_factors, rng)
    sp = cheapest_path_costs(core)
    reg = regions_of(core, n_factors)
    max_c = max(c for (_i, _j, c, _u, _f) in core.arcs)
    pens = []
    for (o, d, _q) in core.commodities:
        L = sp.get(o, {}).get(d, math.inf)
        if not math.isfinite(L):            # destination unreachable even with all arcs open
            L = max_c * core.n_nodes
        pens.append(pen * max(L, 1e-9))
    if label is None:
        label = f"canad_{core.name}_N{N}_cv{cv:g}_rho{rho:g}_pen{pen:g}_seed{seed}"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("SND_V1\n")
        f.write(f"label {label}\nseed {seed}\nfactors {max(1, n_factors)}\ncorrelation {rho!r}\ncv {cv!r}\n")
        f.write(f"nodes {core.n_nodes}\n")
        for i in range(core.n_nodes):          # Canad cores have no coordinates; placed on a circle
            ang = 2 * math.pi * i / core.n_nodes
            f.write(f"node {i} {math.cos(ang):.6f} {math.sin(ang):.6f}\n")
        f.write(f"arcs {len(core.arcs)}\n")
        for a, (i, j, c, u, fc) in enumerate(core.arcs):
            f.write(f"arc {a} {i} {j} {u!r} {c!r} {fc!r}\n")
        f.write(f"commodities {len(core.commodities)}\n")
        for k, (o, d, q) in enumerate(core.commodities):
            f.write(f"commodity {k} {o} {d} {q!r} {reg[k]} {pens[k]!r}\n")
        f.write(f"scenarios {N} equiprobable\n")
        for w in range(N):
            f.write(f"scenario {w + 1} " + " ".join(f"{x:.6f}" for x in dem[w]) + "\n")
    return label


def generate_set(core_paths: Sequence[str], out_dir: str, Ns: Sequence[int], seeds: Sequence[int],
                 cv: float = 0.3, rho: float = 0.5, n_factors: int = 3, pen: float = 5.0) -> List[str]:
    files = []
    for p in core_paths:
        core = read_canad(p)
        for N in Ns:
            for s in seeds:
                lab = f"canad_{core.name}_N{N}_cv{cv:g}_rho{rho:g}_pen{pen:g}_seed{s}"
                fp = os.path.join(out_dir, lab + ".txt")
                if not os.path.exists(fp):
                    write_stochastic_snd(core, fp, N, s, cv, rho, n_factors, pen, label=lab)
                files.append(fp)
    return files
