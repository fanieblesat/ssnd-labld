"""Job list for the evaluation: one line "<instance path> <method>" per run.

Order: seed 1 before seed 2, then set A before set B, then increasing N, so that a complete first
replication is available early; within an instance the methods are de, ld, bd.
"""
import re
import sys


def key(path):
    m = re.search(r"canad_r(\d+)\.(\d)_N(\d+)_.*_seed(\d+)", path)
    core, var, n, seed = (int(g) for g in m.groups())
    return (seed, core >= 10, n, core, var)


def main(lists):
    paths = [l.strip() for f in lists for l in open(f) if l.strip().endswith(".txt")]
    for p in sorted(paths, key=key):
        for meth in ("de", "ld", "bd"):
            print(p, meth)


if __name__ == "__main__":
    main(sys.argv[1:])
