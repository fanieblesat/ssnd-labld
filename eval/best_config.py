"""Turn irace's final best configuration into run_snd.py flags.

    python eval/best_config.py /results/tuning/ld/irace.log > eval/config_ld.txt
Reads the block "# Best configurations as commandlines" at the end of the irace log and takes its
first line (the best configuration); translates "--ev on|off" to run_snd's --bd-no-ev.
"""
import sys


def best_flags(log_path):
    lines = open(log_path).read().splitlines()
    start = max(i for i, l in enumerate(lines) if l.startswith("# Best configurations as commandlines"))
    first = next(l for l in lines[start + 1:] if l.strip())
    toks = first.split()[1:]                    # drop the configuration id
    if "--ev" in toks:
        i = toks.index("--ev")
        off = toks[i + 1] == "off"
        toks = toks[:i] + toks[i + 2:] + (["--bd-no-ev"] if off else [])
    return " ".join(toks)


if __name__ == "__main__":
    print(best_flags(sys.argv[1]))
