"""Criterion T10 (c2) (docs/metal.md): determinism of the Metal GPU path on
this machine.

Thrombin benchmark input with `energy 5`, STEPS steps (default 600), on a
binary built with `--features metal`:
- RUSTFEP_METAL=1 on 4 CPU threads twice, and on 1 thread: final.re, run.en
  and the log without timing lines must be byte-identical;
- reported: that the result differs from the CPU fast mode's (the Metal
  path was active; the log must also carry the "Metal mode" line).

  python3 scripts/bench/metal_check.py [--steps 600]
"""
import argparse
import sys

import fast_mode_check as fm


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--steps", type=int, default=600)
    steps = a.parse_args().steps
    rust = [str(fm.RUSTFEP), "qdyn", "run.inp"]
    runs = {n: fm.run(f"metal_{n}", steps, rust,
                      {"RUSTFEP_THREADS": n.split("_")[0], "RUSTFEP_FAST": "1", "RUSTFEP_METAL": "1"})
            for n in ("4", "4_again", "1")}
    ok = True
    for n, r in runs.items():
        active = "Metal mode:" in r[2]
        same = [r[k] == runs["4"][k] for k in range(3)]
        ok &= all(same) and active
        print(f"metal, {n:8s} threads: final.re {same[0]}, run.en {same[1]}, log {same[2]} "
              f"(identical to the first run); Metal path active: {active}")
    fast = fm.run("metal_ref_fast", steps, rust, {"RUSTFEP_THREADS": "4", "RUSTFEP_FAST": "1", "RUSTFEP_METAL": "0"})
    print(f"Metal differs from the CPU fast mode in final.re (expected): {runs['4'][0] != fast[0]}")
    print(f"Metal differs from the CPU fast mode in run.en (expected): {runs['4'][1] != fast[1]}")
    print("T10 (c2) determinism:", "met" if ok else "NOT met")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
