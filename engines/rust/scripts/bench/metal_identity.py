"""Criterion C1 of docs/perf-metal.md: a change of the Metal path that must
not change results. The metal_check.py run (thrombin benchmark input with
`energy 5`, STEPS steps) with target/release/rustfep and with a saved
binary (`thrombin_bench.py --save LABEL`, build/bench/bin/LABEL/rustfep),
on 4 CPU threads and on 1: final.re and run.en must be byte-identical
between the two binaries. Both need `--features metal`.

  python3 scripts/bench/metal_identity.py LABEL [--steps 600]
"""
import argparse
import sys

import fast_mode_check as fm


def main():
    a = argparse.ArgumentParser()
    a.add_argument("label")
    a.add_argument("--steps", type=int, default=600)
    args = a.parse_args()
    saved = fm.ROOT / "build/bench/bin" / args.label / "rustfep"
    ok = True
    for threads in ("4", "1"):
        env = {"RUSTFEP_THREADS": threads, "RUSTFEP_FAST": "1", "RUSTFEP_METAL": "1"}
        new = fm.run(f"identity_new_{threads}", args.steps, [str(fm.RUSTFEP), "qdyn", "run.inp"], env)
        old = fm.run(f"identity_{args.label}_{threads}", args.steps, [str(saved), "qdyn", "run.inp"], env)
        active = "Metal mode:" in new[2] and "Metal mode:" in old[2]
        same = [new[k] == old[k] for k in range(2)]
        ok &= all(same) and active
        print(f"{threads} threads: final.re {same[0]}, run.en {same[1]} (identical to {args.label}); "
              f"Metal path active in both: {active}")
    print("C1 identity:", "met" if ok else "NOT met")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
