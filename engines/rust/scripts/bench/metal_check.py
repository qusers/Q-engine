"""Criterion T10 (c2) (docs/metal.md) and I1.e (docs/metal-12x.md):
determinism of the Metal GPU path on this machine.

Linear (`--system linear`, default): thrombin benchmark input with `energy 5`,
STEPS steps (default 600), checking final.re, run.en and the log without timing
lines.

Gapsys / Beutler (`--system gapsys` or `beutler`): the metal_systems.py input,
STEPS steps (default 600), checking final.re, energy_table.csv and the log
without timing lines.

On a binary built with `--features metal`:
- RUSTFEP_METAL=1 on 4 CPU threads twice, and on 1 thread: outputs must be
  byte-identical and the log must carry the "Metal mode" line;
- Metal must differ from the CPU fast mode (the Metal path was active).

  python3 scripts/bench/metal_check.py [--system linear|gapsys|beutler] [--steps 600]
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fast_mode_check as fm  # noqa: E402
import metal_systems as ms  # noqa: E402


def run_system(base_dir, system, name, steps, cmd, env, ene_name):
    d = base_dir / name
    ms.prepare(d, system, steps)
    with open(d / "run.log", "w") as log:
        subprocess.run(
            cmd,
            cwd=d,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "RUSTFEP_METAL": "0", **env},
            check=True,
        )
    lines = [
        l
        for l in (d / "run.log").read_text().splitlines()
        if " ms" not in l and "threads" not in l.lower()
    ]
    return (
        (d / "final.re").read_bytes(),
        (d / ene_name).read_bytes(),
        "\n".join(lines),
    )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--steps", type=int, default=600)
    a.add_argument("--system", choices=ms.SYSTEMS, default="linear")
    args = a.parse_args()
    steps = args.steps
    system = args.system
    rust = [str(fm.RUSTFEP), "qdyn", "run.inp"]

    if system == "linear":
        ene_name = "run.en"
        runs = {
            n: fm.run(
                f"metal_{n}",
                steps,
                rust,
                {
                    "RUSTFEP_THREADS": n.split("_")[0],
                    "RUSTFEP_FAST": "1",
                    "RUSTFEP_METAL": "1",
                },
            )
            for n in ("4", "4_again", "1")
        }
        fast = fm.run(
            "metal_ref_fast",
            steps,
            rust,
            {"RUSTFEP_THREADS": "4", "RUSTFEP_FAST": "1", "RUSTFEP_METAL": "0"},
        )
    else:
        ene_name = (
            "run.en"
            if system.startswith("linear") or system.endswith("_neq")
            else "energy_table.csv"
        )
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base_dir = ms.ROOT / "build/metal_check" / f"{system}_{stamp}"
        runs = {
            n: run_system(
                base_dir,
                system,
                f"metal_{n}",
                steps,
                rust,
                {
                    "RUSTFEP_THREADS": n.split("_")[0],
                    "RUSTFEP_FAST": "1",
                    "RUSTFEP_METAL": "1",
                },
                ene_name,
            )
            for n in ("4", "4_again", "1")
        }
        fast = run_system(
            base_dir,
            system,
            "metal_ref_fast",
            steps,
            rust,
            {"RUSTFEP_THREADS": "4", "RUSTFEP_FAST": "1", "RUSTFEP_METAL": "0"},
            ene_name,
        )

    ok = True
    for n, r in runs.items():
        active = "Metal mode:" in r[2]
        same = [r[k] == runs["4"][k] for k in range(3)]
        ok &= all(same) and active
        print(
            f"metal ({system}), {n:8s} threads: final.re {same[0]}, {ene_name} {same[1]}, "
            f"log {same[2]} (identical to the first run); Metal path active: {active}"
        )
    diff_re = runs["4"][0] != fast[0]
    diff_en = runs["4"][1] != fast[1]
    print(f"Metal differs from the CPU fast mode in final.re (expected): {diff_re}")
    print(f"Metal differs from the CPU fast mode in {ene_name} (expected): {diff_en}")
    if system != "linear":
        ok &= diff_re and diff_en
    label = "T10 (c2)" if system == "linear" else f"I1.e ({system})"
    print(f"{label} determinism:", "met" if ok else "NOT met")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
