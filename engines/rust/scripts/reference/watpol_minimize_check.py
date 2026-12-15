"""Criterion T12.3 (c), (d) (docs/overnight-plan.md): the water-polarisation
shell averages and the minimiser, on a QligFEP input.

For each leg directory given (a setupFEP `inputfiles` directory with
dualtop.top, FEP1.fep, eq1.inp, eq2.inp), runs eq1 (minimisation with its
own settings, then STEPS MD steps) with every engine given, with
`minimize_reset_polarisation` off and on, then eq2 (STEPS steps) from each
eq1 restart. Reports the water-polarisation energy before and at the first
shell update (step 100), whether eq2 ran, and which outputs are identical
between engines.

  python3 scripts/reference/watpol_minimize_check.py OUT LEGDIR [LEGDIR ...]
      --engine name=command ... [--steps 200]

An engine command is run as `command eq1.inp` in the run directory, e.g.
  --engine rustfep="target/release/rustfep qdyn" --engine q=build/qdyn/src/q6/qdyn
Engines whose name starts with `q` and does not contain `patched` only run
the key-off variant (unpatched Q ignores unknown keys silently).
"""
import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path


def prepare(src, dst, stage, steps, reset, restart):
    dst.mkdir(parents=True)
    text = (src / f"{stage}.inp").read_text()
    text = text.replace("SEED_VAR", "2924").replace("T_VAR", "298").replace("FEP_VAR", "FEP1.fep")
    text, n = re.subn(r"(?m)^steps\s+\d+", f"steps                     {steps}", text)
    assert n == 1
    text, n = re.subn(r"(?m)^output\s+\d+", "output                    5", text)
    assert n == 1
    if stage == "eq1":
        # Always explicit: rustFEP defaults to on, unpatched Q ignores the key.
        key = f"minimize_reset_polarisation {'on' if reset else 'off'}"
        text, n = re.subn(r"(?m)^minimize\s+on\s*$", f"minimize                  on\n{key}", text)
        assert n == 1
    (dst / f"{stage}.inp").write_text(text)
    for name in ("dualtop.top", "FEP1.fep"):
        shutil.copyfile(src / name, dst / name)
    if restart:
        shutil.copyfile(restart, dst / "eq1.re")


def execute(command, cwd, stage):
    env = dict(os.environ, RUSTFEP_FAST="0", RUSTFEP_THREADS="1")
    with open(cwd / f"{stage}.log", "w") as log:
        return subprocess.run(command.split() + [f"{stage}.inp"], cwd=cwd, stdout=log,
                              stderr=subprocess.STDOUT, env=env).returncode


def polarisation(log, steps=(95, 100, 105, 195)):
    """Water-polarisation energy at the given steps from either log format."""
    text = log.read_text(errors="replace")
    out = {}
    if "Energy summary at step" in text:  # Fortran qdyn
        for block in text.split("Energy summary at step")[1:]:
            step = int(block.split()[0])
            m = re.search(r"(?m)^restraints(.*)$", block)
            if step in steps and m:
                # After the 16-character label: total, fix, slvnt_rad,
                # slvnt_pol, shell, solute as f10.2 (fields can touch).
                row = m.group(1)
                out[step] = float(row[36:46]) if len(row) >= 46 else float("nan")
    else:  # rustFEP (QGPU format): blocks in output order, one per output step
        blocks = re.findall(r"Upolx\t(\S+)", text)
        for k, value in enumerate(blocks):
            if 5 * k in steps:
                out[5 * k] = float(value)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("legs", nargs="+")
    a.add_argument("--engine", action="append", required=True)
    a.add_argument("--steps", type=int, default=200)
    args = a.parse_args()
    engines = dict(e.split("=", 1) for e in args.engine)
    engines = {k: str(Path(v.split()[0]).resolve()) + v[len(v.split()[0]):] for k, v in engines.items()}
    out = Path(args.out)
    for leg in map(Path, args.legs):
        tag = leg.parent.parent.name + "/" + leg.parent.name
        print(f"== {tag}")
        files = {}
        for name, command in engines.items():
            for reset in (False, True):
                if reset and name.startswith("q") and "patched" not in name:
                    continue
                d = out / tag.replace("/", "_") / f"{name}_{'reset' if reset else 'legacy'}"
                prepare(leg, d / "eq1", "eq1", args.steps, reset, None)
                rc1 = execute(command, d / "eq1", "eq1")
                pol = polarisation(d / "eq1/eq1.log")
                re1 = d / "eq1/eq1.re"
                rc2 = None
                if re1.exists():
                    prepare(leg, d / "eq2", "eq2", args.steps, False, re1)
                    rc2 = execute(command, d / "eq2", "eq2")
                files[name, reset] = [p.read_bytes() if p.exists() else None for p in (re1, d / "eq2/eq2.re")]
                cells = "  ".join(f"step {s}: {v:.2f}" for s, v in sorted(pol.items()))
                print(f"  {name:16s} reset {'on ' if reset else 'off'}  eq1 exit {rc1}  Upol {cells}  eq2 exit {rc2}")
        for reset in (False, True):
            group = [(n, f) for (n, r), f in files.items() if r == reset]
            for n, f in group[1:]:
                same = ["not written by either" if x is None and y is None else str(x is not None and x == y)
                        for x, y in zip(f, group[0][1])]
                print(f"  reset {'on ' if reset else 'off'}: {n} vs {group[0][0]}: eq1.re identical: {same[0]}; eq2.re identical: {same[1]}")


if __name__ == "__main__":
    main()
