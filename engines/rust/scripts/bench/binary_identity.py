"""Outputs of two rustfep binaries on the Metal benchmark systems, byte for
byte (docs/metal-12x.md, the "unchanged in bits" criteria of an
increment): final.re, the energy table or energy file, the trajectory and
the log without its timing lines.

  python3 scripts/bench/binary_identity.py OLD_BINARY \\
      --configs gapsys:f4,beutler:f4,linear:f4,beutler:m4,linear:m4 [--steps 300]

The new binary is target/release/rustfep (or --new). Configurations are
metal_bench.py's (`system:engine`, engine `fN`, `mN` or `tN`). Exit status
1 if any file differs or a Metal run was not on the Metal path.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metal_bench as mb  # noqa: E402
import metal_systems as ms  # noqa: E402

FILES = ("final.re", "energy_table.csv", "run.en", "run.dcd")


def outputs(directory, system, steps, binary, env):
    ms.prepare(directory, system, steps)
    with open(directory / "stdout.log", "w") as out, open(directory / "stderr.log", "w") as err:
        subprocess.run([str(binary), "qdyn", "run.inp"], cwd=directory, stdout=out, stderr=err,
                       env=dict(os.environ, **env), check=True)
    log = (directory / "stdout.log").read_text()
    found = {f: (directory / f).read_bytes() for f in FILES if (directory / f).exists()}
    found["log"] = "\n".join(l for l in log.splitlines() if " ms" not in l and "threads" not in l.lower())
    return found, "Metal mode:" in log


def main():
    a = argparse.ArgumentParser()
    a.add_argument("old", type=Path)
    a.add_argument("--new", type=Path, default=mb.RUSTFEP)
    a.add_argument("--configs", required=True)
    a.add_argument("--steps", type=int, default=300)
    args = a.parse_args()
    work = ms.ROOT / "build/binary_identity" / time.strftime("%Y%m%d_%H%M%S")
    ok = True
    for config in args.configs.split(","):
        system, _, env = mb.command(config, {})
        name = config.replace(":", "_")
        new, new_metal = outputs(work / f"{name}_new", system, args.steps, args.new.resolve(), env)
        old, old_metal = outputs(work / f"{name}_old", system, args.steps, args.old.resolve(), env)
        same = {f: new[f] == old[f] for f in new}
        wanted = env["RUSTFEP_METAL"] == "1"
        good = all(same.values()) and set(new) == set(old) and new_metal == old_metal == wanted and len(new) >= 4
        ok &= good
        print(f"{config} ({args.steps} steps): " + ", ".join(f"{f} {v}" for f, v in same.items())
              + f"; Metal path active: {new_metal} (wanted {wanted}): {'identical' if good else 'DIFFERENT'}")
    print(f"old {args.old}, new {args.new}, runs in {work}")
    print("binary identity:", "met" if ok else "NOT met")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
