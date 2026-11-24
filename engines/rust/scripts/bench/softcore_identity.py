"""G3 and the byte-identity check of docs/perf-softcore.md on the six
nonlinear soft-core driver fixtures (reference/system/softcore/drv_*).

Runs each driver with every binary given and every thread count, in fast
mode (or exact with --exact), and requires every output file (final
restart, energy table, ...) and the log without timing lines to be
byte-identical across all runs of that driver.

  python3 scripts/bench/softcore_identity.py BIN [BIN ...] [--threads 1,4,8]
      [--steps N] [--exact]
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "reference/system/softcore"
WORK = ROOT / "build/softcore_identity"
RUN = time.strftime("%Y%m%d-%H%M%S")  # fresh directories, nothing deleted
DRIVERS = [
    "drv_gapsys_arithmetic_correction",
    "drv_gapsys_geometric_direct",
    "drv_beutler_arithmetic_validate",
    "drv_beutler_geometric_correction",
    "drv_gapsys_arithmetic_charge",
    "drv_beutler_geometric_charge",
]
TIMING = re.compile(r"(?i)(time|seconds|elapsed|date|started|ended|host|ms/step|threads)")


def outputs(d):
    out = {}
    for f in sorted(d.iterdir()):
        if f.name in ("system.top", "system.fep", "run.inp", "stderr.log"):
            continue
        data = f.read_bytes()
        if f.name == "stdout.log":
            data = b"\n".join(l for l in data.splitlines() if not TIMING.search(l.decode(errors="replace")))
        out[f.name] = data
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("binaries", nargs="+")
    a.add_argument("--threads", default="1,4,8")
    a.add_argument("--steps", type=int)
    a.add_argument("--exact", action="store_true")
    args = a.parse_args()
    ok = True
    for name in DRIVERS:
        rule = "arithmetic" if "arithmetic" in name else "geometric"
        ref = None
        for b, exe in enumerate(args.binaries):
            for t in args.threads.split(","):
                d = WORK / RUN / f"{name}_b{b}_t{t}"
                d.mkdir(parents=True)
                shutil.copyfile(FIX / f"na_benzene_water_{rule}.top", d / "system.top")
                shutil.copyfile(FIX / f"{name}.fep", d / "system.fep")
                text = (FIX / f"{name}.inp").read_text()
                if args.steps:
                    text = re.sub(r"(?m)^steps\s+\d+", f"steps {args.steps}", text)
                (d / "run.inp").write_text(text)
                env = dict(os.environ, RUSTFEP_THREADS=t, RUSTFEP_FAST="0" if args.exact else "1",
                           RUSTFEP_METAL="0")
                with open(d / "stdout.log", "w") as o, open(d / "stderr.log", "w") as e:
                    r = subprocess.run([exe, "qdyn", "run.inp"], cwd=d, stdout=o, stderr=e, env=env)
                if r.returncode:
                    print(f"{name} b{b} t{t}: exit {r.returncode}, see {d}")
                    ok = False
                    continue
                got = outputs(d)
                if ref is None:
                    ref = got
                    print(f"{name}: reference b{b} t{t}: {', '.join(got)}")
                elif got != ref:
                    diff = [k for k in set(got) | set(ref) if got.get(k) != ref.get(k)]
                    print(f"{name} b{b} t{t}: DIFFERS in {diff}")
                    ok = False
    print("met" if ok else "NOT met")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
