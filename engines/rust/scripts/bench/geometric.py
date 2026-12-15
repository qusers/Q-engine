"""Time 300 geometric SPC steps on macOS. Run through scripts/bench/locked.py.

Pass two release executables and --rounds 3 for an interleaved comparison.
RUSTFEP_PROFILE=1 also prints the driver's phase counters.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "reference/system/solvent"
WORK = ROOT / "build/geometric/run"


def prepare(steps, non_bond=None):
    WORK.mkdir(parents=True, exist_ok=True)
    case = "na_water_geometric_cut"
    text = (FIXTURE / f"{case}_driver.inp").read_text()
    text, count = re.subn(r"(?m)^steps\s+\d+$", f"steps {steps}", text)
    assert count == 1
    if non_bond is not None:
        text, count = re.subn(r"(?m)^non_bond\s+\d+$", f"non_bond {non_bond}", text)
        assert count == 1
    (WORK / "run.inp").write_text(text)
    shutil.copyfile(FIXTURE / f"{case}.top", WORK / "system.top")
    shutil.copyfile(FIXTURE / "na_water.fep", WORK / "system.fep")


def run(exe, threads, fast):
    env = dict(os.environ, RUSTFEP_THREADS=str(threads), RUSTFEP_FAST=str(fast))
    result = subprocess.run([os.environ.get("RUSTFEP_TIME", "/usr/bin/time"), "-l", exe, "qdyn", "run.inp"],
                            cwd=WORK, env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    stats = result.stderr
    wall = float(re.search(r"([\d.]+) real\b", stats)[1])
    instructions = int(re.search(r"(\d+)\s+instructions retired", stats)[1])
    if not instructions:
        raise RuntimeError("macOS did not return retired instructions")
    if env.get("RUSTFEP_PROFILE") == "1":
        print(stats.split(f"{wall:.2f} real")[0].rstrip())
    hashes = tuple(hashlib.sha256((WORK / f).read_bytes()).digest()
                   for f in ("run.en", "final.re"))
    return instructions, wall, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executables", nargs="*", type=Path,
                        default=[ROOT / "target/release/rustfep"])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--non-bond", type=int, help="override the fixture list-rebuild interval")
    args = parser.parse_args()
    if min(args.steps, args.rounds) < 1:
        parser.error("steps and rounds must be positive")
    if args.non_bond is not None and args.non_bond < 1:
        parser.error("non-bond interval must be positive")
    prepare(args.steps, args.non_bond)
    exes = [p.resolve() for p in args.executables]
    results, expected = {}, {}
    for n in range(args.rounds):
        for threads, fast in [(1, 0), (1, 1), (4, 1)]:
            for exe in (exes if n % 2 == 0 else reversed(exes)):
                instructions, wall, hashes = run(exe, threads, fast)
                if expected.setdefault(fast, hashes) != hashes:
                    raise RuntimeError(f"energy or restart mismatch: {exe}, fast={fast}")
                key = (exe, threads, fast)
                results.setdefault(key, []).append((instructions, wall))
                print(f"round {n+1} {exe.name} threads={threads} fast={fast} "
                      f"{instructions:,} instructions {wall:.2f} s", flush=True)
    for (exe, threads, fast), values in results.items():
        ins, wall = zip(*values)
        print(f"median {exe} threads={threads} fast={fast} "
              f"{median(ins)/1e9:.4f} G instructions {median(wall):.2f} s")


if __name__ == "__main__":
    main()
