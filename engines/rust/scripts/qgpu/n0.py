"""N0: compare committed CPU builds in exact and fast modes on frozen Q inputs.

Run under scripts/bench/locked.py. Use separate target directories for the
two archives: shared caches can reuse another tree's local artifacts when
file timestamps go backwards. Keep the outputs in a fresh build/ folder.

    python3 scripts/bench/locked.py python3 scripts/qgpu/n0.py 2febe31 HEAD
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "vacuum_seed": ("benzene_arithmetic_synthetic.top", "fep/benzene_fep_arithmetic_synthetic.fep"),
    "thrombin_seed": ("solvated/thrombin.top", "solvated/thrombin_mid.fep"),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def build(revision, dest):
    commit = git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()
    print(f"{dest.name}: {commit}", flush=True)
    src = dest / "src"
    src.mkdir(parents=True)
    archive = git("archive", commit, "crates", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml")
    subprocess.run(["tar", "-xf", "-"], input=archive, cwd=src, check=True)
    target = dest / "target"
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "rustfep-cli",
                    "--target-dir", target], cwd=src, check=True)
    binary = dest / "rustfep"
    shutil.copy2(target / "release/rustfep", binary)
    return binary


def run(binary, inputs, fast, case, threads):
    mode = "fast" if fast else "exact"
    directory = binary.parent / mode / case
    directory.mkdir(parents=True)
    for name, data in inputs.items():
        (directory / name).write_bytes(data)
    env = dict(os.environ, RUSTFEP_THREADS=str(threads), RUSTFEP_FAST=str(int(fast)))
    env.pop("RUSTFEP_METAL", None)
    with (directory / "log").open("wb") as log:
        subprocess.run([binary, "qdyn", "run.inp"], cwd=directory, env=env, stdout=log, check=True)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("candidate")
    parser.add_argument("--fixtures", type=Path, default=ROOT / "reference/system")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if os.environ.get("RUSTFEP_HEAVY_LOCK_HELD") != "1":
        parser.error("run under python3 scripts/bench/locked.py")

    expected = {}
    for line in (ROOT / "reference/fixtures.sha256").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(maxsplit=1)
            expected[name] = digest

    def read(name):
        data = (args.fixtures / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected[name]:
            raise SystemExit(f"input differs from the frozen Q fixture: {name}")
        return data

    inputs = {
        case: {"run.inp": read(f"qdyn/{case}/run.inp"), "system.top": read(top),
               "system.fep": read(fep)}
        for case, (top, fep) in CASES.items()
    }
    (ROOT / "build").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="n0-", dir=ROOT / "build"))
    print(f"{out}, {args.threads} threads", flush=True)
    binaries = build(args.base, out / "base"), build(args.candidate, out / "candidate")
    failed = []
    for case, files in inputs.items():
        for fast in (False, True):
            a, b = [run(binary, files, fast, case, args.threads) for binary in binaries]
            for name in ("run.en", "run.dcd", "final.re"):
                data = (a / name).read_bytes()
                same = bool(data) and data == (b / name).read_bytes()
                label = (b / name).relative_to(binaries[1].parent)
                print(label, "identical" if same else "DIFFERS OR EMPTY", len(data))
                if not same:
                    failed.append(label)
    if failed:
        raise SystemExit(f"N0 failed for {failed}")


if __name__ == "__main__":
    main()
