"""Criterion C11 of specifications/softcore-nonlinear.md, fast mode: the six soft-core
driver runs (reference/system/softcore/drv_*) with the release CLI in its
default fast mode write the same energy table (energy_table.csv, which holds
the energies and foreign works; specifications/foreign-work-table.md) on 1 and 4
threads, and write no .en or .fhe file. (The exact mode is covered by the
softcore_oracle tests, which match Q at RUSTFEP_THREADS=1 and 4.)

Usage (after cargo build --release -p rustfep-cli):
  python3 scripts/bench/locked.py python3 scripts/reference/softcore_threads.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "reference/system/softcore"
CLI = ROOT / "target/release/rustfep"


def run(name, threads, work):
    d = work / f"{name}_t{threads}"
    d.mkdir()
    rule = "arithmetic" if "arithmetic" in name else "geometric"
    shutil.copy(FIX / f"na_benzene_water_{rule}.top", d / "system.top")
    shutil.copy(FIX / f"{name}.fep", d / "system.fep")
    shutil.copy(FIX / f"{name}.inp", d / "run.inp")
    env = dict(os.environ, RUSTFEP_THREADS=str(threads))
    env.pop("RUSTFEP_FAST", None)
    out = subprocess.run([str(CLI), "qdyn", "run.inp"], cwd=d, env=env, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"{name} t{threads}: {out.stderr}")
    assert "Fast mode" in out.stdout, "expected the fast mode"
    stray = [p.name for p in d.iterdir() if p.suffix in (".en", ".fhe")]
    assert not stray, f"{name}: {stray} written"
    return (d / "energy_table.csv").read_bytes()


def main():
    names = sorted(p.stem for p in FIX.glob("drv_*.inp"))
    assert len(names) == 6
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in names:
            one, four = run(name, 1, work), run(name, 4, work)
            same = one == four
            print(f"{name}: fast mode 1 vs 4 threads, energy table identical: {same} "
                  f"({one.count(b'\n') - 1} rows)")
            ok &= same
    print("C11 fast mode:", "met" if ok else "NOT met")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
