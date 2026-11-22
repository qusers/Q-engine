"""Criterion C11 of docs/softcore-nonlinear.md, fast mode: the six soft-core
driver runs (reference/system/softcore/drv_*) with the release CLI in its
default fast mode write the same run.en and run.en.fhe on 1 and 4 threads.
(The exact mode is covered by the softcore_oracle tests, which match Q at
RUSTFEP_THREADS=1 and 4.) Also checks QligFEP's read_fhe on rustFEP's
sidecars when numpy and scipy import (criterion C10).

Usage (after cargo build --release -p rustfep-cli):
  python3 scripts/bench/locked.py python3 scripts/reference/softcore_threads.py /path/to/Q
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
sys.path.insert(0, str(ROOT / "scripts/reference"))
from q_revision import SOFTCORE_REVISION  # noqa: E402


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
    return (d / "run.en").read_bytes(), (d / "run.en.fhe").read_bytes(), d


def main():
    q = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    names = sorted(p.stem for p in FIX.glob("drv_*.inp"))
    assert len(names) == 6
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        dirs = []
        for name in names:
            one, four = run(name, 1, work), run(name, 4, work)
            same = one[:2] == four[:2]
            exact_q = one[1] == (FIX / f"{name}.en.fhe").read_bytes()
            print(f"{name}: fast mode 1 vs 4 threads identical: {same}; "
                  f".fhe equal to Q's bytes: {exact_q} (not required in fast mode)")
            ok &= same
            dirs.append(one[2])
        if q is not None:
            analysis = work / "analysis"
            analysis.mkdir()
            source = subprocess.run(["git", "-C", str(q), "show", f"{SOFTCORE_REVISION}:src/QligFEP/analyze_fhe.py"],
                                    check=True, capture_output=True, text=True).stdout
            (analysis / "analyze_fhe.py").write_text(source)
            code = ("import sys; sys.path.insert(0, sys.argv[1]); from analyze_fhe import read_fhe\n"
                    "for p in sys.argv[2:]:\n"
                    "    s = read_fhe(p); print('read_fhe ok', p.split('/')[-2], s.format, s.method, s.values.shape)\n")
            cmd = [sys.executable, "-I", "-c", code, str(analysis)] + [str(d / "run.en.fhe") for d in dirs]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode and "No module named" in r.stderr:
                print("C10 not run here: numpy/scipy unavailable to", sys.executable)
            else:
                print(r.stdout.strip() or r.stderr.strip())
                ok &= r.returncode == 0
    print("C11 fast mode:", "met" if ok else "NOT met")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
