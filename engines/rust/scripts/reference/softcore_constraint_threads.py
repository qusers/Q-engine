"""Criteria SC7 (fast mode) and SC8 (foreign-work BAR) of
docs/softcore-constraints.md.

For every window case of reference/system/softcore-constraints/, the release
CLI runs the case's input
  - in fast mode (CLI default) on 1 and 4 threads: run.en and run.en.fhe
    must be identical (SC7);
  - in exact mode (RUSTFEP_FAST=0, 4 threads).
Then QligFEP's analyze_fhe (src/QligFEP/analyze_fhe.py at SOFTCORE_REVISION,
skip=0) is applied per method x constraint set to the five window sidecars
from Q, from rustFEP exact mode and from rustFEP fast mode. The exact-mode
result must equal Q's (SC8); the fast-mode total is reported.

Needs numpy and scipy, e.g. (after cargo build --release -p rustfep-cli):
  python3 scripts/bench/locked.py uv run --no-project --with numpy --with scipy \
      python scripts/reference/softcore_constraint_threads.py /path/to/Q
Work directories under build/softcons-threads are overwritten, never removed.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "reference/system/softcore-constraints"
CLI = ROOT / "target/release/rustfep"
WORK = ROOT / "build/softcons-threads"
sys.path.insert(0, str(ROOT / "scripts/reference"))
from q_revision import SOFTCORE_REVISION  # noqa: E402

METHODS = ("gapsys", "beutler")
SETS = ("shake", "lincs", "settle", "lincs_settle")
WINDOWS = ("l000", "l025", "l050", "l075", "l100")


def run(case, tag, env_extra):
    d = WORK / f"{case}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    meta = json.loads((FIX / "cases.json").read_text())["cases"][case]
    shutil.copyfile(FIX / meta["topology"], d / "system.top")
    for f in ("system.fep", "run.inp"):
        shutil.copyfile(FIX / case / f, d / f)
    env = dict(os.environ, **env_extra)
    if "RUSTFEP_FAST" not in env_extra:
        env.pop("RUSTFEP_FAST", None)
    out = subprocess.run([str(CLI), "qdyn", "run.inp"], cwd=d, env=env, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"{case} {tag}: {out.stderr}")
    return d


def main():
    q = Path(sys.argv[1])
    source = subprocess.run(["git", "-C", str(q), "show", f"{SOFTCORE_REVISION}:src/QligFEP/analyze_fhe.py"],
                            check=True, capture_output=True, text=True).stdout
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "analyze_fhe.py").write_text(source)
    sys.path.insert(0, str(WORK))
    from analyze_fhe import analyze_fhe  # noqa: E402

    ok = True
    for m in METHODS:
        for s in SETS:
            q_paths, exact_paths, fast_paths = [], [], []
            for w in WINDOWS:
                case = f"{m}_{s}_{w}"
                one = run(case, "fast_t1", {"RUSTFEP_THREADS": "1"})
                four = run(case, "fast_t4", {"RUSTFEP_THREADS": "4"})
                exact = run(case, "exact_t4", {"RUSTFEP_THREADS": "4", "RUSTFEP_FAST": "0"})
                same = all((one / f).read_bytes() == (four / f).read_bytes() for f in ("run.en", "run.en.fhe"))
                ok &= same
                if not same:
                    print(f"SC7 {case}: fast mode differs between 1 and 4 threads")
                q_paths.append(FIX / case / "run.en.fhe")
                exact_paths.append(exact / "run.en.fhe")
                fast_paths.append(four / "run.en.fhe")
            want = analyze_fhe(q_paths, skip=0)
            got = analyze_fhe(exact_paths, skip=0)
            fast = analyze_fhe(fast_paths, skip=0)
            equal = got == want
            ok &= equal
            print(f"{m}_{s}: Q dG {want['total_delta_g_kcal']!r}, rustFEP exact {got['total_delta_g_kcal']!r} "
                  f"(result dict equal: {equal}), fast {fast['total_delta_g_kcal']!r} "
                  f"(diff {fast['total_delta_g_kcal'] - want['total_delta_g_kcal']:.2e})")
    print("SC7 fast-mode threads and SC8 BAR:", "met" if ok else "NOT met")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
