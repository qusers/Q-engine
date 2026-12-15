"""Criteria SC7 (fast mode) and SC8 (foreign-work BAR) of
specifications/softcore-constraints.md, and F5 of specifications/foreign-work-table.md.

For every window case of reference/system/softcore-constraints/, the release
CLI runs the case's input (run label = case name, energy table
energy_table.csv in the run directory; no .en or .fhe file is written)
  - in fast mode (CLI default) on 1 and 4 threads: the energy tables must be
    identical (SC7);
  - in exact mode (RUSTFEP_FAST=0, 4 threads).
Per method x constraint set, `rustfep bar` on the five exact-mode tables
must agree with QligFEP's analyze_fhe (src/QligFEP/analyze_fhe.py at
SOFTCORE_REVISION) on Q's five .fhe fixtures (SC8, F5): ΔG per window and
total within 1e-9 kcal/mol, method and parameters equal, other diagnostics within 1e-9 relative, frame
counts and overlap flags exact, for skip=0 and for skip=3 stride=2; with the
default skip (100 > 9 frames) both must refuse. The fast-mode total is
reported.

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


TABLE = "energy_table.csv"
SELECTIONS = ((0, 1), (3, 2))


def run(case, tag, env_extra):
    d = WORK / f"{case}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    for old in (TABLE, "run.en", "run.en.fhe"):
        if (d / old).exists():
            (d / old).write_bytes(b"")  # never removed; emptied so the run starts a new table
    meta = json.loads((FIX / "cases.json").read_text())["cases"][case]
    shutil.copyfile(FIX / meta["topology"], d / "system.top")
    for f in ("system.fep", "run.inp"):
        shutil.copyfile(FIX / case / f, d / f)
    env = dict(os.environ, **env_extra)
    if "RUSTFEP_FAST" not in env_extra:
        env.pop("RUSTFEP_FAST", None)
    out = subprocess.run([str(CLI), "qdyn", "run.inp", "--run", case], cwd=d, env=env,
                         capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"{case} {tag}: {out.stderr}")
    for f in ("run.en", "run.en.fhe"):
        if (d / f).exists() and (d / f).stat().st_size:
            raise RuntimeError(f"{case} {tag}: {f} written")
    return d


def bar(tables, skip, stride, prefix):
    """rustfep bar; returns the JSON dict or the error text."""
    r = subprocess.run([str(CLI), "bar", *map(str, tables), "--skip", str(skip), "--stride", str(stride),
                        "-o", str(prefix)], capture_output=True, text=True)
    if r.returncode:
        return r.stderr.strip()
    return json.loads(Path(f"{prefix}.json").read_text())


def agree(want, got):
    """F5 tolerances; returns a list of differences."""
    bad = []
    if want["windows"] != got["windows"]:
        bad.append(f"windows {want['windows']} vs {got['windows']}")
    if abs(want["total_delta_g_kcal"] - got["total_delta_g_kcal"]) > 1e-9:
        bad.append(f"total {want['total_delta_g_kcal']!r} vs {got['total_delta_g_kcal']!r}")
    for a, b in zip(want["adjacent"], got["adjacent"], strict=True):
        for k, v in a.items():
            w = b[k]
            if isinstance(v, (bool, int)) and not isinstance(v, float):
                ok = v == w
            elif k in ("delta_g_kcal", "cumulative_delta_g_kcal", "lambda2_i", "lambda2_j"):
                ok = abs(v - w) <= 1e-9
            else:
                ok = abs(v - w) <= 1e-9 * max(abs(v), 1e-3)
            if not ok:
                bad.append(f"{a['lambda2_i']}->{a['lambda2_j']} {k}: {v!r} vs {w!r}")
    return bad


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
            q_paths, exact_tables, fast_tables = [], [], []
            for w in WINDOWS:
                case = f"{m}_{s}_{w}"
                one = run(case, "fast_t1", {"RUSTFEP_THREADS": "1"})
                four = run(case, "fast_t4", {"RUSTFEP_THREADS": "4"})
                exact = run(case, "exact_t4", {"RUSTFEP_THREADS": "4", "RUSTFEP_FAST": "0"})
                same = (one / TABLE).read_bytes() == (four / TABLE).read_bytes()
                ok &= same
                if not same:
                    print(f"SC7 {case}: fast mode differs between 1 and 4 threads")
                q_paths.append(FIX / case / "run.en.fhe")
                exact_tables.append(exact / TABLE)
                fast_tables.append(four / TABLE)
            for skip, stride in SELECTIONS:
                want = analyze_fhe(q_paths, skip=skip, stride=stride)
                got = bar(exact_tables, skip, stride, WORK / f"{m}_{s}_exact")
                fast = bar(fast_tables, skip, stride, WORK / f"{m}_{s}_fast")
                if not isinstance(got, str):
                    meta = (got["softcore_method"], tuple(got["softcore_parameters"]))
                    want_meta = (want["softcore_method"], want["softcore_parameters"])
                    if meta != want_meta:
                        ok = False
                        print(f"{m}_{s}: method {meta} vs Q {want_meta}")
                if isinstance(got, str) or isinstance(fast, str):
                    ok = False
                    print(f"{m}_{s} skip {skip} stride {stride}: rustfep bar failed: {got if isinstance(got, str) else fast}")
                    continue
                bad = agree(want, got)
                ok &= not bad
                print(f"{m}_{s} skip {skip} stride {stride}: Q+analyze_fhe dG {want['total_delta_g_kcal']!r}, "
                      f"rustfep bar exact {got['total_delta_g_kcal']!r} "
                      f"(diff {got['total_delta_g_kcal'] - want['total_delta_g_kcal']:.1e}; agree: {not bad}), "
                      f"fast {fast['total_delta_g_kcal']!r}")
                for line in bad:
                    print("   ", line)
            # The default skip leaves no frames: both refuse.
            try:
                analyze_fhe(q_paths)
                q_refused = False
            except ValueError:
                q_refused = True
            r_refused = isinstance(bar(exact_tables, 100, 1, WORK / f"{m}_{s}_default"), str)
            ok &= q_refused and r_refused
            print(f"{m}_{s} default skip: analyze_fhe refuses {q_refused}, rustfep bar refuses {r_refused}")
    print("SC7 fast-mode threads, SC8/F5 BAR:", "met" if ok else "NOT met")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
