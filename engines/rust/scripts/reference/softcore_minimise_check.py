"""Nonlinear soft-core with minimisation (docs/softcore-minimise.md): rustFEP
exact mode against Q `feature/softcore-charge-changing` (998f7498) with the
local FIRE and water-polarisation patches.

  python3 scripts/reference/softcore_minimise_check.py <Q checkout with the commit> <commit>

Builds serial qdyn from `git archive <commit>` (reference flags; of the
reference patch only the signal-handler declarations in qdyn.f90) into build/softcore-minimise/q. Cases: the soft-core/constraint
fixtures' Na+/benzene/water system (charge-changing FEP, lambda 0.5,
foreign lambdas), with `minimize on` added, 200 minimiser steps at most and
120 MD steps (past the first water-polarisation update at step 100):

  method   gapsys, beutler
  set      lincs_settle (LINCS on bonds to hydrogen, SETTLE), shake (strict SHAKE),
           settle (solvent only: the set steepest descent is allowed with)
  minimiser FIRE, SD
  polarisation  as the fixture (non-adaptive, zero offsets), and adaptive

Q's restart and trajectory are compared byte for byte with rustFEP's; Q's
energy file and its .fhe sidecar with rustFEP's energy table, which replaces
both (energy_table_vs_q.py, specifications/foreign-work-table.md).

The provenance of the Q patches under reference/q6/ is recorded in
reference/PROVENANCE.md.
"""
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402
import softcore_cases as sc  # noqa: E402
import energy_table_vs_q  # noqa: E402

OUT = ROOT / "build/softcore-minimise"
FIX = ROOT / "reference/system/softcore-constraints"


def build(q, commit):
    dest = OUT / "q"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", q, "archive", commit, "src/q6"], check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(dest, filter="data")
    src = dest / "src/q6"
    # The reference patch's qdyn.f90 part only (signal-handler declarations
    # that gfortran on macOS needs); its md.f90 part, the dump, is not used.
    patch = (ROOT / "reference/q6/qdyn-softcore.patch").read_text()
    part = patch[patch.index("--- a/src/q6/qdyn.f90"):]
    subprocess.run(["patch", "-p1"], input=part, text=True, cwd=dest, check=True, capture_output=True)
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    link = sc.flags_and_link()
    for name in sc.SOURCES:
        subprocess.run([compiler, *qr.FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    subprocess.run([compiler, *qr.FLAGS, *[f"{n}.o" for n in sc.SOURCES], *link, "-o", "qdyn"], cwd=src, check=True,
                   capture_output=True)
    return src / "qdyn"


def run(cmd, d):
    env = dict(os.environ, RUSTFEP_THREADS="1", RUSTFEP_FAST="0")
    env.pop("BENDFEP_DUMP", None)
    r = subprocess.run(cmd, cwd=d, env=env, text=True, capture_output=True)
    (d / "run.log").write_text(r.stdout + r.stderr)
    text = r.stdout + r.stderr
    bad = [line.strip() for line in text.splitlines()
           if "Terminating" in line or "terminated abnormally" in line or ">>> Error" in line or "ERROR" in line]
    if bad:
        return bad[0][:110]
    return "completed" if r.returncode == 0 else f"exit {r.returncode}: {text.strip().splitlines()[-1][:110]}"


def main():
    qdyn = build(sys.argv[1], sys.argv[2])
    subprocess.run(["cargo", "build", "--release", "-q"], cwd=ROOT, check=True)
    engines = {"q": [str(qdyn), "run.inp"], "rust": [str(ROOT / "target/release/rustfep"), "qdyn", "run.inp"]}
    met = True
    for method in ("gapsys", "beutler"):
        for cset in ("lincs_settle", "shake", "settle"):
            for minimiser in ("FIRE", "SD"):
                for pol in ("fixture", "adaptive"):
                    src = FIX / f"{method}_{cset}_l050"
                    text = (src / "run.inp").read_text()
                    text = text.replace("steps 50\n", "steps 120\n", 1)
                    add = f"minimize on\nminimize_method {minimiser}\nmax_minimize_steps 200\n"
                    assert "[MD]\n" in text and "steps 120" in text
                    text = text.replace("[MD]\n", "[MD]\n" + add, 1)
                    if pol == "adaptive":
                        for old, new in (("polarization_adaptation off", "polarization_adaptation on"),
                                         ("polarization_zero_offsets on", "polarization_zero_offsets off")):
                            assert old in text
                            text = text.replace(old, new, 1)
                    name = f"{method}_{cset}_{minimiser.lower()}_{pol}"
                    ends = {}
                    for eng, cmd in engines.items():
                        d = OUT / name / eng
                        if d.exists():
                            shutil.rmtree(d)
                        d.mkdir(parents=True)
                        shutil.copyfile(src / "system.fep", d / "system.fep")
                        shutil.copyfile(FIX / "arithmetic.top", d / "system.top")
                        (d / "run.inp").write_text(text)
                        ends[eng] = run(cmd, d)
                    qd, rd = OUT / name / "q", OUT / name / "rust"
                    files = sorted(p.name for p in qd.iterdir() if p.name.startswith(("final", "run.dcd")))
                    differ = [f for f in files if not (rd / f).exists() or (qd / f).read_bytes() != (rd / f).read_bytes()]
                    if (qd / "run.en.fhe").exists():
                        files.append("run.en+.fhe vs energy_table.csv")
                        if (rd / "energy_table.csv").exists():
                            differ += energy_table_vs_q.compare(rd / "energy_table.csv", qd / "run.en",
                                                                qd / "run.en.fhe")
                        else:
                            differ.append("no energy_table.csv")
                    same = bool(files) and not differ
                    both_refuse = ends["q"] != "completed" and ends["rust"] != "completed"
                    met &= (same and ends["q"] == ends["rust"] == "completed") or both_refuse
                    print(f"{name}: Q {ends['q']} | rustFEP {ends['rust']} | files {files} | "
                          f"identical: {'yes' if same else 'NO ' + str(differ)}")
    print("all cases identical or refused by both:", met)


if __name__ == "__main__":
    main()
