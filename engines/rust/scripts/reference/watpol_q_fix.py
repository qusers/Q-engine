"""Criterion S3 (docs/watpol-minimize.md): rustFEP's two water-polarisation
repairs against the same repairs in Fortran.

  python3 scripts/reference/watpol_q_fix.py <Q-firefix checkout> <commit> <t13diag build dir>

Builds serial qdyn from `git archive <commit>` of the local Q checkout (Q dev
74f4739c + the FIRE patch + reference/q6/watpol-repairs.patch) with 1ba96fe8
reverted, as the constraint oracles do, into build/watpol-fix/. The third
argument is the build directory of an earlier diagnostic run
(`build/t13diag`): its unrepaired reverted Q dev build and its eq1 end state
of edge 6e->1b (water leg, seed 14380) are reused.

Cases, each run by the unrepaired Q dev, the repaired Q and rustFEP (exact
mode, 1 thread); every output file of the repaired Q is compared byte for
byte with rustFEP's:

  pole_<angle>  one shell water turned to <angle> rad from radial, 5 steps
                (t13_watpol_pole.py's construction)
  sd            eq1 of that edge with its steepest descent, 300 MD steps
                (two polarisation updates)

The provenance of the Q patches under reference/q6/ is recorded in
reference/PROVENANCE.md.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import fire_q_build as fq  # noqa: E402
import t13_watpol_pole as pole  # noqa: E402

OUT = ROOT / "build/watpol-fix"
ANGLES = ("1e-12", "1e-9", "3e-9", "1e-8", "3e-8", "1e-7", "1e-5", "9e-5", "2e-4", "1e-3")


def run(cmd, d):
    env = dict(os.environ, RUSTFEP_THREADS="1", RUSTFEP_FAST="0")
    r = subprocess.run(cmd, cwd=d, env=env, text=True, capture_output=True)
    (d / "run.log").write_text(r.stdout + r.stderr)
    end = [line.strip() for line in (r.stdout + r.stderr).splitlines()
           if "Terminating due to" in line or "terminated abnormally" in line]
    return end[0] if end else "completed"


def same_outputs(a, b):
    names = sorted(p.name for p in a.iterdir() if p.suffix in (".re", ".en", ".dcd") and p.name != "start.re")
    assert names, a
    return [n for n in names if not (b / n).exists() or (a / n).read_bytes() != (b / n).read_bytes()], names


def main():
    q, commit, diag = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
    fq.build(q, commit, fq.DEV_SOURCES, OUT / "qfix_ref", False, revert=fq.REF_REVERT)
    subprocess.run(["cargo", "build", "--release", "-q"], cwd=ROOT, check=True)
    engines = {
        "qold": [str(diag / "qdev-rev/src/q6/qdyn"), "run.inp"],
        "qfix": [str(OUT / "qfix_ref/src/q6/qdyn"), "run.inp"],
        "rust": [str(ROOT / "target/release/rustfep"), "qdyn", "run.inp"],
    }
    pole.SRC = diag / "runs-6e1b-s14380-qrev/water/eq1/qrev"
    for a in ANGLES:
        ends = {}
        for name, cmd in engines.items():
            d = OUT / f"pole_{a}" / name
            if d.exists():
                shutil.rmtree(d)
            sys.argv = [sys.argv[0], a, str(d)]
            pole.prepare()
            ends[name] = run(cmd, d)
        bad, names = same_outputs(OUT / f"pole_{a}/qfix", OUT / f"pole_{a}/rust")
        old, _ = same_outputs(OUT / f"pole_{a}/qfix", OUT / f"pole_{a}/qold")
        print(f"pole {a}: unrepaired Q: {ends['qold']} | repaired Q: {ends['qfix']} | rustFEP: {ends['rust']} | "
              f"rustFEP = repaired Q: {'yes' if not bad else 'NO ' + str(bad)} ({len(names)} files) | "
              f"repaired Q = unrepaired Q: {'yes' if not old else 'no'}")
    ends = {}
    for name, cmd in engines.items():
        d = OUT / "sd" / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for f in ("dualtop.top", "FEP1.fep"):
            shutil.copyfile(pole.SRC / f, d / f)
        text = (pole.SRC / "run.inp").read_text().splitlines()
        text = ["steps                     300" if line.split()[:1] == ["steps"] else line for line in text]
        (d / "run.inp").write_text("\n".join(text) + "\n")
        ends[name] = run(cmd, d)
        log = (d / "run.log").read_text()
        ends[name] += f", reset line: {'yes' if 'averages reset after the minimization' in log else 'no'}"
    bad, names = same_outputs(OUT / "sd/qfix", OUT / "sd/rust")
    old, _ = same_outputs(OUT / "sd/qfix", OUT / "sd/qold")
    print(f"sd: unrepaired Q: {ends['qold']} | repaired Q: {ends['qfix']} | rustFEP: {ends['rust']} | "
          f"rustFEP = repaired Q: {'yes' if not bad else 'NO ' + str(bad)} ({len(names)} files) | "
          f"repaired Q = unrepaired Q: {'yes' if not old else 'no'}")


if __name__ == "__main__":
    main()
