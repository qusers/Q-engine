"""Fixtures of the FIRE port (specifications/fire-minimiser.md, Part 2, P1-P3).

Runs Q dev (FIRE_REVISION, built from `git archive` by
`fire_q_build.py <Q> ref` into build/fire/qdev_ref: 1ba96fe8, Q dev's bonded
singularity handling, reverted because rustFEP keeps Q main's bonded
arithmetic, plus an inert x/v dump around `fire_minimize`) on the Na+-benzene-SPC water sphere
of the existing `sphere/na_water_minimize` fixture (topology and FEP file
reused as they are) and writes reference/system/fire/:

  <case>.inp        the qdyn input (files: system.top, system.fep)
  <case>.en, .re    Q dev's energy file and final restart (P1 cases)
  <case>.pre, .post x and v right before fire_minimize, x right after it
                    (raw f64; P2 case)
  <case>.fire.txt   Q dev's FIRE block of stdout ("Fast inertial ..." to the
                    last "Pair list rebuilds" line); absent without FIRE
  manifest.json     revision, binary hash, source fixture hashes, inputs

Cases:
  na_water_fire          minimize_method FIRE, 200 steps per phase, 30 MD steps, no MD constraints (P1)
  na_water_fire_off      the same with minimize off (P1 control)
  na_water_fire_shake    shake_solvent on, minimize_freeze_qatoms on, steps 0 (P2)

  python3 scripts/bench/locked.py python3 scripts/reference/fire_fixtures.py

With `fix` (docs/fire-fix.md, Part 2): the corrected FIRE of patched Q dev
(FIRE_REVISION + FIRE_FIX_PATCH, `fire_q_build.py <Q> fix` -> build/fire-fix/qfix_ref)
into reference/system/fire_fix/, with one more case:
  na_water_fire_hshake   shake_solvent and shake_hydrogens on, no freeze, steps 0 (dumps)

  python3 scripts/bench/locked.py python3 scripts/reference/fire_fixtures.py fix
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
from q_revision import FIRE_BRANCH, FIRE_FIX_LOCAL_COMMIT, FIRE_FIX_PATCH, FIRE_REVISION  # noqa: E402

FIX = sys.argv[1:] == ["fix"]
QDYN = ROOT / ("build/fire-fix/qfix_ref/src/q6/qdyn" if FIX else "build/fire/qdev_ref/src/q6/qdyn")
SRC = ROOT / "reference/system/sphere"
OUT = ROOT / ("reference/system/fire_fix" if FIX else "reference/system/fire")
RUNS = ROOT / ("build/fire-fix/fixtures" if FIX else "build/fire/fixtures")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def edit(text, pairs):
    for old, new in pairs:
        assert text.count(old) == 1, old
        text = text.replace(old, new, 1)
    return text


def inputs():
    base = (SRC / "na_water_minimize_driver.inp").read_text()
    base = edit(base, [("max_minimize_steps        8", "max_minimize_steps        200")])
    fire = edit(base, [("[MD]\n", "[MD]\nminimize_method           FIRE\n")])
    cases = {
        "na_water_fire": fire,
        "na_water_fire_off": edit(base, [("minimize                  on", "minimize                  off")]),
        "na_water_fire_shake": edit(fire, [
            ("[MD]\n", "[MD]\nminimize_freeze_qatoms    on\n"),
            ("steps                     30", "steps                     0"),
            ("shake_solvent             off", "shake_solvent             on"),
        ]),
    }
    if FIX:
        cases["na_water_fire_hshake"] = edit(fire, [
            ("steps                     30", "steps                     0"),
            ("shake_solvent             off", "shake_solvent             on"),
            ("shake_hydrogens           off", "shake_hydrogens           on"),
        ])
    return cases


def fire_block(log):
    lines = log.splitlines()
    start = [i for i, l in enumerate(lines) if l.startswith("Fast inertial relaxation engine")]
    end = [i for i, l in enumerate(lines) if l.startswith("Pair list rebuilds")]
    if not start:
        return None
    return "\n".join(lines[start[0]:end[-1] + 1]) + "\n"


def main():
    OUT.mkdir(exist_ok=True)
    manifest = {
        "q_branch": FIRE_BRANCH,
        "q_revision": FIRE_REVISION,
        "patch": ("reverse of `git show 1ba96fe8 -- src/q6/md.f90`; inert Q_FIRE_DUMP hook (fire_q_build.py)"
                  + (f"; {FIRE_FIX_PATCH} (sha256 {sha(ROOT / FIRE_FIX_PATCH)}, = local commit "
                     f"{FIRE_FIX_LOCAL_COMMIT}, not upstream)" if FIX else "")),
        "qdyn_sha256": sha(QDYN), "built_by": "scripts/reference/fire_q_build.py",
        "source": {f"sphere/na_water_minimize.{e}": sha(SRC / f"na_water_minimize.{e}") for e in ("top", "fep")},
        "cases": {},
    }
    for case, text in inputs().items():
        run = RUNS / case
        if run.exists():
            shutil.rmtree(run)
        run.mkdir(parents=True)
        shutil.copy(SRC / "na_water_minimize.top", run / "system.top")
        shutil.copy(SRC / "na_water_minimize.fep", run / "system.fep")
        (run / "run.inp").write_text(text)
        shake = case in ("na_water_fire_shake", "na_water_fire_hshake")
        env = dict(os.environ, Q_FIRE_DUMP=str(run / "dump")) if shake else None
        log = subprocess.run([str(QDYN), "run.inp"], cwd=run, capture_output=True, text=True, check=True,
                             env=env).stdout
        (run / "q.log").write_text(log)
        assert "terminated normally" in log, case
        (OUT / f"{case}.inp").write_text(text)
        if shake:
            shutil.copy(run / "dump.pre", OUT / f"{case}.pre")
            shutil.copy(run / "dump.post", OUT / f"{case}.post")
        else:
            shutil.copy(run / "run.en", OUT / f"{case}.en")
            shutil.copy(run / "final.re", OUT / f"{case}.re")
        block = fire_block(log)
        if block:
            (OUT / f"{case}.fire.txt").write_text(block)
        manifest["cases"][case] = {"fire_block": block is not None}
        print(case, "ok")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
