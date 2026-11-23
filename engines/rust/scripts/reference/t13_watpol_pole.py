"""Criterion F (docs/t13-kernel-check.md): does a shell water whose dipole is
within `angle` rad of radial make SETTLE fail through watpol's 1e-12 clamp?

Takes a restart (qdev-rev's eq1 final state of edge 6e->1b water, seed
14380), turns one shell-1 water rigidly about its oxygen so that its dipole
makes `angle` with the radial direction (geometry: SETTLE's O-H 0.9572 A,
H-H 1.5136 A), gives its three atoms the oxygen's velocity, and writes
`start.re` into a run directory with a 5-step input (0.2 fs, no new
velocities, eq1's other settings). Q builds and rustFEP then run it.

Usage: python3 scripts/reference/t13_watpol_pole.py ANGLE RUNDIR
       python3 scripts/reference/t13_watpol_pole.py all
`all` prepares and runs ANGLE in 1e-9 1e-8 3e-8 1e-7 1e-5 with qdev0, qdev-rev
and rustFEP exact mode (1 thread) under build/t13diag/pole/ and prints each
outcome.
"""
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
from fep_estimators import _records  # noqa: E402

SRC = ROOT / "build/t13diag/runs-6e1b-s14380-qrev/water/eq1/qrev"
CENTRE = (17.072, -12.649, 22.515)  # dualtop.top solvent centre
D_OH, D_HH = 0.95720, 1.51360
NAT_SOLUTE = 104  # dualtop.top (edge 6e->1b water leg): no. of solute atoms
SHELL1 = (24.22, 24.72)


def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def run_all():
    build = ROOT / "build/t13diag"
    engines = {"q0": [str(build / "qdev0/src/q6/qdyn"), "run.inp"],
               "qrev": [str(build / "qdev-rev/src/q6/qdyn"), "run.inp"],
               "rx1": [str(ROOT / "target/release/rustfep"), "qdyn", "run.inp"]}
    for a in ("1e-9", "1e-8", "3e-8", "1e-7", "1e-5"):
        for name, cmd in engines.items():
            d = build / "pole" / f"a{a}" / name
            sys.argv = [sys.argv[0], a, str(d)]
            prepare()
            env = dict(os.environ, RUSTFEP_THREADS="1", RUSTFEP_FAST="0")
            log = subprocess.run(cmd, cwd=d, env=env, text=True, capture_output=True)
            (d / "run.log").write_text(log.stdout + log.stderr)
            end = [line.strip() for line in (log.stdout + log.stderr).splitlines()
                   if "Terminating due to" in line or "terminated abnormally" in line]
            print(f"angle {a} {name}: rc {log.returncode} {end[0] if end else 'completed'}")


def main():
    if sys.argv[1] == "all":
        return run_all()
    prepare()


def prepare():
    angle, run = float(sys.argv[1]), Path(sys.argv[2])
    data = bytearray((SRC / "final.re").read_bytes())
    recs = list(_records(bytes(data)))
    n3 = struct.unpack_from("<i", recs[0])[0]
    x = list(struct.unpack_from(f"<{n3}d", recs[0], 4))
    v = list(struct.unpack_from(f"<{n3}d", recs[1], 4))
    natom = n3 // 3
    chosen = None
    for o in range(NAT_SOLUTE, natom, 3):
        r = math.dist(x[3 * o:3 * o + 3], CENTRE)
        if SHELL1[0] + 0.1 < r < SHELL1[1] - 0.1:
            chosen = o
            break
    o = chosen
    xo = x[3 * o:3 * o + 3]
    u = unit([xo[k] - CENTRE[k] for k in range(3)])
    p = unit(cross(u, [1.0, 0.0, 0.0]))
    q = cross(u, p)
    # Dipole direction d: u turned by `angle` towards p; H atoms at +/- half
    # the HOH angle about d in the d-q plane.
    d = [math.cos(angle) * u[k] + math.sin(angle) * p[k] for k in range(3)]
    half = math.asin(0.5 * D_HH / D_OH)
    for h, sign in ((1, 1.0), (2, -1.0)):
        for k in range(3):
            x[3 * (o + h) + k] = xo[k] + D_OH * (math.cos(half) * d[k] + sign * math.sin(half) * q[k])
            v[3 * (o + h) + k] = v[3 * o + k]
    # Rewrite the two records in place (record markers unchanged).
    struct.pack_into(f"<{n3}d", data, 8, *x)
    struct.pack_into(f"<{n3}d", data, 8 * n3 + 20, *v)
    run.mkdir(parents=True, exist_ok=True)
    (run / "start.re").write_bytes(bytes(data))
    for name in ("dualtop.top", "FEP1.fep"):
        shutil.copyfile(SRC / name, run / name)
    text = (SRC / "run.inp").read_text().splitlines()
    out = []
    for line in text:
        key = line.split()[0].lower() if line.split() else ""
        if key in ("random_seed", "initial_temperature", "minimize", "minimize_method",
                   "max_minimize_steps", "minimize_tolerance", "minimize_step_size"):
            continue
        if key == "steps":
            line = "steps                     5"
        if key == "output":
            line = "output                    1"
        if key == "energy" and line.split()[1] == "5":
            line = "energy                    1"
        out.append(line)
        if line.strip().lower() == "[files]":
            out.append("restart                   start.re")
    (run / "run.inp").write_text("\n".join(out) + "\n")
    print(f"water oxygen atom {o + 1}, r = {math.dist(xo, CENTRE):.3f} A, dipole angle {angle:g} rad")


if __name__ == "__main__":
    main()
