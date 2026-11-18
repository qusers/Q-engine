"""qfep fixture cases beyond the sampled windows (T7.4; not Q fixtures).

Runs the reference qfep (built from the same archive as qdyn) on:

  benzene_alpha_gas   the benzene_fep_geometric_synthetic windows with a
      state-2 alpha of 2.5, the QQ-only mode (`gas` = 1), 50 skipped points,
      30 bins and at least 5 points per bin
  evb_two_state       synthetic two-state energy files (5 windows, 400
      frames) with one off-diagonal record per frame; qfep's own EVB
      coupling (A, mu, eta, r0) gives c1**2, c2**2 and <r_xy>
  evb_three_state     synthetic three-state files with two off-diagonal
      records; ground states from qfep's tred2/tqli diagonalisation

Writes reference/system/qfep/<case>.qfep.inp, <case>.qfep.out and the
synthetic <case>_w<k>.en files.

Usage: python3 scripts/reference/qfep_cases.py /absolute/path/to/Q
"""
import json
import os
import platform
import shutil
from pathlib import Path
import random
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/qfep"


def record(body):
    return struct.pack("<i", len(body)) + body + struct.pack("<i", len(body))


def energy_file(frames):
    """frames: list of (states, offd); states are (lambda, 15-value tail
    without lambda), offd are (i, j, Hij, rkl)."""
    out = bytearray()
    for states, offd in frames:
        for k, values in enumerate(states, start=1):
            out += record(struct.pack("<i15d", k, *values))
        out += record(b"".join(struct.pack("<iidd", *o) for o in offd))
    return bytes(out)


def state(lam, total, el, vdw):
    # lambda, total, q bonded (4), qx el/vdw, qq el/vdw, qp el/vdw, qw el/vdw, restraint
    return (lam, total, 0.0, 0.0, 0.0, 0.0, el, vdw, el, vdw, 0.0, 0.0, 0.0, 0.0, 0.0)


def synthetic(name, lambdas, rng, offd_count):
    files = []
    nstates = len(lambdas[0])
    for k, lam in enumerate(lambdas):
        frames = []
        for _ in range(400):
            base = rng.gauss(0.0, 2.0)
            states = []
            for s in range(nstates):
                # State energies shift with the window; vdW part is half the total.
                total = base + rng.gauss(4.0 * s - 3.0 * k * s / max(1, len(lambdas) - 1), 1.5)
                states.append(state(lam[s], total, 0.5 * total, 0.5 * total))
            offd = [(i + 1, i + 2, rng.gauss(-5.0, 1.0), 2.5 + rng.gauss(0.0, 0.2))
                    for i in range(offd_count)]
            frames.append((states, offd))
        path = OUT / f"{name}_w{k}.en"
        path.write_bytes(energy_file(frames))
        files.append(path.name)
    return files


def qfep_input(files, nstates, kt_line, nbins, nmin, alphas, offd_rows, coeff):
    lines = [str(len(files)), f"{nstates} 0", kt_line, str(nbins), str(nmin), *alphas,
             str(len(offd_rows)), *offd_rows, coeff, *files]
    return "\n".join(lines) + "\n"


def main():
    q = Path(sys.argv[1]).resolve()
    qr.build(q)
    src = qr.BUILD / "src/q6"
    compiler = shutil.which(os.environ.get("FC", "gfortran"))
    for name in qr.QFEP_SOURCES:
        subprocess.run([compiler, *qr.FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *qr.FLAGS, *[f"{n}.o" for n in qr.QFEP_SOURCES], *link, "-o", "qfep"],
                   cwd=src, check=True, capture_output=True)
    qfep = src / "qfep"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261118)
    # Quoted: an unquoted '/' ends qfep's list-directed read of the name.
    windows = [f"'../windows/benzene_fep_geometric_synthetic_w{k}.en'" for k in range(5)]
    two = [(1.0, 0.0), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.0, 1.0)]
    three = [(1.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 1.0, 0.0), (0.0, 0.5, 0.5), (0.0, 0.0, 1.0)]
    cases = {
        "benzene_alpha_gas": qfep_input(windows, 2, "0.596 50 1", 30, 5, ["2.5"], [], "1 -1"),
        "evb_two_state": qfep_input(synthetic("evb_two_state", two, rng, 1), 2, "0.596 20", 40, 5,
                                    ["0.0"], ["1 2 20.0 0.5 0.1 2.5"], "1 -1"),
        "evb_three_state": qfep_input(synthetic("evb_three_state", three, rng, 2), 3, "0.596 20", 40, 5,
                                      ["1.0", "-2.0"], ["1 2 15.0 0.4 0.2 2.4", "2 3 10.0 0.3 0.0 2.6"],
                                      "1 -1 0"),
    }
    for name, stdin in cases.items():
        out = subprocess.run([str(qfep)], input=stdin, cwd=OUT, text=True, capture_output=True,
                             check=True, timeout=120).stdout
        (OUT / f"{name}.qfep.inp").write_text(stdin)
        (OUT / f"{name}.qfep.out").write_text(out)
        print(f"{name}: {len(out.splitlines())} lines")
    (OUT / "cases.json").write_text(json.dumps(
        {"q_revision": qr.REVISION, "cases": sorted(cases), "seed": 20261118,
         "qfep_source_blob": qr.git(q, "rev-parse", f"{qr.REVISION}:src/q6/qfep.f90").strip()},
        indent=1) + "\n")


if __name__ == "__main__":
    main()
