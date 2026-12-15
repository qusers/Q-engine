"""Q dev qfep fixtures: energies.csv and stdout (docs/qfep-energies-csv.md).

Builds qfep from `git archive` of Q `dev` (DEV_REVISION in q_revision.py) with
the fixture flags of qdyn_reference.py, runs it on every existing qfep case
(reference/system/windows/*.qfep.inp and reference/system/qfep/*.qfep.inp)
in a scratch copy of the case directory, and writes

  reference/system/qfep-dev/<case>.energies.csv
  reference/system/qfep-dev/<case>.qfep.out
  reference/system/qfep-dev/f06_values.txt   gfortran f0.6 of a value list
  reference/system/qfep-dev/cases.json       revision, flags, source blob

Usage: python3 scripts/reference/qfep_csv_cases.py /absolute/path/to/Q
"""
import io
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402
from q_revision import DEV_REVISION  # noqa: E402

SYSTEM = ROOT / "reference/system"
OUT = SYSTEM / "qfep-dev"
BUILD = ROOT / "build/qfep-dev"
SOURCES = ["sizes", "misc", "nrgy", "parse", "qfep"]

# C2 value list: zero, signed zero, |x| < 1, ties, large magnitudes.
VALUES = [0.0, -0.0, 0.5, -0.5, 1e-7, -1e-7, 4e-7, 5e-7, -5e-7, 6e-7, 0.0000005,
          0.1234565, 0.1234575, 1.0000005, -1.0000005, 2.5, -2.5, 123.456789,
          -123.4567894999, 99999.9999995, -99999.9999995, 1e10, -1e10, 1.23456789e15,
          3.141592653589793, -2.718281828459045, 0.999999, 0.9999995, -0.9999995,
          1e-300, 7.0e-6, 1.5e-6, 2.5e-6, -3.5e-6,
          # Exact binary ties at the sixth decimal.
          0.0078125, -0.0078125, 0.0234375, 0.0390625, 1.0078125, 2.0234375]


def fc():
    return shutil.which(os.environ.get("FC", "gfortran"))


def link_flags():
    if platform.system() != "Darwin":
        return []
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    return ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]


def build(q):
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True)
    archive = qr.git(q, "archive", DEV_REVISION, "src/q6", text=False)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(BUILD, filter="data")
    src = BUILD / "src/q6"
    for name in SOURCES:
        subprocess.run([fc(), *qr.FLAGS, "-c", f"{name}.f90"], cwd=src, check=True,
                       capture_output=True)
    subprocess.run([fc(), *qr.FLAGS, *[f"{n}.o" for n in SOURCES], *link_flags(), "-o", "qfep"],
                   cwd=src, check=True, capture_output=True)
    return src / "qfep"


def f06(tmp):
    prog = Path(tmp) / "f06.f90"
    # Exact binary64 values, passed as their int64 bit patterns.
    bits = [int.from_bytes(struct.pack("<d", v), "little", signed=True) for v in VALUES]
    prog.write_text("program f06\n  integer(8) :: b\n  integer :: ios\n  do\n"
                    "    read(*,*,iostat=ios) b\n    if (ios /= 0) exit\n"
                    "    write(*,'(f0.6)') transfer(b, 1d0)\n  end do\nend program f06\n")
    exe = Path(tmp) / "f06"
    subprocess.run([fc(), *qr.FLAGS, str(prog), *link_flags(), "-o", str(exe)], check=True,
                   capture_output=True)
    out = subprocess.run([str(exe)], input="".join(f"{b}\n" for b in bits), check=True,
                         capture_output=True, text=True).stdout
    return "".join(f"{b} {line}\n" for b, line in zip(bits, out.splitlines()))


def main():
    q = Path(sys.argv[1]).resolve()
    qfep = build(q)
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        (OUT / "f06_values.txt").write_text(f06(tmp))
        for inp in sorted([*SYSTEM.glob("windows/*.qfep.inp"), *SYSTEM.glob("qfep/*.qfep.inp")]):
            name = inp.name.removesuffix(".qfep.inp")
            # Inputs name files relative to their own directory (`../windows/`).
            work = Path(tmp) / name / inp.parent.name
            work.mkdir(parents=True)
            if inp.parent.name != "windows":
                (work.parent / "windows").symlink_to(SYSTEM / "windows")
            for f in inp.parent.glob("*.en"):
                (work / f.name).symlink_to(f)
            stdin = inp.read_text()
            out = subprocess.run([str(qfep)], input=stdin, cwd=work, text=True,
                                 capture_output=True, check=True).stdout
            (OUT / f"{name}.qfep.out").write_text(out)
            shutil.copyfile(work / "energies.csv", OUT / f"{name}.energies.csv")
            cases.append({"case": name, "input": str(inp.relative_to(SYSTEM))})
            print(f"{name}: done")
        # C4: more points to skip than the files hold, so qfep stops inside
        # part 0 after the first file; the CSV holds the header and every
        # record read until then. (A missing file is not used: Q then reads
        # the next input line as a replacement name, which rustFEP does not.)
        inp = SYSTEM / "qfep/evb_two_state.qfep.inp"
        work = Path(tmp) / "skip_too_many" / "qfep"
        work.mkdir(parents=True)
        for f in inp.parent.glob("evb_two_state_w*.en"):
            (work / f.name).symlink_to(f)
        stdin = inp.read_text().replace("\n0.596 20\n", "\n0.596 1000\n", 1)
        run = subprocess.run([str(qfep)], input=stdin, cwd=work, text=True, capture_output=True)
        assert "less than number of points to skip" in run.stdout, run.stdout[-500:]
        (OUT / "skip_too_many.qfep.inp").write_text(stdin)
        (OUT / "skip_too_many.qfep.out").write_text(run.stdout)
        shutil.copyfile(work / "energies.csv", OUT / "skip_too_many.energies.csv")
        cases.append({"case": "skip_too_many", "input": "qfep-dev/skip_too_many.qfep.inp",
                      "fails": True, "energy_files": "qfep"})
        print("skip_too_many: done")
    meta = {"q_revision": DEV_REVISION, "branch": "dev", "flags": qr.FLAGS,
            "qfep_source_blob": qr.git(q, "rev-parse", f"{DEV_REVISION}:src/q6/qfep.f90").strip(),
            "cases": cases}
    (OUT / "cases.json").write_text(json.dumps(meta, indent=1) + "\n")
    # The run writes into the existing directory without clearing it, so a
    # file left by an earlier (draft) run would survive as an unlisted
    # fixture (docs/test-infra.md, I1). Refuse loudly instead.
    written = {"f06_values.txt", "cases.json", "skip_too_many.qfep.inp"}
    for c in cases:
        written |= {f"{c['case']}.qfep.out", f"{c['case']}.energies.csv"}
    stale = sorted(p.name for p in OUT.iterdir() if p.name not in written)
    if stale:
        sys.exit(f"{OUT} holds files this run did not write: {', '.join(stale)}; "
                 "delete them by hand, then run scripts/reference/verify_fixtures.py")


if __name__ == "__main__":
    main()
