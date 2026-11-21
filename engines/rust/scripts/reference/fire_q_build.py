"""Builds the Q binaries of the FIRE analysis (docs/fire-minimiser.md) from
`git archive` (the Q checkout is not touched), with the reference flags of
qdyn_reference.py:

  build/fire/qdev/src/q6/qdyn          Q dev  (FIRE_REVISION), unmodified
  build/fire/qdev_trace/src/q6/qdyn    Q dev  + TRACE (below)
  build/fire/qmain_trace/src/q6/qdyn   Q main (REVISION)   + TRACE

TRACE adds one subroutine called at the end of `pot_energy` (master only).
When the environment variable Q_TRACE names a file it writes, per call, the
call number, E%potential, the RMS and the maximum |component| of the raw
gradient d (before FIRE's constraint projection) at full precision. Without
Q_TRACE it does nothing, so results are unchanged; it adds no arithmetic to
the simulation.

  python3 scripts/reference/fire_q_build.py /path/to/Q
"""
import io
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
from q_revision import FIRE_REVISION, REVISION  # noqa: E402
from qdyn_reference import FLAGS  # noqa: E402

MAIN_SOURCES = ["sizes", "misc", "nrgy", "mpiglob", "prmfile", "index", "topo", "mask", "trj", "qatom", "md",
                "qdyn"]
# Q dev's makefile: qdyn also needs lincs.o and settle.o (md uses them).
DEV_SOURCES = ["sizes", "misc", "nrgy", "mpiglob", "prmfile", "index", "topo", "mask", "trj", "qatom", "lincs",
               "settle", "md", "qdyn"]

TRACE = """
subroutine fire_analysis_trace
  ! FIRE analysis trace (not part of upstream Q; scripts/reference/fire_q_build.py).
  character(len=4096), save :: path = ''
  logical, save :: checked = .false., active = .false.
  integer, save :: ncall = 0
  integer :: length, status, n3
  if (nodeid .ne. 0) return
  if (.not. checked) then
    checked = .true.
    call get_environment_variable('Q_TRACE', path, length, status)
    active = (status == 0 .and. length > 0)
    if (active) open(unit=96, file=trim(path), status='replace', action='write')
  end if
  if (.not. active) return
  ncall = ncall + 1
  n3 = 3*natom
  write(96,'(i8,3(1x,es24.16))') ncall, E%potential, &
    sqrt(dot_product(d(1:n3), d(1:n3))/n3), maxval(abs(d(1:n3)))
  flush(96)
end subroutine fire_analysis_trace
"""


def build(q, rev, sources, dest, trace):
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", q, "archive", rev, "src/q6"], check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(dest, filter="data")
    src = dest / "src/q6"
    if trace:
        md = src / "md.f90"
        text = md.read_text()
        marker = "end subroutine pot_energy\n"
        assert text.count(marker) == 1, "pot_energy end not unique"
        text = text.replace(marker, "  call fire_analysis_trace\n" + marker + TRACE, 1)
        md.write_text(text)
    if rev == REVISION:
        # Q main's qdyn.f90 needs the macOS signal-handler declarations of the
        # reference patch (qdyn.f90 part only; Q dev already has them).
        patch = (ROOT / "reference/q6/qdyn.patch").read_text()
        part = patch[patch.index("diff -ruN -x * a/src/q6/qdyn.f90"):]
        subprocess.run(["patch", "-p1"], input=part, text=True, cwd=dest, check=True, capture_output=True)
    compiler = shutil.which("gfortran")
    for name in sources:
        subprocess.run([compiler, *FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *FLAGS, *[f"{n}.o" for n in sources], *link, "-o", "qdyn"], cwd=src, check=True,
                   capture_output=True)
    print(src / "qdyn")


def main():
    q = sys.argv[1]
    out = ROOT / "build/fire"
    build(q, FIRE_REVISION, DEV_SOURCES, out / "qdev", False)
    build(q, FIRE_REVISION, DEV_SOURCES, out / "qdev_trace", True)
    build(q, REVISION, MAIN_SOURCES, out / "qmain_trace", True)


if __name__ == "__main__":
    main()
