"""Builds the Q binaries of the FIRE analysis (specifications/fire-minimiser.md) from
`git archive` (the Q checkout is not touched), with the reference flags of
qdyn_reference.py:

  build/fire/qdev/src/q6/qdyn          Q dev  (FIRE_REVISION), unmodified
  build/fire/qdev_trace/src/q6/qdyn    Q dev  + TRACE (below)
  build/fire/qmain_trace/src/q6/qdyn   Q main (REVISION)   + TRACE
  build/fire/qdev_ref/src/q6/qdyn      Q dev with 1ba96fe8 reverted (FIRE port fixtures)

1ba96fe8 ("adopt QGPU singularity handling for bonded forces") changes the
angle and improper force arithmetic in Q dev; rustFEP follows Q main there
and that change is not part of the FIRE port. Reverting it (the reverse of
`git show 1ba96fe8 -- src/q6/md.f90`, applied to Q dev's md.f90) isolates
FIRE, so the FIRE port can be bit-identical to Q dev on everything else.
qdev_ref also gets DUMP: when the environment variable Q_FIRE_DUMP names a
path prefix, x and v (3*natom f64 each, raw little-endian, stream access)
are written to <prefix>.pre right before `call fire_minimize`, and x to
<prefix>.post right after it. It only reads x and v; without Q_FIRE_DUMP it
does nothing.

TRACE adds one subroutine called at the end of `pot_energy` (master only).
When the environment variable Q_TRACE names a file it writes, per call, the
call number, E%potential, the RMS and the maximum |component| of the raw
gradient d (before FIRE's constraint projection) at full precision. Without
Q_TRACE it does nothing, so results are unchanged; it adds no arithmetic to
the simulation.

  python3 scripts/reference/fire_q_build.py /path/to/Q        # all but qdev_ref
  python3 scripts/reference/fire_q_build.py /path/to/Q ref    # qdev_ref only
  python3 scripts/reference/fire_q_build.py /path/to/Q fix    # corrected FIRE:

  build/fire-fix/qfix/src/q6/qdyn       FIRE_REVISION + FIRE_FIX_PATCH (thrombin runs)
  build/fire-fix/qfix_ref/src/q6/qdyn   the same with 1ba96fe8 reverted and the DUMP
                                        hook (fixtures of fire_fix/)

The provenance of the Q patches under reference/q6/ is recorded in
reference/PROVENANCE.md.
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
from q_revision import FIRE_FIX_PATCH, FIRE_REVISION, REVISION  # noqa: E402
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


REF_REVERT = "1ba96fe8"


DUMP = """
subroutine fire_port_dump(suffix, with_v)
  ! FIRE port fixture (not part of upstream Q; scripts/reference/fire_q_build.py).
  character(*), intent(in) :: suffix
  logical, intent(in) :: with_v
  character(len=4096) :: prefix
  integer :: length, status
  if (nodeid .ne. 0) return
  call get_environment_variable('Q_FIRE_DUMP', prefix, length, status)
  if (status .ne. 0 .or. length .eq. 0) return
  open(unit=97, file=trim(prefix)//suffix, status='replace', access='stream', form='unformatted', &
       action='write')
  write(97) x(1:3*natom)
  if (with_v) write(97) v(1:3*natom)
  close(97)
end subroutine fire_port_dump
"""


def build(q, rev, sources, dest, trace, revert=None, patch=None):
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", q, "archive", rev, "src/q6"], check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(dest, filter="data")
    src = dest / "src/q6"
    if patch:
        subprocess.run(["patch", "-p1"], input=(ROOT / patch).read_text(), text=True, cwd=dest, check=True,
                       capture_output=True)
    if revert:
        diff = subprocess.run(["git", "-C", q, "show", revert, "--", "src/q6/md.f90"], check=True,
                              capture_output=True, text=True).stdout
        subprocess.run(["patch", "-R", "-p1"], input=diff, text=True, cwd=dest, check=True, capture_output=True)
        md = src / "md.f90"
        text = md.read_text()
        call = "    call fire_minimize\n"
        marker = "end subroutine pot_energy\n"
        assert text.count(call) == 1 and text.count(marker) == 1
        text = text.replace(call, "    call fire_port_dump('.pre', .true.)\n" + call
                            + "    call fire_port_dump('.post', .false.)\n", 1)
        text = text.replace(marker, marker + DUMP, 1)
        md.write_text(text)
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
    if sys.argv[2:] == ["fix"]:
        fix = ROOT / "build/fire-fix"
        build(q, FIRE_REVISION, DEV_SOURCES, fix / "qfix", False, patch=FIRE_FIX_PATCH)
        build(q, FIRE_REVISION, DEV_SOURCES, fix / "qfix_ref", False, revert=REF_REVERT, patch=FIRE_FIX_PATCH)
        return
    if sys.argv[2:] == ["ref"]:
        build(q, FIRE_REVISION, DEV_SOURCES, out / "qdev_ref", False, revert=REF_REVERT)
        return
    build(q, FIRE_REVISION, DEV_SOURCES, out / "qdev", False)
    build(q, FIRE_REVISION, DEV_SOURCES, out / "qdev_trace", True)
    build(q, REVISION, MAIN_SOURCES, out / "qmain_trace", True)


if __name__ == "__main__":
    main()
