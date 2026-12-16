"""Builds Q (pinned revision, `git archive`; the checkout is not touched)
with reference/q6/minimize-reset-polarisation.patch applied, for criterion
T12.3 (d): serial qdyn in build/watpol/q/src/q6/qdyn, built exactly as the
reference qdyn (qdyn_reference.py: same flags, reference/q6/qdyn.patch
first), so the only difference from build/qdyn is the patch under test.

  python3 scripts/reference/watpol_q_patch.py /path/to/Q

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
from q_revision import REVISION  # noqa: E402
from qdyn_reference import FLAGS, SOURCES  # noqa: E402

PATCH = ROOT / "reference/q6/minimize-reset-polarisation.patch"
BUILD = ROOT / "build/watpol/q"


def main():
    q = sys.argv[1]
    BUILD.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", "-C", q, "archive", REVISION, "src/q6"], check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(BUILD, filter="data")
    # As the reference build: qdyn.patch first (gfortran signal handlers on
    # macOS, opt-in dumps), then the change under test.
    for patch in (ROOT / "reference/q6/qdyn.patch", PATCH):
        subprocess.run(["patch", "-p1", "-i", str(patch)], cwd=BUILD, check=True, capture_output=True)
    src = BUILD / "src/q6"
    compiler = shutil.which("gfortran")
    for name in SOURCES:
        subprocess.run([compiler, *FLAGS, "-c", f"{name}.f90"], cwd=src, check=True, capture_output=True)
    link = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
    subprocess.run([compiler, *FLAGS, *[f"{n}.o" for n in SOURCES], *link, "-o", "qdyn"], cwd=src, check=True,
                   capture_output=True)
    print(src / "qdyn")


if __name__ == "__main__":
    main()
