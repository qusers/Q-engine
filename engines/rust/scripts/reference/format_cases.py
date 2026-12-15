"""Oracle for gfortran F and I edit descriptors as Q's programs print them.

Compiles a small Fortran program with the reference flags (qdyn_reference.
FLAGS) and writes reference/system/qfep/format_cases.txt: one line per
binary64 value, its bits in hex, then the value printed with each F format
in FORMATS between bars. A second block prints integers with I formats.

Values: random magnitudes from 1e-6 to 1e12 of both signs, decimal ties at
each printed precision (exact and near-exact in binary), zeros of both
signs, the largest values that fit each width, infinities and NaN.

Usage: python3 scripts/reference/format_cases.py
"""
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import qdyn_reference as qr  # noqa: E402

OUT = ROOT / "reference/system/qfep/format_cases.txt"
FORMATS = ["f6.2", "f6.3", "f8.2", "f8.3", "f8.6", "f9.2", "f9.3", "f10.1", "f10.3"]
IFORMATS = ["i1", "i2", "i4", "i5", "i6", "i8"]


def values():
    rng = random.Random(20261118)
    out = [0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1.0, -1.0, 0.5, -0.5]
    for _ in range(4000):
        mag = 10 ** rng.uniform(-6, 12)
        out.append(rng.choice([-1, 1]) * mag)
    for d in range(1, 7):
        for k in range(0, 400):
            tie = (k + 0.5) / 10 ** d
            for v in (tie, -tie, tie * (1 + 2 ** -52), tie * (1 - 2 ** -52)):
                out.append(v)
    for w in (6, 8, 9, 10):
        for d in (1, 2, 3, 6):
            if d < w - 1:
                top = 10 ** (w - d - 1)
                out += [top - 0.5 * 10 ** -d, top - 0.6 * 10 ** -d, -(top / 10) + 0.4 * 10 ** -d,
                        -(top / 10) + 0.5 * 10 ** -d, -(top / 10) + 0.6 * 10 ** -d]
    return out


def main():
    vals = values()
    ints = [0, 1, -1, 9, 10, -9, -10, 99, 100, -99, 999, 1000, 9999, 10000, -9999, 99999, 100000,
            -99999, 999999, 1000000, 12345678, -1234567, 2147483647, -2147483648]
    fmt = ",".join(f'"|",{f}' for f in FORMATS)
    ifmt = ",".join(f'"|",{f}' for f in IFORMATS)
    src = f"""program fmt
  implicit none
  integer :: n, i, k
  integer(8) :: bits
  real(8) :: x
  read(*,*) n
  do i = 1, n
    read(*,*) bits
    x = transfer(bits, x)
    write(*,'(z16.16,{fmt},a)') bits, {", ".join("x" for _ in FORMATS)}, '|'
  end do
  read(*,*) n
  do i = 1, n
    read(*,*) k
    write(*,'(i12,{ifmt},a)') k, {", ".join("k" for _ in IFORMATS)}, '|'
  end do
end program fmt
"""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "fmt.f90").write_text(src)
        compiler = shutil.which(os.environ.get("FC", "gfortran"))
        link = []
        if sys.platform == "darwin":
            sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
            link = ["-isysroot", sdk, "-L" + str(Path(sdk) / "usr/lib")]
        subprocess.run([compiler, *qr.FLAGS, "fmt.f90", *link, "-o", "fmt"], cwd=tmp, check=True)
        stdin = [str(len(vals))] + [str(struct.unpack("<q", struct.pack("<d", v))[0]) for v in vals]
        stdin += [str(len(ints))] + [str(k) for k in ints]
        out = subprocess.run([str(Path(tmp) / "fmt")], input="\n".join(stdin) + "\n", text=True,
                             capture_output=True, check=True).stdout
    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = f"# gfortran edit descriptors; formats {' '.join(FORMATS)}; integers {' '.join(IFORMATS)}\n"
    OUT.write_text(header + out)
    print(f"{OUT.relative_to(ROOT)}: {len(vals)} values, {len(ints)} integers")


if __name__ == "__main__":
    main()
