"""QGPU's SETTLE kernel on the host, as an oracle for rustFEP's SETTLE
(docs/constraints-issues.md, criterion I9.4).

QGPU has SETTLE only as a CUDA kernel (src/core/cuda/src/cuda_settle.cu at
QGPU_CONSTRAINTS_REVISION). This script takes that file from `git archive`,
extracts `clamp_nonnegative`, `calc_fast_water_shake_kernel` and
`make_fast_water` with purely textual substitutions (CUDA qualifiers removed,
`rsqrt` -> correctly rounded `1/sqrt`, the thread index passed as an
argument; see scripts/reference/qgpu_settle_driver.cpp), compiles them with
clang++ -O2 -ffp-contract=off and runs them on N seeded random SPC waters:

  old: exact SPC geometry, random orientation, oxygen uniform in a 20 A ball
  new: old + per-atom displacement of random direction and length <= 0.05 A

Writes reference/system/constraints-issues/qgpu_settle/{input.f64,qgpu.f64}
(little-endian f64; input: per water 9 old then 9 new coordinates; qgpu: 9
constrained coordinates per water) and cases.json (revision, substitutions,
compiler, flags, geometry, seed, hashes).

Usage: python3 scripts/reference/qgpu_settle.py /absolute/path/to/Q
"""
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reference"))
import q_revision  # noqa: E402

OUT = ROOT / "reference/system/constraints-issues/qgpu_settle"
BUILD = ROOT / "build/qgpu-settle"
DRIVER = ROOT / "scripts/reference/qgpu_settle_driver.cpp"
FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off"]
N = 10000
SEED = 20261121
D_OH = 1.0
D_HH = 2.0 * math.sin(math.radians(109.47) / 2.0)
M_O = 15.9994
M_H = 1.008
SUBSTITUTIONS = [
    ("__device__ ", ""),
    ("__global__ ", ""),
    ("rsqrt(", "host_rsqrt("),
    ("int idx = blockIdx.x * blockDim.x + threadIdx.x;", "int idx = host_idx;"),
    ("const coord_t* xcoords) {", "const coord_t* xcoords, int host_idx) {"),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def kernel(q):
    source = subprocess.run(
        ["git", "-C", str(q), "show",
         f"{q_revision.QGPU_CONSTRAINTS_REVISION}:src/core/cuda/src/cuda_settle.cu"],
        check=True, capture_output=True, text=True).stdout
    start = source.index("__device__ double clamp_nonnegative")
    stop = source.index("void CudaSettleSolver::init")
    body = source[start:stop].replace("}  // namespace\n", "")
    for old, new in SUBSTITUTIONS:
        if old not in body:
            raise RuntimeError(f"substitution anchor missing: {old!r}")
        body = body.replace(old, new)
    return source, body


def rotation(rng):
    # Uniform random rotation from a normalised Gaussian quaternion.
    q = [rng.gauss(0.0, 1.0) for _ in range(4)]
    n = math.sqrt(sum(c * c for c in q))
    w, x, y, z = (c / n for c in q)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def waters():
    rng = random.Random(SEED)
    half = 0.5 * D_HH
    height = math.sqrt(D_OH * D_OH - half * half)
    local = [(0.0, 0.0, 0.0), (half, -height, 0.0), (-half, -height, 0.0)]
    values = []
    for _ in range(N):
        while True:
            centre = [rng.uniform(-20.0, 20.0) for _ in range(3)]
            if sum(c * c for c in centre) <= 400.0:
                break
        r = rotation(rng)
        old = []
        for atom in local:
            old.extend(centre[i] + sum(r[i][k] * atom[k] for k in range(3)) for i in range(3))
        new = list(old)
        for a in range(3):
            d = [rng.gauss(0.0, 1.0) for _ in range(3)]
            n = math.sqrt(sum(c * c for c in d))
            length = rng.uniform(0.0, 0.05)
            for i in range(3):
                new[3 * a + i] += d[i] / n * length
        values.extend(old + new)
    return values


def main():
    q = Path(sys.argv[1]).resolve()
    source, body = kernel(q)
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True)
    (BUILD / "qgpu_settle_kernel.inc").write_text(body)
    compiler = shutil.which("clang++")
    exe = BUILD / "qgpu-settle"
    subprocess.run([compiler, *FLAGS, f"-I{BUILD}", str(DRIVER), "-o", str(exe)], check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    data = struct.pack(f"<{18 * N}d", *waters())
    (OUT / "input.f64").write_bytes(data)
    subprocess.run([str(exe), str(OUT / "input.f64"), str(OUT / "qgpu.f64"), str(N), repr(D_OH),
                    repr(D_HH), repr(M_O), repr(M_H)], check=True)
    record = {
        "qgpu_revision": q_revision.QGPU_CONSTRAINTS_REVISION,
        "qgpu_branch": q_revision.QGPU_CONSTRAINTS_BRANCH,
        "source": "src/core/cuda/src/cuda_settle.cu",
        "source_sha256": sha(source.encode()),
        "kernel_inc_sha256": sha(body.encode()),
        "driver_sha256": sha(DRIVER.read_bytes()),
        "substitutions": SUBSTITUTIONS,
        "compiler": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "flags": FLAGS,
        "waters": N, "seed": SEED, "d_oh": D_OH, "d_hh": D_HH, "m_o": M_O, "m_h": M_H,
        "max_displacement": 0.05, "ball_radius": 20.0,
        "files": {f: sha((OUT / f).read_bytes()) for f in ["input.f64", "qgpu.f64"]},
    }
    (OUT / "cases.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record["files"]))


if __name__ == "__main__":
    main()
