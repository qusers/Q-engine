"""Q restart files (md.f90 write_xfin / prep_coord / wat_shells): Fortran
unformatted sequential records with 4-byte length markers (gfortran):
`nat3, x(1:nat3)` and `nat3, v(1:nat3)` (integer(4), real(8)), then for a
sphere with water polarisation restraints `nshell, theta_corr(1:nshell)`
(integer(4), default REAL). Periodic-box records are not supported.
"""
from pathlib import Path
import struct

import numpy as np


def _records(data):
    pos, out = 0, []
    while pos < len(data):
        (n,) = struct.unpack_from("<i", data, pos)
        body = data[pos + 4:pos + 4 + n]
        (m,) = struct.unpack_from("<i", data, pos + 4 + n)
        if m != n or len(body) != n:
            raise ValueError("Malformed unformatted record")
        out.append(body)
        pos += n + 8
    return out


def read(path):
    """Returns x, v ([natom][3] binary64) and theta_corr (F32 values as
    floats; empty without the polarisation record)."""
    records = _records(Path(path).read_bytes())
    if len(records) not in (2, 3):
        raise ValueError("Unsupported restart file (periodic box?)")
    arrays = []
    for body in records[:2]:
        (nat3,) = struct.unpack_from("<i", body)
        if len(body) != 4 + 8 * nat3 or nat3 % 3:
            raise ValueError("Bad coordinate or velocity record")
        arrays.append(np.frombuffer(body, dtype="<f8", offset=4).reshape(-1, 3).copy())
    theta = []
    if len(records) == 3:
        (n,) = struct.unpack_from("<i", records[2])
        if len(records[2]) != 4 + 4 * n:
            raise ValueError("Bad polarisation record")
        theta = [float(t) for t in np.frombuffer(records[2], dtype="<f4", offset=4)]
    return arrays[0], arrays[1], theta


def write(path, x, v, theta=()):
    def record(body):
        return struct.pack("<i", len(body)) + body + struct.pack("<i", len(body))
    out = b""
    for a in (x, v):
        a = np.asarray(a, dtype="<f8").reshape(-1)
        out += record(struct.pack("<i", a.size) + a.tobytes())
    if len(theta):
        out += record(struct.pack("<i", len(theta)) + np.asarray(theta, dtype="<f4").tobytes())
    Path(path).write_bytes(out)
