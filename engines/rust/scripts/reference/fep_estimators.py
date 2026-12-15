"""Free-energy estimators reproducing Q's qfep (QGPU c783d270) for two states.

Each window is a list of per-frame state energies [E_1, E_2] (EQ%total) and
its weight vector. After skipping `skip` frames per window, the formulas and
loop order follow qfep.f90 Parts 1 and 4-6:

- Zwanzig forward/reverse between adjacent windows and their average <dG>;
- trapezoidal TI of <E_2 - E_1> over lambda(1) (qfep's sign convention);
- overlap sampling (Lu et al.), qfep's initial BAR constant;
- Bennett acceptance ratio iterated as qfep does (stop when the update is
  below 0.001 kcal/mol).

`read_energy_file` reads qdyn's unformatted energy files (`put_ene`).
"""
import math
from pathlib import Path
import struct

FIELDS = ["lambda", "total", "q_bond", "q_angle", "q_torsion", "q_improper", "qx_el", "qx_vdw",
          "qq_el", "qq_vdw", "qp_el", "qp_vdw", "qw_el", "qw_vdw", "restraint"]


def _records(data):
    pos = 0
    while pos < len(data):
        (n,) = struct.unpack_from("<i", data, pos)
        body = data[pos + 4:pos + 4 + n]
        (m,) = struct.unpack_from("<i", data, pos + 4 + n)
        if m != n:
            raise ValueError("Corrupt Fortran record")
        yield body
        pos += 8 + n


def read_energy_file(path, nstates=2):
    """Frames of [dict(state energies)] from a qdyn energy file without off-diagonals."""
    records = list(_records(Path(path).read_bytes()))
    per_frame = nstates + 1
    if len(records) % per_frame:
        raise ValueError("Unexpected record count")
    frames = []
    for k in range(0, len(records), per_frame):
        states = []
        for s in range(nstates):
            body = records[k + s]
            index, *values = struct.unpack("<i15d", body)
            if index != s + 1:
                raise ValueError("Unexpected state index")
            states.append(dict(zip(FIELDS, values)))
        if records[k + nstates]:
            raise ValueError("Off-diagonal records are not supported")
        frames.append(states)
    return frames


def _exp(x):
    """IEEE-like exp: overflow gives inf (as Fortran), not a Python error."""
    return math.inf if x > 709.0 else math.exp(x)


def _log(x):
    return math.inf if x == math.inf else (-math.inf if x == 0.0 else math.log(x))


def _ratio(a, b):
    """IEEE-like division for nonnegative sums (qfep divides without checks)."""
    if b == 0.0:
        return math.nan if a == 0.0 else math.inf
    return a / b


def _veff(weights, energies):
    return sum(w * e for w, e in zip(weights, energies))


def zwanzig(windows, kt, skip):
    """qfep Part 1: per-step dGf, dGr and the running average <dG>."""
    n = len(windows)
    dgf, dgr = [0.0] * n, [0.0] * n
    for i in range(n - 1):
        lam, lam_next, v = windows[i]["lambdas"], windows[i + 1]["lambdas"], windows[i]["energies"][skip:]
        dgf[i] = -kt * _log(sum(_exp(-(_veff(lam_next, e) - _veff(lam, e)) / kt) for e in v) / len(v))
    for i in range(n - 1, 0, -1):
        lam, lam_prev, v = windows[i]["lambdas"], windows[i - 1]["lambdas"], windows[i]["energies"][skip:]
        dgr[i] = -kt * _log(sum(_exp(-(_veff(lam_prev, e) - _veff(lam, e)) / kt) for e in v) / len(v))
    dg = [0.0]
    for i in range(1, n):
        dg.append(dg[-1] + 0.5 * (dgf[i - 1] - dgr[i]))
    return {"forward": dgf[:-1], "reverse": dgr[1:], "total": dg[-1], "cumulative": dg}


def thermodynamic_integration(windows, skip):
    """qfep Part 4: trapezoid of <E_2 - E_1> over lambda(1) decreasing."""
    means = [sum(e[1] - e[0] for e in w["energies"][skip:]) / len(w["energies"][skip:]) for w in windows]
    total = 0.0
    for i in range(1, len(windows)):
        dlam = windows[i - 1]["lambdas"][0] - windows[i]["lambdas"][0]
        total += 0.5 * (means[i - 1] + means[i]) * dlam
    return {"means": means, "total": total}


def overlap(windows, kt, skip):
    """qfep Part 5 (Lu et al.), also qfep's initial BAR constant."""
    out = []
    for i in range(len(windows) - 1):
        a, b = windows[i], windows[i + 1]
        va, vb = a["energies"][skip:], b["energies"][skip:]
        sf = sum(_exp(-((_veff(b["lambdas"], e) - _veff(a["lambdas"], e)) / 2) / kt) for e in va) / len(va)
        sb = sum(_exp(((_veff(b["lambdas"], e) - _veff(a["lambdas"], e)) / 2) / kt) for e in vb) / len(vb)
        out.append(-kt * _log(_ratio(sf, sb)))
    return {"steps": out, "total": sum(out)}


def bar(windows, kt, skip, tolerance=0.001, max_iterations=10000):
    """qfep Part 6: Bennett acceptance ratio with qfep's fixed-point iteration."""
    initial = overlap(windows, kt, skip)["steps"]
    out = []
    for i in range(len(windows) - 1):
        a, b = windows[i], windows[i + 1]
        va, vb = a["energies"][skip:], b["energies"][skip:]
        nfnr, nrnf = len(va) / len(vb), len(vb) / len(va)
        konst, change, count = initial[i], 1.0, 0
        while change > tolerance:
            # qfep has no iteration cap; an oscillating fixed point (seen on
            # short blocks of poorly overlapping windows) would loop forever.
            count += 1
            if count > max_iterations:
                konst = math.nan
                break
            sf = sum(1 / (1 + nfnr * _exp(((_veff(b["lambdas"], e) - _veff(a["lambdas"], e)) - konst) / kt))
                     for e in va) / len(va)
            sb = sum(1 / (1 + nrnf * _exp((-(_veff(b["lambdas"], e) - _veff(a["lambdas"], e)) + konst) / kt))
                     for e in vb) / len(vb)
            dg = -kt * _log(_ratio(sf, sb) * _exp(-konst / kt) * nfnr)
            change, konst = abs(konst - dg), dg
            if not change == change:  # NaN ends qfep's loop as well
                break
        out.append(konst)
    return {"steps": out, "total": sum(out)}


def block_standard_error(values, blocks=10):
    """Standard error of the mean from `blocks` contiguous block means."""
    size = len(values) // blocks
    means = [sum(values[k * size:(k + 1) * size]) / size for k in range(blocks)]
    mean = sum(means) / blocks
    return math.sqrt(sum((m - mean) ** 2 for m in means) / (blocks * (blocks - 1)))


def ti_standard_error(windows, skip, blocks=10):
    """Block-averaging uncertainty of the TI total (trapezoid weights)."""
    errors = [block_standard_error([e[1] - e[0] for e in w["energies"][skip:]], blocks) for w in windows]
    weights = [0.0] * len(windows)
    for i in range(1, len(windows)):
        dlam = abs(windows[i - 1]["lambdas"][0] - windows[i]["lambdas"][0])
        weights[i - 1] += 0.5 * dlam
        weights[i] += 0.5 * dlam
    return math.sqrt(sum((w * e) ** 2 for w, e in zip(weights, errors)))


def _fixed_fields(line, widths):
    """Split a Fortran fixed-format line; overflowed fields ('***') give None."""
    out, pos = [], 0
    for w in widths:
        field = line[pos:pos + w].strip()
        pos += w
        out.append(None if "*" in field else float(field))
    return out


def bar_bootstrap_standard_error(windows, kt, skip, block=20, samples=100, seed=20261110):
    """Moving-block bootstrap standard error of the BAR total. Each window's
    post-skip frames are resampled once per bootstrap sample, in contiguous
    blocks of `block` frames (respecting time correlation), and that one
    resample feeds both adjacent window pairs. Fixed seed; numpy BAR with the
    same fixed point as `bar`; nonfinite resamples give an infinite error."""
    import numpy as np
    rng = np.random.default_rng(seed)
    data = [np.array(w["energies"][skip:], dtype=float) for w in windows]
    lams = [np.array(w["lambdas"], dtype=float) for w in windows]

    def resample(x):
        starts = rng.integers(0, len(x) - block + 1, size=-(-len(x) // block))
        return np.concatenate([x[s:s + block] for s in starts])[:len(x)]

    def bar_pair(fa, fb):
        with np.errstate(all="ignore"):
            konst = -kt * np.log(np.mean(np.exp(-fa / 2 / kt)) / np.mean(np.exp(fb / 2 / kt)))
            ratio = len(fa) / len(fb)
            for _ in range(10000):
                sf = np.mean(1 / (1 + ratio * np.exp((fa - konst) / kt)))
                sb = np.mean(1 / (1 + (1 / ratio) * np.exp((-fb + konst) / kt)))
                dg = -kt * np.log(sf / sb * np.exp(-konst / kt) * ratio)
                change, konst = abs(konst - dg), dg
                if not change > 0.001:
                    break
        return konst
    totals = []
    for _ in range(samples):
        sampled = [resample(x) for x in data]
        total = 0.0
        for i in range(len(windows) - 1):
            dl = lams[i + 1] - lams[i]
            total += bar_pair(sampled[i] @ dl, sampled[i + 1] @ dl)
        totals.append(total)
    totals = np.array(totals)
    if not np.all(np.isfinite(totals)):
        return math.inf
    return float(np.std(totals, ddof=1))


def parse_qfep(text):
    """Totals of qfep Parts 1, 4, 5 and 6 (last row, last column), 3 decimals.

    Rows use qfep's formats (3x,f8.6,nf9.3); overflowed fields become None."""
    parts, current = {}, None
    widths = {1: [11, 9, 9, 9, 9, 9], 4: [11, 9, 9], 5: [11, 9, 9], 6: [11, 9, 9]}
    for line in text.splitlines():
        if line.startswith("# Part "):
            current = int(line.split()[2].rstrip(":"))
            parts[current] = []
        elif current in (1, 4, 5, 6) and line.strip() and not line.startswith("#"):
            parts[current].append(_fixed_fields(line, widths[current]))
    return {"zwanzig": parts[1][-1][-1], "ti": parts[4][-1][-1], "overlap": parts[5][-1][-1], "bar": parts[6][-1][-1],
            "zwanzig_forward": [row[1] for row in parts[1][1:]], "zwanzig_reverse": [row[3] for row in parts[1][:-1]]}
