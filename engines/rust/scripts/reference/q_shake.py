"""Binary64 reference for Q's SHAKE (Q c783d270 md.f90: init_shake, shake,
initial_shaking and the constrained part of md_run), with qdyn's kinds:
binary64 coordinates, velocities, bond lengths and time step; default-REAL
`winv` (their sum is formed in default REAL), `shake_tol = 0.0001` (a
default-REAL literal) and `boltz`. Atom indices are one-based as in Q.
See docs/thrombin-gate.md (SHAKE extension).
"""
import math

import numpy as np

from q_num import f32

SHAKE_TOL = float(f32(0.0001))     # real(8), parameter :: shake_tol = 0.0001
SHAKE_MAX_ITER = 1000
BOLTZ = float(f32(0.001986))
Q_TIME_UNIT = float(f32(0.020462))


def constraints(top, solvent=True, hydrogens=False, solute=False, redefined=()):
    """Q's init_shake for a topology with molecule records. `redefined` holds
    the atom pairs of bonds redefined by the FEP file (code 0: never shaken).
    FEP `[shake_constraints]` are not supported (q_fep rejects the section).

    Returns `molecules` (Q's compacted list, each a list of (i, j, dist2) in
    Q's order; an empty molecule can remain listed, exactly as Q's compaction
    leaves it), `bonds` (indices into top.bonds of shaken bonds, removed from
    the energy by shrink_topology), `angles` (indices into top.angles cleared
    because their end atoms are constrained), `count`, `ndegf`, `ndegfree`
    (Q's integers; the excluded-atom term is truncated as Fortran does) and
    the solute/solvent splits."""
    if top.molecules is None:
        raise ValueError("SHAKE needs the topology's molecule records")
    start = list(top.molecules) + [top.natom + 1]        # istart_mol(nmol+1)
    nmol = len(top.molecules)
    heavy = [top.masses[t - 1] >= 4.0 for t in top.iac]  # topo.f90: mass < 4.0 is hydrogen
    redefined = {frozenset(p) for p in redefined}
    sphere = top.boundary != "PBC"
    lists = [[] for _ in range(nmol)]
    shaken, exclshk, mol = [], 0.0, 0
    for b, (ia, ja, code) in enumerate(top.bonds):
        while ia >= start[mol]:                          # mol is one-based here
            mol += 1
        if frozenset((ia, ja)) in redefined:
            continue
        if ((hydrogens and (not heavy[ia - 1] or not heavy[ja - 1])) or (solute and ia <= top.nat_solute)
                or (solvent and ia > top.nat_solute)):
            lists[mol - 1].append((ia, ja, top.bond_codes[code][1] ** 2))
            shaken.append(b)
            if sphere:
                exclshk += 0.5 * ((ia in top.excluded) + (ja in top.excluded))
    nwat = (top.natom - top.nat_solute) // 3
    solute_count = sum(len(m) for m in lists[:nmol - nwat])
    # Q's in-place compaction of molecules without constraints.
    trg, nxt = 1, 2
    while nxt <= nmol:
        if not lists[trg - 1]:
            lists[trg - 1], lists[nxt - 1] = lists[nxt - 1], []
            nxt += 1
        else:
            trg += 1
            if trg == nxt:
                nxt += 1
    molecules = lists[:trg]
    count = sum(len(m) for m in molecules)
    if count != len(shaken):
        raise RuntimeError("Q's molecule compaction lost constraints")
    cleared = []
    for m in molecules:
        for ia, ja, _ in m:
            for a, (i, _, k, _) in enumerate(top.angles):
                if (i == ia and k == ja) or (i == ja and k == ia):
                    cleared.append(a)
                    break
    ndegf = 3 * top.natom - count
    ndegfree = int(ndegf - 3 * len(top.excluded) + exclshk)
    ndegf_solvent = ndegf - 3 * top.nat_solute + solute_count
    ndegfree_solvent = 3 * (top.natom - top.nat_solute) - (count - solute_count)
    return {"molecules": molecules, "bonds": shaken, "angles": sorted(set(cleared)), "count": count,
            "listed_molecules": trg, "nmol": nmol, "ndegf": ndegf, "ndegfree": ndegfree,
            "ndegf_solvent": ndegf_solvent, "ndegfree_solvent": ndegfree_solvent, "solute_count": solute_count}


def reduced(top, cons, source=None):
    """Copy of `top` without the shaken bonds and cleared angles of `cons`
    (indices into `source`, default `top`; `top` may already lack terms the
    FEP file redefined). Solute counts are adjusted; Q's swap-removal order
    is not reproduced (it only changes summation order)."""
    import copy
    source = source or top
    out = copy.copy(top)
    bonds = {frozenset(source.bonds[b][:2]) for b in cons["bonds"]}
    drop = [source.angles[a] for a in cons["angles"]]
    out.bonds = [b for b in top.bonds if frozenset(b[:2]) not in bonds]
    out.nbonds_solute = sum(1 for b in out.bonds if b[0] <= top.nat_solute)
    out.angles = []
    for a in top.angles:
        if a in drop:
            drop.remove(a)
        else:
            out.angles.append(a)
    out.nangles_solute = sum(1 for a in out.angles if a[0] <= top.nat_solute)
    if len(out.bonds) != len(top.bonds) - len(bonds):
        raise ValueError("A shaken bond is missing from the topology")
    return out


def winv(top):
    """md.f90 prep_sim: default-REAL 1/mass."""
    return [float(f32(1.0 / top.masses[t - 1])) for t in top.iac]


def shake(xx, x, molecules, w):
    """Q's shake(xx, x): corrects `x` along the bond vectors of `xx`.
    Returns the new coordinates, the total iteration count (before Q's
    division by nmol) and the smallest relative distance of any convergence
    decision from its threshold, min | |diff| / (tol dist2) - 1 |."""
    x = [list(map(float, p)) for p in x]
    xx = [list(map(float, p)) for p in xx]
    total, margin = 0, math.inf
    for mol in molecules:
        ready = [False] * len(mol)
        nits = 0
        while True:
            for ic, (i, j, dist2) in enumerate(mol):
                if ready[ic]:
                    continue
                a, b = x[i - 1], x[j - 1]
                xij = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
                xij2 = xij[0] ** 2 + xij[1] ** 2 + xij[2] ** 2
                diff = dist2 - xij2
                margin = min(margin, abs(abs(diff) / (SHAKE_TOL * dist2) - 1.0))
                if abs(diff) < SHAKE_TOL * dist2:
                    ready[ic] = True
                p, q = xx[i - 1], xx[j - 1]
                xxij = (p[0] - q[0], p[1] - q[1], p[2] - q[2])
                dot = xij[0] * xxij[0] + xij[1] * xxij[1] + xij[2] * xxij[2]
                corr = diff / (2.0 * dot * float(f32(w[i - 1] + w[j - 1])))
                for c in range(3):
                    a[c] = a[c] + xxij[c] * corr * w[i - 1]
                    b[c] = b[c] - xxij[c] * corr * w[j - 1]
            nits += 1
            if all(ready):
                break
            if nits >= SHAKE_MAX_ITER:
                raise RuntimeError("shake failure")
        total += nits
    return np.array(x), total, margin


def residuals(x, molecules):
    """Relative constraint violations (dist2 - |xij|^2) / dist2, Q's order."""
    x = np.asarray(x)
    return np.array([(d2 - float(((x[i - 1] - x[j - 1]) ** 2).sum())) / d2 for m in molecules for i, j, d2 in m])


def initial_shaking(x, v, molecules, w, dt):
    """Q's initial_shaking: x-shaking against the unshaken coordinates, then
    shaking of x - dt v against the shaken x. Returns x, v, both iteration
    totals and the smallest decision margin."""
    x0 = np.asarray(x, dtype=np.float64)
    x1, nx, mx = shake(x0, x0, molecules, w)
    back, nv, mv = shake(x1, x1 - dt * np.asarray(v, dtype=np.float64), molecules, w)
    return x1, (x1 - back) / dt, (nx, nv), min(mx, mv)


def tfree(top, v, ndegfree, masses):
    """Q temperature(): free-atom temperature with Ndegfree as default REAL."""
    v = np.asarray(v, dtype=np.float64)
    ekin = 0.5 * masses * (v * v).sum(1)
    free = np.ones(top.natom, dtype=bool)
    free[np.array(sorted(top.excluded), dtype=int) - 1] = False
    return 2.0 * math.fsum(ekin[free]) / BOLTZ / float(f32(ndegfree))


def split_tfree(top, v, split, masses):
    """Q temperature() with detail_temps: free temperatures of the solute
    and of the solvent; split = (nat_solute, Ndegfree_solute,
    Ndegfree_solvent)."""
    n, solute, solvent = split
    v = np.asarray(v, dtype=np.float64)
    ekin = 0.5 * masses * (v * v).sum(1)
    free = np.ones(top.natom, dtype=bool)
    free[np.array(sorted(top.excluded), dtype=int) - 1] = False
    return (2.0 * math.fsum(ekin[:n][free[:n]]) / BOLTZ / float(f32(solute)),
            2.0 * math.fsum(ekin[n:][free[n:]]) / BOLTZ / float(f32(solvent)))


def excl_tscale(top, v, ndegf, ndegfree, masses, rate, temp0):
    """Q main's excluded-atom bath (`excluded_thermostat separate`, the
    default): excluded atoms couple to their own temperature over
    Ndegf - Ndegfree degrees of freedom; 1 when that temperature is 0."""
    if not top.excluded or ndegf <= ndegfree:
        return 1.0
    v = np.asarray(v, dtype=np.float64)
    ekin = 0.5 * masses * (v * v).sum(1)
    idx = np.array(sorted(top.excluded), dtype=int) - 1
    texcl = 2.0 * math.fsum(ekin[idx]) / BOLTZ / float(f32(ndegf - ndegfree))
    return math.sqrt(1.0 + rate * (temp0 / texcl - 1.0)) if texcl > 0.0 else 1.0


def ekinmax(ndegf, temp0, natom):
    """md_run's Ekinmax = 1000.0*Ndegf*boltz*Temp0/2.0/real(natom), default
    REAL up to Temp0."""
    a = f32(f32(1000.0 * float(f32(ndegf))) * f32(0.001986))
    return float(a) * temp0 / 2.0 / float(f32(natom))


def zero_hot(v, masses, limit):
    """Q main's temperature(): velocities of atoms above Ekinmax are zeroed."""
    v = np.array(v, dtype=np.float64)
    ekin = 0.5 * masses * (v * v).sum(1)
    v[ekin > limit] = 0.0
    return v


def step(top, x, v, d, molecules, w, dt, rate, temp0, ndegfree, masses, split=None, ndegf=None,
         excluded_thermostat="separate"):
    """One md_run update from Q's state at a force call (coordinates,
    half-step velocities entering the step, total gradient): Berendsen
    factor from the entering velocities, leap-frog, SHAKE, v = (x - xx)/dt.
    `rate` is dt/tau. With `split` (see split_tfree) Q's separate_scaling:
    one factor for the solute, one for the solvent. Excluded atoms follow
    Q main's `excluded_thermostat` (default separate; `ndegf` needed). Returns x, v, the
    iteration total, the decision margin and the largest coordinate change
    SHAKE made."""
    x, v, d = (np.asarray(a, dtype=np.float64) for a in (x, v, d))
    if split:
        tscale = np.empty((top.natom, 1))
        for part, t in zip((slice(0, split[0]), slice(split[0], None)), split_tfree(top, v, split, masses)):
            tscale[part] = math.sqrt(1.0 + rate * (temp0 / t - 1.0))
    else:
        t = tfree(top, v, ndegfree, masses)
        tscale = math.sqrt(1.0 + rate * (temp0 / t - 1.0))
    if excluded_thermostat in ("separate", "none") and top.excluded:
        tscale = np.broadcast_to(np.asarray(tscale, dtype=np.float64), (top.natom, 1)).copy()
        excl = np.array(sorted(top.excluded), dtype=int) - 1
        tscale[excl] = (excl_tscale(top, v, ndegf, ndegfree, masses, rate, temp0)
                        if excluded_thermostat == "separate" else 1.0)
    wi = np.array(w)[:, None]
    vn = (v - d * wi * dt) * tscale
    xn = x + vn * dt
    if not molecules:
        return xn, vn, 0, math.inf, 0.0
    xs, total, margin = shake(x, xn, molecules, w)
    vs = (xs - x) / dt
    if ndegf is not None:
        vs = zero_hot(vs, masses, ekinmax(ndegf, temp0, top.natom))
    return xs, vs, total, margin, float(np.abs(xs - xn).max())


def unconstrained(top, x, v, d, w, dt, rate, temp0, ndegfree, masses, split=None):
    """The leap-frog coordinates of `step` before SHAKE (Q's x on entry to shake)."""
    return step(top, x, v, d, [], w, dt, rate, temp0, ndegfree, masses, split=split)[0]
