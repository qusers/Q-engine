"""Binary64 references for Q's sphere restraints at system level.

Follows Q c783d270 md.f90: make_shell/make_shell2 (shell flags), temperature
(Tfree), fix_shell, p_restrain (sequence mode 0 and distance branches) and
restrain_solvent, with qdyn's kinds: binary64 coordinates, masses and
parameters, default-REAL literals (boltz, wat_sphere constants). Atom indices
are one-based as in Q. See docs/thrombin-gate.md (restraint extension).
"""
import math

import numpy as np

from q_num import f32

BOLTZ = f32(0.001986)          # md.f90: real, parameter :: boltz = 0.001986
FK_FIX = 200.0                 # md.f90: real(8), parameter :: fk_fix = 200.0


def read_restraints(text):
    """[sequence_restraints] `i j fk ih to_center` and [distance_restraints]
    `i j d1 d2 fk ipsi` records of a qdyn input (numeric atom indices only)."""
    sections, current = {}, None
    for raw in text.splitlines():
        line = raw.split("!")[0].split("#")[0].strip()
        if not line:
            continue
        if line.startswith("["):
            current = line.strip("[]").strip().lower()
            sections.setdefault(current, [])
            continue
        if current in ("sequence_restraints", "distance_restraints"):
            sections[current].append(line.split())
    seq = [(int(w[0]), int(w[1]), float(w[2]), int(w[3]), int(w[4])) for w in sections.get("sequence_restraints", [])]
    dist = [(int(w[0]), int(w[1]), float(w[2]), float(w[3]), float(w[4]), int(w[5]))
            for w in sections.get("distance_restraints", [])]
    return seq, dist


def masses(top):
    return np.array([top.masses[t - 1] for t in top.iac], dtype=np.float64)


def heavy(top):
    return masses(top) >= 4.0            # topo.f90: mass < 4.0 is hydrogen


def xtop(top):
    return np.array(top.coordinates, dtype=np.float64).reshape(-1, 3)


def shell_flags(top, rexcl_i):
    """Q make_shell (switch atoms) or make_shell2 (charge-group centroid) on
    the topology coordinates: every atom of a solute charge group whose switch
    atom is non-excluded and heavy, with its distance from xpcent > rexcl_i."""
    x0, hv = xtop(top), heavy(top)
    centre = np.array(top.sphere["xpcent"], dtype=np.float64)
    flags = np.zeros(top.natom, dtype=bool)
    for switch, atoms in top.charge_groups[:top.ncgp_solute]:
        if switch in top.excluded or not hv[switch - 1]:
            continue
        if top.switch_atoms:
            c = x0[switch - 1]
        else:
            c = x0[np.array(atoms) - 1].sum(0) / float(np.float32(len(atoms)))
        if float(np.dot(c - centre, c - centre)) > rexcl_i ** 2:
            flags[np.array(atoms) - 1] = True
    return flags


def tfree(top, v, ndegfree=None):
    """Q temperature(): free-atom temperature (sphere: excluded atoms are not
    free), Ndegfree = 3 natom - 3 nexats without SHAKE (else q_shake's)."""
    v = np.asarray(v, dtype=np.float64)
    ekin = 0.5 * masses(top) * (v * v).sum(1)
    free = np.ones(top.natom, dtype=bool)
    free[np.array(sorted(top.excluded), dtype=int) - 1] = False
    if ndegfree is None:
        ndegfree = 3 * top.natom - 3 * len(top.excluded)
    # Q sums solute then solvent atoms in order; fsum makes the order immaterial.
    return 2.0 * math.fsum(ekin[free]) / BOLTZ / float(ndegfree)


def fix_shell(top, x, shell, k_shell):
    """Per-atom fix (k=200, excluded) and shell (k_shell) energies and the
    gradient; an atom with both flags reports U twice and applies d once."""
    x0 = xtop(top)
    excl = np.zeros(top.natom, dtype=bool)
    excl[np.array(sorted(top.excluded), dtype=int) - 1] = True
    k = np.where(excl, FK_FIX, k_shell)
    active = excl | shell
    dr = x - x0
    u = 0.5 * k * (dr * dr).sum(1)
    g = np.where(active[:, None], k[:, None] * dr, 0.0)
    return np.where(excl, u, 0.0), np.where(shell, u, 0.0), g


def sequence(top, x, restraint):
    """Sequence restraint, to_center 0 only: per-atom harmonic to xtop."""
    i, j, fk, ih, to_center = restraint
    if to_center != 0:
        raise NotImplementedError("Only to_center 0 has a system-level reference")
    x0, hv = xtop(top), heavy(top)
    u = np.zeros(top.natom)
    g = np.zeros((top.natom, 3))
    for a in range(i - 1, j):
        if hv[a] or ih == 1:
            dr = x[a] - x0[a]
            u[a] = 0.5 * fk * float(dr @ dr)
            g[a] = fk * dr
    return u, g


def distance(x, restraint, lambdas):
    """Distance restraint: (U, gradient on i, gradient on j, per-state energies).
    ipsi=0 adds U to every state with weight 1; ipsi>0 to that state only, with
    the gradient weighted by its lambda. Inside [d1, d2] Q skips the term."""
    i, j, d1, d2, fk, ipsi = restraint
    dr = x[j - 1] - x[i - 1]
    b = math.sqrt(float(dr @ dr))
    if b < d1:
        db = b - d1
    elif b > d2:
        db = b - d2
    else:
        return 0.0, np.zeros(3), np.zeros(3), [0.0] * len(lambdas)
    u = 0.5 * fk * db * db
    wgt = lambdas[ipsi - 1] if ipsi else 1.0
    dv = wgt * fk * db / b
    states = [u if ipsi in (0, s + 1) else 0.0 for s in range(len(lambdas))]
    return u, -dr * dv, dr * dv, states


def protein(top, x, seq, dist, lambdas):
    """Sequence + distance restraints: per-term energies (for bounds), Q's
    E%restraint%protein = sequence + sum_s lambda_s EQ(s)%restraint, the
    per-state EQ restraint and the gradient."""
    g = np.zeros((top.natom, 3))
    seq_terms, seq_sum = [], 0.0
    for r in seq:
        u, gs = sequence(top, x, r)
        seq_terms.append(u)
        g += gs
    states = [0.0] * len(lambdas)
    dist_terms = []
    for r in dist:
        u, gi, gj, per_state = distance(x, r, lambdas)
        dist_terms.append(u)
        g[r[0] - 1] += gi
        g[r[1] - 1] += gj
        states = [a + b for a, b in zip(states, per_state)]
    seq_u = np.concatenate(seq_terms) if seq_terms else np.zeros(0)
    total = math.fsum(seq_u) + math.fsum(l * s for l, s in zip(lambdas, states))
    return {"sequence_terms": seq_u, "distance_terms": np.array(dist_terms), "states": states, "protein": total,
            "gradient": g}


def radial_atoms(top):
    """Switch atoms of the non-excluded solvent charge groups (restrain_solvent)."""
    return [switch for switch, _ in top.charge_groups[top.ncgp_solute:] if switch not in top.excluded]


def radial(top, x, temperature, k, depth, width):
    """restrain_solvent: per-water energies and gradient, binary64 with the
    radius shift sqrt(boltz Tfree / k) of the current free temperature."""
    centre = np.array(top.sphere["xwcent"], dtype=np.float64)
    shift = math.sqrt(BOLTZ * temperature / k) if k != 0 else 0.0
    radius = top.sphere["rwat"] - shift
    atoms = np.array(radial_atoms(top)) - 1
    dr = x[atoms] - centre
    b = np.sqrt((dr * dr).sum(1))
    db = b - radius
    f = np.exp(width * np.minimum(db, 0.0))
    u = np.where(db > 0, 0.5 * k * db * db - depth, np.where(b > 0, depth * (f * f - 2.0 * f), 0.0))
    dv = np.where(db > 0, k * db / np.where(b > 0, b, 1.0),
                  np.where(b > 0, -2.0 * depth * width * (f - f * f) / np.where(b > 0, b, 1.0), 0.0))
    g = np.zeros((top.natom, 3))
    g[atoms] = dv[:, None] * dr
    return u, g, radius


def radial_parameters(rwat, k, depth=-1.0, width=-1.0):
    """wat_sphere defaults for Dwmz/awmz (-1: unset), default-REAL literals."""
    if depth == -1.0:
        depth = f32(0.26) * math.exp(-f32(0.19) * (rwat - 15.0)) + f32(0.74)
    if width == -1.0:
        width = f32(0.2) / (1.0 + math.exp(f32(0.4) * (rwat - 25.0))) + f32(0.3)
    return k, depth, width


def watpol_plan(top, x, step, fkwpol, born=False, qcharge=0.0, state=None):
    """Q watpol shell membership, ranks and targets for one force call (via
    scripts/q_watpol.py, Q arithmetic). Water model from the last topology
    bond/angle codes and the first solvent atom's charge, as wat_shells does.
    `state` gives the pre-call per-shell theta_corr/avtheta/avn_insh (zero
    after setup without restart). Returns the q_watpol plan and the waters."""
    import q_watpol
    from q_topology import waters
    ws = waters(top)
    bond = top.bond_codes[top.bonds[-1][2]]
    angle = top.angle_codes[top.angles[-1][3]]
    count = q_watpol.shells(top.sphere["rwat"], qcharge if born else 0.0, top.charges[top.nat_solute], bond[1],
                            angle[1])["count"]
    state = state or {key: [0.0] * count for key in ["theta_corr", "avtheta", "avn_insh"]}
    case = {"radius": top.sphere["rwat"], "qcharge": qcharge if born else 0.0,
            "oxygen_charge": top.charges[top.nat_solute], "bond_length": bond[1], "angle_degrees": angle[1],
            "centre": list(top.sphere["xwcent"]), "step": step,
            "waters": [{"excluded": o in top.excluded, "positions": [list(x[a - 1]) for a in (o, h1, h2)]}
                       for o, h1, h2 in ws], **state}
    return q_watpol.prepare(case), ws


def watpol(top, x, plan, ws, fkwpol):
    """Per-water U = k/2 (theta - theta0 + corr)^2 and grad U in binary64,
    theta = angle(H1 + H2 - 2 O, O - centre); waters outside every shell
    (plan None) contribute nothing."""
    centre = np.array(top.sphere["xwcent"], dtype=np.float64)
    u, g = [], np.zeros((top.natom, 3))
    for entry, (o, h1, h2) in zip(plan["plan"], ws):
        if entry is None:
            continue
        a = x[h1 - 1] + x[h2 - 1] - 2.0 * x[o - 1]
        b = x[o - 1] - centre
        na, nb = math.sqrt(float(a @ a)), math.sqrt(float(b @ b))
        c = float(a @ b) / (na * nb)
        theta = math.acos(max(-1.0, min(1.0, c)))
        s = theta - entry["theta0"] + entry["correction"]
        u.append(0.5 * fkwpol * s * s)
        sin = math.sqrt(max(0.0, 1.0 - c * c))
        dtheta_da = -(b / nb - c * a / na) / (na * sin)
        dtheta_db = -(a / na - c * b / nb) / (nb * sin)
        f = fkwpol * s
        g[h1 - 1] += f * dtheta_da
        g[h2 - 1] += f * dtheta_da
        g[o - 1] += f * (dtheta_db - 2.0 * dtheta_da)
    return np.array(u), g
