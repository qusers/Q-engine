"""Binary64 reference for Q's sphere local reaction field (md.f90
cgp_centers, the field accumulation of nbpplis2_lrf/nbpwlis2_lrf/nbwwlist_lrf
and their switch-atom counterparts, lrf_taylor), for an all-covering LRF
cutoff. Q provenance and licensing: reference/PROVENANCE.md.

Fields are built from the positions at a list build and stay frozen; the
expansion is evaluated at the current positions.
"""
import math

import numpy as np


def charges(top):
    """Q's crg: F32 topology charges scaled by sqrt(coulomb), stored F32."""
    return (np.array(top.charges, dtype=np.float32).astype(np.float64)
            * math.sqrt(top.coulomb)).astype(np.float32).astype(np.float64)


def fields(top, positions, lists, qatoms=()):
    """Per eligible charge group (solute groups, then waters, as in
    q_topology.group_lists): centre and phi0, phi1[3], phi2[3,3], phi3[3,3,3]
    from every non-Q atom of every group not listed with it. Also returns
    the gross sums of |terms| of phi0 and phi1 for error budgets."""
    x = np.asarray(positions, dtype=np.float64)
    q = charges(top)
    members = [np.array(atoms, dtype=int) - 1 for _, atoms in lists["groups"]] \
        + [np.array(w, dtype=int) - 1 for w in lists["waters"]]
    qset = set(qatoms)
    owner = np.full(top.natom, -1)
    for g, atoms in enumerate(members):
        owner[atoms] = g
    source = np.array([owner[i] >= 0 and i + 1 not in qset for i in range(top.natom)])
    idx = np.flatnonzero(source)
    listed = lists["listed"]
    eye = np.eye(3)
    out = []
    for g, atoms in enumerate(members):
        centre = x[atoms].sum(0) / float(len(atoms))
        src = idx[~listed[owner[idx], g]]
        dr = x[src] - centre
        r2 = (dr * dr).sum(1)
        f0 = q[src] / (r2 * np.sqrt(r2))
        f1 = 3.0 * f0 / r2
        f2 = -f1 / r2
        phi0 = (f0 * r2).sum()
        phi1 = -(f0[:, None] * dr).sum(0)
        phi2 = np.einsum("n,na,nb->ab", f1, dr, dr) - f0.sum() * eye
        delta = (np.einsum("ab,nc->nabc", eye, dr) + np.einsum("ac,nb->nabc", eye, dr)
                 + np.einsum("bc,na->nabc", eye, dr))
        phi3 = np.einsum("n,nabc->abc", f2, 5.0 * np.einsum("na,nb,nc->nabc", dr, dr, dr) - r2[:, None, None, None] * delta)
        out.append({"atoms": atoms, "centre": centre, "phi0": phi0, "phi1": phi1, "phi2": phi2, "phi3": phi3,
                    "gross0": np.abs(f0 * r2).sum(), "gross1": np.abs(f0[:, None] * dr).sum()})
    return out


def taylor(top, positions, group_fields, qatoms=()):
    """lrf_taylor: per-atom energies q V / 2 and the gradient -q dV for the
    non-Q atoms of the eligible groups, at the current positions."""
    x = np.asarray(positions, dtype=np.float64)
    q = charges(top)
    qset = set(qatoms)
    energy, grad = np.zeros(top.natom), np.zeros((top.natom, 3))
    for f in group_fields:
        atoms = np.array([a for a in f["atoms"] if a + 1 not in qset], dtype=int)
        if not len(atoms):
            continue
        dr = f["centre"] - x[atoms]
        v = f["phi0"] + dr @ f["phi1"] + 0.5 * np.einsum("na,ab,nb->n", dr, f["phi2"], dr)
        df = f["phi1"] + dr @ f["phi2"].T + 0.5 * np.einsum("abc,nb,nc->na", f["phi3"], dr, dr)
        energy[atoms] = 0.5 * q[atoms] * v
        grad[atoms] = -q[atoms][:, None] * df
    return energy, grad
