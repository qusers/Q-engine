"""Criterion A1 (docs/fire-minimiser.md): accuracy of Q dev's
`fire_project_gradient` (74f4739c2a) on rigid waters, against the exact
linearised constraint projection.

Q dev projects the gradient d by a virtual steepest-descent step
xx = x - s*winv*d (s = min(1e-6, 1e-4/max|d*winv|)), applies SHAKE
(relative tolerance SHAKE_TOL = 1e-4 on the squared length) and returns
d_proj = -(xx' - x)/(s*winv). The exact tangent gradient under the same
mass metric is d - G^T (G M^-1 G^T)^-1 G M^-1 d (G: constraint Jacobian).
This script ports Q dev's `shake` (one molecule, per-sweep corrections and a
full post-sweep check) and the projection literally, and reports the error
of d_proj for waters that satisfy their constraints (a) exactly and (b) to
within SHAKE's tolerance, as they do after any SHAKE call in FIRE or MD.

It also reports the velocity noise that SHAKE's tolerance alone injects
through FIRE's v = (x_new - x_old)/dt at a given time step.

  python3 scripts/reference/fire_projection_check.py
"""
import numpy as np

SHAKE_TOL = 1e-4
FS_TO_INTERNAL = 0.020462
M_O, M_H = 15.9994, 1.008
B_OH, B_HH = 0.9572, 1.5139  # TIP3P geometry


def shake(xx, x, bonds, winv):
    """Q dev `shake` for one molecule (md.f90, 74f4739c2a)."""
    x = x.copy()
    for _ in range(1000):
        corrected = False
        for i, j, t2 in bonds:
            xij = x[i] - x[j]
            diff = t2 - xij @ xij
            if abs(diff) < SHAKE_TOL * t2:
                continue
            xxij = xx[i] - xx[j]
            corr = diff / (2.0 * (xij @ xxij) * (winv[i] + winv[j]))
            x[i] += xxij * corr * winv[i]
            x[j] -= xxij * corr * winv[j]
            corrected = True
        if not corrected:
            return x
        if all(abs(t2 - (x[i] - x[j]) @ (x[i] - x[j])) < SHAKE_TOL * t2 for i, j, t2 in bonds):
            return x
    raise RuntimeError("shake failure")


def project_q(x, d, bonds, winv):
    acc = np.max(np.abs(d) * winv[:, None])
    s = min(1e-6, 1e-4 / acc)
    xx = x - s * winv[:, None] * d
    xx = shake(x, xx, bonds, winv)
    return -(xx - x) / (s * winv[:, None])


def project_exact(x, d, bonds, winv):
    n = len(x)
    g = np.zeros((len(bonds), 3 * n))
    for k, (i, j, _) in enumerate(bonds):
        r = x[i] - x[j]
        g[k, 3 * i:3 * i + 3] = 2 * r
        g[k, 3 * j:3 * j + 3] = -2 * r
    minv = np.repeat(winv, 3)
    a = g @ (minv[:, None] * g.T)
    flat = d.reshape(-1)
    return (flat - g.T @ np.linalg.solve(a, g @ (minv * flat))).reshape(n, 3)


def water(rng):
    ang = 2 * np.arcsin(B_HH / 2 / B_OH)
    x = np.array([[0, 0, 0], [B_OH, 0, 0], [B_OH * np.cos(ang), B_OH * np.sin(ang), 0]])
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return x @ q.T + rng.normal(size=3) * 5


def main():
    rng = np.random.default_rng(1)
    winv = np.array([1 / M_O, 1 / M_H, 1 / M_H])
    bonds = [(0, 1, B_OH ** 2), (0, 2, B_OH ** 2), (1, 2, B_HH ** 2)]
    print("Gradient projection error |d_proj(Q dev) - d_proj(exact)| / |d_proj(exact)|, 2000 waters,"
          " random gradients of RMS F per atom")
    for frms in (1.0, 10.0, 50.0):
        for label, perturb in (("exact constraints", 0.0), ("within SHAKE tolerance", 1.0)):
            errs, tangent = [], []
            for _ in range(2000):
                x = water(rng)
                if perturb:
                    # residual constraint errors as left by SHAKE: |b^2 - b0^2| < tol*b0^2
                    for _ in range(50):
                        y = x + rng.normal(scale=2e-5, size=x.shape)
                        if all(abs(t2 - (y[i] - y[j]) @ (y[i] - y[j])) < SHAKE_TOL * t2 for i, j, t2 in bonds):
                            x = y
                d = rng.normal(scale=frms / np.sqrt(3), size=(3, 3))
                pe = project_exact(x, d, bonds, winv)
                pq = project_q(x, d, bonds, winv)
                errs.append(np.linalg.norm(pq - pe) / np.linalg.norm(pe))
                tangent.append(np.linalg.norm(pe) / np.linalg.norm(d))
            errs = np.array(errs)
            print(f"  F_rms {frms:5.1f}  {label:24s}  median {np.median(errs):8.3f}  95th pct "
                  f"{np.percentile(errs, 95):8.3f}  max {errs.max():8.3f}   (|d_tangent|/|d| median "
                  f"{np.median(tangent):.2f})")
    print()
    print("Fraction of gradients Q dev leaves unprojected (|d_proj - d|/|d| < 1e-3), 1000 waters each:")
    for frms in (1.0, 10.0, 50.0, 200.0, 1000.0):
        n = 0
        for _ in range(1000):
            x = water(rng)
            d = rng.normal(scale=frms / np.sqrt(3), size=(3, 3))
            n += np.linalg.norm(project_q(x, d, bonds, winv) - d) / np.linalg.norm(d) < 1e-3
        print(f"  F_rms {frms:7.1f}: {n / 1000:.3f}")
    print()
    print("Velocity noise from SHAKE's tolerance in FIRE's v = (x_new - x_old)/dt: a bond length")
    print("residual of up to tol*b0/2 that changes between steps moves an atom by up to")
    dx = SHAKE_TOL * B_OH / 2
    for dt_fs in (1.0, 0.1, 0.01, 1e-3, 1e-4):
        dt = dt_fs * FS_TO_INTERNAL
        v_noise = dx / dt
        v_force = 10.0 * (1 / M_H) * dt  # one step's velocity gain of an H under 10 kcal/mol/A
        print(f"  dt {dt_fs:7.4f} fs: noise up to {v_noise:10.3e} A/unit vs force-driven {v_force:10.3e}"
              f"  (ratio {v_noise / v_force:9.2e})")


if __name__ == "__main__":
    main()
