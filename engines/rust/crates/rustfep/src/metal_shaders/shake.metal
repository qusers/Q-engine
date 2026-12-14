#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
};

struct GpuShakeComp {
    uint atom_offset;
    uint n_atoms;
    uint constr_offset;
    uint n_constr;
};

struct GpuShakeMol {
    uint constr_offset;
    uint n_constr;
    uint pad0;
    uint pad1;
};

struct GpuShakeAtom {
    uint global_atom;
    float winv;
    uint pad0;
    uint pad1;
};

// Precomputed per-constraint targets in double-single (`hi + lo`) precision.
// `local_i` and `local_j` are local indices into the component's atom slice for
// `shake_small_components`, while `global_i` and `global_j` are global atom
// indices used directly by `shake_general_components`.
struct GpuShakeConstr {
    uint local_i;
    uint local_j;
    uint global_i;
    uint global_j;
    float winv_i;
    float winv_j;
    float dist2_hi;
    float dist2_lo;
    float tol_dist2_hi;
    float tol_dist2_lo;
    float two_inv_msum_hi;
    float two_inv_msum_lo;
    float min_proj_hi;
    float min_proj_lo;
    uint pad0;
    uint pad1;
};

struct ShakeUniforms {
    uint n_small;
    uint n_general;
    uint strict;
    uint max_iter;
    uint record_iters;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Double-single (~48-bit) IEEE-754 helpers matching `resident.metal`.
struct Ds {
    float hi;
    float lo;
};

struct Ds3 {
    Ds x;
    Ds y;
    Ds z;
};

static inline Ds two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return Ds{s, e};
}

static inline Ds ds_add(Ds a, Ds b) {
    Ds s = two_sum(a.hi, b.hi);
    Ds t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return two_sum(s.hi, s.lo);
}

static inline Ds ds_sub(Ds a, Ds b) {
    return ds_add(a, Ds{-b.hi, -b.lo});
}

static inline Ds two_prod(float a, float b) {
    float p = a * b;
    float err = fma(a, b, -p);
    return Ds{p, err};
}

static inline Ds ds_mul(Ds a, Ds b) {
    Ds p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return two_sum(p.hi, p.lo);
}

static inline Ds ds_sqr(Ds a) {
    Ds p = two_prod(a.hi, a.hi);
    p.lo += 2.0f * a.hi * a.lo;
    return two_sum(p.hi, p.lo);
}

static inline Ds ds_div(Ds a, Ds b) {
    float inv_b = 1.0f / b.hi;
    float q1 = a.hi * inv_b;
    Ds r = ds_sub(a, ds_mul(b, Ds{q1, 0.0f}));
    float q2 = r.hi * inv_b;
    r = ds_sub(r, ds_mul(b, Ds{q2, 0.0f}));
    float q3 = r.hi * inv_b;
    Ds s = two_sum(q1, q2);
    return ds_add(s, Ds{q3, 0.0f});
}

static inline Ds ds_abs(Ds a) {
    Ds n = two_sum(a.hi, a.lo);
    return (n.hi < 0.0f) ? Ds{-n.hi, -n.lo} : n;
}

static inline bool ds_lt(Ds a, Ds b) {
    Ds d = ds_sub(a, b);
    return (d.hi < 0.0f) || (d.hi == 0.0f && d.lo < 0.0f);
}

static inline bool ds_le(Ds a, Ds b) {
    Ds d = ds_sub(a, b);
    return (d.hi < 0.0f) || (d.hi == 0.0f && d.lo <= 0.0f);
}

static inline bool ds_gt(Ds a, Ds b) {
    return ds_lt(b, a);
}

static inline bool ds_isfinite(Ds a) {
    return isfinite(a.hi) && isfinite(a.lo);
}

static inline Ds3 ds3_add(Ds3 a, Ds3 b) {
    return Ds3{ds_add(a.x, b.x), ds_add(a.y, b.y), ds_add(a.z, b.z)};
}

static inline Ds3 ds3_sub(Ds3 a, Ds3 b) {
    return Ds3{ds_sub(a.x, b.x), ds_sub(a.y, b.y), ds_sub(a.z, b.z)};
}

static inline Ds3 ds3_scale(Ds3 a, Ds s) {
    return Ds3{ds_mul(a.x, s), ds_mul(a.y, s), ds_mul(a.z, s)};
}

static inline Ds ds3_dot(Ds3 a, Ds3 b) {
    return ds_add(ds_add(ds_mul(a.x, b.x), ds_mul(a.y, b.y)), ds_mul(a.z, b.z));
}

static inline Ds3 load_atom_ds3(const device Atom *atoms, uint i) {
    Atom a = atoms[i];
    float3 h = float3(a.hi);
    float3 l = float3(a.lo);
    return Ds3{Ds{h.x, l.x}, Ds{h.y, l.y}, Ds{h.z, l.z}};
}

static inline void store_atom_ds3(device Atom *atoms, uint i, Ds3 p) {
    atoms[i].hi = packed_float3(p.x.hi, p.y.hi, p.z.hi);
    atoms[i].lo = packed_float3(p.x.lo, p.y.lo, p.z.lo);
}

static inline Ds3 load_f4_ds3(const device float4 *hi, const device float4 *lo, uint i) {
    float4 h = hi[i];
    float4 l = lo[i];
    return Ds3{Ds{h.x, l.x}, Ds{h.y, l.y}, Ds{h.z, l.z}};
}

// Fast register-only SHAKE for small connected components (`n_atoms <= 4`, `n_constr <= 3`):
// covers all 3-atom water triangles and all H-bond stars (X-H, X-H2, X-H3).
// Reproduces both Q main's f32-tolerance rule (`strict == 0`) and Q dev's strict
// rule (`strict != 0`) in double-single (`Ds`) arithmetic.
kernel void shake_small_components(device Atom *atoms [[buffer(0)]],
                                   const device float4 *x_old_hi [[buffer(1)]],
                                   const device float4 *x_old_lo [[buffer(2)]],
                                   const device GpuShakeComp *comps [[buffer(3)]],
                                   const device GpuShakeAtom *shake_atoms [[buffer(4)]],
                                   const device GpuShakeConstr *constrs [[buffer(5)]],
                                   device atomic_uint *batch_error_flag [[buffer(6)]],
                                   device uint *shake_iters [[buffer(7)]],
                                   constant ShakeUniforms &su [[buffer(8)]],
                                   uint cid [[thread_position_in_grid]]) {
    if (cid >= su.n_small) {
        return;
    }
    GpuShakeComp cp = comps[cid];
    uint na = cp.n_atoms;
    uint nc = cp.n_constr;

    uint ga[4];
    float wi_a[4];
    Ds3 x[4];
    Ds3 xx[4];
    for (uint a = 0u; a < na; a++) {
        GpuShakeAtom sa = shake_atoms[cp.atom_offset + a];
        ga[a] = sa.global_atom;
        wi_a[a] = sa.winv;
        x[a] = load_atom_ds3(atoms, ga[a]);
        xx[a] = load_f4_ds3(x_old_hi, x_old_lo, ga[a]);
    }

    uint li[3];
    uint lj[3];
    Ds dist2[3];
    Ds tol_dist2[3];
    Ds two_ims[3];
    Ds min_proj[3];
    Ds3 xxij[3];
    bool ready[3];
    for (uint c = 0u; c < nc; c++) {
        GpuShakeConstr sc = constrs[cp.constr_offset + c];
        li[c] = sc.local_i;
        lj[c] = sc.local_j;
        dist2[c] = Ds{sc.dist2_hi, sc.dist2_lo};
        tol_dist2[c] = Ds{sc.tol_dist2_hi, sc.tol_dist2_lo};
        two_ims[c] = Ds{sc.two_inv_msum_hi, sc.two_inv_msum_lo};
        min_proj[c] = Ds{sc.min_proj_hi, sc.min_proj_lo};
        xxij[c] = ds3_sub(xx[li[c]], xx[lj[c]]);
        ready[c] = false;
    }

    uint nits = 0u;
    Ds one = Ds{1.0f, 0.0f};
    if (su.strict == 0u) {
        // Q main rule: `ready` mask per constraint; applies correction even on
        // the pass that marks a constraint ready.
        for (;;) {
            bool all_ready = true;
            for (uint c = 0u; c < nc; c++) {
                if (ready[c]) {
                    continue;
                }
                uint ai = li[c];
                uint aj = lj[c];
                Ds3 xij = ds3_sub(x[ai], x[aj]);
                Ds xij2 = ds3_dot(xij, xij);
                Ds diff = ds_sub(dist2[c], xij2);
                if (!ds_isfinite(xij2) || !ds_isfinite(diff)) {
                    atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                    return;
                }
                if (ds_lt(ds_abs(diff), tol_dist2[c])) {
                    ready[c] = true;
                } else {
                    all_ready = false;
                }
                Ds scp = ds3_dot(xij, xxij[c]);
                Ds denom = ds_mul(scp, two_ims[c]);
                if (!ds_isfinite(denom) || (denom.hi == 0.0f && denom.lo == 0.0f)) {
                    atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                    return;
                }
                Ds corr = ds_div(diff, denom);
                if (!ds_isfinite(corr)) {
                    atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                    return;
                }
                Ds ci = ds_mul(corr, Ds{wi_a[ai], 0.0f});
                Ds cj = ds_mul(corr, Ds{wi_a[aj], 0.0f});
                x[ai] = ds3_add(x[ai], ds3_scale(xxij[c], ci));
                x[aj] = ds3_sub(x[aj], ds3_scale(xxij[c], cj));
            }
            nits += 1u;
            if (all_ready) {
                break;
            }
            if (nits >= su.max_iter) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
        }
    } else {
        // Q dev strict rule (`strict_molecule`).
        Ds zero = Ds{0.0f, 0.0f};
        for (;;) {
            bool corrected = false;
            for (uint c = 0u; c < nc; c++) {
                if (!ds_isfinite(dist2[c]) || ds_le(dist2[c], zero)
                    || !ds_isfinite(two_ims[c]) || ds_le(two_ims[c], zero)) {
                    atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                    return;
                }
                uint ai = li[c];
                uint aj = lj[c];
                Ds3 xij = ds3_sub(x[ai], x[aj]);
                Ds xij2 = ds3_dot(xij, xij);
                Ds diff = ds_sub(dist2[c], xij2);
                if (!ds_isfinite(xij2) || !ds_isfinite(diff)) {
                    atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                    return;
                }
                if (ds_lt(ds_abs(diff), tol_dist2[c])) {
                    continue;
                }
                Ds scp = ds3_dot(xij, xxij[c]);
                if (!ds_isfinite(scp) || ds_le(scp, min_proj[c])) {
                    atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                    return;
                }
                Ds corr = ds_div(diff, ds_mul(scp, two_ims[c]));
                Ds ci = ds_mul(corr, Ds{wi_a[ai], 0.0f});
                Ds cj = ds_mul(corr, Ds{wi_a[aj], 0.0f});
                if (!ds_isfinite(corr) || ds_gt(ds_abs(ci), one) || ds_gt(ds_abs(cj), one)) {
                    atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                    return;
                }
                x[ai] = ds3_add(x[ai], ds3_scale(xxij[c], ci));
                x[aj] = ds3_sub(x[aj], ds3_scale(xxij[c], cj));
                corrected = true;
            }
            nits += 1u;
            if (!corrected) {
                break;
            }
            bool converged = true;
            for (uint c = 0u; c < nc; c++) {
                Ds3 xij = ds3_sub(x[li[c]], x[lj[c]]);
                Ds xij2 = ds3_dot(xij, xij);
                Ds diff = ds_sub(dist2[c], xij2);
                if (!ds_isfinite(xij2) || !ds_lt(ds_abs(diff), tol_dist2[c])) {
                    converged = false;
                    break;
                }
            }
            if (converged) {
                break;
            }
            if (nits >= su.max_iter) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
        }
    }

    for (uint a = 0u; a < na; a++) {
        store_atom_ds3(atoms, ga[a], x[a]);
    }
    if (su.record_iters != 0u) {
        shake_iters[cid] = nits;
    }
}

// General SHAKE kernel for arbitrarily large connected components and
// cross-molecule bonded clusters (e.g., disulfide-linked chains under
// `shake_solute on`): 1 thread per atom-disjoint cluster, running its
// `GpuShakeMol` list sequentially in exact CPU molecule order.
kernel void shake_general_components(device Atom *atoms [[buffer(0)]],
                                     const device float4 *x_old_hi [[buffer(1)]],
                                     const device float4 *x_old_lo [[buffer(2)]],
                                     const device GpuShakeComp *comps [[buffer(3)]],
                                     const device GpuShakeConstr *constrs [[buffer(4)]],
                                     device uchar *shake_ready [[buffer(5)]],
                                     device atomic_uint *batch_error_flag [[buffer(6)]],
                                     device uint *shake_iters [[buffer(7)]],
                                     constant ShakeUniforms &su [[buffer(8)]],
                                     const device GpuShakeMol *shake_mols [[buffer(9)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= su.n_general) {
        return;
    }
    uint cid = su.n_small + gid;
    GpuShakeComp cp = comps[cid];
    uint mol0 = cp.atom_offset;
    uint nmols = cp.n_atoms;
    uint total_nits = 0u;
    Ds one = Ds{1.0f, 0.0f};
    Ds zero = Ds{0.0f, 0.0f};

    for (uint mi = 0u; mi < nmols; mi++) {
        GpuShakeMol mol = shake_mols[mol0 + mi];
        uint c0 = mol.constr_offset;
        uint nc = mol.n_constr;
        uint nits = 0u;
        if (su.strict == 0u) {
            for (uint c = 0u; c < nc; c++) {
                shake_ready[c0 + c] = 0u;
            }
            for (;;) {
                bool all_ready = true;
                for (uint c = 0u; c < nc; c++) {
                    if (shake_ready[c0 + c] != 0u) {
                        continue;
                    }
                    GpuShakeConstr sc = constrs[c0 + c];
                    Ds3 xi = load_atom_ds3(atoms, sc.global_i);
                    Ds3 xj = load_atom_ds3(atoms, sc.global_j);
                    Ds3 xij = ds3_sub(xi, xj);
                    Ds xij2 = ds3_dot(xij, xij);
                    Ds dist2 = Ds{sc.dist2_hi, sc.dist2_lo};
                    Ds diff = ds_sub(dist2, xij2);
                    if (!ds_isfinite(xij2) || !ds_isfinite(diff)) {
                        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                        return;
                    }
                    if (ds_lt(ds_abs(diff), Ds{sc.tol_dist2_hi, sc.tol_dist2_lo})) {
                        shake_ready[c0 + c] = 1u;
                    } else {
                        all_ready = false;
                    }
                    Ds3 xxi = load_f4_ds3(x_old_hi, x_old_lo, sc.global_i);
                    Ds3 xxj = load_f4_ds3(x_old_hi, x_old_lo, sc.global_j);
                    Ds3 xxij = ds3_sub(xxi, xxj);
                    Ds scp = ds3_dot(xij, xxij);
                    Ds denom = ds_mul(scp, Ds{sc.two_inv_msum_hi, sc.two_inv_msum_lo});
                    if (!ds_isfinite(denom) || (denom.hi == 0.0f && denom.lo == 0.0f)) {
                        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                        return;
                    }
                    Ds corr = ds_div(diff, denom);
                    if (!ds_isfinite(corr)) {
                        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                        return;
                    }
                    Ds ci = ds_mul(corr, Ds{sc.winv_i, 0.0f});
                    Ds cj = ds_mul(corr, Ds{sc.winv_j, 0.0f});
                    store_atom_ds3(atoms, sc.global_i, ds3_add(xi, ds3_scale(xxij, ci)));
                    store_atom_ds3(atoms, sc.global_j, ds3_sub(xj, ds3_scale(xxij, cj)));
                }
                nits += 1u;
                if (all_ready) {
                    break;
                }
                if (nits >= su.max_iter) {
                    atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                    return;
                }
            }
        } else {
            for (;;) {
                bool corrected = false;
                for (uint c = 0u; c < nc; c++) {
                    GpuShakeConstr sc = constrs[c0 + c];
                    Ds dist2 = Ds{sc.dist2_hi, sc.dist2_lo};
                    Ds two_ims = Ds{sc.two_inv_msum_hi, sc.two_inv_msum_lo};
                    if (!ds_isfinite(dist2) || ds_le(dist2, zero)
                        || !ds_isfinite(two_ims) || ds_le(two_ims, zero)) {
                        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                        return;
                    }
                    Ds3 xi = load_atom_ds3(atoms, sc.global_i);
                    Ds3 xj = load_atom_ds3(atoms, sc.global_j);
                    Ds3 xij = ds3_sub(xi, xj);
                    Ds xij2 = ds3_dot(xij, xij);
                    Ds diff = ds_sub(dist2, xij2);
                    if (!ds_isfinite(xij2) || !ds_isfinite(diff)) {
                        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                        return;
                    }
                    if (ds_lt(ds_abs(diff), Ds{sc.tol_dist2_hi, sc.tol_dist2_lo})) {
                        continue;
                    }
                    Ds3 xxi = load_f4_ds3(x_old_hi, x_old_lo, sc.global_i);
                    Ds3 xxj = load_f4_ds3(x_old_hi, x_old_lo, sc.global_j);
                    Ds3 xxij = ds3_sub(xxi, xxj);
                    Ds scp = ds3_dot(xij, xxij);
                    if (!ds_isfinite(scp) || ds_le(scp, Ds{sc.min_proj_hi, sc.min_proj_lo})) {
                        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                        return;
                    }
                    Ds corr = ds_div(diff, ds_mul(scp, two_ims));
                    Ds ci = ds_mul(corr, Ds{sc.winv_i, 0.0f});
                    Ds cj = ds_mul(corr, Ds{sc.winv_j, 0.0f});
                    if (!ds_isfinite(corr) || ds_gt(ds_abs(ci), one) || ds_gt(ds_abs(cj), one)) {
                        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                        return;
                    }
                    store_atom_ds3(atoms, sc.global_i, ds3_add(xi, ds3_scale(xxij, ci)));
                    store_atom_ds3(atoms, sc.global_j, ds3_sub(xj, ds3_scale(xxij, cj)));
                    corrected = true;
                }
                nits += 1u;
                if (!corrected) {
                    break;
                }
                bool converged = true;
                for (uint c = 0u; c < nc; c++) {
                    GpuShakeConstr sc = constrs[c0 + c];
                    Ds3 xi = load_atom_ds3(atoms, sc.global_i);
                    Ds3 xj = load_atom_ds3(atoms, sc.global_j);
                    Ds3 xij = ds3_sub(xi, xj);
                    Ds xij2 = ds3_dot(xij, xij);
                    Ds diff = ds_sub(Ds{sc.dist2_hi, sc.dist2_lo}, xij2);
                    if (!ds_isfinite(xij2) || !ds_lt(ds_abs(diff), Ds{sc.tol_dist2_hi, sc.tol_dist2_lo})) {
                        converged = false;
                        break;
                    }
                }
                if (converged) {
                    break;
                }
                if (nits >= su.max_iter) {
                    atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                    return;
                }
            }
        }
        total_nits += nits;
    }
    if (su.record_iters != 0u) {
        shake_iters[cid] = total_nits;
    }
}

// Test-only deterministic rollback injection kernel (R3b): only dispatched when
// `BatchStepRequest::inject_error` is true (never dispatched in production).
kernel void inject_batch_error(device atomic_uint *batch_error_flag [[buffer(0)]]) {
    atomic_fetch_or_explicit(batch_error_flag, 1u, memory_order_relaxed);
}
