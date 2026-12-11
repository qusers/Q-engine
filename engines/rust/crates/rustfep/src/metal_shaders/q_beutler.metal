#include <metal_stdlib>
using namespace metal;

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
};

struct QpQStateBeutler {
    uint atom;
    uint lj_row;
    float q;
    float lam;
    float rq2;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct QpLjBeutler {
    float c12;
    float c6;
    float rlj6;
    float pad;
};

struct QpPartner {
    uint atom;
    uint ctyp;
    float qj_abs;
    uint pad;
};

struct QwQStateBeutler {
    uint atom;
    uint h_has_lj;
    float lam;
    uint pad0;
    float o_c12;
    float o_c6;
    float o_rlj6;
    float o_qq;
    float o_rq2;
    float h_qq;
    float h_rq2;
    uint pad1;
};

struct QUniforms {
    uint natom;
    uint n_qp_q;
    uint n_qp_partners;
    uint n_qp_types;
    uint n_qw_q;
    uint n_qw_waters;
    uint n_qw_o_sg;
    uint n_qw_sg;
    uint n_q_reduce;
    uint n_qw_h_base;
    uint any_h_has_lj;
    uint pad2;
};

struct AuxQqBeutler {
    uint i;
    uint j;
    uint slot_i;
    uint slot_j;
    float c12;
    float c6;
    float rlj6;
    float qq;
    float rq2;
    float lam;
    uint overlap_active;
    uint pad;
};

struct AuxQqC1Uniforms {
    uint n_qq;
    uint pad0;
    uint pad1;
    uint pad2;
};

static inline void sum3(thread float3 &h, thread float3 &l, float3 t) {
    float3 s = h + t;
    float3 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

static inline float3 shfl_down3(float3 v, ushort off) {
    return float3(simd_shuffle_down(v.x, off),
                  simd_shuffle_down(v.y, off),
                  simd_shuffle_down(v.z, off));
}

static inline void simd_reduce3_hl(thread float3 &h, thread float3 &l, ushort simd_w) {
    for (ushort off = simd_w >> 1; off > 0; off >>= 1) {
        float3 oh = shfl_down3(h, off);
        float3 ol = shfl_down3(l, off);
        sum3(h, l, oh);
        l += ol;
    }
}

// Beutler LJ radial force factor (dV/dr)/r.
// denom = r^6 + r_lj^6; va = c12 / denom^2; vb = c6 / denom;
// dv = (-12 * va + 6 * vb) * r^4 / denom.
static inline float beutler_lj_dv(float r2, float c12, float c6, float rlj6, thread bool &overlap) {
    if (c12 == 0.0f && c6 == 0.0f) {
        return 0.0f;
    }
    float r4 = r2 * r2;
    float denom = r4 * r2 + rlj6;
    if (!(denom > 0.0f)) {
        overlap = true;
        return 0.0f;
    }
    float inv = 1.0f / denom;
    float va = c12 * (inv * inv);
    float vb = c6 * inv;
    return (-12.0f * va + 6.0f * vb) * r4 * inv;
}

// Beutler Coulomb radial force factor (dV/dr)/r.
// denom = r^2 + r_q^2; dv = -qq / denom^(3/2).
static inline float beutler_el_dv(float r2, float qq, float rq2, thread bool &overlap) {
    if (qq == 0.0f) {
        return 0.0f;
    }
    float denom = r2 + rq2;
    if (!(denom > 0.0f)) {
        overlap = true;
        return 0.0f;
    }
    float ir = rsqrt(denom);
    return -(qq * ir) * (ir * ir);
}

// Shared Q-solute pair force evaluation (exact antisymmetry between partner and Q passes).
static inline float3 qp_beutler_force(float3 hj, float3 lj, float qj, uint ctyp,
                                      float3 hi, float3 li, float qq_q, float lam, float rq2,
                                      const device QpLjBeutler *lj_row) {
    float3 dx = (hj - hi) + (lj - li);
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    QpLjBeutler l = lj_row[ctyp];
    bool overlap = false;
    float dv_lj = beutler_lj_dv(r2, l.c12, l.c6, l.rlj6, overlap);
    float dv_el = beutler_el_dv(r2, qq_q * qj, rq2, overlap);
    if (overlap) {
        return float3(NAN);
    }
    return ((dv_lj + dv_el) * lam) * dx;
}

// Beutler Q-solute partner forces: 128-thread TG cooperatively tiles 64 Q-states
// + Q-atom positions in threadgroup memory; overwrites `q_out[partner]`.
kernel void qp_forces_beutler(const device Atom *atoms [[buffer(0)]],
                              const device QpQStateBeutler *qstates [[buffer(1)]],
                              const device QpLjBeutler *qp_lj [[buffer(2)]],
                              const device QpPartner *partners [[buffer(3)]],
                              device float *q_out [[buffer(4)]],
                              constant QUniforms &qu [[buffer(5)]],
                              uint tg_id [[threadgroup_position_in_grid]],
                              uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QpQStateBeutler sh_qs[64u];
    threadgroup float3 sh_hi[64u];
    threadgroup float3 sh_lo[64u];

    uint tid = tg_id * 128u + ltid;
    bool active = tid < qu.n_qp_partners;
    uint patom = 0u;
    uint ctyp = 0u;
    float3 hj = float3(0.0f);
    float3 lj = float3(0.0f);
    float qj = 0.0f;
    if (active) {
        QpPartner pt = partners[tid];
        patom = pt.atom;
        ctyp = pt.ctyp;
        Atom aj = atoms[patom];
        hj = float3(aj.hi);
        lj = float3(aj.lo);
        qj = aj.q;
    }
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint k0 = 0u; k0 < qu.n_qp_q; k0 += 64u) {
        uint tile_n = min(64u, qu.n_qp_q - k0);
        if (ltid < tile_n) {
            QpQStateBeutler qa = qstates[k0 + ltid];
            sh_qs[ltid] = qa;
            Atom ai = atoms[qa.atom];
            sh_hi[ltid] = float3(ai.hi);
            sh_lo[ltid] = float3(ai.lo);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint m = 0u; m < tile_n; m++) {
                QpQStateBeutler qa = sh_qs[m];
                uint base = qa.lj_row * qu.n_qp_types;
                sum3(gh, gl, qp_beutler_force(hj, lj, qj, ctyp,
                                              sh_hi[m], sh_lo[m], qa.q, qa.lam, qa.rq2,
                                              qp_lj + base));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        device float *r = q_out + 8u * patom;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
    }
}

// Beutler Q-solute Q-atom forces: 128 threads (4 SIMD groups) per active Q-state `k`.
kernel void qp_q_forces_beutler(const device Atom *atoms [[buffer(0)]],
                                const device QpQStateBeutler *qstates [[buffer(1)]],
                                const device QpLjBeutler *qp_lj [[buffer(2)]],
                                const device QpPartner *partners [[buffer(3)]],
                                device float *qp_part [[buffer(4)]],
                                constant QUniforms &qu [[buffer(5)]],
                                uint k [[threadgroup_position_in_grid]],
                                uint ltid [[thread_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort simd_id [[simdgroup_index_in_threadgroup]],
                                ushort simd_w [[threads_per_simdgroup]]) {
    threadgroup float3 sh_gh[4u];
    threadgroup float3 sh_gl[4u];
    if (k >= qu.n_qp_q) {
        return;
    }
    QpQStateBeutler qa = qstates[k];
    Atom ai = atoms[qa.atom];
    float3 hi = float3(ai.hi);
    float3 li = float3(ai.lo);
    const device QpLjBeutler *lj_row = qp_lj + qa.lj_row * qu.n_qp_types;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint j = ltid; j < qu.n_qp_partners; j += 128u) {
        QpPartner pt = partners[j];
        Atom aj = atoms[pt.atom];
        sum3(gh, gl, -qp_beutler_force(float3(aj.hi), float3(aj.lo), aj.q, pt.ctyp,
                                       hi, li, qa.q, qa.lam, qa.rq2, lj_row));
    }
    simd_reduce3_hl(gh, gl, simd_w);
    if (lane == 0u) {
        sh_gh[simd_id] = gh;
        sh_gl[simd_id] = gl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid == 0u) {
        float3 th = sh_gh[0], tl = sh_gl[0];
        for (uint s = 1u; s < 4u; s++) {
            sum3(th, tl, sh_gh[s]);
            tl += sh_gl[s];
        }
        device float *dst = qp_part + 8u * k;
        dst[0] = th.x; dst[1] = th.y; dst[2] = th.z;
        dst[3] = tl.x; dst[4] = tl.y; dst[5] = tl.z;
        dst[6] = 0.0f; dst[7] = 0.0f;
    }
}

// Beutler Q-water partner forces: 128-thread TG cooperatively tiles Q-states + positions.
kernel void qw_forces_beutler(const device Atom *atoms [[buffer(0)]],
                              const device QwQStateBeutler *qstates [[buffer(1)]],
                              const device QpLjBeutler *qw_h_lj [[buffer(2)]],
                              const device uint *qw_atoms [[buffer(3)]],
                              device float *q_out [[buffer(4)]],
                              constant QUniforms &qu [[buffer(5)]],
                              uint tg_id [[threadgroup_position_in_grid]],
                              uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QwQStateBeutler sh_qs[32u];
    threadgroup float3 sh_hq[64u];
    threadgroup float3 sh_hi[64u];
    threadgroup float3 sh_lo[64u];

    uint tid = tg_id * 128u + ltid;
    uint watom = qw_atoms[tid];
    bool active = watom != 0xffffffffu;
    bool is_o = tg_id < qu.n_qw_o_sg;
    float3 hj = float3(0.0f);
    float3 lj = float3(0.0f);
    if (active) {
        Atom aj = atoms[watom];
        hj = float3(aj.hi);
        lj = float3(aj.lo);
    }
    float3 gh = float3(0.0f), gl = float3(0.0f);

    if (is_o) {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 32u) {
            uint tile_n = min(32u, qu.n_qw_q - k0);
            if (ltid < tile_n) {
                QwQStateBeutler qa = qstates[k0 + ltid];
                sh_qs[ltid] = qa;
                Atom ai = atoms[qa.atom];
                sh_hi[ltid] = float3(ai.hi);
                sh_lo[ltid] = float3(ai.lo);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint m = 0u; m < tile_n; m++) {
                    QwQStateBeutler qa = sh_qs[m];
                    float3 dx = (hj - sh_hi[m]) + (lj - sh_lo[m]);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    bool overlap = false;
                    float dv_lj = beutler_lj_dv(r2, qa.o_c12, qa.o_c6, qa.o_rlj6, overlap);
                    float dv_el = beutler_el_dv(r2, qa.o_qq, qa.o_rq2, overlap);
                    if (overlap) {
                        gh = float3(NAN);
                    } else {
                        sum3(gh, gl, ((dv_lj + dv_el) * qa.lam) * dx);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (qu.any_h_has_lj == 0u) {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 64u) {
            uint tile_n = min(64u, qu.n_qw_q - k0);
            if (ltid < tile_n) {
                const device QwQStateBeutler &qa = qstates[k0 + ltid];
                sh_hq[ltid] = float3(qa.h_qq, qa.h_rq2, qa.lam);
                Atom ai = atoms[qa.atom];
                sh_hi[ltid] = float3(ai.hi);
                sh_lo[ltid] = float3(ai.lo);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint m = 0u; m < tile_n; m++) {
                    float3 hq = sh_hq[m];
                    float3 dx = (hj - sh_hi[m]) + (lj - sh_lo[m]);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    bool overlap = false;
                    float dv_el = beutler_el_dv(r2, hq.x, hq.y, overlap);
                    if (overlap) {
                        gh = float3(NAN);
                    } else {
                        sum3(gh, gl, (dv_el * hq.z) * dx);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 32u) {
            uint tile_n = min(32u, qu.n_qw_q - k0);
            if (ltid < tile_n) {
                QwQStateBeutler qa = qstates[k0 + ltid];
                sh_qs[ltid] = qa;
                Atom ai = atoms[qa.atom];
                sh_hi[ltid] = float3(ai.hi);
                sh_lo[ltid] = float3(ai.lo);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint m = 0u; m < tile_n; m++) {
                    QwQStateBeutler qa = sh_qs[m];
                    float3 dx = (hj - sh_hi[m]) + (lj - sh_lo[m]);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    bool overlap = false;
                    float dv_el = beutler_el_dv(r2, qa.h_qq, qa.h_rq2, overlap);
                    float dv_lj = 0.0f;
                    if (qa.h_has_lj != 0u) {
                        QpLjBeutler l = qw_h_lj[k0 + m];
                        dv_lj = beutler_lj_dv(r2, l.c12, l.c6, l.rlj6, overlap);
                    }
                    if (overlap) {
                        gh = float3(NAN);
                    } else {
                        sum3(gh, gl, ((dv_lj + dv_el) * qa.lam) * dx);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (active) {
        device float *r = q_out + 8u * watom;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
    }
}

// Beutler Q-water Q-atom forces: 256 threads (8 SIMD groups) per active Q-state `k`.
kernel void qw_q_forces_beutler(const device Atom *atoms [[buffer(0)]],
                                const device QwQStateBeutler *qstates [[buffer(1)]],
                                const device QpLjBeutler *qw_h_lj [[buffer(2)]],
                                const device uint *qw_atoms [[buffer(3)]],
                                device float *qw_part [[buffer(4)]],
                                constant QUniforms &qu [[buffer(5)]],
                                uint k [[threadgroup_position_in_grid]],
                                uint ltid [[thread_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort simd_id [[simdgroup_index_in_threadgroup]],
                                ushort simd_w [[threads_per_simdgroup]]) {
    threadgroup float3 sh_gh[8u];
    threadgroup float3 sh_gl[8u];
    if (k >= qu.n_qw_q) {
        return;
    }
    const device QwQStateBeutler &qa = qstates[k];
    Atom ai = atoms[qa.atom];
    float3 hi = float3(ai.hi);
    float3 li = float3(ai.lo);
    float lam = qa.lam;
    float o_c12 = qa.o_c12, o_c6 = qa.o_c6, o_rlj6 = qa.o_rlj6;
    float o_qq = qa.o_qq, o_rq2 = qa.o_rq2;
    float h_qq = qa.h_qq, h_rq2 = qa.h_rq2;
    uint h_has_lj = qa.h_has_lj;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    if (h_has_lj == 0u) {
        for (uint i = ltid; i < qu.n_qw_waters; i += 256u) {
            uint o = qw_atoms[i];
            Atom ao = atoms[o];
            float3 dxo = (float3(ao.hi) - hi) + (float3(ao.lo) - li);
            float r2o = dxo.x * dxo.x + dxo.y * dxo.y + dxo.z * dxo.z;
            bool ov0 = false;
            float dv_lj = beutler_lj_dv(r2o, o_c12, o_c6, o_rlj6, ov0);
            float dv_el = beutler_el_dv(r2o, o_qq, o_rq2, ov0);
            if (ov0) {
                gh = float3(NAN);
            } else {
                sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxo);
            }
            for (uint s = 1u; s <= 2u; s++) {
                Atom ah = atoms[o + s];
                float3 dxh = (float3(ah.hi) - hi) + (float3(ah.lo) - li);
                float r2h = dxh.x * dxh.x + dxh.y * dxh.y + dxh.z * dxh.z;
                bool ovh = false;
                float dv_h = beutler_el_dv(r2h, h_qq, h_rq2, ovh);
                if (ovh) {
                    gh = float3(NAN);
                } else {
                    sum3(gh, gl, -(dv_h * lam) * dxh);
                }
            }
        }
    } else {
        QpLjBeutler hl = qw_h_lj[k];
        for (uint i = ltid; i < qu.n_qw_waters; i += 256u) {
            uint o = qw_atoms[i];
            Atom ao = atoms[o];
            float3 dxo = (float3(ao.hi) - hi) + (float3(ao.lo) - li);
            float r2o = dxo.x * dxo.x + dxo.y * dxo.y + dxo.z * dxo.z;
            bool ov0 = false;
            float dv_lj = beutler_lj_dv(r2o, o_c12, o_c6, o_rlj6, ov0);
            float dv_el = beutler_el_dv(r2o, o_qq, o_rq2, ov0);
            if (ov0) {
                gh = float3(NAN);
            } else {
                sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxo);
            }
            for (uint s = 1u; s <= 2u; s++) {
                Atom ah = atoms[o + s];
                float3 dxh = (float3(ah.hi) - hi) + (float3(ah.lo) - li);
                float r2h = dxh.x * dxh.x + dxh.y * dxh.y + dxh.z * dxh.z;
                bool ovh = false;
                float dv_el_h = beutler_el_dv(r2h, h_qq, h_rq2, ovh);
                float dv_lj_h = beutler_lj_dv(r2h, hl.c12, hl.c6, hl.rlj6, ovh);
                if (ovh) {
                    gh = float3(NAN);
                } else {
                    sum3(gh, gl, -((dv_lj_h + dv_el_h) * lam) * dxh);
                }
            }
        }
    }

    simd_reduce3_hl(gh, gl, simd_w);
    if (lane == 0u) {
        sh_gh[simd_id] = gh;
        sh_gl[simd_id] = gl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid == 0u) {
        float3 th = sh_gh[0], tl = sh_gl[0];
        for (uint s = 1u; s < 8u; s++) {
            sum3(th, tl, sh_gh[s]);
            tl += sh_gl[s];
        }
        device float *dst = qw_part + 8u * k;
        dst[0] = th.x; dst[1] = th.y; dst[2] = th.z;
        dst[3] = tl.x; dst[4] = tl.y; dst[5] = tl.z;
        dst[6] = 0.0f; dst[7] = 0.0f;
    }
}

constant float F_ACC_SCALE = 268435456.0f;
constant float F_ACC_MAX = 1.0e9f;

static inline bool f_quant3(float3 v, thread long3 &q) {
    if (!(isfinite(v.x) && isfinite(v.y) && isfinite(v.z)
          && fabs(v.x) <= F_ACC_MAX && fabs(v.y) <= F_ACC_MAX && fabs(v.z) <= F_ACC_MAX)) {
        return false;
    }
    q = long3(long(rint(v.x * F_ACC_SCALE)),
              long(rint(v.y * F_ACC_SCALE)),
              long(rint(v.z * F_ACC_SCALE)));
    return true;
}

static inline void f_acc_add1(device atomic_uint *f_acc, uint idx, long q) {
    if (q == 0L) {
        return;
    }
    ulong uq = ulong(q);
    uint lo = uint(uq & 0xffffffffull);
    uint hi = uint(uq >> 32u);
    uint old_lo = atomic_fetch_add_explicit(f_acc + 2u * idx, lo, memory_order_relaxed);
    uint carry = ((old_lo + lo) < old_lo) ? 1u : 0u;
    uint hi_add = hi + carry;
    if (hi_add != 0u) {
        atomic_fetch_add_explicit(f_acc + 2u * idx + 1u, hi_add, memory_order_relaxed);
    }
}

static inline void f_acc_add3(device atomic_uint *f_acc, uint atom, long3 q) {
    uint base = 3u * atom;
    f_acc_add1(f_acc, base + 0u, q.x);
    f_acc_add1(f_acc, base + 1u, q.y);
    f_acc_add1(f_acc, base + 2u, q.z);
}

// Beutler Q-Q (and any code-1/code-3 Q-solute fallback pairs), accumulated
// directly into the shared 64-bit split fixed-point `f_acc` buffer.
kernel void aux_qq_beutler(const device Atom *atoms [[buffer(0)]],
                           const device AuxQqBeutler *qqs [[buffer(1)]],
                           device atomic_uint *f_acc [[buffer(2)]],
                           device atomic_uint *nonfinite_flag [[buffer(3)]],
                           constant AuxQqC1Uniforms &au [[buffer(4)]],
                           uint tid [[thread_position_in_grid]]) {
    if (tid >= au.n_qq) {
        return;
    }
    AuxQqBeutler t = qqs[tid];
    Atom ai = atoms[t.i];
    Atom aj = atoms[t.j];
    float3 dx = (float3(aj.hi) - float3(ai.hi)) + (float3(aj.lo) - float3(ai.lo));
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    bool overlap = false;
    float dv_lj = beutler_lj_dv(r2, t.c12, t.c6, t.rlj6, overlap);
    float dv_el = beutler_el_dv(r2, t.qq, t.rq2, overlap);
    if (overlap) {
        if (t.overlap_active != 0u) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
        return;
    }
    float3 f = ((dv_lj + dv_el) * t.lam) * dx;
    long3 qf;
    if (!f_quant3(f, qf)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return;
    }
    f_acc_add3(f_acc, t.i, -qf);
    f_acc_add3(f_acc, t.j, qf);
}
