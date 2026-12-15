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

// ---------------------------------------------------------------------------
// S3 Stage 1: Single-Pass 64-bit Fixed-Point (`2^35` + `2^28` spill) Beutler Q-Pair Kernels
// ---------------------------------------------------------------------------
constant float B_Q_HI_SCALE = 8192.0f;
constant float B_Q_HI_INV = 1.0f / 8192.0f;
constant float B_Q35_SCALE = 34359738368.0f;
constant float B_Q35_INV = 1.0f / 34359738368.0f;

static inline void b_q_write_acc35(device float *q_out, uint atom,
                                   long3 acc35, bool had_nan) {
    device float *r = q_out + 8u * atom;
    if (had_nan) {
        r[0] = NAN; r[1] = NAN; r[2] = NAN;
        r[3] = 0.0f; r[4] = 0.0f; r[5] = 0.0f;
        r[6] = 0.0f; r[7] = 0.0f;
        return;
    }
    float fxf = float(acc35.x), fyf = float(acc35.y), fzf = float(acc35.z);
    float3 gh = float3(fxf, fyf, fzf) * B_Q35_INV;
    float3 gl = float3(float(acc35.x - long(fxf)),
                       float(acc35.y - long(fyf)),
                       float(acc35.z - long(fzf))) * B_Q35_INV;
    r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
    r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    r[6] = 0.0f; r[7] = 0.0f;
}

static inline void b_q_flush_acc35(device float *q_out, uint atom,
                                   long3 acc35, bool first_tile, bool had_nan) {
    device float *r = q_out + 8u * atom;
    if (had_nan) {
        r[0] = NAN; r[1] = NAN; r[2] = NAN;
        r[3] = 0.0f; r[4] = 0.0f; r[5] = 0.0f;
        r[6] = 0.0f; r[7] = 0.0f;
        return;
    }
    float fxf = float(acc35.x), fyf = float(acc35.y), fzf = float(acc35.z);
    float3 ah = float3(fxf, fyf, fzf) * B_Q35_INV;
    float3 al = float3(float(acc35.x - long(fxf)),
                       float(acc35.y - long(fyf)),
                       float(acc35.z - long(fzf))) * B_Q35_INV;
    if (first_tile) {
        r[0] = ah.x; r[1] = ah.y; r[2] = ah.z;
        r[3] = al.x; r[4] = al.y; r[5] = al.z;
        r[6] = 0.0f; r[7] = 0.0f;
    } else {
        float3 gh = float3(r[0], r[1], r[2]);
        float3 gl = float3(r[3], r[4], r[5]);
        sum3(gh, gl, ah);
        gl += al;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    }
}

// Cold-path spillover for `|f| > 256` or nonfinite `f`: kept out-of-line so the
// hot inner loop never pays register pressure for `long(float)` or `f_acc` atomics.
__attribute__((noinline))
static bool b_spill_pair(float3 f,
                         uint atom_j,
                         uint atom_i,
                         device atomic_uint *f_acc,
                         device atomic_uint *nonfinite_flag) {
    long3 ql;
    if (!f_quant3(f, ql)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return true;
    }
    f_acc_add3(f_acc, atom_j, ql);
    f_acc_add3(f_acc, atom_i, -ql);
    return false;
}

__attribute__((noinline))
static float qw_beutler_h_lj_dv(float r2,
                                uint k_idx,
                                const device QwQStateBeutler *qstates,
                                const device QpLjBeutler *qw_h_lj,
                                thread bool &ov) {
    if (qstates[k_idx].h_has_lj == 0u) {
        return 0.0f;
    }
    QpLjBeutler hl = qw_h_lj[k_idx];
    return beutler_lj_dv(r2, hl.c12, hl.c6, hl.rlj6, ov);
}

// 1-pass Beutler Q-solute forces (128-thread TG = 4 SIMD groups: 2 partner halves of
// 32 partners x 2-way split over 128-state Q tile -> 196 warps, 1 tile on thrombin,
// 49 staggered `q_f_acc` flushes/Q-state; branchless 48-bit `dx`, `2^13 + 2^22 = 2^35`
// fixed-point with L1 cap `256.0`).
kernel void qp_forces_beutler_1pass(const device float4 *atoms_f4 [[buffer(0)]],
                                    const device Atom *atoms [[buffer(1)]],
                                    const device QpQStateBeutler *qstates [[buffer(2)]],
                                    const device QpLjBeutler *qp_lj [[buffer(3)]],
                                    const device QpPartner *partners [[buffer(4)]],
                                    device float *q_out [[buffer(5)]],
                                    device atomic_uint *f_acc [[buffer(6)]],
                                    device atomic_uint *nonfinite_flag [[buffer(7)]],
                                    constant QUniforms &qu [[buffer(8)]],
                                    const device ushort *q_atom_reduce_idx [[buffer(9)]],
                                    device atomic_uint *q_f_acc [[buffer(10)]],
                                    uint tg_id [[threadgroup_position_in_grid]],
                                    uint ltid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort sg_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_hi_q[128u];     // [hi.xyz, q]
    threadgroup float4 sh_lo_lam[128u];   // [lo.xyz, lam]
    threadgroup float sh_rq2[128u];
    threadgroup uint sh_ljrow[128u];
    threadgroup long sh_qx[2u * 128u];    // reused after tile loop for partner reduction
    threadgroup long sh_qy[2u * 128u];
    threadgroup long sh_qz[2u * 128u];
    threadgroup uchar sh_pnan[128u];
    (void)atoms_f4;

    uint half_id = uint(sg_id) >> 1u;
    uint qsplit = uint(sg_id) & 1u;
    uint tid = tg_id * 64u + half_id * 32u + uint(lane);
    bool active = tid < qu.n_qp_partners;
    uint patom = 0u, ctyp = 0u;
    float qj = 0.0f;
    float3 hj = float3(0.0f), lj = float3(0.0f);
    if (active) {
        QpPartner pt = partners[tid];
        patom = pt.atom;
        ctyp = pt.ctyp;
        Atom aj = atoms[patom];
        hj = float3(aj.hi);
        lj = float3(aj.lo);
        qj = aj.q;
    }
    long3 acc_tot = long3(0L);
    bool had_nan = false;

    for (uint k0 = 0u; k0 < qu.n_qp_q; k0 += 128u) {
        uint tn = min(128u, qu.n_qp_q - k0);
        if (ltid < tn) {
            QpQStateBeutler qa = qstates[k0 + ltid];
            Atom ai = atoms[qa.atom];
            sh_ljrow[ltid] = qa.lj_row;
            sh_hi_q[ltid] = float4(float3(ai.hi), qa.q);
            sh_lo_lam[ltid] = float4(float3(ai.lo), qa.lam);
            sh_rq2[ltid] = qa.rq2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int3 acc_hi = int3(0), acc_lo = int3(0);
        for (uint m = qsplit; m < tn; m += 2u) {
            float4 hq = sh_hi_q[m];
            float4 ll = sh_lo_lam[m];
            float rq2 = sh_rq2[m];
            int3 qh = int3(0), ql = int3(0);
            if (active) {
                float3 dx = (hj - hq.xyz) + (lj - ll.xyz);
                float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                QpLjBeutler l = qp_lj[sh_ljrow[m] * qu.n_qp_types + ctyp];
                bool overlap = false;
                float dv_lj = beutler_lj_dv(r2, l.c12, l.c6, l.rlj6, overlap);
                float dv_el = beutler_el_dv(r2, hq.w * qj, rq2, overlap);
                if (overlap) {
                    had_nan = true;
                    atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
                } else {
                    float3 f = ((dv_lj + dv_el) * ll.w) * dx;
                    if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                        float3 fh = rint(f * B_Q_HI_SCALE);
                        qh = int3(fh);
                        ql = int3(rint((f - fh * B_Q_HI_INV) * B_Q35_SCALE));
                        acc_hi += qh;
                        acc_lo += ql;
                    } else {
                        had_nan |= b_spill_pair(f, patom, qstates[k0 + m].atom, f_acc, nonfinite_flag);
                    }
                }
            }
            int shx = simd_sum(qh.x), shy = simd_sum(qh.y), shz = simd_sum(qh.z);
            int slx = simd_sum(ql.x), sly = simd_sum(ql.y), slz = simd_sum(ql.z);
            if (lane == 0u) {
                uint slot = half_id * 128u + m;
                sh_qx[slot] = (long(shx) << 22) + long(slx);
                sh_qy[slot] = (long(shy) << 22) + long(sly);
                sh_qz[slot] = (long(shz) << 22) + long(slz);
            }
        }
        acc_tot += (long3(acc_hi) << 22) + long3(acc_lo);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ltid < tn) {
            uint m = (ltid + tg_id) % tn;
            uint qidx = uint(q_atom_reduce_idx[qstates[k0 + m].atom]);
            long3 tot = long3(sh_qx[m] + sh_qx[128u + m],
                              sh_qy[m] + sh_qy[128u + m],
                              sh_qz[m] + sh_qz[128u + m]);
            f_acc_add3(q_f_acc, qidx, -tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    sh_qx[ltid] = acc_tot.x;
    sh_qy[ltid] = acc_tot.y;
    sh_qz[ltid] = acc_tot.z;
    sh_pnan[ltid] = uchar(had_nan);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qsplit == 0u && active) {
        uint s0 = half_id * 64u + uint(lane);
        uint s1 = s0 + 32u;
        long3 tot = long3(sh_qx[s0] + sh_qx[s1],
                          sh_qy[s0] + sh_qy[s1],
                          sh_qz[s0] + sh_qz[s1]);
        bool any_nan = (sh_pnan[s0] | sh_pnan[s1]) != 0u;
        b_q_write_acc35(q_out, patom, tot, any_nan);
    }
}

// 1-pass whole-water Beutler Q-water forces (128-thread TG = 4 SIMD groups sharing
// 32 waters, splitting the 128-state Q tile 4 ways -> 128 warps on thrombin instead
// of 32; post-loop staggered `q_f_acc` flush; reused `sh_qx/qy/qz[128]` for O/H1/H2
// reduction keeps TG memory <= 10.2 KB for 3 TGs/core occupancy).
kernel void qw_forces_beutler_1pass(const device float4 *atoms_f4 [[buffer(0)]],
                                    const device Atom *atoms [[buffer(1)]],
                                    const device QwQStateBeutler *qstates [[buffer(2)]],
                                    const device QpLjBeutler *qw_h_lj [[buffer(3)]],
                                    const device uint *qw_atoms [[buffer(4)]],
                                    device float *q_out [[buffer(5)]],
                                    device atomic_uint *f_acc [[buffer(6)]],
                                    device atomic_uint *nonfinite_flag [[buffer(7)]],
                                    constant QUniforms &qu [[buffer(8)]],
                                    const device ushort *q_atom_reduce_idx [[buffer(9)]],
                                    device atomic_uint *q_f_acc [[buffer(10)]],
                                    uint tg_id [[threadgroup_position_in_grid]],
                                    uint ltid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort sg_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_o_lj[128u];  // [o_c12, o_c6, o_rlj6, lam]
    threadgroup float4 sh_el[128u];    // [o_qq, o_rq2, h_qq, h_rq2]
    threadgroup float sh_hix[128u];
    threadgroup float sh_hiy[128u];
    threadgroup float sh_hiz[128u];
    threadgroup float sh_lox[128u];
    threadgroup float sh_loy[128u];
    threadgroup float sh_loz[128u];
    threadgroup long sh_qx[128u];      // Q-atom tile sums, then reused for O/H1/H2 reduction
    threadgroup long sh_qy[128u];
    threadgroup long sh_qz[128u];
    threadgroup uchar sh_wnan[128u];
    (void)atoms_f4;

    uint w = tg_id * 32u + uint(lane);
    bool active = w < qu.n_qw_waters;
    uint o = active ? qw_atoms[w] : 0u;
    float3 ho = float3(0.0f), lo = float3(0.0f);
    float3 hh1 = float3(0.0f), lh1 = float3(0.0f);
    float3 hh2 = float3(0.0f), lh2 = float3(0.0f);
    if (active) {
        Atom a0 = atoms[o];
        Atom a1 = atoms[o + 1u];
        Atom a2 = atoms[o + 2u];
        ho = float3(a0.hi); lo = float3(a0.lo);
        hh1 = float3(a1.hi); lh1 = float3(a1.lo);
        hh2 = float3(a2.hi); lh2 = float3(a2.lo);
    }
    bool any_h_lj = (qu.any_h_has_lj != 0u);

    for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 128u) {
        uint tn = min(128u, qu.n_qw_q - k0);
        if (ltid < tn) {
            QwQStateBeutler qa = qstates[k0 + ltid];
            Atom ai = atoms[qa.atom];
            sh_hix[ltid] = ai.hi.x; sh_hiy[ltid] = ai.hi.y; sh_hiz[ltid] = ai.hi.z;
            sh_lox[ltid] = ai.lo.x; sh_loy[ltid] = ai.lo.y; sh_loz[ltid] = ai.lo.z;
            sh_o_lj[ltid] = float4(qa.o_c12, qa.o_c6, qa.o_rlj6, qa.lam);
            sh_el[ltid] = float4(qa.o_qq, qa.o_rq2, qa.h_qq, qa.h_rq2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int3 ao_h = int3(0), ao_l = int3(0);
        int3 ah1_h = int3(0), ah1_l = int3(0);
        int3 ah2_h = int3(0), ah2_l = int3(0);
        uchar nan_bits = 0u;

        for (uint m = uint(sg_id); m < tn; m += 4u) {
            float3 hi = float3(sh_hix[m], sh_hiy[m], sh_hiz[m]);
            float3 li = float3(sh_lox[m], sh_loy[m], sh_loz[m]);
            float4 olj = sh_o_lj[m];
            float4 el = sh_el[m];
            int3 qht = int3(0), qlt = int3(0);
            if (active) {
                // Oxygen site
                {
                    float3 dx = (ho - hi) + (lo - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    bool ov = false;
                    float dv = beutler_lj_dv(r2, olj.x, olj.y, olj.z, ov)
                             + beutler_el_dv(r2, el.x, el.y, ov);
                    if (ov) {
                        nan_bits |= 1u;
                        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
                    } else {
                        float3 f = (dv * olj.w) * dx;
                        if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                            float3 fh = rint(f * B_Q_HI_SCALE);
                            int3 qh = int3(fh);
                            int3 ql = int3(rint((f - fh * B_Q_HI_INV) * B_Q35_SCALE));
                            ao_h += qh; ao_l += ql;
                            qht = qh; qlt = ql;
                        } else if (b_spill_pair(f, o, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                            nan_bits |= 1u;
                        }
                    }
                }
                // H1 site
                {
                    float3 dx = (hh1 - hi) + (lh1 - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    bool ov = false;
                    float dv = beutler_el_dv(r2, el.z, el.w, ov);
                    if (any_h_lj) {
                        dv += qw_beutler_h_lj_dv(r2, k0 + m, qstates, qw_h_lj, ov);
                    }
                    if (ov) {
                        nan_bits |= 2u;
                        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
                    } else {
                        float3 f = (dv * olj.w) * dx;
                        if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                            float3 fh = rint(f * B_Q_HI_SCALE);
                            int3 qh = int3(fh);
                            int3 ql = int3(rint((f - fh * B_Q_HI_INV) * B_Q35_SCALE));
                            ah1_h += qh; ah1_l += ql;
                            qht += qh; qlt += ql;
                        } else if (b_spill_pair(f, o + 1u, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                            nan_bits |= 2u;
                        }
                    }
                }
                // H2 site
                {
                    float3 dx = (hh2 - hi) + (lh2 - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    bool ov = false;
                    float dv = beutler_el_dv(r2, el.z, el.w, ov);
                    if (any_h_lj) {
                        dv += qw_beutler_h_lj_dv(r2, k0 + m, qstates, qw_h_lj, ov);
                    }
                    if (ov) {
                        nan_bits |= 4u;
                        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
                    } else {
                        float3 f = (dv * olj.w) * dx;
                        if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                            float3 fh = rint(f * B_Q_HI_SCALE);
                            int3 qh = int3(fh);
                            int3 ql = int3(rint((f - fh * B_Q_HI_INV) * B_Q35_SCALE));
                            ah2_h += qh; ah2_l += ql;
                            qht += qh; qlt += ql;
                        } else if (b_spill_pair(f, o + 2u, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                            nan_bits |= 4u;
                        }
                    }
                }
            }
            int shx = simd_sum(qht.x), shy = simd_sum(qht.y), shz = simd_sum(qht.z);
            int slx = simd_sum(qlt.x), sly = simd_sum(qlt.y), slz = simd_sum(qlt.z);
            if (lane == 0u) {
                sh_qx[m] = (long(shx) << 22) + long(slx);
                sh_qy[m] = (long(shy) << 22) + long(sly);
                sh_qz[m] = (long(shz) << 22) + long(slz);
            }
        }
        sh_wnan[ltid] = nan_bits;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ltid < tn) {
            uint m = (ltid + tg_id) % tn;
            uint qidx = uint(q_atom_reduce_idx[qstates[k0 + m].atom]);
            f_acc_add3(q_f_acc, qidx, -long3(sh_qx[m], sh_qy[m], sh_qz[m]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool first_tile = (k0 == 0u);
        uchar nmask = (sg_id == 0u)
            ? (sh_wnan[uint(lane)] | sh_wnan[32u + uint(lane)]
               | sh_wnan[64u + uint(lane)] | sh_wnan[96u + uint(lane)])
            : 0u;
        {
            long3 v = (long3(ao_h) << 22) + long3(ao_l);
            sh_qx[ltid] = v.x; sh_qy[ltid] = v.y; sh_qz[ltid] = v.z;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u && active) {
                uint l = uint(lane);
                long3 tot = long3(sh_qx[l] + sh_qx[32u + l] + sh_qx[64u + l] + sh_qx[96u + l],
                                  sh_qy[l] + sh_qy[32u + l] + sh_qy[64u + l] + sh_qy[96u + l],
                                  sh_qz[l] + sh_qz[32u + l] + sh_qz[64u + l] + sh_qz[96u + l]);
                b_q_flush_acc35(q_out, o, tot, first_tile, (nmask & 1u) != 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            long3 v = (long3(ah1_h) << 22) + long3(ah1_l);
            sh_qx[ltid] = v.x; sh_qy[ltid] = v.y; sh_qz[ltid] = v.z;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u && active) {
                uint l = uint(lane);
                long3 tot = long3(sh_qx[l] + sh_qx[32u + l] + sh_qx[64u + l] + sh_qx[96u + l],
                                  sh_qy[l] + sh_qy[32u + l] + sh_qy[64u + l] + sh_qy[96u + l],
                                  sh_qz[l] + sh_qz[32u + l] + sh_qz[64u + l] + sh_qz[96u + l]);
                b_q_flush_acc35(q_out, o + 1u, tot, first_tile, (nmask & 2u) != 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            long3 v = (long3(ah2_h) << 22) + long3(ah2_l);
            sh_qx[ltid] = v.x; sh_qy[ltid] = v.y; sh_qz[ltid] = v.z;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u && active) {
                uint l = uint(lane);
                long3 tot = long3(sh_qx[l] + sh_qx[32u + l] + sh_qx[64u + l] + sh_qx[96u + l],
                                  sh_qy[l] + sh_qy[32u + l] + sh_qy[64u + l] + sh_qy[96u + l],
                                  sh_qz[l] + sh_qz[32u + l] + sh_qz[64u + l] + sh_qz[96u + l]);
                b_q_flush_acc35(q_out, o + 2u, tot, first_tile, (nmask & 4u) != 0u);
            }
            if (k0 + 128u < qu.n_qw_q) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}
