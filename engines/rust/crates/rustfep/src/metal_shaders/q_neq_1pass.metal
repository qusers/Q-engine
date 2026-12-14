// Single-pass wide fixed-point NEQ Q-pair kernels (Gapsys and linear).
// Mirrors `q_gapsys.metal` and `q_linear.metal` 1-pass designs, reading per-step
// switching parameters from `NeqStepSlot` (256-byte aligned) during tile load so
// the inner loops match equilibrium 1-pass speed with zero Phase 2 pass.
// Compiled with `MTLMathMode::Safe` + `MTLMathFloatingPointFunctions::Fast`.

#include <metal_stdlib>
using namespace metal;

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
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
    uint pad0;
};

struct QpPartner {
    uint atom;
    uint ctyp;
    float qj_abs;
    uint pad;
};

struct NeqStepSlot {
    float lam[2];
    float lj_scale[2];
    float q_factor[2];
    uint pad[58];
};

struct QpQStateGapsysNeq {
    uint atom;
    uint lj_row;
    uint state;
    uint enabled;
    float q;
    float sigma_qi;
    float max_rlj_unit;
    float max_rq_unit;
};

struct QpLjGapsysNeq {
    float c12;
    float c6;
    float rlj_unit;
    float pad;
};

struct QwQStateGapsysNeq {
    uint atom;
    uint h_has_lj;
    uint state;
    uint enabled;
    float o_c12;
    float o_c6;
    float o_rlj_unit;
    float o_qq;
    float o_rq_unit;
    float h_qq;
    float h_rq_unit;
    float pad;
};

struct QpQStateLinearNeq {
    uint atom;
    uint lj_row;
    float q;
    uint state;
};

struct QpLjLinear {
    float c12;
    float c6;
    float sc;
    float pad;
};

struct QwQStateLinearNeq {
    uint atom;
    uint h_has_lj;
    uint state;
    uint pad0;
    float o_c12;
    float o_c6;
    float o_sc;
    float o_qq;
    float h_qq;
    uint pad1;
    uint pad2;
    uint pad3;
};

static inline void sum3(thread float3 &h, thread float3 &l, float3 t) {
    float3 s = h + t;
    float3 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

constant float Q_ACC_SCALE = 268435456.0f;
constant float Q_ACC_MAX = 1.0e9f;

constant float L_Q_HI_SCALE = 8192.0f;
constant float L_Q_HI_INV = 1.0f / 8192.0f;
constant float L_Q35_SCALE = 34359738368.0f;
constant float L_Q35_INV = 1.0f / 34359738368.0f;

static inline bool q_f_quant3(float3 v, thread long3 &q) {
    if (!(isfinite(v.x) && isfinite(v.y) && isfinite(v.z)
          && fabs(v.x) <= Q_ACC_MAX && fabs(v.y) <= Q_ACC_MAX && fabs(v.z) <= Q_ACC_MAX)) {
        return false;
    }
    q = long3(long(rint(v.x * Q_ACC_SCALE)),
              long(rint(v.y * Q_ACC_SCALE)),
              long(rint(v.z * Q_ACC_SCALE)));
    return true;
}

static inline void q_f_acc_add1(device atomic_uint *f_acc, uint idx, long q) {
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

static inline void q_f_acc_add3(device atomic_uint *f_acc, uint atom, long3 q) {
    uint base = 3u * atom;
    q_f_acc_add1(f_acc, base + 0u, q.x);
    q_f_acc_add1(f_acc, base + 1u, q.y);
    q_f_acc_add1(f_acc, base + 2u, q.z);
}

__attribute__((noinline))
static bool q_spill_pair(float3 f,
                         uint atom_j,
                         uint atom_i,
                         device atomic_uint *f_acc,
                         device atomic_uint *nonfinite_flag) {
    long3 ql;
    if (!q_f_quant3(f, ql)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return true;
    }
    q_f_acc_add3(f_acc, atom_j, ql);
    q_f_acc_add3(f_acc, atom_i, -ql);
    return false;
}

static inline void l_q_write_acc35(device float *q_out, uint atom,
                                   long3 acc35, bool had_nan) {
    device float *r = q_out + 8u * atom;
    if (had_nan) {
        r[0] = NAN; r[1] = NAN; r[2] = NAN;
        r[3] = 0.0f; r[4] = 0.0f; r[5] = 0.0f;
        r[6] = 0.0f; r[7] = 0.0f;
        return;
    }
    float fxf = float(acc35.x), fyf = float(acc35.y), fzf = float(acc35.z);
    float3 gh = float3(fxf, fyf, fzf) * L_Q35_INV;
    float3 gl = float3(float(acc35.x - long(fxf)),
                       float(acc35.y - long(fyf)),
                       float(acc35.z - long(fzf))) * L_Q35_INV;
    r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
    r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    r[6] = 0.0f; r[7] = 0.0f;
}

static inline void l_q_flush_acc35(device float *q_out, uint atom,
                                   long3 acc35, bool first_tile, bool had_nan) {
    device float *r = q_out + 8u * atom;
    if (had_nan) {
        r[0] = NAN; r[1] = NAN; r[2] = NAN;
        r[3] = 0.0f; r[4] = 0.0f; r[5] = 0.0f;
        r[6] = 0.0f; r[7] = 0.0f;
        return;
    }
    float fxf = float(acc35.x), fyf = float(acc35.y), fzf = float(acc35.z);
    float3 ah = float3(fxf, fyf, fzf) * L_Q35_INV;
    float3 al = float3(float(acc35.x - long(fxf)),
                       float(acc35.y - long(fyf)),
                       float(acc35.z - long(fzf))) * L_Q35_INV;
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

static inline float gapsys_lj_dv_dyn(float r2, float ir2, float ir,
                                     float c12, float c6, float r_lj) {
    if (c12 == 0.0f && c6 == 0.0f) {
        return 0.0f;
    }
    if (r_lj > 0.0f && r2 < r_lj * r_lj) {
        float inv_rlj = 1.0f / r_lj;
        float inv2 = inv_rlj * inv_rlj;
        float inv6 = inv2 * inv2 * inv2;
        float inv7 = inv6 * inv_rlj;
        float inv13 = inv6 * inv7;
        float k_rep = c12 * inv13;
        float k_att = c6 * inv7;
        float u_s = 1.0f - (r2 * ir) * inv_rlj;
        if (u_s < 0.0f) {
            u_s = 0.0f;
        }
        return (-(12.0f + 156.0f * u_s) * k_rep + (6.0f + 42.0f * u_s) * k_att) * ir;
    }
    float ir6 = ir2 * ir2 * ir2;
    float va = c12 * (ir6 * ir6);
    float vb = c6 * ir6;
    return (-12.0f * va + 6.0f * vb) * ir2;
}

static inline float gapsys_el_dv_dyn(float r2, float ir2, float ir, float qq, float rq) {
    if (qq == 0.0f) {
        return 0.0f;
    }
    if (rq > 0.0f && r2 < rq * rq) {
        float inv_rq = 1.0f / rq;
        float u_s = 1.0f - (r2 * ir) * inv_rq;
        if (u_s < 0.0f) {
            u_s = 0.0f;
        }
        return -qq * (1.0f + 2.0f * u_s) * (inv_rq * inv_rq) * ir;
    }
    return -(qq * ir) * ir2;
}

static inline float linear_lj_dv(float r2, float ir2, float c12, float c6, float sc) {
    if (c12 == 0.0f && c6 == 0.0f) {
        return 0.0f;
    }
    if (sc == 0.0f) {
        float ir6 = ir2 * ir2 * ir2;
        float va = c12 * (ir6 * ir6);
        float vb = c6 * ir6;
        return (-12.0f * va + 6.0f * vb) * ir2;
    }
    float r4 = r2 * r2;
    float inv_lj = 1.0f / (r4 * r2 + sc);
    float va = c12 * (inv_lj * inv_lj);
    float vb = c6 * inv_lj;
    return (-12.0f * va + 6.0f * vb) * r4 * inv_lj;
}

// ---------------------------------------------------------------------------
// 1. Gapsys NEQ 1-pass Q-solute and Q-water kernels
// ---------------------------------------------------------------------------
__attribute__((noinline))
static float qp_soft_dv_gapsys_neq(float r2, float ir2, float ir,
                                   uint k_idx, uint lj_idx, float qj, float qj_abs,
                                   const device QpQStateGapsysNeq *qstates,
                                   const device QpLjGapsysNeq *qp_lj,
                                   constant NeqStepSlot &neq) {
    QpQStateGapsysNeq qa = qstates[k_idx];
    float lam = neq.lam[qa.state];
    float lj_scale = (qa.enabled != 0u) ? neq.lj_scale[qa.state] : 0.0f;
    float qf = (qa.enabled != 0u) ? neq.q_factor[qa.state] : 0.0f;
    QpLjGapsysNeq l = qp_lj[lj_idx];
    float dv_lj = gapsys_lj_dv_dyn(r2, ir2, ir, l.c12, l.c6, l.rlj_unit * lj_scale);
    float qq = qa.q * qj;
    float rq = (qf > 0.0f) ? (qf * (1.0f + qa.sigma_qi * qj_abs)) : 0.0f;
    float dv_el = gapsys_el_dv_dyn(r2, ir2, ir, qq, rq);
    return (dv_lj + dv_el) * lam;
}

__attribute__((noinline))
static float qw_soft_o_dv_gapsys_neq(float r2, float ir2, float ir,
                                     uint k_idx,
                                     const device QwQStateGapsysNeq *qstates,
                                     constant NeqStepSlot &neq) {
    QwQStateGapsysNeq qa = qstates[k_idx];
    float lam = neq.lam[qa.state];
    float lj_scale = (qa.enabled != 0u) ? neq.lj_scale[qa.state] : 0.0f;
    float qf = (qa.enabled != 0u) ? neq.q_factor[qa.state] : 0.0f;
    float dv_lj = gapsys_lj_dv_dyn(r2, ir2, ir, qa.o_c12, qa.o_c6, qa.o_rlj_unit * lj_scale);
    float dv_el = gapsys_el_dv_dyn(r2, ir2, ir, qa.o_qq, qa.o_rq_unit * qf);
    return (dv_lj + dv_el) * lam;
}

__attribute__((noinline))
static float qw_soft_h_dv_gapsys_neq(float r2, float ir2, float ir,
                                     uint k_idx,
                                     const device QwQStateGapsysNeq *qstates,
                                     constant NeqStepSlot &neq) {
    QwQStateGapsysNeq qa = qstates[k_idx];
    float lam = neq.lam[qa.state];
    float qf = (qa.enabled != 0u) ? neq.q_factor[qa.state] : 0.0f;
    return gapsys_el_dv_dyn(r2, ir2, ir, qa.h_qq, qa.h_rq_unit * qf) * lam;
}

__attribute__((noinline))
static float qw_h_lj_dv_gapsys_neq(float r2, float ir2, float ir,
                                   uint k_idx,
                                   const device QwQStateGapsysNeq *qstates,
                                   const device QpLjGapsysNeq *qw_h_lj,
                                   constant NeqStepSlot &neq) {
    QwQStateGapsysNeq qa = qstates[k_idx];
    if (qa.h_has_lj == 0u) {
        return 0.0f;
    }
    float lam = neq.lam[qa.state];
    float lj_scale = (qa.enabled != 0u) ? neq.lj_scale[qa.state] : 0.0f;
    QpLjGapsysNeq hl = qw_h_lj[k_idx];
    return gapsys_lj_dv_dyn(r2, ir2, ir, hl.c12, hl.c6, hl.rlj_unit * lj_scale) * lam;
}

kernel void qp_forces_gapsys_neq_1pass(const device Atom *atoms [[buffer(0)]],
                                       const device QpQStateGapsysNeq *qstates [[buffer(1)]],
                                       const device float2 *qp_lj2 [[buffer(2)]],
                                       const device QpLjGapsysNeq *qp_lj [[buffer(3)]],
                                       const device QpPartner *partners [[buffer(4)]],
                                       device float *q_out [[buffer(5)]],
                                       device atomic_uint *f_acc [[buffer(6)]],
                                       device atomic_uint *nonfinite_flag [[buffer(7)]],
                                       constant QUniforms &qu [[buffer(8)]],
                                       const device ushort *q_atom_reduce_idx [[buffer(9)]],
                                       device atomic_uint *q_f_acc [[buffer(10)]],
                                       constant NeqStepSlot &neq [[buffer(11)]],
                                       uint tg_id [[threadgroup_position_in_grid]],
                                       uint ltid [[thread_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort sg_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_hi_q[128u];    // [hi.xyz, q]
    threadgroup float4 sh_lo_lam[128u];  // [lo.xyz, lam]
    threadgroup float sh_rs2[128u];
    threadgroup uint sh_ljrow[128u];
    threadgroup long sh_qx[2u * 128u];   // reused after tile loop for partner reduction
    threadgroup long sh_qy[2u * 128u];
    threadgroup long sh_qz[2u * 128u];
    threadgroup uchar sh_pnan[128u];

    uint half_id = uint(sg_id) >> 1u;
    uint qsplit = uint(sg_id) & 1u;
    uint tid = tg_id * 64u + half_id * 32u + uint(lane);
    bool active = tid < qu.n_qp_partners;
    uint patom = 0u, ctyp = 0u;
    float qj_abs = 0.0f, qj = 0.0f;
    float3 hj = float3(0.0f), lj = float3(0.0f);
    if (active) {
        QpPartner pt = partners[tid];
        patom = pt.atom;
        ctyp = pt.ctyp;
        qj_abs = pt.qj_abs;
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
            QpQStateGapsysNeq qa = qstates[k0 + ltid];
            float lam = neq.lam[qa.state];
            float lj_scale = (qa.enabled != 0u) ? neq.lj_scale[qa.state] : 0.0f;
            float qf = (qa.enabled != 0u) ? neq.q_factor[qa.state] : 0.0f;
            float rsoft = max(qa.max_rlj_unit * lj_scale, qa.max_rq_unit * qf);
            Atom ai = atoms[qa.atom];
            sh_ljrow[ltid] = qa.lj_row;
            sh_hi_q[ltid] = float4(float3(ai.hi), qa.q);
            sh_lo_lam[ltid] = float4(float3(ai.lo), lam);
            sh_rs2[ltid] = max((rsoft * rsoft) * (1.0f + 1.0e-5f), 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int3 acc_hi = int3(0), acc_lo = int3(0);
        for (uint m = qsplit; m < tn; m += 2u) {
            float4 ll = sh_lo_lam[m];
            if (ll.w == 0.0f) {
                continue;
            }
            float4 hq = sh_hi_q[m];
            int3 qh = int3(0), ql = int3(0);
            if (active) {
                uint idx = sh_ljrow[m] * qu.n_qp_types + ctyp;
                float2 lj2 = qp_lj2[idx];
                float3 dx = (hj - hq.xyz) + (lj - ll.xyz);
                float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                float3 f;
                if (r2 > 0.0f) {
                    float ir = rsqrt(r2);
                    float ir2 = ir * ir;
                    float dv;
                    if (r2 >= sh_rs2[m]) {
                        float ir6 = ir2 * ir2 * ir2;
                        dv = ((-12.0f * lj2.x * (ir6 * ir6) + 6.0f * lj2.y * ir6 - (hq.w * qj) * ir) * ll.w) * ir2;
                    } else {
                        dv = qp_soft_dv_gapsys_neq(r2, ir2, ir, k0 + m, idx, qj, qj_abs, qstates, qp_lj, neq);
                    }
                    f = dv * dx;
                } else {
                    f = float3(NAN);
                }
                if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                    float3 fh = rint(f * L_Q_HI_SCALE);
                    qh = int3(fh);
                    ql = int3(rint((f - fh * L_Q_HI_INV) * L_Q35_SCALE));
                    acc_hi += qh;
                    acc_lo += ql;
                } else {
                    had_nan |= q_spill_pair(f, patom, qstates[k0 + m].atom, f_acc, nonfinite_flag);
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
            if (sh_lo_lam[m].w != 0.0f) {
                uint qidx = uint(q_atom_reduce_idx[qstates[k0 + m].atom]);
                long3 tot = long3(sh_qx[m] + sh_qx[128u + m],
                                  sh_qy[m] + sh_qy[128u + m],
                                  sh_qz[m] + sh_qz[128u + m]);
                q_f_acc_add3(q_f_acc, qidx, -tot);
            }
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
        l_q_write_acc35(q_out, patom, tot, any_nan);
    }
}

kernel void qw_forces_gapsys_neq_1pass(const device Atom *atoms [[buffer(0)]],
                                       const device QwQStateGapsysNeq *qstates [[buffer(1)]],
                                       const device QpLjGapsysNeq *qw_h_lj [[buffer(2)]],
                                       const device uint *qw_atoms [[buffer(3)]],
                                       device float *q_out [[buffer(4)]],
                                       device atomic_uint *f_acc [[buffer(5)]],
                                       device atomic_uint *nonfinite_flag [[buffer(6)]],
                                       constant QUniforms &qu [[buffer(7)]],
                                       const device ushort *q_atom_reduce_idx [[buffer(8)]],
                                       device atomic_uint *q_f_acc [[buffer(9)]],
                                       constant NeqStepSlot &neq [[buffer(10)]],
                                       uint tg_id [[threadgroup_position_in_grid]],
                                       uint ltid [[thread_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort sg_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_o[128u];    // [o_c12, o_c6, o_qq, max(o_rlj2, o_rq2)]
    threadgroup float4 sh_h[128u];    // [h_qq, h_rq2, lam, 0]
    threadgroup float sh_hix[128u];
    threadgroup float sh_hiy[128u];
    threadgroup float sh_hiz[128u];
    threadgroup float sh_lox[128u];
    threadgroup float sh_loy[128u];
    threadgroup float sh_loz[128u];
    threadgroup long sh_qx[128u];     // Q-atom tile sums, then reused for O/H1/H2 reduction
    threadgroup long sh_qy[128u];
    threadgroup long sh_qz[128u];
    threadgroup uchar sh_wnan[128u];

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
            QwQStateGapsysNeq qa = qstates[k0 + ltid];
            float lam = neq.lam[qa.state];
            float lj_scale = (qa.enabled != 0u) ? neq.lj_scale[qa.state] : 0.0f;
            float qf = (qa.enabled != 0u) ? neq.q_factor[qa.state] : 0.0f;
            float o_rlj = qa.o_rlj_unit * lj_scale;
            float o_rq = qa.o_rq_unit * qf;
            float h_rq = qa.h_rq_unit * qf;
            Atom ai = atoms[qa.atom];
            sh_hix[ltid] = ai.hi.x; sh_hiy[ltid] = ai.hi.y; sh_hiz[ltid] = ai.hi.z;
            sh_lox[ltid] = ai.lo.x; sh_loy[ltid] = ai.lo.y; sh_loz[ltid] = ai.lo.z;
            sh_o[ltid] = float4(qa.o_c12, qa.o_c6, qa.o_qq,
                                max(o_rlj * o_rlj, o_rq * o_rq) * (1.0f + 1.0e-5f));
            sh_h[ltid] = float4(qa.h_qq, (h_rq * h_rq) * (1.0f + 1.0e-5f), lam, 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int3 ao_h = int3(0), ao_l = int3(0);
        int3 ah1_h = int3(0), ah1_l = int3(0);
        int3 ah2_h = int3(0), ah2_l = int3(0);
        uchar nan_bits = 0u;

        for (uint m = uint(sg_id); m < tn; m += 4u) {
            float4 hm = sh_h[m];
            float lam = hm.z;
            if (lam == 0.0f) {
                continue;
            }
            float3 hi = float3(sh_hix[m], sh_hiy[m], sh_hiz[m]);
            float3 li = float3(sh_lox[m], sh_loy[m], sh_loz[m]);
            float4 om = sh_o[m];
            int3 qht = int3(0), qlt = int3(0);
            if (active) {
                // Oxygen site
                {
                    float3 dx = (ho - hi) + (lo - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float3 f;
                    if (r2 > 0.0f) {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv;
                        if (r2 >= om.w) {
                            float ir6 = ir2 * ir2 * ir2;
                            dv = ((-12.0f * om.x * (ir6 * ir6) + 6.0f * om.y * ir6 - om.z * ir) * lam) * ir2;
                        } else {
                            dv = qw_soft_o_dv_gapsys_neq(r2, ir2, ir, k0 + m, qstates, neq);
                        }
                        f = dv * dx;
                    } else {
                        f = float3(NAN);
                    }
                    if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                        float3 fh = rint(f * L_Q_HI_SCALE);
                        int3 qh = int3(fh);
                        int3 ql = int3(rint((f - fh * L_Q_HI_INV) * L_Q35_SCALE));
                        ao_h += qh; ao_l += ql;
                        qht = qh; qlt = ql;
                    } else if (q_spill_pair(f, o, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                        nan_bits |= 1u;
                    }
                }
                // H1 site
                {
                    float3 dx = (hh1 - hi) + (lh1 - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float3 f;
                    if (r2 > 0.0f) {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv;
                        if (r2 >= hm.y && !any_h_lj) {
                            dv = (-(hm.x * ir) * ir2) * lam;
                        } else {
                            dv = (r2 >= hm.y)
                                ? ((-(hm.x * ir) * ir2) * lam)
                                : qw_soft_h_dv_gapsys_neq(r2, ir2, ir, k0 + m, qstates, neq);
                            if (any_h_lj) {
                                dv += qw_h_lj_dv_gapsys_neq(r2, ir2, ir, k0 + m, qstates, qw_h_lj, neq);
                            }
                        }
                        f = dv * dx;
                    } else {
                        f = float3(NAN);
                    }
                    if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                        float3 fh = rint(f * L_Q_HI_SCALE);
                        int3 qh = int3(fh);
                        int3 ql = int3(rint((f - fh * L_Q_HI_INV) * L_Q35_SCALE));
                        ah1_h += qh; ah1_l += ql;
                        qht += qh; qlt += ql;
                    } else if (q_spill_pair(f, o + 1u, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                        nan_bits |= 2u;
                    }
                }
                // H2 site
                {
                    float3 dx = (hh2 - hi) + (lh2 - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float3 f;
                    if (r2 > 0.0f) {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv;
                        if (r2 >= hm.y && !any_h_lj) {
                            dv = (-(hm.x * ir) * ir2) * lam;
                        } else {
                            dv = (r2 >= hm.y)
                                ? ((-(hm.x * ir) * ir2) * lam)
                                : qw_soft_h_dv_gapsys_neq(r2, ir2, ir, k0 + m, qstates, neq);
                            if (any_h_lj) {
                                dv += qw_h_lj_dv_gapsys_neq(r2, ir2, ir, k0 + m, qstates, qw_h_lj, neq);
                            }
                        }
                        f = dv * dx;
                    } else {
                        f = float3(NAN);
                    }
                    if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                        float3 fh = rint(f * L_Q_HI_SCALE);
                        int3 qh = int3(fh);
                        int3 ql = int3(rint((f - fh * L_Q_HI_INV) * L_Q35_SCALE));
                        ah2_h += qh; ah2_l += ql;
                        qht += qh; qlt += ql;
                    } else if (q_spill_pair(f, o + 2u, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                        nan_bits |= 4u;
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
            if (sh_h[m].z != 0.0f) {
                uint qidx = uint(q_atom_reduce_idx[qstates[k0 + m].atom]);
                q_f_acc_add3(q_f_acc, qidx, -long3(sh_qx[m], sh_qy[m], sh_qz[m]));
            }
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
                l_q_flush_acc35(q_out, o, tot, first_tile, (nmask & 1u) != 0u);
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
                l_q_flush_acc35(q_out, o + 1u, tot, first_tile, (nmask & 2u) != 0u);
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
                l_q_flush_acc35(q_out, o + 2u, tot, first_tile, (nmask & 4u) != 0u);
            }
            if (k0 + 128u < qu.n_qw_q) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Linear NEQ 1-pass Q-solute and Q-water kernels
// ---------------------------------------------------------------------------
__attribute__((noinline))
static float qw_linear_neq_h_lj_dv(float r2,
                                   float ir2,
                                   uint k_idx,
                                   const device QwQStateLinearNeq *qstates,
                                   const device QpLjLinear *qw_h_lj) {
    if (qstates[k_idx].h_has_lj == 0u) {
        return 0.0f;
    }
    QpLjLinear hl = qw_h_lj[k_idx];
    return linear_lj_dv(r2, ir2, hl.c12, hl.c6, hl.sc);
}

kernel void qp_forces_linear_neq_1pass(const device float4 *atoms_f4 [[buffer(0)]],
                                       const device Atom *atoms [[buffer(1)]],
                                       const device QpQStateLinearNeq *qstates [[buffer(2)]],
                                       const device QpLjLinear *qp_lj [[buffer(3)]],
                                       const device QpPartner *partners [[buffer(4)]],
                                       device float *q_out [[buffer(5)]],
                                       device atomic_uint *f_acc [[buffer(6)]],
                                       device atomic_uint *nonfinite_flag [[buffer(7)]],
                                       constant QUniforms &qu [[buffer(8)]],
                                       const device ushort *q_atom_reduce_idx [[buffer(9)]],
                                       device atomic_uint *q_f_acc [[buffer(10)]],
                                       constant NeqStepSlot &neq [[buffer(11)]],
                                       uint tg_id [[threadgroup_position_in_grid]],
                                       uint ltid [[thread_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort sg_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_hi_q[128u];     // [hi.xyz, q]
    threadgroup float4 sh_lo_lam[128u];   // [lo.xyz, lam]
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
            QpQStateLinearNeq qa = qstates[k0 + ltid];
            Atom ai = atoms[qa.atom];
            sh_ljrow[ltid] = qa.lj_row;
            sh_hi_q[ltid] = float4(float3(ai.hi), qa.q);
            sh_lo_lam[ltid] = float4(float3(ai.lo), neq.lam[qa.state]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int3 acc_hi = int3(0), acc_lo = int3(0);
        for (uint m = qsplit; m < tn; m += 2u) {
            float4 ll = sh_lo_lam[m];
            if (ll.w == 0.0f) {
                continue;
            }
            float4 hq = sh_hi_q[m];
            int3 qh = int3(0), ql = int3(0);
            if (active) {
                float3 dx = (hj - hq.xyz) + (lj - ll.xyz);
                float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                float ir = rsqrt(r2);
                float ir2 = ir * ir;
                QpLjLinear l = qp_lj[sh_ljrow[m] * qu.n_qp_types + ctyp];
                float dv_lj = linear_lj_dv(r2, ir2, l.c12, l.c6, l.sc);
                float qq = hq.w * qj;
                float dv_el = (qq != 0.0f) ? (-(qq * ir) * ir2) : 0.0f;
                float3 f = (r2 > 0.0f) ? (((dv_lj + dv_el) * ll.w) * dx) : float3(NAN);
                if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                    float3 fh = rint(f * L_Q_HI_SCALE);
                    qh = int3(fh);
                    ql = int3(rint((f - fh * L_Q_HI_INV) * L_Q35_SCALE));
                    acc_hi += qh;
                    acc_lo += ql;
                } else {
                    had_nan |= q_spill_pair(f, patom, qstates[k0 + m].atom, f_acc, nonfinite_flag);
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
            if (sh_lo_lam[m].w != 0.0f) {
                uint qidx = uint(q_atom_reduce_idx[qstates[k0 + m].atom]);
                long3 tot = long3(sh_qx[m] + sh_qx[128u + m],
                                  sh_qy[m] + sh_qy[128u + m],
                                  sh_qz[m] + sh_qz[128u + m]);
                q_f_acc_add3(q_f_acc, qidx, -tot);
            }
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
        l_q_write_acc35(q_out, patom, tot, any_nan);
    }
}

kernel void qw_forces_linear_neq_1pass(const device float4 *atoms_f4 [[buffer(0)]],
                                       const device Atom *atoms [[buffer(1)]],
                                       const device QwQStateLinearNeq *qstates [[buffer(2)]],
                                       const device QpLjLinear *qw_h_lj [[buffer(3)]],
                                       const device uint *qw_atoms [[buffer(4)]],
                                       device float *q_out [[buffer(5)]],
                                       device atomic_uint *f_acc [[buffer(6)]],
                                       device atomic_uint *nonfinite_flag [[buffer(7)]],
                                       constant QUniforms &qu [[buffer(8)]],
                                       const device ushort *q_atom_reduce_idx [[buffer(9)]],
                                       device atomic_uint *q_f_acc [[buffer(10)]],
                                       constant NeqStepSlot &neq [[buffer(11)]],
                                       uint tg_id [[threadgroup_position_in_grid]],
                                       uint ltid [[thread_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort sg_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_o_lj[128u];  // [o_c12, o_c6, o_sc, lam]
    threadgroup float2 sh_el[128u];    // [o_qq, h_qq]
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
            QwQStateLinearNeq qa = qstates[k0 + ltid];
            Atom ai = atoms[qa.atom];
            sh_hix[ltid] = ai.hi.x; sh_hiy[ltid] = ai.hi.y; sh_hiz[ltid] = ai.hi.z;
            sh_lox[ltid] = ai.lo.x; sh_loy[ltid] = ai.lo.y; sh_loz[ltid] = ai.lo.z;
            sh_o_lj[ltid] = float4(qa.o_c12, qa.o_c6, qa.o_sc, neq.lam[qa.state]);
            sh_el[ltid] = float2(qa.o_qq, qa.h_qq);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int3 ao_h = int3(0), ao_l = int3(0);
        int3 ah1_h = int3(0), ah1_l = int3(0);
        int3 ah2_h = int3(0), ah2_l = int3(0);
        uchar nan_bits = 0u;

        for (uint m = uint(sg_id); m < tn; m += 4u) {
            float4 olj = sh_o_lj[m];
            if (olj.w == 0.0f) {
                continue;
            }
            float3 hi = float3(sh_hix[m], sh_hiy[m], sh_hiz[m]);
            float3 li = float3(sh_lox[m], sh_loy[m], sh_loz[m]);
            float2 el = sh_el[m];
            int3 qht = int3(0), qlt = int3(0);
            if (active) {
                // Oxygen site
                {
                    float3 dx = (ho - hi) + (lo - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float ir = rsqrt(r2); float ir2 = ir * ir;
                    float dv_lj = linear_lj_dv(r2, ir2, olj.x, olj.y, olj.z);
                    float dv_el = (el.x != 0.0f) ? (-(el.x * ir) * ir2) : 0.0f;
                    float3 f = (r2 > 0.0f) ? (((dv_lj + dv_el) * olj.w) * dx) : float3(NAN);
                    if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                        float3 fh = rint(f * L_Q_HI_SCALE);
                        int3 qh = int3(fh);
                        int3 ql = int3(rint((f - fh * L_Q_HI_INV) * L_Q35_SCALE));
                        ao_h += qh; ao_l += ql;
                        qht = qh; qlt = ql;
                    } else if (q_spill_pair(f, o, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                        nan_bits |= 1u;
                    }
                }
                // H1 site
                {
                    float3 dx = (hh1 - hi) + (lh1 - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float ir = rsqrt(r2); float ir2 = ir * ir;
                    float dv = (el.y != 0.0f) ? (-(el.y * ir) * ir2) : 0.0f;
                    if (any_h_lj) {
                        dv += qw_linear_neq_h_lj_dv(r2, ir2, k0 + m, qstates, qw_h_lj);
                    }
                    float3 f = (r2 > 0.0f) ? ((dv * olj.w) * dx) : float3(NAN);
                    if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                        float3 fh = rint(f * L_Q_HI_SCALE);
                        int3 qh = int3(fh);
                        int3 ql = int3(rint((f - fh * L_Q_HI_INV) * L_Q35_SCALE));
                        ah1_h += qh; ah1_l += ql;
                        qht += qh; qlt += ql;
                    } else if (q_spill_pair(f, o + 1u, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                        nan_bits |= 2u;
                    }
                }
                // H2 site
                {
                    float3 dx = (hh2 - hi) + (lh2 - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float ir = rsqrt(r2); float ir2 = ir * ir;
                    float dv = (el.y != 0.0f) ? (-(el.y * ir) * ir2) : 0.0f;
                    if (any_h_lj) {
                        dv += qw_linear_neq_h_lj_dv(r2, ir2, k0 + m, qstates, qw_h_lj);
                    }
                    float3 f = (r2 > 0.0f) ? ((dv * olj.w) * dx) : float3(NAN);
                    if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                        float3 fh = rint(f * L_Q_HI_SCALE);
                        int3 qh = int3(fh);
                        int3 ql = int3(rint((f - fh * L_Q_HI_INV) * L_Q35_SCALE));
                        ah2_h += qh; ah2_l += ql;
                        qht += qh; qlt += ql;
                    } else if (q_spill_pair(f, o + 2u, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                        nan_bits |= 4u;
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
            if (sh_o_lj[m].w != 0.0f) {
                uint qidx = uint(q_atom_reduce_idx[qstates[k0 + m].atom]);
                q_f_acc_add3(q_f_acc, qidx, -long3(sh_qx[m], sh_qy[m], sh_qz[m]));
            }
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
                l_q_flush_acc35(q_out, o, tot, first_tile, (nmask & 1u) != 0u);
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
                l_q_flush_acc35(q_out, o + 1u, tot, first_tile, (nmask & 2u) != 0u);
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
                l_q_flush_acc35(q_out, o + 2u, tot, first_tile, (nmask & 4u) != 0u);
            }
            if (k0 + 128u < qu.n_qw_q) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}
