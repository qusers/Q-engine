// Brief C3 (Increment 12): NEQ per-step lambda switching kernels on the
// GPU-resident batch path (Gapsys and linear Q-pairs, Q-Q, Q-bonded, and
// state-weighted input restraints). All kernels read the per-step `NeqStepSlot`
// constant buffer indexed by `step_in_batch` (`256`-byte aligned). Existing
// shader files are untouched so equilibrium G/B/L remain byte-identical.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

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
    uint pad2;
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
    float lam_lo[2];
    uint pad[56];
};

// Gapsys NEQ descriptors (lambda-independent static tables).
struct QpQStateGapsysNeq {
    uint atom;
    uint lj_row;
    uint state;
    uint enabled;
    float q;
    float sigma_qi;
    uint pad0;
    uint pad1;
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

struct AuxQqGapsysNeq {
    uint i;
    uint j;
    uint slot_i;
    uint slot_j;
    uint state;
    uint enabled;
    uint pad0;
    uint pad1;
    float c12;
    float c6;
    float rlj_unit;
    float qq;
    float rq_unit;
    float pad2;
    float pad3;
    float pad4;
};

struct AuxQqCountUniforms {
    uint n_qq;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Linear NEQ descriptors (reuse existing `QpLjLinear` / `AuxQqLinear` / `AuxQqExp` layouts).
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

struct AuxQqLinear {
    uint i;
    uint j;
    uint slot_i;
    uint slot_j;
    float c12;
    float c6;
    float sc;
    float qq;
    float lam;
    uint state;
    uint pad1;
    uint pad2;
};

struct AuxQqExp {
    uint i;
    uint j;
    uint slot_i;
    uint slot_j;
    float a;
    float b;
    float b_lib;
    float sc;
    float qq;
    float lam;
    uint has_lib_disp;
    uint state;
};

// Q-bonded structs (identical layout to `c2_terms.metal` so buffers are shared).
struct GpuQBond {
    uint i;
    uint j;
    uint pad0;
    uint pad1;
};

struct GpuQBondState {
    uint active;
    uint slot_i;
    uint slot_j;
    uint pad;
    float dmz_hi;
    float dmz_lo;
    float amz_hi;
    float amz_lo;
    float r0_hi;
    float r0_lo;
    float fk_hi;
    float fk_lo;
};

struct GpuQAngle {
    uint i;
    uint j;
    uint k;
    uint state;
    uint slot_i;
    uint slot_j0;
    uint slot_j1;
    uint slot_k;
    int couple_bond;
    uint bi;
    uint bj;
    uint pad;
    float fk_hi;
    float fk_lo;
    float ang0_hi;
    float ang0_lo;
    float lam_hi;
    float lam_lo;
    float pad2;
    float pad3;
};

struct GpuQUrey {
    uint i;
    uint k;
    uint state;
    int couple_bond;
    uint bi;
    uint bj;
    uint pad0;
    uint pad1;
    float ureyfk_hi;
    float ureyfk_lo;
    float ureyr0_hi;
    float ureyr0_lo;
};

struct GpuMorseState {
    float4 hi;
    float4 lo;
};

struct GpuQTorsion {
    uint i;
    uint j;
    uint k;
    uint l;
    uint state;
    uint slot0;
    int couple_bond;
    uint bi;
    uint bj;
    uint rmult_abs_int;
    int rmult_sign;
    uint pad;
    float fk;
    float rmult;
    float deltor;
    float lam;
    float phase_sin;
    float phase_cos;
    float pad1;
    float pad2;
};

struct GpuQImproper {
    uint i;
    uint j;
    uint k;
    uint l;
    uint state;
    uint slot0;
    int couple_bond;
    uint couple_flag;
    uint bi;
    uint bj;
    float fk;
    float phase_sin;
    float lam;
    float phase_cos;
    float pad1;
    float pad2;
};

struct QBondedUniforms {
    uint nstates;
    uint n_qbonds;
    uint n_qangles;
    uint n_qurey;
    uint n_qtors;
    uint n_qimps;
    uint urey_tid0;
    uint tors_tid0;
    uint imp_tid0;
    uint rest_total_tids;
    uint qgpu_singularity;
    float two_pi;
    float lambdas[16];
    float lambdas_lo[16];
};

// State-weighted (`ipsi > 0`) input restraints for NEQ.
struct AuxPosNeq {
    uint atom;
    uint slot;
    packed_float3 x0_hi;
    float fk_x;
    packed_float3 x0_lo;
    float fk_y;
    float fk_z;
    uint state;
};

struct AuxDistNeq {
    uint i;
    uint j;
    uint slot_i;
    uint slot_j;
    float d1;
    float d2;
    float fk;
    uint state;
};

struct AuxAngleNeq {
    uint i;
    uint j;
    uint k;
    uint slot_i;
    uint slot_j0;
    uint slot_j1;
    uint slot_k;
    float ang_rad;
    float fk;
    uint state;
};

struct AuxRestNeqUniforms {
    uint n_pos;
    uint n_dist;
    uint n_angle;
    uint dist_tid0;
    uint angle_tid0;
    uint total_tids;
    uint pad0;
    uint pad1;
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

static inline float3 disp(Atom a, Atom b) {
    return (float3(b.hi) - float3(a.hi)) + (float3(b.lo) - float3(a.lo));
}

static inline float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline float3 cross3(float3 a, float3 b) {
    return float3(a.y * b.z - a.z * b.y,
                  a.z * b.x - a.x * b.z,
                  a.x * b.y - a.y * b.x);
}

static inline float clamp_keep_nan(float x, float lo, float hi) {
    return isnan(x) ? x : clamp(x, lo, hi);
}

static inline bool finite3(float3 v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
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

static inline bool dihedral_acc_wide(float dv_eff,
                                     float3 rji, float3 rjk, float3 rkl,
                                     float3 rnj, float3 rnk,
                                     float bj2inv, float bk2inv,
                                     float rjk2inv, float rjk_len,
                                     uint ai, uint aj, uint ak, uint al,
                                     device atomic_uint *f_acc) {
    float3 fi = (dv_eff * rjk_len * bj2inv) * rnj;
    float3 fl = -(dv_eff * rjk_len * bk2inv) * rnk;
    float ci = dot3(rji, rjk) * rjk2inv;
    float cl = dot3(rkl, rjk) * rjk2inv;
    float3 s = ci * fi + cl * fl;
    long3 q_fi, q_s, q_fl;
    if (!(f_quant3(fi, q_fi) && f_quant3(s, q_s) && f_quant3(fl, q_fl))) {
        return false;
    }
    f_acc_add3(f_acc, ai, q_fi);
    f_acc_add3(f_acc, aj, q_s - q_fi);
    f_acc_add3(f_acc, ak, -q_s - q_fl);
    f_acc_add3(f_acc, al, q_fl);
    return true;
}

// Cancellation-free Gapsys LJ dV/dr/r with dynamic `r_lj`.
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

// Cancellation-free Gapsys Coulomb dV/dr/r with dynamic `rq`.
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
// 1. Gapsys NEQ Q-solute and Q-water pair kernels (2 states, per-step lambda;
//    48-bit `hi+lo` displacements matching Linear NEQ).
static inline float3 qp_pair_force_gapsys_neq(float3 hj, float3 lj, float qj, float qj_abs,
                                              uint ctyp, float3 hi, float3 li, float qq_q,
                                              float lam, float lj_scale, float qf, float sigma_qi,
                                              const device QpLjGapsysNeq *lj_row) {
    if (lam == 0.0f) {
        return float3(0.0f);
    }
    float3 dx = (hj - hi) + (lj - li);
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    if (!(r2 > 0.0f)) {
        return float3(NAN);
    }
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    QpLjGapsysNeq l = lj_row[ctyp];
    float dv_lj = gapsys_lj_dv_dyn(r2, ir2, ir, l.c12, l.c6, l.rlj_unit * lj_scale);
    float qq = qq_q * qj;
    float rq = (qf > 0.0f) ? (qf * (1.0f + sigma_qi * qj_abs)) : 0.0f;
    float dv_el = gapsys_el_dv_dyn(r2, ir2, ir, qq, rq);
    return ((dv_lj + dv_el) * lam) * dx;
}

kernel void qp_forces_gapsys_neq(const device Atom *atoms [[buffer(0)]],
                                 const device QpQStateGapsysNeq *qstates [[buffer(1)]],
                                 const device QpLjGapsysNeq *qp_lj [[buffer(2)]],
                                 const device QpPartner *partners [[buffer(3)]],
                                 device float *q_out [[buffer(4)]],
                                 constant QUniforms &qu [[buffer(5)]],
                                 constant NeqStepSlot &neq [[buffer(6)]],
                                 uint tg_id [[threadgroup_position_in_grid]],
                                 uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QpQStateGapsysNeq sh_qs[64u];
    threadgroup float3 sh_hi[64u];
    threadgroup float3 sh_lo[64u];

    uint tid = tg_id * 128u + ltid;
    bool active = tid < qu.n_qp_partners;
    uint patom = 0u;
    uint ctyp = 0u;
    float qj_abs = 0.0f;
    float3 hj = float3(0.0f), lj = float3(0.0f);
    float qj = 0.0f;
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
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint k0 = 0u; k0 < qu.n_qp_q; k0 += 64u) {
        uint tile_n = min(64u, qu.n_qp_q - k0);
        if (ltid < tile_n) {
            QpQStateGapsysNeq qa = qstates[k0 + ltid];
            sh_qs[ltid] = qa;
            Atom ai = atoms[qa.atom];
            sh_hi[ltid] = float3(ai.hi);
            sh_lo[ltid] = float3(ai.lo);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint m = 0u; m < tile_n; m++) {
                QpQStateGapsysNeq qa = sh_qs[m];
                float lam = neq.lam[qa.state];
                if (lam == 0.0f) {
                    continue;
                }
                float lj_scale = (qa.enabled != 0u) ? neq.lj_scale[qa.state] : 0.0f;
                float qf = (qa.enabled != 0u) ? neq.q_factor[qa.state] : 0.0f;
                uint base = qa.lj_row * qu.n_qp_types;
                sum3(gh, gl, qp_pair_force_gapsys_neq(hj, lj, qj, qj_abs, ctyp,
                                                      sh_hi[m], sh_lo[m], qa.q, lam, lj_scale,
                                                      qf, qa.sigma_qi, qp_lj + base));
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

kernel void qp_q_forces_gapsys_neq(const device Atom *atoms [[buffer(0)]],
                                   const device QpQStateGapsysNeq *qstates [[buffer(1)]],
                                   const device QpLjGapsysNeq *qp_lj [[buffer(2)]],
                                   const device QpPartner *partners [[buffer(3)]],
                                   device float *qp_part [[buffer(4)]],
                                   constant QUniforms &qu [[buffer(5)]],
                                   constant NeqStepSlot &neq [[buffer(6)]],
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
    QpQStateGapsysNeq qa = qstates[k];
    float lam = neq.lam[qa.state];
    if (lam == 0.0f) {
        if (ltid == 0u) {
            device float *dst = qp_part + 8u * k;
            for (uint c = 0u; c < 8u; c++) {
                dst[c] = 0.0f;
            }
        }
        return;
    }
    float lj_scale = (qa.enabled != 0u) ? neq.lj_scale[qa.state] : 0.0f;
    float qf = (qa.enabled != 0u) ? neq.q_factor[qa.state] : 0.0f;
    Atom ai = atoms[qa.atom];
    float3 hi = float3(ai.hi);
    float3 li = float3(ai.lo);
    const device QpLjGapsysNeq *lj_row = qp_lj + qa.lj_row * qu.n_qp_types;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint j = ltid; j < qu.n_qp_partners; j += 128u) {
        QpPartner pt = partners[j];
        Atom aj = atoms[pt.atom];
        sum3(gh, gl, -qp_pair_force_gapsys_neq(float3(aj.hi), float3(aj.lo), aj.q, pt.qj_abs,
                                               pt.ctyp, hi, li, qa.q, lam, lj_scale, qf,
                                               qa.sigma_qi, lj_row));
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

kernel void qw_forces_gapsys_neq(const device Atom *atoms [[buffer(0)]],
                                 const device QwQStateGapsysNeq *qstates [[buffer(1)]],
                                 const device QpLjGapsysNeq *qw_h_lj [[buffer(2)]],
                                 const device uint *qw_atoms [[buffer(3)]],
                                 device float *q_out [[buffer(4)]],
                                 constant QUniforms &qu [[buffer(5)]],
                                 constant NeqStepSlot &neq [[buffer(6)]],
                                 uint tg_id [[threadgroup_position_in_grid]],
                                 uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QwQStateGapsysNeq sh_qs[32u];
    threadgroup float3 sh_hi[32u];
    threadgroup float3 sh_lo[32u];

    uint tid = tg_id * 128u + ltid;
    uint watom = qw_atoms[tid];
    bool active = watom != 0xffffffffu;
    bool is_o = tg_id < qu.n_qw_o_sg;
    float3 hj = float3(0.0f), lj = float3(0.0f);
    if (active) {
        Atom aj = atoms[watom];
        hj = float3(aj.hi);
        lj = float3(aj.lo);
    }
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 32u) {
        uint tile_n = min(32u, qu.n_qw_q - k0);
        if (ltid < tile_n) {
            QwQStateGapsysNeq qa = qstates[k0 + ltid];
            sh_qs[ltid] = qa;
            Atom ai = atoms[qa.atom];
            sh_hi[ltid] = float3(ai.hi);
            sh_lo[ltid] = float3(ai.lo);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint m = 0u; m < tile_n; m++) {
                QwQStateGapsysNeq qa = sh_qs[m];
                float lam = neq.lam[qa.state];
                if (lam == 0.0f) {
                    continue;
                }
                float3 dx = (hj - sh_hi[m]) + (lj - sh_lo[m]);
                float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                if (!(r2 > 0.0f)) {
                    gh = float3(NAN);
                } else {
                    float ir = rsqrt(r2);
                    float ir2 = ir * ir;
                    float lj_scale = (qa.enabled != 0u) ? neq.lj_scale[qa.state] : 0.0f;
                    float qf = (qa.enabled != 0u) ? neq.q_factor[qa.state] : 0.0f;
                    if (is_o) {
                        float dv_lj = gapsys_lj_dv_dyn(r2, ir2, ir, qa.o_c12, qa.o_c6,
                                                       qa.o_rlj_unit * lj_scale);
                        float dv_el = gapsys_el_dv_dyn(r2, ir2, ir, qa.o_qq,
                                                       qa.o_rq_unit * qf);
                        sum3(gh, gl, ((dv_lj + dv_el) * lam) * dx);
                    } else {
                        float dv_el = gapsys_el_dv_dyn(r2, ir2, ir, qa.h_qq,
                                                       qa.h_rq_unit * qf);
                        float dv_lj = 0.0f;
                        if (qa.h_has_lj != 0u) {
                            QpLjGapsysNeq hl = qw_h_lj[k0 + m];
                            dv_lj = gapsys_lj_dv_dyn(r2, ir2, ir, hl.c12, hl.c6,
                                                     hl.rlj_unit * lj_scale);
                        }
                        sum3(gh, gl, ((dv_lj + dv_el) * lam) * dx);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        device float *r = q_out + 8u * watom;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
    }
}

kernel void qw_q_forces_gapsys_neq(const device Atom *atoms [[buffer(0)]],
                                   const device QwQStateGapsysNeq *qstates [[buffer(1)]],
                                   const device QpLjGapsysNeq *qw_h_lj [[buffer(2)]],
                                   const device uint *qw_atoms [[buffer(3)]],
                                   device float *qw_part [[buffer(4)]],
                                   constant QUniforms &qu [[buffer(5)]],
                                   constant NeqStepSlot &neq [[buffer(6)]],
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
    QwQStateGapsysNeq qa = qstates[k];
    float lam = neq.lam[qa.state];
    if (lam == 0.0f) {
        if (ltid == 0u) {
            device float *dst = qw_part + 8u * k;
            for (uint c = 0u; c < 8u; c++) {
                dst[c] = 0.0f;
            }
        }
        return;
    }
    float lj_scale = (qa.enabled != 0u) ? neq.lj_scale[qa.state] : 0.0f;
    float qf = (qa.enabled != 0u) ? neq.q_factor[qa.state] : 0.0f;
    Atom ai = atoms[qa.atom];
    float3 hi = float3(ai.hi);
    float3 li = float3(ai.lo);
    float o_rlj = qa.o_rlj_unit * lj_scale;
    float o_rq = qa.o_rq_unit * qf;
    float h_rq = qa.h_rq_unit * qf;
    QpLjGapsysNeq hl = (qa.h_has_lj != 0u) ? qw_h_lj[k] : QpLjGapsysNeq{0.0f, 0.0f, 0.0f, 0.0f};
    float h_rlj = hl.rlj_unit * lj_scale;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint i = ltid; i < qu.n_qw_waters; i += 256u) {
        uint o = qw_atoms[i];
        Atom ao = atoms[o];
        float3 dxo = (float3(ao.hi) - hi) + (float3(ao.lo) - li);
        float r2o = dxo.x * dxo.x + dxo.y * dxo.y + dxo.z * dxo.z;
        if (!(r2o > 0.0f)) {
            gh = float3(NAN);
        } else {
            float ir = rsqrt(r2o);
            float ir2 = ir * ir;
            float dv_lj = gapsys_lj_dv_dyn(r2o, ir2, ir, qa.o_c12, qa.o_c6, o_rlj);
            float dv_el = gapsys_el_dv_dyn(r2o, ir2, ir, qa.o_qq, o_rq);
            sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxo);
        }
        for (uint s = 1u; s <= 2u; s++) {
            Atom ah = atoms[o + s];
            float3 dxh = (float3(ah.hi) - hi) + (float3(ah.lo) - li);
            float r2h = dxh.x * dxh.x + dxh.y * dxh.y + dxh.z * dxh.z;
            if (!(r2h > 0.0f)) {
                gh = float3(NAN);
            } else {
                float ir = rsqrt(r2h);
                float ir2 = ir * ir;
                float dv_el = gapsys_el_dv_dyn(r2h, ir2, ir, qa.h_qq, h_rq);
                float dv_lj = (qa.h_has_lj != 0u)
                    ? gapsys_lj_dv_dyn(r2h, ir2, ir, hl.c12, hl.c6, h_rlj)
                    : 0.0f;
                sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxh);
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

kernel void aux_qq_gapsys_neq(const device Atom *atoms [[buffer(0)]],
                              const device AuxQqGapsysNeq *qqs [[buffer(1)]],
                              device atomic_uint *f_acc [[buffer(2)]],
                              device atomic_uint *nonfinite_flag [[buffer(3)]],
                              constant AuxQqCountUniforms &au [[buffer(4)]],
                              constant NeqStepSlot &neq [[buffer(5)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= au.n_qq) {
        return;
    }
    AuxQqGapsysNeq t = qqs[tid];
    float lam = neq.lam[t.state];
    if (lam == 0.0f) {
        return;
    }
    float3 dx = disp(atoms[t.i], atoms[t.j]);
    float r2 = dot3(dx, dx);
    if (!(r2 > 0.0f)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return;
    }
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    float lj_scale = (t.enabled != 0u) ? neq.lj_scale[t.state] : 0.0f;
    float qf = (t.enabled != 0u) ? neq.q_factor[t.state] : 0.0f;
    float dv_lj = gapsys_lj_dv_dyn(r2, ir2, ir, t.c12, t.c6, t.rlj_unit * lj_scale);
    float dv_el = gapsys_el_dv_dyn(r2, ir2, ir, t.qq, t.rq_unit * qf);
    float3 f = ((dv_lj + dv_el) * lam) * dx;
    long3 q_f;
    if (!f_quant3(f, q_f)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return;
    }
    f_acc_add3(f_acc, t.i, -q_f);
    f_acc_add3(f_acc, t.j, q_f);
}

// ---------------------------------------------------------------------------
// 2. Linear NEQ Q-solute, Q-water, and Q-Q kernels (2 states, per-step lambda).
static inline float3 qp_linear_force_neq(float3 hj, float3 lj, float qj, uint ctyp,
                                         float3 hi, float3 li, float qq_q, float lam,
                                         const device QpLjLinear *lj_row) {
    if (lam == 0.0f) {
        return float3(0.0f);
    }
    float3 dx = (hj - hi) + (lj - li);
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    if (!(r2 > 0.0f)) {
        return float3(NAN);
    }
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    QpLjLinear l = lj_row[ctyp];
    float dv_lj = linear_lj_dv(r2, ir2, l.c12, l.c6, l.sc);
    float qq = qq_q * qj;
    float dv_el = (qq != 0.0f) ? (-(qq * ir) * ir2) : 0.0f;
    return ((dv_lj + dv_el) * lam) * dx;
}

kernel void qp_forces_linear_neq(const device Atom *atoms [[buffer(0)]],
                                 const device QpQStateLinearNeq *qstates [[buffer(1)]],
                                 const device QpLjLinear *qp_lj [[buffer(2)]],
                                 const device QpPartner *partners [[buffer(3)]],
                                 device float *q_out [[buffer(4)]],
                                 constant QUniforms &qu [[buffer(5)]],
                                 constant NeqStepSlot &neq [[buffer(6)]],
                                 uint tg_id [[threadgroup_position_in_grid]],
                                 uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QpQStateLinearNeq sh_qs[64u];
    threadgroup float3 sh_hi[64u];
    threadgroup float3 sh_lo[64u];

    uint tid = tg_id * 128u + ltid;
    bool active = tid < qu.n_qp_partners;
    uint patom = 0u;
    uint ctyp = 0u;
    float3 hj = float3(0.0f), lj = float3(0.0f);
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
            QpQStateLinearNeq qa = qstates[k0 + ltid];
            sh_qs[ltid] = qa;
            Atom ai = atoms[qa.atom];
            sh_hi[ltid] = float3(ai.hi);
            sh_lo[ltid] = float3(ai.lo);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint m = 0u; m < tile_n; m++) {
                QpQStateLinearNeq qa = sh_qs[m];
                float lam = neq.lam[qa.state];
                if (lam == 0.0f) {
                    continue;
                }
                uint base = qa.lj_row * qu.n_qp_types;
                sum3(gh, gl, qp_linear_force_neq(hj, lj, qj, ctyp,
                                                 sh_hi[m], sh_lo[m], qa.q, lam,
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

kernel void qp_q_forces_linear_neq(const device Atom *atoms [[buffer(0)]],
                                   const device QpQStateLinearNeq *qstates [[buffer(1)]],
                                   const device QpLjLinear *qp_lj [[buffer(2)]],
                                   const device QpPartner *partners [[buffer(3)]],
                                   device float *qp_part [[buffer(4)]],
                                   constant QUniforms &qu [[buffer(5)]],
                                   constant NeqStepSlot &neq [[buffer(6)]],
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
    QpQStateLinearNeq qa = qstates[k];
    float lam = neq.lam[qa.state];
    if (lam == 0.0f) {
        if (ltid == 0u) {
            device float *dst = qp_part + 8u * k;
            for (uint c = 0u; c < 8u; c++) {
                dst[c] = 0.0f;
            }
        }
        return;
    }
    Atom ai = atoms[qa.atom];
    float3 hi = float3(ai.hi);
    float3 li = float3(ai.lo);
    const device QpLjLinear *lj_row = qp_lj + qa.lj_row * qu.n_qp_types;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint j = ltid; j < qu.n_qp_partners; j += 128u) {
        QpPartner pt = partners[j];
        Atom aj = atoms[pt.atom];
        sum3(gh, gl, -qp_linear_force_neq(float3(aj.hi), float3(aj.lo), aj.q, pt.ctyp,
                                          hi, li, qa.q, lam, lj_row));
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

kernel void qw_forces_linear_neq(const device Atom *atoms [[buffer(0)]],
                                 const device QwQStateLinearNeq *qstates [[buffer(1)]],
                                 const device QpLjLinear *qw_h_lj [[buffer(2)]],
                                 const device uint *qw_atoms [[buffer(3)]],
                                 device float *q_out [[buffer(4)]],
                                 constant QUniforms &qu [[buffer(5)]],
                                 constant NeqStepSlot &neq [[buffer(6)]],
                                 uint tg_id [[threadgroup_position_in_grid]],
                                 uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QwQStateLinearNeq sh_qs[32u];
    threadgroup float3 sh_hi[32u];
    threadgroup float3 sh_lo[32u];

    uint tid = tg_id * 128u + ltid;
    uint watom = qw_atoms[tid];
    bool active = watom != 0xffffffffu;
    bool is_o = tg_id < qu.n_qw_o_sg;
    float3 hj = float3(0.0f), lj = float3(0.0f);
    if (active) {
        Atom aj = atoms[watom];
        hj = float3(aj.hi);
        lj = float3(aj.lo);
    }
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 32u) {
        uint tile_n = min(32u, qu.n_qw_q - k0);
        if (ltid < tile_n) {
            QwQStateLinearNeq qa = qstates[k0 + ltid];
            sh_qs[ltid] = qa;
            Atom ai = atoms[qa.atom];
            sh_hi[ltid] = float3(ai.hi);
            sh_lo[ltid] = float3(ai.lo);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint m = 0u; m < tile_n; m++) {
                QwQStateLinearNeq qa = sh_qs[m];
                float lam = neq.lam[qa.state];
                if (lam == 0.0f) {
                    continue;
                }
                float3 dx = (hj - sh_hi[m]) + (lj - sh_lo[m]);
                float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                if (!(r2 > 0.0f)) {
                    gh = float3(NAN);
                } else {
                    float ir = rsqrt(r2);
                    float ir2 = ir * ir;
                    if (is_o) {
                        float dv_lj = linear_lj_dv(r2, ir2, qa.o_c12, qa.o_c6, qa.o_sc);
                        float dv_el = (qa.o_qq != 0.0f) ? (-(qa.o_qq * ir) * ir2) : 0.0f;
                        sum3(gh, gl, ((dv_lj + dv_el) * lam) * dx);
                    } else {
                        float dv_el = (qa.h_qq != 0.0f) ? (-(qa.h_qq * ir) * ir2) : 0.0f;
                        float dv_lj = 0.0f;
                        if (qa.h_has_lj != 0u) {
                            QpLjLinear hl = qw_h_lj[k0 + m];
                            dv_lj = linear_lj_dv(r2, ir2, hl.c12, hl.c6, hl.sc);
                        }
                        sum3(gh, gl, ((dv_lj + dv_el) * lam) * dx);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        device float *r = q_out + 8u * watom;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
    }
}

kernel void qw_q_forces_linear_neq(const device Atom *atoms [[buffer(0)]],
                                   const device QwQStateLinearNeq *qstates [[buffer(1)]],
                                   const device QpLjLinear *qw_h_lj [[buffer(2)]],
                                   const device uint *qw_atoms [[buffer(3)]],
                                   device float *qw_part [[buffer(4)]],
                                   constant QUniforms &qu [[buffer(5)]],
                                   constant NeqStepSlot &neq [[buffer(6)]],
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
    QwQStateLinearNeq qa = qstates[k];
    float lam = neq.lam[qa.state];
    if (lam == 0.0f) {
        if (ltid == 0u) {
            device float *dst = qw_part + 8u * k;
            for (uint c = 0u; c < 8u; c++) {
                dst[c] = 0.0f;
            }
        }
        return;
    }
    Atom ai = atoms[qa.atom];
    float3 hi = float3(ai.hi);
    float3 li = float3(ai.lo);
    QpLjLinear hl = (qa.h_has_lj != 0u) ? qw_h_lj[k] : QpLjLinear{0.0f, 0.0f, 0.0f, 0.0f};
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint i = ltid; i < qu.n_qw_waters; i += 256u) {
        uint o = qw_atoms[i];
        Atom ao = atoms[o];
        float3 dxo = (float3(ao.hi) - hi) + (float3(ao.lo) - li);
        float r2o = dxo.x * dxo.x + dxo.y * dxo.y + dxo.z * dxo.z;
        if (!(r2o > 0.0f)) {
            gh = float3(NAN);
        } else {
            float ir = rsqrt(r2o);
            float ir2 = ir * ir;
            float dv_lj = linear_lj_dv(r2o, ir2, qa.o_c12, qa.o_c6, qa.o_sc);
            float dv_el = (qa.o_qq != 0.0f) ? (-(qa.o_qq * ir) * ir2) : 0.0f;
            sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxo);
        }
        for (uint s = 1u; s <= 2u; s++) {
            Atom ah = atoms[o + s];
            float3 dxh = (float3(ah.hi) - hi) + (float3(ah.lo) - li);
            float r2h = dxh.x * dxh.x + dxh.y * dxh.y + dxh.z * dxh.z;
            if (!(r2h > 0.0f)) {
                gh = float3(NAN);
            } else {
                float ir = rsqrt(r2h);
                float ir2 = ir * ir;
                float dv_el = (qa.h_qq != 0.0f) ? (-(qa.h_qq * ir) * ir2) : 0.0f;
                float dv_lj = (qa.h_has_lj != 0u)
                    ? linear_lj_dv(r2h, ir2, hl.c12, hl.c6, hl.sc)
                    : 0.0f;
                sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxh);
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

kernel void aux_qq_linear_neq(const device Atom *atoms [[buffer(0)]],
                              const device AuxQqLinear *qqs [[buffer(1)]],
                              device atomic_uint *f_acc [[buffer(2)]],
                              device atomic_uint *nonfinite_flag [[buffer(3)]],
                              constant AuxQqCountUniforms &au [[buffer(4)]],
                              constant NeqStepSlot &neq [[buffer(5)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= au.n_qq) {
        return;
    }
    AuxQqLinear t = qqs[tid];
    float lam = neq.lam[t.state];
    if (lam == 0.0f) {
        return;
    }
    float3 dx = disp(atoms[t.i], atoms[t.j]);
    float r2 = dot3(dx, dx);
    if (!(r2 > 0.0f)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return;
    }
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    float dv_lj = linear_lj_dv(r2, ir2, t.c12, t.c6, t.sc);
    float dv_el = (t.qq != 0.0f) ? (-(t.qq * ir) * ir2) : 0.0f;
    float3 f = ((dv_lj + dv_el) * lam) * dx;
    long3 q_f;
    if (!f_quant3(f, q_f)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return;
    }
    f_acc_add3(f_acc, t.i, -q_f);
    f_acc_add3(f_acc, t.j, q_f);
}

kernel void aux_qq_exp_neq(const device Atom *atoms [[buffer(0)]],
                           const device AuxQqExp *qqs [[buffer(1)]],
                           device atomic_uint *f_acc [[buffer(2)]],
                           device atomic_uint *nonfinite_flag [[buffer(3)]],
                           constant AuxQqCountUniforms &au [[buffer(4)]],
                           constant NeqStepSlot &neq [[buffer(5)]],
                           uint tid [[thread_position_in_grid]]) {
    if (tid >= au.n_qq) {
        return;
    }
    AuxQqExp t = qqs[tid];
    float lam = neq.lam[t.state];
    if (lam == 0.0f) {
        return;
    }
    float3 dx = disp(atoms[t.i], atoms[t.j]);
    float r2 = dot3(dx, dx);
    if (!(r2 > 0.0f)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return;
    }
    float dist = sqrt(r2);
    float ir = 1.0f / dist;
    float ir2 = 1.0f / r2;
    float vel = t.qq * ir;
    float va = t.a * exp(-t.b * dist);
    float dv_lj = -t.b * va * ir;
    if (t.has_lib_disp != 0u) {
        float r6_hc = r2 * r2 * r2;
        float r6 = 1.0f / (r6_hc + t.sc);
        float vb = t.b_lib * r6;
        dv_lj += 6.0f * vb * ir2;
    }
    float dv = (-vel * ir2 + dv_lj) * lam;
    float3 f = dv * dx;
    long3 q_f;
    if (!f_quant3(f, q_f)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return;
    }
    f_acc_add3(f_acc, t.i, -q_f);
    f_acc_add3(f_acc, t.j, q_f);
}

// ---------------------------------------------------------------------------
// 3. Q-atom bonded NEQ kernels (reusing C2 buffers, reading `neq.lam[s]`,
//    accumulating directly into the shared 64-bit fixed-point `f_acc` buffer).
static inline void dihedral_geom(Atom ai, Atom aj, Atom ak, Atom al,
                                 thread float3 &rji, thread float3 &rjk, thread float3 &rkl,
                                 thread float3 &rnj, thread float3 &rnk,
                                 thread float &bj2inv, thread float &bk2inv,
                                 thread float &rjk2inv, thread float &rjk_len,
                                 thread float &scp, thread float &sin_phi) {
    rji = disp(aj, ai);
    rjk = disp(aj, ak);
    rkl = disp(ak, al);
    rnj = cross3(rji, rjk);
    rnk = cross3(rkl, rjk);
    bj2inv = 1.0f / dot3(rnj, rnj);
    bk2inv = 1.0f / dot3(rnk, rnk);
    float bjinv = sqrt(bj2inv);
    float bkinv = sqrt(bk2inv);
    float rjk2 = dot3(rjk, rjk);
    rjk2inv = 1.0f / rjk2;
    rjk_len = sqrt(rjk2);
    float rjkinv = 1.0f / rjk_len;
    float bb = bjinv * bkinv;
    scp = dot3(rnj, rnk) * bb;
    float sign_v = dot3(rjk, cross3(rnj, rnk));
    sin_phi = sign_v * bb * rjkinv;
}

struct WbDs {
    float hi;
    float lo;
};

static inline WbDs wb_two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return WbDs{s, e};
}

static inline WbDs wb_ds_add(WbDs a, WbDs b) {
    WbDs s = wb_two_sum(a.hi, b.hi);
    WbDs t = wb_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = wb_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return wb_two_sum(s.hi, s.lo);
}

static inline WbDs wb_ds_sub(WbDs a, WbDs b) {
    return wb_ds_add(a, WbDs{-b.hi, -b.lo});
}

static inline WbDs wb_ds_neg(WbDs a) {
    return WbDs{-a.hi, -a.lo};
}

static inline WbDs wb_two_prod(float a, float b) {
    float p = a * b;
    float err = fma(a, b, -p);
    return WbDs{p, err};
}

static inline WbDs wb_ds_mul(WbDs a, WbDs b) {
    WbDs p = wb_two_prod(a.hi, b.hi);
    p.lo = fma(a.hi, b.lo, p.lo);
    p.lo = fma(a.lo, b.hi, p.lo);
    return wb_two_sum(p.hi, p.lo);
}

static inline WbDs wb_ds_mul_f(WbDs a, float b) {
    WbDs p = wb_two_prod(a.hi, b);
    p.lo = fma(a.lo, b, p.lo);
    return wb_two_sum(p.hi, p.lo);
}

static inline WbDs wb_ds_sqr(WbDs a) {
    WbDs p = wb_two_prod(a.hi, a.hi);
    p.lo = fma(2.0f * a.hi, a.lo, p.lo);
    return wb_two_sum(p.hi, p.lo);
}

static inline bool wb_ds_lt(WbDs a, WbDs b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}

static inline bool wb_ds_gt(WbDs a, WbDs b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

static inline WbDs wb_ds_clamp_keep_nan(WbDs v, WbDs lo, WbDs hi) {
    if (wb_ds_gt(v, hi)) {
        return hi;
    } else if (wb_ds_lt(v, lo)) {
        return lo;
    }
    return v;
}

static inline WbDs wb_ds_inv(WbDs a) {
    float q1 = 1.0f / a.hi;
    WbDs r = wb_ds_sub(WbDs{1.0f, 0.0f}, wb_ds_mul_f(a, q1));
    float r1 = r.hi + r.lo;
    float q2 = (q1 * r1) * (1.0f + r1);
    return wb_two_sum(q1, q2);
}

static inline WbDs wb_ds_rsqrt(WbDs a) {
    if (!(a.hi > 0.0f)) {
        return WbDs{NAN, NAN};
    }
    float y0 = rsqrt(a.hi);
    float y1 = y0 * fma(-0.5f * a.hi, y0 * y0, 1.5f);
    WbDs r2_y1sq = wb_ds_mul(a, wb_two_prod(y1, y1));
    float err = (1.0f - r2_y1sq.hi) - r2_y1sq.lo;
    return wb_two_sum(y1, (0.5f * y1) * err);
}

static inline WbDs wb_ds_sqrt(WbDs a) {
    if (a.hi == 0.0f && a.lo == 0.0f) {
        return WbDs{0.0f, 0.0f};
    }
    if (!(a.hi > 0.0f)) {
        return WbDs{NAN, NAN};
    }
    WbDs ir = wb_ds_rsqrt(a);
    return wb_ds_mul(a, ir);
}

constant float4 WB_DS_SINCOS_TBL[17] = {
    {1.000000000e+00f,  0.000000000e+00f,  0.000000000e+00f,  0.000000000e+00f}, // 0
    {9.807852507e-01f,  2.973947311e-08f,  1.950903237e-01f, -1.670471539e-09f}, // 1
    {9.238795042e-01f,  2.830748969e-08f,  3.826834261e-01f,  6.223350724e-09f}, // 2
    {8.314695954e-01f,  1.687026341e-08f,  5.555702448e-01f, -1.176952136e-08f}, // 3
    {7.071067691e-01f,  1.210161749e-08f,  7.071067691e-01f,  1.210161749e-08f}, // 4
    {5.555702448e-01f, -1.176952136e-08f,  8.314695954e-01f,  1.687026341e-08f}, // 5
    {3.826834261e-01f,  6.223350724e-09f,  9.238795042e-01f,  2.830748969e-08f}, // 6
    {1.950903237e-01f, -1.670471428e-09f,  9.807852507e-01f,  2.973947311e-08f}, // 7
    {0.000000000e+00f,  0.000000000e+00f,  1.000000000e+00f,  0.000000000e+00f}, // 8
    {-1.950903237e-01f,  1.670471539e-09f,  9.807852507e-01f,  2.973947311e-08f}, // 9
    {-3.826834261e-01f, -6.223350724e-09f,  9.238795042e-01f,  2.830748969e-08f}, // 10
    {-5.555702448e-01f,  1.176952136e-08f,  8.314695954e-01f,  1.687026341e-08f}, // 11
    {-7.071067691e-01f, -1.210161749e-08f,  7.071067691e-01f,  1.210161749e-08f}, // 12
    {-8.314695954e-01f, -1.687026341e-08f,  5.555702448e-01f, -1.176952136e-08f}, // 13
    {-9.238795042e-01f, -2.830748969e-08f,  3.826834261e-01f,  6.223351168e-09f}, // 14
    {-9.807852507e-01f, -2.973947311e-08f,  1.950903237e-01f, -1.670471095e-09f}, // 15
    {-1.000000000e+00f,  0.000000000e+00f,  0.000000000e+00f,  0.000000000e+00f}, // 16
};

static inline void wb_ds_sincos_f(float y, thread WbDs &cy, thread WbDs &sy) {
    int k = int(rint(y * 5.092958178940651f));
    if (k < 0) k = 0;
    if (k > 16) k = 16;
    WbDs pi16 = WbDs{1.963495463e-01f, -5.463923536e-09f};
    WbDs r = wb_ds_sub(WbDs{y, 0.0f}, wb_ds_mul_f(pi16, float(k)));
    WbDs r2 = wb_ds_sqr(r);
    WbDs r4 = wb_ds_sqr(r2);
    WbDs c4 = wb_ds_mul(r4, WbDs{4.166666791e-02f, -1.241763470e-09f});
    float c6 = (r4.hi * r2.hi) * (-1.0f / 720.0f);
    WbDs cr = wb_ds_add(wb_ds_sub(WbDs{1.0f, 0.0f}, wb_ds_mul_f(r2, 0.5f)),
                        wb_ds_add(c4, WbDs{c6, 0.0f}));
    WbDs r3 = wb_ds_mul(r, r2);
    WbDs s3 = wb_ds_mul(r3, WbDs{1.666666716e-01f, -4.967053879e-09f});
    float s5 = (r3.hi * r2.hi) * fma(r2.hi, -1.0f / 5040.0f, 1.0f / 120.0f);
    WbDs sr = wb_ds_add(wb_ds_sub(r, s3), WbDs{s5, 0.0f});
    float4 t = WB_DS_SINCOS_TBL[k];
    WbDs ck = WbDs{t.x, t.y};
    WbDs sk = WbDs{t.z, t.w};
    cy = wb_ds_sub(wb_ds_mul(ck, cr), wb_ds_mul(sk, sr));
    sy = wb_ds_add(wb_ds_mul(sk, cr), wb_ds_mul(ck, sr));
}

static inline WbDs wb_ds_acos_with_s(WbDs c, WbDs s) {
    if (isnan(c.hi) || isnan(s.hi)) {
        return WbDs{NAN, NAN};
    }
    if (fabs(c.hi) <= 0.875f) {
        float y0 = acos(c.hi);
        WbDs cy0, sy0;
        wb_ds_sincos_f(y0, cy0, sy0);
        WbDs diff = wb_ds_sub(cy0, c);
        float t = (diff.hi + diff.lo) / sy0.hi;
        float dy = t * fma(-0.5f * (cy0.hi / sy0.hi), t, 1.0f);
        return wb_two_sum(y0, dy);
    } else {
        float y0 = asin(s.hi);
        WbDs cy0, sy0;
        wb_ds_sincos_f(y0, cy0, sy0);
        WbDs diff = wb_ds_sub(s, sy0);
        float t = (diff.hi + diff.lo) / cy0.hi;
        float dy = t * fma(0.5f * (sy0.hi / cy0.hi), t, 1.0f);
        WbDs y = wb_two_sum(y0, dy);
        if (c.hi > 0.0f) {
            return y;
        }
        return wb_ds_sub(WbDs{3.141592741e+00f, -8.742277657e-08f}, y);
    }
}

static inline bool f_quant1_ds(WbDs v, thread long &q) {
    if (!(isfinite(v.hi) && isfinite(v.lo)
          && fabs(v.hi) <= F_ACC_MAX && fabs(v.lo) <= F_ACC_MAX)) {
        return false;
    }
    float hi_s = v.hi * F_ACC_SCALE;
    float hi_r = rint(hi_s);
    float frac = hi_s - hi_r;
    q = long(hi_r) + long(rint(fma(v.lo, F_ACC_SCALE, frac)));
    return true;
}

static inline bool f_quant3_ds(WbDs vx, WbDs vy, WbDs vz, thread long3 &q) {
    long qx, qy, qz;
    if (!(f_quant1_ds(vx, qx) && f_quant1_ds(vy, qy) && f_quant1_ds(vz, qz))) {
        return false;
    }
    q = long3(qx, qy, qz);
    return true;
}

static inline void wb_ds_exp_and_1mexp(WbDs x, thread WbDs &fexp, thread WbDs &one_minus_fexp) {
    WbDs u = wb_ds_neg(x);
    if (!(isfinite(u.hi) && isfinite(u.lo))) {
        fexp = WbDs{NAN, NAN};
        one_minus_fexp = WbDs{NAN, NAN};
        return;
    }
    if (u.hi > 88.0f) {
        fexp = WbDs{NAN, NAN};
        one_minus_fexp = WbDs{NAN, NAN};
        return;
    }
    if (u.hi < -86.6f) {
        fexp = WbDs{0.0f, 0.0f};
        one_minus_fexp = WbDs{1.0f, 0.0f};
        return;
    }
    int k = int(rint(u.hi * 1.4426950408889634f));
    WbDs ln2 = WbDs{6.931471825e-01f, -1.904654212e-09f};
    WbDs t = wb_ds_sub(u, wb_ds_mul_f(ln2, float(k)));
    float th = t.hi;
    float tail = fma(th, 2.505210794e-08f, 2.755731998e-07f);
    tail = fma(th, tail, 2.755731884e-06f);
    tail = fma(th, tail, 2.480158764e-05f);
    tail = fma(th, tail, 1.984127011e-04f);
    tail = fma(th, tail, 1.388888923e-03f);
    WbDs p = WbDs{tail, 0.0f};
    p = wb_ds_add(WbDs{8.333333768e-03f, -4.346172033e-10f}, wb_ds_mul(t, p));
    p = wb_ds_add(WbDs{4.166666791e-02f, -1.241763470e-09f}, wb_ds_mul(t, p));
    p = wb_ds_add(WbDs{1.666666716e-01f, -4.967053879e-09f}, wb_ds_mul(t, p));
    p = wb_ds_add(WbDs{5.000000000e-01f, 0.000000000e+00f}, wb_ds_mul(t, p));
    WbDs em1 = wb_ds_mul(t, wb_ds_add(WbDs{1.0f, 0.0f}, wb_ds_mul(t, p)));
    WbDs ex = wb_ds_add(WbDs{1.0f, 0.0f}, em1);
    if (k == 0) {
        fexp = ex;
        one_minus_fexp = wb_ds_neg(em1);
    } else {
        fexp = WbDs{ldexp(ex.hi, k), ldexp(ex.lo, k)};
        one_minus_fexp = wb_ds_sub(WbDs{1.0f, 0.0f}, fexp);
    }
}

kernel void q_bonded_bonds_neq(const device Atom *atoms [[buffer(0)]],
                               const device GpuQBond *bonds [[buffer(1)]],
                               const device GpuQBondState *bond_states [[buffer(2)]],
                               device GpuMorseState *morse_persist [[buffer(3)]],
                               device GpuMorseState *morse_by_state [[buffer(4)]],
                               device atomic_uint *f_acc [[buffer(5)]],
                               device atomic_uint *nonfinite_flag [[buffer(6)]],
                               constant QBondedUniforms &qbu [[buffer(7)]],
                               constant NeqStepSlot &neq [[buffer(8)]],
                               uint ib [[thread_position_in_grid]]) {
    if (ib >= qbu.n_qbonds) {
        return;
    }
    GpuQBond b = bonds[ib];
    Atom ai = atoms[b.i];
    Atom aj = atoms[b.j];
    WbDs rx = wb_ds_sub(WbDs{aj.hi[0], aj.lo[0]}, WbDs{ai.hi[0], ai.lo[0]});
    WbDs ry = wb_ds_sub(WbDs{aj.hi[1], aj.lo[1]}, WbDs{ai.hi[1], ai.lo[1]});
    WbDs rz = wb_ds_sub(WbDs{aj.hi[2], aj.lo[2]}, WbDs{ai.hi[2], ai.lo[2]});
    WbDs r2 = wb_ds_add(wb_ds_add(wb_ds_sqr(rx), wb_ds_sqr(ry)), wb_ds_sqr(rz));
    WbDs ir = wb_ds_rsqrt(r2);
    WbDs len = wb_ds_mul(r2, ir);
    GpuMorseState ms = {float4(0.0f), float4(0.0f)};
    for (uint s = 0u; s < qbu.nstates; s++) {
        GpuQBondState st = bond_states[ib * qbu.nstates + s];
        if (st.active != 0u) {
            if (!(len.hi > 0.0f)) {
                atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
                ms = {float4(NAN), float4(NAN)};
                morse_by_state[s * qbu.n_qbonds + ib] = ms;
                continue;
            }
            WbDs db = wb_ds_sub(len, WbDs{st.r0_hi, st.r0_lo});
            WbDs lam = WbDs{neq.lam[s], neq.lam_lo[s]};
            WbDs dmz = WbDs{st.dmz_hi, st.dmz_lo};
            WbDs amz = WbDs{st.amz_hi, st.amz_lo};
            WbDs fk = WbDs{st.fk_hi, st.fk_lo};
            WbDs x = wb_ds_mul(amz, db);
            WbDs fexp, one_minus_fexp;
            wb_ds_exp_and_1mexp(x, fexp, one_minus_fexp);
            WbDs fexp_diff = wb_ds_mul(fexp, one_minus_fexp);
            WbDs morse_dv = wb_ds_mul(wb_ds_mul(wb_ds_mul_f(dmz, 2.0f), amz), fexp_diff);
            WbDs harm_dv = wb_ds_mul(fk, db);
            WbDs dv = wb_ds_mul(wb_ds_mul(wb_ds_add(morse_dv, harm_dv), lam), ir);
            WbDs fjx = wb_ds_mul(rx, dv);
            WbDs fjy = wb_ds_mul(ry, dv);
            WbDs fjz = wb_ds_mul(rz, dv);
            if (db.hi > 0.0f || (db.hi == 0.0f && db.lo > 0.0f)) {
                WbDs e_m = wb_ds_mul(fexp, wb_ds_sub(WbDs{2.0f, 0.0f}, fexp));
                WbDs f = wb_ds_mul(wb_ds_mul(wb_ds_mul(wb_ds_mul_f(amz, 2.0f), fexp_diff), lam), ir);
                WbDs fx = wb_ds_mul(f, rx);
                WbDs fy = wb_ds_mul(f, ry);
                WbDs fz = wb_ds_mul(f, rz);
                ms.hi = float4(e_m.hi, fx.hi, fy.hi, fz.hi);
                ms.lo = float4(e_m.lo, fx.lo, fy.lo, fz.lo);
            } else {
                ms = {float4(1.0f, 0.0f, 0.0f, 0.0f), float4(0.0f)};
            }
            long3 q_fj;
            if (!(f_quant3_ds(fjx, fjy, fjz, q_fj)
                  && isfinite(ms.hi.x) && isfinite(ms.lo.x)
                  && finite3(ms.hi.yzw) && finite3(ms.lo.yzw))) {
                atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
            } else {
                f_acc_add3(f_acc, b.i, -q_fj);
                f_acc_add3(f_acc, b.j, q_fj);
            }
        } else {
            // Dissociated bond: neither factor nor gradient carries over.
            ms = {float4(0.0f), float4(0.0f)};
        }
        morse_by_state[s * qbu.n_qbonds + ib] = ms;
    }
    morse_persist[ib] = ms;
}

kernel void q_bonded_rest_neq(const device Atom *atoms [[buffer(0)]],
                              const device GpuQAngle *angles [[buffer(1)]],
                              const device GpuQUrey *ureys [[buffer(2)]],
                              const device GpuQTorsion *torsions [[buffer(3)]],
                              const device GpuQImproper *impropers [[buffer(4)]],
                              const device GpuMorseState *morse_by_state [[buffer(5)]],
                              device atomic_uint *f_acc [[buffer(6)]],
                              device atomic_uint *nonfinite_flag [[buffer(7)]],
                              constant QBondedUniforms &qbu [[buffer(8)]],
                              constant NeqStepSlot &neq [[buffer(9)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid < qbu.n_qangles) {
        GpuQAngle a = angles[tid];
        WbDs lam = WbDs{neq.lam[a.state], neq.lam_lo[a.state]};
        Atom ai = atoms[a.i];
        Atom aj = atoms[a.j];
        Atom ak = atoms[a.k];
        WbDs rji_x = wb_ds_sub(WbDs{ai.hi[0], ai.lo[0]}, WbDs{aj.hi[0], aj.lo[0]});
        WbDs rji_y = wb_ds_sub(WbDs{ai.hi[1], ai.lo[1]}, WbDs{aj.hi[1], aj.lo[1]});
        WbDs rji_z = wb_ds_sub(WbDs{ai.hi[2], ai.lo[2]}, WbDs{aj.hi[2], aj.lo[2]});
        WbDs rjk_x = wb_ds_sub(WbDs{ak.hi[0], ak.lo[0]}, WbDs{aj.hi[0], aj.lo[0]});
        WbDs rjk_y = wb_ds_sub(WbDs{ak.hi[1], ak.lo[1]}, WbDs{aj.hi[1], aj.lo[1]});
        WbDs rjk_z = wb_ds_sub(WbDs{ak.hi[2], ak.lo[2]}, WbDs{aj.hi[2], aj.lo[2]});
        WbDs rji2 = wb_ds_add(wb_ds_add(wb_ds_sqr(rji_x), wb_ds_sqr(rji_y)), wb_ds_sqr(rji_z));
        WbDs rjk2 = wb_ds_add(wb_ds_add(wb_ds_sqr(rjk_x), wb_ds_sqr(rjk_y)), wb_ds_sqr(rjk_z));
        WbDs bjiinv = wb_ds_rsqrt(rji2);
        WbDs bjkinv = wb_ds_rsqrt(rjk2);
        WbDs ux = wb_ds_mul(rji_x, bjiinv);
        WbDs uy = wb_ds_mul(rji_y, bjiinv);
        WbDs uz = wb_ds_mul(rji_z, bjiinv);
        WbDs vx = wb_ds_mul(rjk_x, bjkinv);
        WbDs vy = wb_ds_mul(rjk_y, bjkinv);
        WbDs vz = wb_ds_mul(rjk_z, bjkinv);
        WbDs scp_force = wb_ds_add(wb_ds_add(wb_ds_mul(ux, vx), wb_ds_mul(uy, vy)), wb_ds_mul(uz, vz));
        WbDs cx = wb_ds_sub(wb_ds_mul(uy, vz), wb_ds_mul(uz, vy));
        WbDs cy = wb_ds_sub(wb_ds_mul(uz, vx), wb_ds_mul(ux, vz));
        WbDs cz = wb_ds_sub(wb_ds_mul(ux, vy), wb_ds_mul(uy, vx));
        WbDs sin_ang = wb_ds_sqrt(wb_ds_add(wb_ds_add(wb_ds_sqr(cx), wb_ds_sqr(cy)), wb_ds_sqr(cz)));
        WbDs lim_hi = WbDs{9.990000129e-01f, -1.287460361e-08f};
        WbDs angv;
        WbDs dix, diy, diz, dkx, dky, dkz;
        if (qbu.qgpu_singularity != 0u
            && (wb_ds_gt(scp_force, lim_hi) || wb_ds_lt(scp_force, wb_ds_neg(lim_hi)))) {
            WbDs scp = wb_ds_clamp_keep_nan(scp_force, wb_ds_neg(lim_hi), lim_hi);
            WbDs one = WbDs{1.0f, 0.0f};
            WbDs s = wb_ds_sqrt(wb_ds_mul(wb_ds_sub(one, scp), wb_ds_add(one, scp)));
            angv = wb_ds_acos_with_s(scp, s);
            WbDs f1 = wb_ds_neg(wb_ds_inv(s));
            WbDs fi_s = wb_ds_mul(f1, bjiinv);
            WbDs fk_s = wb_ds_mul(f1, bjkinv);
            dix = wb_ds_mul(fi_s, wb_ds_sub(vx, wb_ds_mul(scp_force, ux)));
            diy = wb_ds_mul(fi_s, wb_ds_sub(vy, wb_ds_mul(scp_force, uy)));
            diz = wb_ds_mul(fi_s, wb_ds_sub(vz, wb_ds_mul(scp_force, uz)));
            dkx = wb_ds_mul(fk_s, wb_ds_sub(ux, wb_ds_mul(scp_force, vx)));
            dky = wb_ds_mul(fk_s, wb_ds_sub(uy, wb_ds_mul(scp_force, vy)));
            dkz = wb_ds_mul(fk_s, wb_ds_sub(uz, wb_ds_mul(scp_force, vz)));
        } else {
            WbDs scp = wb_ds_clamp_keep_nan(scp_force, WbDs{-1.0f, 0.0f}, WbDs{1.0f, 0.0f});
            angv = wb_ds_acos_with_s(scp, sin_ang);
            if (qbu.qgpu_singularity == 0u && sin_ang.hi < 1.0e-12f) {
                WbDs f1 = WbDs{-1.0e12f, 0.0f};
                WbDs fi_s = wb_ds_mul(f1, bjiinv);
                WbDs fk_s = wb_ds_mul(f1, bjkinv);
                dix = wb_ds_mul(fi_s, wb_ds_sub(vx, wb_ds_mul(scp, ux)));
                diy = wb_ds_mul(fi_s, wb_ds_sub(vy, wb_ds_mul(scp, uy)));
                diz = wb_ds_mul(fi_s, wb_ds_sub(vz, wb_ds_mul(scp, uz)));
                dkx = wb_ds_mul(fk_s, wb_ds_sub(ux, wb_ds_mul(scp, vx)));
                dky = wb_ds_mul(fk_s, wb_ds_sub(uy, wb_ds_mul(scp, vy)));
                dkz = wb_ds_mul(fk_s, wb_ds_sub(uz, wb_ds_mul(scp, vz)));
            } else {
                WbDs inv_s = wb_ds_inv(sin_ang);
                WbDs nx = wb_ds_mul(cx, inv_s);
                WbDs ny = wb_ds_mul(cy, inv_s);
                WbDs nz = wb_ds_mul(cz, inv_s);
                dix = wb_ds_mul(wb_ds_sub(wb_ds_mul(uy, nz), wb_ds_mul(uz, ny)), bjiinv);
                diy = wb_ds_mul(wb_ds_sub(wb_ds_mul(uz, nx), wb_ds_mul(ux, nz)), bjiinv);
                diz = wb_ds_mul(wb_ds_sub(wb_ds_mul(ux, ny), wb_ds_mul(uy, nx)), bjiinv);
                dkx = wb_ds_mul(wb_ds_sub(wb_ds_mul(ny, vz), wb_ds_mul(nz, vy)), bjkinv);
                dky = wb_ds_mul(wb_ds_sub(wb_ds_mul(nz, vx), wb_ds_mul(nx, vz)), bjkinv);
                dkz = wb_ds_mul(wb_ds_sub(wb_ds_mul(nx, vy), wb_ds_mul(ny, vx)), bjkinv);
            }
        }
        WbDs fk = WbDs{a.fk_hi, a.fk_lo};
        WbDs ang0 = WbDs{a.ang0_hi, a.ang0_lo};
        WbDs da = wb_ds_sub(angv, ang0);
        WbDs ae = wb_ds_mul(wb_ds_mul_f(fk, 0.5f), wb_ds_sqr(da));
        WbDs gamma = WbDs{1.0f, 0.0f};
        WbDs dmix = WbDs{0.0f, 0.0f};
        WbDs dmiy = WbDs{0.0f, 0.0f};
        WbDs dmiz = WbDs{0.0f, 0.0f};
        if (a.couple_bond >= 0) {
            GpuMorseState ms = morse_by_state[a.state * qbu.n_qbonds + uint(a.couple_bond)];
            gamma = WbDs{ms.hi.x, ms.lo.x};
            dmix = WbDs{ms.hi.y, ms.lo.y};
            dmiy = WbDs{ms.hi.z, ms.lo.z};
            dmiz = WbDs{ms.hi.w, ms.lo.w};
        }
        WbDs dv = wb_ds_mul(wb_ds_mul(wb_ds_mul(gamma, fk), da), lam);
        WbDs gix = wb_ds_mul(dv, dix);
        WbDs giy = wb_ds_mul(dv, diy);
        WbDs giz = wb_ds_mul(dv, diz);
        WbDs gkx = wb_ds_mul(dv, dkx);
        WbDs gky = wb_ds_mul(dv, dky);
        WbDs gkz = wb_ds_mul(dv, dkz);
        long3 q_gi, q_gk;
        bool ok = f_quant3_ds(gix, giy, giz, q_gi) && f_quant3_ds(gkx, gky, gkz, q_gk);
        if (ok) {
            f_acc_add3(f_acc, a.i, q_gi);
            f_acc_add3(f_acc, a.j, -(q_gi + q_gk));
            f_acc_add3(f_acc, a.k, q_gk);
        }
        if (a.couple_bond >= 0) {
            WbDs mbx = wb_ds_mul(dmix, ae);
            WbDs mby = wb_ds_mul(dmiy, ae);
            WbDs mbz = wb_ds_mul(dmiz, ae);
            long3 q_mb;
            if (f_quant3_ds(mbx, mby, mbz, q_mb)) {
                f_acc_add3(f_acc, a.bi, q_mb);
                f_acc_add3(f_acc, a.bj, -q_mb);
            } else {
                ok = false;
            }
        }
        if (!ok) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
    } else if (tid >= qbu.urey_tid0 && tid < qbu.urey_tid0 + qbu.n_qurey) {
        uint idx = tid - qbu.urey_tid0;
        GpuQUrey u = ureys[idx];
        Atom ui = atoms[u.i];
        Atom uk = atoms[u.k];
        WbDs rx = wb_ds_sub(WbDs{uk.hi[0], uk.lo[0]}, WbDs{ui.hi[0], ui.lo[0]});
        WbDs ry = wb_ds_sub(WbDs{uk.hi[1], uk.lo[1]}, WbDs{ui.hi[1], ui.lo[1]});
        WbDs rz = wb_ds_sub(WbDs{uk.hi[2], uk.lo[2]}, WbDs{ui.hi[2], ui.lo[2]});
        WbDs r2 = wb_ds_add(wb_ds_add(wb_ds_sqr(rx), wb_ds_sqr(ry)), wb_ds_sqr(rz));
        WbDs dik = wb_ds_sqrt(r2);
        WbDs ureyfk = WbDs{u.ureyfk_hi, u.ureyfk_lo};
        WbDs ureyr0 = WbDs{u.ureyr0_hi, u.ureyr0_lo};
        WbDs ru = wb_ds_sub(dik, ureyr0);
        WbDs eurey = wb_ds_mul(ureyfk, wb_ds_sqr(ru));
        WbDs gamma = WbDs{1.0f, 0.0f};
        if (u.couple_bond >= 0) {
            GpuMorseState ms = morse_by_state[u.state * qbu.n_qbonds + uint(u.couple_bond)];
            gamma = WbDs{ms.hi.x, ms.lo.x};
            WbDs mbx = wb_ds_mul(WbDs{ms.hi.y, ms.lo.y}, eurey);
            WbDs mby = wb_ds_mul(WbDs{ms.hi.z, ms.lo.z}, eurey);
            WbDs mbz = wb_ds_mul(WbDs{ms.hi.w, ms.lo.w}, eurey);
            long3 q_mb;
            if (f_quant3_ds(mbx, mby, mbz, q_mb)) {
                f_acc_add3(f_acc, u.bi, q_mb);
                f_acc_add3(f_acc, u.bj, -q_mb);
            } else {
                atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
            }
        }
        WbDs lam = WbDs{neq.lam[u.state], neq.lam_lo[u.state]};
        if ((lam.hi != 0.0f || lam.lo != 0.0f) && (gamma.hi != 0.0f || gamma.lo != 0.0f)) {
            WbDs du = wb_ds_mul(wb_ds_mul(wb_ds_mul_f(ureyfk, 2.0f), gamma), lam);
            WbDs scale = (u.ureyr0_hi == 0.0f && u.ureyr0_lo == 0.0f)
                             ? du
                             : wb_ds_mul(wb_ds_mul(du, ru), wb_ds_inv(dik));
            WbDs gkx = wb_ds_mul(scale, rx);
            WbDs gky = wb_ds_mul(scale, ry);
            WbDs gkz = wb_ds_mul(scale, rz);
            long3 q_gk;
            if (f_quant3_ds(gkx, gky, gkz, q_gk)) {
                f_acc_add3(f_acc, u.i, -q_gk);
                f_acc_add3(f_acc, u.k, q_gk);
            } else {
                atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
            }
        }
    } else if (tid >= qbu.tors_tid0 && tid < qbu.tors_tid0 + qbu.n_qtors) {
        uint idx = tid - qbu.tors_tid0;
        GpuQTorsion t = torsions[idx];
        float lam = neq.lam[t.state];
        float3 rji, rjk, rkl, rnj, rnk;
        float bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi;
        dihedral_geom(atoms[t.i], atoms[t.j], atoms[t.k], atoms[t.l],
                      rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi);
        float c = clamp_keep_nan(scp, -1.0f, 1.0f);
        float sin_arg, cos_arg;
        if (t.rmult_abs_int != 0u) {
            float sn = sin_phi;
            float cn = c;
            for (uint m = 1u; m < t.rmult_abs_int; m++) {
                float nsn = sn * c + cn * sin_phi;
                float ncn = cn * c - sn * sin_phi;
                sn = nsn;
                cn = ncn;
            }
            if (t.rmult_sign < 0) {
                sn = -sn;
            }
            sin_arg = sn * t.phase_cos - cn * t.phase_sin;
            cos_arg = cn * t.phase_cos + sn * t.phase_sin;
        } else {
            float phi = atan2(sin_phi, c);
            float arg = t.rmult * phi - t.deltor;
            sin_arg = sin(arg);
            cos_arg = cos(arg);
        }
        float pe = t.fk * (1.0f + cos_arg);
        float gamma = 1.0f;
        float3 dmi = float3(0.0f);
        if (t.couple_bond >= 0) {
            GpuMorseState ms = morse_by_state[t.state * qbu.n_qbonds + uint(t.couple_bond)];
            gamma = ms.hi.x;
            dmi = ms.hi.yzw;
        }
        float dv = -(t.rmult * t.fk * sin_arg * gamma * lam);
        // The Cartesian factors use the normals directly. Even at a
        // plane a shifted torsion can have nonzero dU/dphi.
        bool ok = dihedral_acc_wide(dv, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv,
                                    rjk2inv, rjk_len, t.i, t.j, t.k, t.l, f_acc);
        if (t.couple_bond >= 0) {
            float3 mb = dmi * pe;
            long3 q_mb;
            if (f_quant3(mb, q_mb)) {
                f_acc_add3(f_acc, t.bi, q_mb);
                f_acc_add3(f_acc, t.bj, -q_mb);
            } else {
                ok = false;
            }
        }
        if (!ok) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
    } else if (tid >= qbu.imp_tid0 && tid < qbu.imp_tid0 + qbu.n_qimps) {
        uint idx = tid - qbu.imp_tid0;
        GpuQImproper im = impropers[idx];
        float lam = neq.lam[im.state];
        float3 rji, rjk, rkl, rnj, rnk;
        float bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi;
        dihedral_geom(atoms[im.i], atoms[im.j], atoms[im.k], atoms[im.l],
                      rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi);
        float c = clamp_keep_nan(scp, -1.0f, 1.0f);
        // Form the displacement before atan2: rounding phi to float pi
        // before wrapping would reverse one side of the harmonic cusp.
        float sd = sin_phi * im.phase_cos - c * im.phase_sin;
        float cd = c * im.phase_cos + sin_phi * im.phase_sin;
        float arg = (sd == 0.0f && cd < 0.0f) ? -0.5f * qbu.two_pi : atan2(sd, cd);
        float dv_raw = im.fk * arg;
        float pe = 0.5f * dv_raw * arg;
        float gamma = 1.0f;
        float3 dmi = float3(0.0f);
        if (im.couple_bond >= 0) {
            GpuMorseState ms = morse_by_state[im.state * qbu.n_qbonds + uint(im.couple_bond)];
            bool complement = im.couple_flag == 1u;
            gamma = complement ? (1.0f - ms.hi.x) : ms.hi.x;
            dmi = complement ? -ms.hi.yzw : ms.hi.yzw;
        }
        float dv = dv_raw * gamma * lam;
        bool ok = dihedral_acc_wide(dv, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv,
                                    rjk2inv, rjk_len, im.i, im.j, im.k, im.l, f_acc);
        if (im.couple_bond >= 0) {
            float3 mb = dmi * pe;
            long3 q_mb;
            if (f_quant3(mb, q_mb)) {
                f_acc_add3(f_acc, im.bi, q_mb);
                f_acc_add3(f_acc, im.bj, -q_mb);
            } else {
                ok = false;
            }
        }
        if (!ok) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. State-weighted (`ipsi > 0`) input restraints for NEQ (`pos`, `dist`, `angle`),
//    accumulated directly into the shared 64-bit fixed-point `f_acc` buffer.
kernel void aux_rest_neq(const device Atom *atoms [[buffer(0)]],
                         const device AuxPosNeq *poses [[buffer(1)]],
                         const device AuxDistNeq *dists [[buffer(2)]],
                         const device AuxAngleNeq *angles [[buffer(3)]],
                         device atomic_uint *f_acc [[buffer(4)]],
                         device atomic_uint *nonfinite_flag [[buffer(5)]],
                         constant AuxRestNeqUniforms &ru [[buffer(6)]],
                         constant NeqStepSlot &neq [[buffer(7)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid < ru.n_pos) {
        AuxPosNeq p = poses[tid];
        float w = neq.lam[p.state];
        Atom a = atoms[p.atom];
        float3 dr = (float3(a.hi) - float3(p.x0_hi)) + (float3(a.lo) - float3(p.x0_lo));
        float3 f = float3(p.fk_x * w * dr.x, p.fk_y * w * dr.y, p.fk_z * w * dr.z);
        long3 q_f;
        if (!f_quant3(f, q_f)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        } else {
            f_acc_add3(f_acc, p.atom, q_f);
        }
    } else if (tid >= ru.dist_tid0 && tid < ru.dist_tid0 + ru.n_dist) {
        uint idx = tid - ru.dist_tid0;
        AuxDistNeq d = dists[idx];
        float w = neq.lam[d.state];
        float3 dr = disp(atoms[d.i], atoms[d.j]);
        float b = sqrt(dot3(dr, dr));
        float db = (b < d.d1) ? (b - d.d1) : ((b > d.d2) ? (b - d.d2) : 0.0f);
        if (db != 0.0f) {
            float dv = w * d.fk * db / b;
            float3 f = dr * dv;
            long3 q_f;
            if (!f_quant3(f, q_f)) {
                atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
            } else {
                f_acc_add3(f_acc, d.i, -q_f);
                f_acc_add3(f_acc, d.j, q_f);
            }
        }
    } else if (tid >= ru.angle_tid0 && tid < ru.angle_tid0 + ru.n_angle) {
        uint idx = tid - ru.angle_tid0;
        AuxAngleNeq a = angles[idx];
        float w = neq.lam[a.state];
        Atom ai = atoms[a.i];
        Atom aj = atoms[a.j];
        Atom ak = atoms[a.k];
        float3 rji = disp(aj, ai);
        float3 rjk = disp(aj, ak);
        float r2ij = dot3(rji, rji);
        float r2jk = dot3(rjk, rjk);
        float bjiinv = rsqrt(r2ij);
        float bjkinv = rsqrt(r2jk);
        float3 u = rji * bjiinv;
        float3 v = rjk * bjkinv;
        float scp = clamp_keep_nan(dot3(u, v), -1.0f, 1.0f);
        float3 c = cross3(u, v);
        float sin_ang = sqrt(dot3(c, c));
        float theta = atan2(sin_ang, scp);
        float db = theta - a.ang_rad;
        float dv = w * a.fk * db;
        float3 di, dk;
        if (sin_ang < 1.0e-12f) {
            float f1 = -1.0e12f;
            di = f1 * (v - scp * u) * bjiinv;
            dk = f1 * (u - scp * v) * bjkinv;
        } else {
            float3 n_hat = c / sin_ang;
            di = cross3(u, n_hat) * bjiinv;
            dk = cross3(n_hat, v) * bjkinv;
        }
        float3 gi = dv * di;
        float3 gk = dv * dk;
        long3 q_gi, q_gk;
        if (!(f_quant3(gi, q_gi) && f_quant3(gk, q_gk))) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        } else {
            f_acc_add3(f_acc, a.i, q_gi);
            f_acc_add3(f_acc, a.j, -(q_gi + q_gk));
            f_acc_add3(f_acc, a.k, q_gk);
        }
    }
}
