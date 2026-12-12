// Brief C3 (Increment 12): NEQ per-step lambda switching kernels on the
// GPU-resident batch path (Q-Q, Q-bonded, and state-weighted input restraints;
// Q-solute and Q-water pairs live in `q_neq_1pass.metal`). All kernels read the
// per-step `NeqStepSlot` constant buffer indexed by `step_in_batch` (`256`-byte aligned).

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
    uint pad[58];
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
    float dmz;
    float amz;
    float r0;
    float fk;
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
    float fk;
    float ang0;
    float lam;
    float pad2;
};

struct GpuQUrey {
    uint i;
    uint k;
    uint state;
    uint couple_bond;
    uint bi;
    uint bj;
    float ureyfk;
    float ureyr0;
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
    float limit_k;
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
    float imp0;
    float lam;
    float pad0;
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
// 1. Gapsys NEQ Q-Q kernel (2 states, per-step lambda).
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
// 2. Linear NEQ Q-Q kernels (2 states, per-step lambda).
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

kernel void q_bonded_bonds_neq(const device Atom *atoms [[buffer(0)]],
                               const device GpuQBond *bonds [[buffer(1)]],
                               const device GpuQBondState *bond_states [[buffer(2)]],
                               device float4 *morse_persist [[buffer(3)]],
                               device float4 *morse_by_state [[buffer(4)]],
                               device atomic_uint *f_acc [[buffer(5)]],
                               device atomic_uint *nonfinite_flag [[buffer(6)]],
                               constant QBondedUniforms &qbu [[buffer(7)]],
                               constant NeqStepSlot &neq [[buffer(8)]],
                               uint ib [[thread_position_in_grid]]) {
    if (ib >= qbu.n_qbonds) {
        return;
    }
    GpuQBond b = bonds[ib];
    float3 r = disp(atoms[b.i], atoms[b.j]);
    float len = sqrt(dot3(r, r));
    float4 ms = morse_persist[ib];
    for (uint s = 0u; s < qbu.nstates; s++) {
        GpuQBondState st = bond_states[ib * qbu.nstates + s];
        if (st.active != 0u) {
            if (!(len > 0.0f)) {
                atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
                ms = float4(NAN);
                morse_by_state[s * qbu.n_qbonds + ib] = ms;
                continue;
            }
            float db = len - st.r0;
            float lam = neq.lam[s];
            float x = st.amz * db;
            float fexp = exp(-x);
            float one_minus_fexp;
            if (fabs(x) < 1.0e-3f) {
                one_minus_fexp = x * (1.0f - x * (0.5f - x * (0.16666667f - x * 0.041666668f)));
            } else {
                one_minus_fexp = 1.0f - fexp;
            }
            float fexp_diff = fexp * one_minus_fexp;
            float dv = (2.0f * st.dmz * st.amz * fexp_diff + st.fk * db) * lam / len;
            float3 fj = dv * r;
            if (db > 0.0f) {
                float e_m = fexp * (2.0f - fexp);
                float f = 2.0f * st.amz * fexp_diff * lam / len;
                ms = float4(e_m, f * r.x, f * r.y, f * r.z);
            } else {
                ms = float4(1.0f, 0.0f, 0.0f, 0.0f);
            }
            long3 q_fj;
            if (!(f_quant3(fj, q_fj) && isfinite(ms.x) && finite3(ms.yzw))) {
                atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
            } else {
                f_acc_add3(f_acc, b.i, -q_fj);
                f_acc_add3(f_acc, b.j, q_fj);
            }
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
                              const device float4 *morse_by_state [[buffer(5)]],
                              device atomic_uint *f_acc [[buffer(6)]],
                              device atomic_uint *nonfinite_flag [[buffer(7)]],
                              constant QBondedUniforms &qbu [[buffer(8)]],
                              constant NeqStepSlot &neq [[buffer(9)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid < qbu.n_qangles) {
        GpuQAngle a = angles[tid];
        float lam = neq.lam[a.state];
        Atom ai = atoms[a.i];
        Atom aj = atoms[a.j];
        Atom ak = atoms[a.k];
        float3 rji = disp(aj, ai);
        float3 rjk = disp(aj, ak);
        float bji2inv = 1.0f / dot3(rji, rji);
        float bjk2inv = 1.0f / dot3(rjk, rjk);
        float bjiinv = sqrt(bji2inv);
        float bjkinv = sqrt(bjk2inv);
        float3 u = rji * bjiinv;
        float3 v = rjk * bjkinv;
        float scp_force = dot3(u, v);
        float3 c = cross3(u, v);
        float sin_ang = sqrt(dot3(c, c));
        float angv;
        float3 di, dk;
        if (qbu.qgpu_singularity != 0u && fabs(scp_force) > 0.999f) {
            float scp = clamp_keep_nan(scp_force, -0.999f, 0.999f);
            angv = acos(scp);
            float s = sqrt((1.0f - scp) * (1.0f + scp));
            float f1 = -1.0f / s;
            di = f1 * (v - scp_force * u) * bjiinv;
            dk = f1 * (u - scp_force * v) * bjkinv;
        } else {
            angv = atan2(sin_ang, scp_force);
            if (qbu.qgpu_singularity == 0u && sin_ang < 1.0e-12f) {
                float scp = clamp_keep_nan(scp_force, -1.0f, 1.0f);
                float f1 = -1.0e12f;
                di = f1 * (v - scp * u) * bjiinv;
                dk = f1 * (u - scp * v) * bjkinv;
            } else {
                float3 n_hat = c / sin_ang;
                di = cross3(u, n_hat) * bjiinv;
                dk = cross3(n_hat, v) * bjkinv;
            }
        }
        float da = angv - a.ang0;
        float ae = 0.5f * a.fk * (da * da);
        float gamma = 1.0f;
        float3 dmi = float3(0.0f);
        if (a.couple_bond >= 0) {
            float4 ms = morse_by_state[a.state * qbu.n_qbonds + uint(a.couple_bond)];
            gamma = ms.x;
            dmi = ms.yzw;
        }
        float dv = gamma * a.fk * da * lam;
        float3 gi = dv * di;
        float3 gk = dv * dk;
        long3 q_gi, q_gk;
        bool ok = f_quant3(gi, q_gi) && f_quant3(gk, q_gk);
        if (ok) {
            f_acc_add3(f_acc, a.i, q_gi);
            f_acc_add3(f_acc, a.j, -(q_gi + q_gk));
            f_acc_add3(f_acc, a.k, q_gk);
        }
        if (a.couple_bond >= 0) {
            float3 mb = dmi * ae;
            long3 q_mb;
            if (f_quant3(mb, q_mb)) {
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
        float3 r = disp(atoms[u.i], atoms[u.k]);
        float dik = sqrt(dot3(r, r));
        float ru = dik - u.ureyr0;
        float eurey = u.ureyfk * (ru * ru);
        float4 ms = morse_by_state[u.state * qbu.n_qbonds + u.couple_bond];
        float3 mb = ms.yzw * eurey;
        long3 q_mb;
        if (!f_quant3(mb, q_mb)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        } else {
            f_acc_add3(f_acc, u.bi, q_mb);
            f_acc_add3(f_acc, u.bj, -q_mb);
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
            float4 ms = morse_by_state[t.state * qbu.n_qbonds + uint(t.couple_bond)];
            gamma = ms.x;
            dmi = ms.yzw;
        }
        float dv = -(t.rmult * t.fk * sin_arg * gamma * lam);
        float dv_eff;
        if (qbu.qgpu_singularity != 0u) {
            if (fabs(sin_phi) < 1.0e-6f) {
                float c_sgn = (c < 0.0f) ? -1.0f : 1.0f;
                dv_eff = -(t.limit_k * gamma * lam * cos_arg * c_sgn) * sin_phi;
            } else {
                dv_eff = dv;
            }
        } else if (fabs(sin_phi) < 1.0e-12f) {
            dv_eff = dv * (sin_phi / 1.0e-12f);
        } else {
            dv_eff = dv;
        }
        bool ok = dihedral_acc_wide(dv_eff, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv,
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
        float phi = atan2(sin_phi, c);
        float arg = phi - im.imp0;
        arg -= qbu.two_pi * round(arg / qbu.two_pi);
        float dv_raw = im.fk * arg;
        float pe = 0.5f * dv_raw * arg;
        float gamma = 1.0f;
        float3 dmi = float3(0.0f);
        if (im.couple_bond >= 0) {
            float4 ms = morse_by_state[im.state * qbu.n_qbonds + uint(im.couple_bond)];
            gamma = (im.couple_flag == 1u) ? (1.0f - ms.x) : ms.x;
            dmi = ms.yzw;
        }
        float dv = dv_raw * gamma * lam;
        float dv_eff = (fabs(sin_phi) < 1.0e-12f) ? (dv * (sin_phi / 1.0e-12f)) : dv;
        bool ok = dihedral_acc_wide(dv_eff, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv,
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
