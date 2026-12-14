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
    uint pad;
};

struct AuxQqExpUniforms {
    uint n_qq;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct AuxSeqGroup {
    uint start;
    uint count;
    uint pad0;
    uint pad1;
};

struct AuxSeqMember {
    uint atom;
    uint slot;
    float w_pos;
    float w_force;
    packed_float3 x0_hi;
    float pad0;
    packed_float3 x0_lo;
    float pad1;
};

struct GpuBond {
    uint i;
    uint j;
    float fk_hi;
    float fk_lo;
    float bnd0_hi;
    float bnd0_lo;
};

struct GpuAngle {
    uint i;
    uint j;
    uint k;
    float fk_hi;
    float fk_lo;
    float ang0_hi;
    float ang0_lo;
    uint _pad;
};

struct GpuTorsion {
    uint i;
    uint j;
    uint k;
    uint l;
    float rmult;
    float deltor;
    float paths;
    float rmult_fk;
    float limit_k;
    float phase_sin;
    float phase_cos;
    uint rmult_int;
    float fk;
};

struct GpuImproper {
    uint i;
    uint j;
    uint k;
    uint l;
    float fk;
    float imp0;
    float phase_sin;
    float phase_cos;
};

struct WaterBondedUniforms {
    uint nbonds;
    uint nangles;
    uint ntors;
    uint nimps;
    uint angle_tid0;
    uint tors_tid0;
    uint imp_tid0;
    uint total_tids;
    uint bond_slot0;
    uint angle_slot0;
    uint tors_slot0;
    uint imp_slot0;
    uint ff_type;
    uint qgpu_singularity;
    float two_pi;
    uint pad0;
};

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

static inline void sum3(thread float3 &h, thread float3 &l, float3 t) {
    float3 s = h + t;
    float3 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

static inline float3 disp(Atom a, Atom b) {
    return (float3(b.hi) - float3(a.hi)) + (float3(b.lo) - float3(a.lo));
}

static inline float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline float3 cross3(float3 a, float3 b) {
    return float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

static inline float clamp_keep_nan(float v, float lo, float hi) {
    if (v > hi) {
        return hi;
    } else if (v < lo) {
        return lo;
    }
    return v;
}

static inline bool finite3(float3 v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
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

// ---------------------------------------------------------------------------
// 1. Multi-state Q-atom force reduction (`nstates != 2`, up to MAX_STATES).
//    Bit 31 of `q_reduce_slots[p]` selects `qw_part` (1) vs `qp_part` (0).
kernel void q_reduce_multi(const device uint *q_reduce_atoms [[buffer(0)]],
                           const device uint *q_reduce_offsets [[buffer(1)]],
                           const device uint *q_reduce_slots [[buffer(2)]],
                           const device float *qp_part [[buffer(3)]],
                           const device float *qw_part [[buffer(4)]],
                           device float *q_out [[buffer(5)]],
                           constant QUniforms &qu [[buffer(6)]],
                           uint idx [[thread_position_in_grid]]) {
    if (idx >= qu.n_q_reduce) {
        return;
    }
    uint atom = q_reduce_atoms[idx];
    uint p0 = q_reduce_offsets[idx];
    uint p1 = q_reduce_offsets[idx + 1u];
    float3 qgh = float3(0.0f), qgl = float3(0.0f);
    for (uint p = p0; p < p1; p++) {
        uint entry = q_reduce_slots[p];
        bool is_qw = (entry & 0x80000000u) != 0u;
        uint slot = entry & 0x7fffffffu;
        if (!is_qw) {
            if (qu.n_qp_partners > 0u) {
                const device float *src = qp_part + 8u * slot;
                sum3(qgh, qgl, float3(src[0], src[1], src[2]));
                qgl += float3(src[3], src[4], src[5]);
            }
        } else {
            if (qu.n_qw_waters > 0u) {
                const device float *src = qw_part + 8u * slot;
                sum3(qgh, qgl, float3(src[0], src[1], src[2]));
                qgl += float3(src[3], src[4], src[5]);
            }
        }
    }
    device float *qr = q_out + 8u * atom;
    qr[0] = qgh.x; qr[1] = qgh.y; qr[2] = qgh.z;
    qr[3] = qgl.x; qr[4] = qgl.y; qr[5] = qgl.z;
    qr[6] = 0.0f;  qr[7] = 0.0f;
}

// ---------------------------------------------------------------------------
// 2. Linear Q-Q LJ code-2 (exponential repulsion + optional library-charge
//    dispersion) pairs accumulated directly into the wide 64-bit `f_acc` buffer.
kernel void aux_qq_exp(const device Atom *atoms [[buffer(0)]],
                       const device AuxQqExp *qqs [[buffer(1)]],
                       device atomic_uint *f_acc [[buffer(2)]],
                       device atomic_uint *nonfinite_flag [[buffer(3)]],
                       constant AuxQqExpUniforms &au [[buffer(4)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= au.n_qq) {
        return;
    }
    AuxQqExp t = qqs[tid];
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
    float dv = (-vel * ir2 + dv_lj) * t.lam;
    float3 f = dv * dx;
    long3 qf;
    if (!f_quant3(f, qf)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return;
    }
    f_acc_add3(f_acc, t.i, -qf);
    f_acc_add3(f_acc, t.j, qf);
}

// ---------------------------------------------------------------------------
// 3. Input sequence restraints in mode 1 (geometric centre) and mode 2
//    (centre of mass): one 256-thread TG per restraint group, deterministic
//    compensated displacement reduction and direct accumulation into `f_acc`.
kernel void aux_seq_center(const device Atom *atoms [[buffer(0)]],
                           const device AuxSeqGroup *groups [[buffer(1)]],
                           const device AuxSeqMember *members [[buffer(2)]],
                           device atomic_uint *f_acc [[buffer(3)]],
                           device atomic_uint *nonfinite_flag [[buffer(4)]],
                           uint tg_id [[threadgroup_position_in_grid]],
                           uint ltid [[thread_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort simd_id [[simdgroup_index_in_threadgroup]],
                           ushort simd_w [[threads_per_simdgroup]]) {
    threadgroup float3 sh_gh[8u];
    threadgroup float3 sh_gl[8u];
    threadgroup float3 tg_dr;

    AuxSeqGroup g = groups[tg_id];
    float3 lh = float3(0.0f), ll = float3(0.0f);
    for (uint k = ltid; k < g.count; k += 256u) {
        AuxSeqMember m = members[g.start + k];
        Atom a = atoms[m.atom];
        float3 dx = (float3(a.hi) - float3(m.x0_hi)) + (float3(a.lo) - float3(m.x0_lo));
        sum3(lh, ll, m.w_pos * dx);
    }
    simd_reduce3_hl(lh, ll, simd_w);
    if (lane == 0u) {
        sh_gh[simd_id] = lh;
        sh_gl[simd_id] = ll;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid == 0u) {
        float3 th = sh_gh[0], tl = sh_gl[0];
        for (uint s = 1u; s < 8u; s++) {
            sum3(th, tl, sh_gh[s]);
            tl += sh_gl[s];
        }
        tg_dr = th + tl;
        if (!finite3(tg_dr)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 dr = tg_dr;
    for (uint k = ltid; k < g.count; k += 256u) {
        AuxSeqMember m = members[g.start + k];
        float3 f = m.w_force * dr;
        long3 qf;
        if (!f_quant3(f, qf)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        } else {
            f_acc_add3(f_acc, m.atom, qf);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Solvent / flexible-water bonded terms (`nbonds_solute..`, etc.)
//    accumulated directly into the wide 64-bit `f_acc` buffer (exact zero net
//    internal force, order-independent, no 32-bit overflow risk). Bonds and
//    angles evaluate in 47-bit double-single and quantize at 2^28 via `f_quant3_ds`.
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

kernel void water_bonded_terms(const device Atom *atoms [[buffer(0)]],
                               const device GpuBond *bonds [[buffer(1)]],
                               const device GpuAngle *angles [[buffer(2)]],
                               const device GpuTorsion *torsions [[buffer(3)]],
                               const device GpuImproper *impropers [[buffer(4)]],
                               device atomic_uint *f_acc [[buffer(5)]],
                               device atomic_uint *nonfinite_flag [[buffer(6)]],
                               constant WaterBondedUniforms &wb [[buffer(7)]],
                               uint tid [[thread_position_in_grid]]) {
    if (tid < wb.nbonds) {
        GpuBond b = bonds[tid];
        Atom ai = atoms[b.i];
        Atom aj = atoms[b.j];
        WbDs rx = wb_ds_sub(WbDs{aj.hi[0], aj.lo[0]}, WbDs{ai.hi[0], ai.lo[0]});
        WbDs ry = wb_ds_sub(WbDs{aj.hi[1], aj.lo[1]}, WbDs{ai.hi[1], ai.lo[1]});
        WbDs rz = wb_ds_sub(WbDs{aj.hi[2], aj.lo[2]}, WbDs{ai.hi[2], ai.lo[2]});
        WbDs r2 = wb_ds_add(wb_ds_add(wb_ds_sqr(rx), wb_ds_sqr(ry)), wb_ds_sqr(rz));
        WbDs ir = wb_ds_rsqrt(r2);
        WbDs len = wb_ds_mul(r2, ir);
        WbDs db = wb_ds_sub(len, WbDs{b.bnd0_hi, b.bnd0_lo});
        WbDs dv = wb_ds_mul(wb_ds_mul(WbDs{b.fk_hi, b.fk_lo}, db), ir);
        WbDs fjx = wb_ds_mul(rx, dv);
        WbDs fjy = wb_ds_mul(ry, dv);
        WbDs fjz = wb_ds_mul(rz, dv);
        long3 q_fj;
        if (!f_quant3_ds(fjx, fjy, fjz, q_fj)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        } else {
            f_acc_add3(f_acc, b.i, -q_fj);
            f_acc_add3(f_acc, b.j, q_fj);
        }
    } else if (tid >= wb.angle_tid0 && tid < wb.angle_tid0 + wb.nangles) {
        uint idx = tid - wb.angle_tid0;
        GpuAngle a = angles[idx];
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
        WbDs bji2inv = wb_ds_sqr(bjiinv);
        WbDs bjk2inv = wb_ds_sqr(bjkinv);
        WbDs inv_prod = wb_ds_mul(bjiinv, bjkinv);
        WbDs dot_ij = wb_ds_add(wb_ds_add(wb_ds_mul(rji_x, rjk_x), wb_ds_mul(rji_y, rjk_y)),
                                wb_ds_mul(rji_z, rjk_z));
        WbDs scp_force = wb_ds_mul(dot_ij, inv_prod);
        WbDs lim_hi = (wb.qgpu_singularity != 0u)
            ? WbDs{9.990000129e-01f, -1.287460361e-08f}
            : WbDs{1.0f, 0.0f};
        WbDs scp = wb_ds_clamp_keep_nan(scp_force, wb_ds_neg(lim_hi), lim_hi);
        WbDs one = WbDs{1.0f, 0.0f};
        WbDs s2 = wb_ds_mul(wb_ds_sub(one, scp), wb_ds_add(one, scp));
        WbDs s = wb_ds_sqrt(s2);
        WbDs angv = wb_ds_acos_with_s(scp, s);
        WbDs da = wb_ds_sub(angv, WbDs{a.ang0_hi, a.ang0_lo});
        WbDs dv = wb_ds_mul(WbDs{a.fk_hi, a.fk_lo}, da);
        WbDs f1;
        WbDs scp_use;
        if (wb.qgpu_singularity != 0u) {
            f1 = wb_ds_neg(wb_ds_inv(s));
            scp_use = scp_force;
        } else if (fabs(s.hi) < 1.0e-12f) {
            f1 = WbDs{-1.0e12f, 0.0f};
            scp_use = scp;
        } else {
            f1 = wb_ds_neg(wb_ds_inv(s));
            scp_use = scp;
        }
        WbDs scale = wb_ds_mul(dv, f1);
        WbDs ci = wb_ds_mul(scp_use, bji2inv);
        WbDs ck = wb_ds_mul(scp_use, bjk2inv);
        WbDs gix = wb_ds_mul(scale, wb_ds_sub(wb_ds_mul(rjk_x, inv_prod), wb_ds_mul(ci, rji_x)));
        WbDs giy = wb_ds_mul(scale, wb_ds_sub(wb_ds_mul(rjk_y, inv_prod), wb_ds_mul(ci, rji_y)));
        WbDs giz = wb_ds_mul(scale, wb_ds_sub(wb_ds_mul(rjk_z, inv_prod), wb_ds_mul(ci, rji_z)));
        WbDs gkx = wb_ds_mul(scale, wb_ds_sub(wb_ds_mul(rji_x, inv_prod), wb_ds_mul(ck, rjk_x)));
        WbDs gky = wb_ds_mul(scale, wb_ds_sub(wb_ds_mul(rji_y, inv_prod), wb_ds_mul(ck, rjk_y)));
        WbDs gkz = wb_ds_mul(scale, wb_ds_sub(wb_ds_mul(rji_z, inv_prod), wb_ds_mul(ck, rjk_z)));
        long3 q_gi, q_gk;
        if (!(f_quant3_ds(gix, giy, giz, q_gi) && f_quant3_ds(gkx, gky, gkz, q_gk))) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        } else {
            f_acc_add3(f_acc, a.i, q_gi);
            f_acc_add3(f_acc, a.j, -(q_gi + q_gk));
            f_acc_add3(f_acc, a.k, q_gk);
        }
    } else if (tid >= wb.tors_tid0 && tid < wb.tors_tid0 + wb.ntors) {
        uint idx = tid - wb.tors_tid0;
        GpuTorsion t = torsions[idx];
        float3 rji, rjk, rkl, rnj, rnk;
        float bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi;
        dihedral_geom(atoms[t.i], atoms[t.j], atoms[t.k], atoms[t.l],
                      rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi);
        float c = clamp_keep_nan(scp, -1.0f, 1.0f);
        float sin_arg, cos_arg;
        if (t.rmult_int != 0u) {
            float sn = sin_phi;
            float cn = c;
            for (uint m = 1u; m < t.rmult_int; m++) {
                float nsn = sn * c + cn * sin_phi;
                float ncn = cn * c - sn * sin_phi;
                sn = nsn;
                cn = ncn;
            }
            sin_arg = sn * t.phase_cos - cn * t.phase_sin;
            cos_arg = cn * t.phase_cos + sn * t.phase_sin;
        } else {
            float phi = atan2(sin_phi, c);
            float arg = t.rmult * phi - t.deltor;
            sin_arg = sin(arg);
            cos_arg = cos(arg);
        }
        float dv = -(t.rmult_fk * sin_arg * t.paths);
        float dv_eff;
        if (wb.qgpu_singularity != 0u) {
            if (fabs(sin_phi) < 1.0e-6f) {
                float c_sgn = (c < 0.0f) ? -1.0f : 1.0f;
                dv_eff = -(t.limit_k * cos_arg * c_sgn) * sin_phi;
            } else {
                dv_eff = dv;
            }
        } else if (fabs(sin_phi) < 1.0e-12f) {
            dv_eff = dv * (sin_phi / 1.0e-12f);
        } else {
            dv_eff = dv;
        }
        if (!dihedral_acc_wide(dv_eff, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv,
                               rjk2inv, rjk_len, t.i, t.j, t.k, t.l, f_acc)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
    } else if (tid >= wb.imp_tid0 && tid < wb.imp_tid0 + wb.nimps) {
        uint idx = tid - wb.imp_tid0;
        GpuImproper m = impropers[idx];
        float3 rji, rjk, rkl, rnj, rnk;
        float bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi;
        dihedral_geom(atoms[m.i], atoms[m.j], atoms[m.k], atoms[m.l],
                      rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi);
        float c = clamp_keep_nan(scp, -1.0f, 1.0f);
        float dv_eff;
        if (wb.ff_type == 2u) {
            float s2 = 2.0f * sin_phi * c;
            float c2 = c * c - sin_phi * sin_phi;
            float sin_arg = s2 * m.phase_cos - c2 * m.phase_sin;
            float cos_arg = c2 * m.phase_cos + s2 * m.phase_sin;
            float dv = -((2.0f * m.fk) * sin_arg);
            if (wb.qgpu_singularity != 0u) {
                if (fabs(sin_phi) < 1.0e-6f) {
                    float c_sgn = (c < 0.0f) ? -1.0f : 1.0f;
                    dv_eff = -((4.0f * m.fk) * cos_arg * c_sgn) * sin_phi;
                } else {
                    dv_eff = dv;
                }
            } else if (fabs(sin_phi) < 1.0e-12f) {
                dv_eff = dv * (sin_phi / 1.0e-12f);
            } else {
                dv_eff = dv;
            }
        } else {
            float phi = atan2(sin_phi, c);
            float arg = phi - m.imp0;
            arg -= wb.two_pi * round(arg / wb.two_pi);
            float dv = m.fk * arg;
            if (fabs(sin_phi) < 1.0e-12f) {
                dv_eff = dv * (sin_phi / 1.0e-12f);
            } else {
                dv_eff = dv;
            }
        }
        if (!dihedral_acc_wide(dv_eff, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv,
                               rjk2inv, rjk_len, m.i, m.j, m.k, m.l, f_acc)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Q-atom bonds (harmonic & Morse) across states `0..nstates` sequentially
//    per bond. Write independent factors to `morse_by_state` and return
//    the final state's scratch in `morse_persist`. Forces accumulate directly
//    into the wide 64-bit `f_acc` buffer (avoiding `f_acc32` overflow on
//    compressed Morse bonds and preserving 3.73e-9 LSB on stretched Morse tails).
kernel void q_bonded_bonds(const device Atom *atoms [[buffer(0)]],
                           const device GpuQBond *bonds [[buffer(1)]],
                           const device GpuQBondState *bond_states [[buffer(2)]],
                           device GpuMorseState *morse_persist [[buffer(3)]],
                           device GpuMorseState *morse_by_state [[buffer(4)]],
                           device atomic_uint *f_acc [[buffer(5)]],
                           device atomic_uint *nonfinite_flag [[buffer(6)]],
                           constant QBondedUniforms &qbu [[buffer(7)]],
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
            WbDs lam = WbDs{qbu.lambdas[s], qbu.lambdas_lo[s]};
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

// ---------------------------------------------------------------------------
// 6. Q-atom angles, CHARMM Urey-Bradley couplings, torsions, and impropers
//    (Phase 2, after `q_bonded_bonds` writes `morse_by_state`), accumulated
//    directly into the wide 64-bit `f_acc` buffer.
kernel void q_bonded_rest(const device Atom *atoms [[buffer(0)]],
                          const device GpuQAngle *angles [[buffer(1)]],
                          const device GpuQUrey *ureys [[buffer(2)]],
                          const device GpuQTorsion *torsions [[buffer(3)]],
                          const device GpuQImproper *impropers [[buffer(4)]],
                          const device GpuMorseState *morse_by_state [[buffer(5)]],
                          device atomic_uint *f_acc [[buffer(6)]],
                          device atomic_uint *nonfinite_flag [[buffer(7)]],
                          constant QBondedUniforms &qbu [[buffer(8)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid < qbu.n_qangles) {
        GpuQAngle a = angles[tid];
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
        WbDs lam = WbDs{a.lam_hi, a.lam_lo};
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
        WbDs lam = WbDs{qbu.lambdas[u.state], qbu.lambdas_lo[u.state]};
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
        float dv = -(t.rmult * t.fk * sin_arg * gamma * t.lam);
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
        GpuQImproper m = impropers[idx];
        float3 rji, rjk, rkl, rnj, rnk;
        float bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi;
        dihedral_geom(atoms[m.i], atoms[m.j], atoms[m.k], atoms[m.l],
                      rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi);
        float c = clamp_keep_nan(scp, -1.0f, 1.0f);
        // Form the displacement before atan2: rounding phi to float pi
        // before wrapping would reverse one side of the harmonic cusp.
        float sd = sin_phi * m.phase_cos - c * m.phase_sin;
        float cd = c * m.phase_cos + sin_phi * m.phase_sin;
        float arg = (sd == 0.0f && cd < 0.0f) ? -0.5f * qbu.two_pi : atan2(sd, cd);
        float dv_raw = m.fk * arg;
        float pe = 0.5f * dv_raw * arg;
        float gamma = 1.0f;
        float3 dmi = float3(0.0f);
        if (m.couple_bond >= 0) {
            GpuMorseState ms = morse_by_state[m.state * qbu.n_qbonds + uint(m.couple_bond)];
            bool complement = m.couple_flag == 1u;
            gamma = complement ? (1.0f - ms.hi.x) : ms.hi.x;
            dmi = complement ? -ms.hi.yzw : ms.hi.yzw;
        }
        float dv = dv_raw * gamma * m.lam;
        bool ok = dihedral_acc_wide(dv, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv,
                                    rjk2inv, rjk_len, m.i, m.j, m.k, m.l, f_acc);
        if (m.couple_bond >= 0) {
            float3 mb = dmi * pe;
            long3 q_mb;
            if (f_quant3(mb, q_mb)) {
                f_acc_add3(f_acc, m.bi, q_mb);
                f_acc_add3(f_acc, m.bj, -q_mb);
            } else {
                ok = false;
            }
        }
        if (!ok) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
    }
}
