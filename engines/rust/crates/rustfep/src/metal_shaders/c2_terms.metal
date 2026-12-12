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
    float fk;
    float bnd0;
};

struct GpuAngle {
    uint i;
    uint j;
    uint k;
    float fk;
    float ang0;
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
    int couple_bond;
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
//    internal force, order-independent, no 32-bit overflow risk).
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
        float3 r = disp(atoms[b.i], atoms[b.j]);
        float len = sqrt(dot3(r, r));
        float db = len - b.bnd0;
        float dv = b.fk * db / len;
        float3 fj = r * dv;
        long3 q_fj;
        if (!f_quant3(fj, q_fj)) {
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
        if (wb.qgpu_singularity != 0u && fabs(scp_force) > 0.999f) {
            float scp = clamp_keep_nan(scp_force, -0.999f, 0.999f);
            angv = acos(scp);
            float s = sqrt((1.0f - scp) * (1.0f + scp));
            float f1 = -1.0f / s;
            di = f1 * (v - scp_force * u) * bjiinv;
            dk = f1 * (u - scp_force * v) * bjkinv;
        } else {
            angv = atan2(sin_ang, scp_force);
            if (wb.qgpu_singularity == 0u && sin_ang < 1.0e-12f) {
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
        float dv = a.fk * da;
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
                           device float4 *morse_persist [[buffer(3)]],
                           device float4 *morse_by_state [[buffer(4)]],
                           device atomic_uint *f_acc [[buffer(5)]],
                           device atomic_uint *nonfinite_flag [[buffer(6)]],
                           constant QBondedUniforms &qbu [[buffer(7)]],
                           uint ib [[thread_position_in_grid]]) {
    if (ib >= qbu.n_qbonds) {
        return;
    }
    GpuQBond b = bonds[ib];
    float3 r = disp(atoms[b.i], atoms[b.j]);
    float r2 = dot3(r, r);
    float len = sqrt(r2);
    float4 ms = float4(0.0f);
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
            float lam = qbu.lambdas[s];
            float x = st.amz * db;
            float fexp = exp(-x);
            // Cancellation-free `1 - exp(-x)` for small `|x|` and `1 - (1 - fexp)^2 = fexp * (2 - fexp)`
            // for large positive `x` (Morse far from equilibrium).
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
        } else {
            // Dissociated bond: neither factor nor gradient carries over.
            ms = float4(0.0f);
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
                          const device float4 *morse_by_state [[buffer(5)]],
                          device atomic_uint *f_acc [[buffer(6)]],
                          device atomic_uint *nonfinite_flag [[buffer(7)]],
                          constant QBondedUniforms &qbu [[buffer(8)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid < qbu.n_qangles) {
        GpuQAngle a = angles[tid];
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
        float dv = gamma * a.fk * da * a.lam;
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
        float gamma = 1.0f;
        if (u.couple_bond >= 0) {
            float4 ms = morse_by_state[u.state * qbu.n_qbonds + uint(u.couple_bond)];
            gamma = ms.x;
            long3 q_mb;
            if (f_quant3(ms.yzw * (u.ureyfk * (ru * ru)), q_mb)) {
                f_acc_add3(f_acc, u.bi, q_mb);
                f_acc_add3(f_acc, u.bj, -q_mb);
            } else {
                atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
            }
        }
        float lam = qbu.lambdas[u.state];
        if (lam != 0.0f && gamma != 0.0f) {
            float du = 2.0f * u.ureyfk * gamma * lam;
            float scale = u.ureyr0 == 0.0f ? du : du * ru / dik;
            long3 q_gk;
            if (f_quant3(scale * r, q_gk)) {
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
            float4 ms = morse_by_state[t.state * qbu.n_qbonds + uint(t.couple_bond)];
            gamma = ms.x;
            dmi = ms.yzw;
        }
        float dv = -(t.rmult * t.fk * sin_arg * gamma * t.lam);
        float dv_eff;
        if (qbu.qgpu_singularity != 0u) {
            if (fabs(sin_phi) < 1.0e-6f) {
                float c_sgn = (c < 0.0f) ? -1.0f : 1.0f;
                dv_eff = -(t.limit_k * gamma * t.lam * cos_arg * c_sgn) * sin_phi;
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
        GpuQImproper m = impropers[idx];
        float3 rji, rjk, rkl, rnj, rnk;
        float bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi;
        dihedral_geom(atoms[m.i], atoms[m.j], atoms[m.k], atoms[m.l],
                      rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi);
        float c = clamp_keep_nan(scp, -1.0f, 1.0f);
        float phi = atan2(sin_phi, c);
        float arg = phi - m.imp0;
        arg -= qbu.two_pi * round(arg / qbu.two_pi);
        float dv_raw = m.fk * arg;
        float pe = 0.5f * dv_raw * arg;
        float gamma = 1.0f;
        float3 dmi = float3(0.0f);
        if (m.couple_bond >= 0) {
            float4 ms = morse_by_state[m.state * qbu.n_qbonds + uint(m.couple_bond)];
            bool complement = m.couple_flag == 1u;
            gamma = complement ? (1.0f - ms.x) : ms.x;
            dmi = complement ? -ms.yzw : ms.yzw;
        }
        float dv = dv_raw * gamma * m.lam;
        float dv_eff = (fabs(sin_phi) < 1.0e-12f) ? (dv * (sin_phi / 1.0e-12f)) : dv;
        bool ok = dihedral_acc_wide(dv_eff, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv,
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
