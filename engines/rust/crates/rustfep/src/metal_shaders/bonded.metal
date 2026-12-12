
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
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

struct GpuTorsionGroup {
    uint i;
    uint j;
    uint k;
    uint l;
    uint term_start;
    uint term_end;
};

struct GpuTorsionTerm {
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

struct BondedUniforms {
    uint nbonds;
    uint nangles;
    uint ntors;
    uint nimps;
    uint angle_tid0;
    uint tors_tid0;
    uint imp_tid0;
    uint total_tids;
    uint angle_slot0;
    uint tors_slot0;
    uint imp_slot0;
    uint n_bonded_atoms;
    uint ff_type;
    uint qgpu_singularity;
    float two_pi;
    uint nbonds_true;
    uint ntors_groups;
    uint acc_tors_tid0;
    uint acc_imp_tid0;
    uint acc_total_tids;
};

static inline void sum3(thread float3 &h, thread float3 &l, float3 t) {
    float3 s = h + t;
    float3 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

// Displacement vector x_b - x_a from the split hi/lo position words.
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

// Explicit clamp that preserves NaN (unlike Metal's `clamp`/`min`/`max`).
static inline float clamp_keep_nan(float v, float lo, float hi) {
    if (v > hi) {
        return hi;
    } else if (v < lo) {
        return lo;
    }
    return v;
}

// Shared dihedral geometry. `sin_phi` is computed from the scalar triple
// product `dot(rjk, cross(rnj, rnk)) / (|rjk| |rnj| |rnk|)` so it keeps full
// 24-bit relative precision near phi = 0 and phi = ±pi.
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

// Blondel-Karplus singularity-free dihedral gradients: analytically equal to
// `bonded.rs`'s `(-1/sin phi) * brackets` without dividing by `sin phi` or
// cancelling near phi = 0 / ±pi. Decomposed into three exact equal-and-opposite
// pairs `(+fi, -fi)`, `(+s, -s)`, `(-fl, +fl)` so Newton's third law holds
// without f32 rounding drift.
static inline void dihedral_write(float dv_eff,
                                  float3 rji, float3 rjk, float3 rkl,
                                  float3 rnj, float3 rnk,
                                  float bj2inv, float bk2inv,
                                  float rjk2inv, float rjk_len,
                                  device packed_float3 *slots, uint s0) {
    float3 fi = (dv_eff * rjk_len * bj2inv) * rnj;
    float3 fl = -(dv_eff * rjk_len * bk2inv) * rnk;
    float ci = dot3(rji, rjk) * rjk2inv;
    float cl = dot3(rkl, rjk) * rjk2inv;
    float3 s = ci * fi + cl * fl;
    slots[s0] = packed_float3(fi);
    slots[s0 + 1u] = packed_float3(-fi);
    slots[s0 + 2u] = packed_float3(s);
    slots[s0 + 3u] = packed_float3(-s);
    slots[s0 + 4u] = packed_float3(-fl);
    slots[s0 + 5u] = packed_float3(fl);
}

kernel void bonded_terms(const device Atom *atoms [[buffer(0)]],
                         const device GpuBond *bonds [[buffer(1)]],
                         const device GpuAngle *angles [[buffer(2)]],
                         const device GpuTorsion *torsions [[buffer(3)]],
                         const device GpuImproper *impropers [[buffer(4)]],
                         device packed_float3 *slots [[buffer(5)]],
                         constant BondedUniforms &bu [[buffer(6)]],
#if WANT_ENERGIES
                         device float *tg_energies [[buffer(7)]],
                         uint tg_id [[threadgroup_position_in_grid]],
                         uint ltid [[thread_index_in_threadgroup]],
#endif
                         uint tid [[thread_position_in_grid]]) {
#if WANT_ENERGIES
    float eb = 0.0f, ea = 0.0f, et = 0.0f, ei = 0.0f;
#endif
    if (tid < bu.nbonds) {
        GpuBond b = bonds[tid];
        float3 r = disp(atoms[b.i], atoms[b.j]);
        float len = sqrt(dot3(r, r));
        float db = len - b.bnd0;
        float dv = b.fk * db / len;
        float3 fj = r * dv;
        uint s0 = 2u * tid;
        slots[s0] = packed_float3(-fj);
        slots[s0 + 1u] = packed_float3(fj);
#if WANT_ENERGIES
        float e_term = 0.5f * b.fk * (db * db);
        if (tid < bu.nbonds_true) {
            eb = e_term;
        } else {
            ea = e_term;
        }
#endif
    } else if (tid >= bu.angle_tid0 && tid < bu.angle_tid0 + bu.nangles) {
        uint idx = tid - bu.angle_tid0;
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
        float scp = dot3(rji, rjk) * bjiinv * bjkinv;
        float scp_force = scp;
        float limit = (bu.qgpu_singularity != 0u) ? 0.999f : 1.0f;
        scp = clamp_keep_nan(scp, -limit, limit);
        float angv = acos(scp);
        float da = angv - a.ang0;
        float dv = a.fk * da;
#if WANT_ENERGIES
        ea = 0.5f * a.fk * (da * da);
#endif
        float s = sqrt((1.0f - scp) * (1.0f + scp));
        float f1;
        float scp_use;
        if (bu.qgpu_singularity != 0u) {
            f1 = -1.0f / s;
            scp_use = scp_force;
        } else if (fabs(s) < 1.0e-12f) {
            f1 = -1.0e12f;
            scp_use = scp;
        } else {
            f1 = -1.0f / s;
            scp_use = scp;
        }
        float3 di = f1 * (rjk * bjiinv * bjkinv - scp_use * rji * bji2inv);
        float3 dk = f1 * (rji * bjiinv * bjkinv - scp_use * rjk * bjk2inv);
        float3 gi = dv * di;
        float3 gk = dv * dk;
        uint s0 = bu.angle_slot0 + 4u * idx;
        slots[s0] = packed_float3(gi);
        slots[s0 + 1u] = packed_float3(-gi);
        slots[s0 + 2u] = packed_float3(-gk);
        slots[s0 + 3u] = packed_float3(gk);
    } else if (tid >= bu.tors_tid0 && tid < bu.tors_tid0 + bu.ntors) {
        uint idx = tid - bu.tors_tid0;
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
#if WANT_ENERGIES
        et = t.fk * (1.0f + cos_arg) * t.paths;
#endif
        float dv = -(t.rmult_fk * sin_arg * t.paths);
        float dv_eff;
        if (bu.qgpu_singularity != 0u) {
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
        dihedral_write(dv_eff, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len,
                       slots, bu.tors_slot0 + 6u * idx);
    } else if (tid >= bu.imp_tid0 && tid < bu.imp_tid0 + bu.nimps) {
        uint idx = tid - bu.imp_tid0;
        GpuImproper m = impropers[idx];
        float3 rji, rjk, rkl, rnj, rnk;
        float bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi;
        dihedral_geom(atoms[m.i], atoms[m.j], atoms[m.k], atoms[m.l],
                      rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi);
        float c = clamp_keep_nan(scp, -1.0f, 1.0f);
        float dv_eff;
        if (bu.ff_type == 2u) {
            float s2 = 2.0f * sin_phi * c;
            float c2 = c * c - sin_phi * sin_phi;
            float sin_arg = s2 * m.phase_cos - c2 * m.phase_sin;
            float cos_arg = c2 * m.phase_cos + s2 * m.phase_sin;
#if WANT_ENERGIES
            ei = m.fk * (1.0f + cos_arg);
#endif
            float dv = -((2.0f * m.fk) * sin_arg);
            if (bu.qgpu_singularity != 0u) {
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
            arg -= bu.two_pi * round(arg / bu.two_pi);
            float dv = m.fk * arg;
#if WANT_ENERGIES
            ei = 0.5f * dv * arg;
#endif
            if (fabs(sin_phi) < 1.0e-12f) {
                dv_eff = dv * (sin_phi / 1.0e-12f);
            } else {
                dv_eff = dv;
            }
        }
        dihedral_write(dv_eff, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len,
                       slots, bu.imp_slot0 + 6u * idx);
    }
#if WANT_ENERGIES
    threadgroup float sh_e[256u * 4u];
    sh_e[4u * ltid + 0u] = eb;
    sh_e[4u * ltid + 1u] = ea;
    sh_e[4u * ltid + 2u] = et;
    sh_e[4u * ltid + 3u] = ei;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid < 4u) {
        float h = 0.0f;
        float l = 0.0f;
        for (uint k = 0u; k < 256u; k++) {
            float t = sh_e[4u * k + ltid];
            float s = h + t;
            float b = s - h;
            l += (h - (s - b)) + (t - b);
            h = s;
        }
        device float *dst = tg_energies + 8u * tg_id;
        dst[ltid] = h;
        dst[4u + ltid] = l;
    }
#endif
}

kernel void bonded_reduce(const device uint *atom_offsets [[buffer(0)]],
                          const device uint *atom_slots [[buffer(1)]],
                          const device packed_float3 *slots [[buffer(2)]],
                          device float *out [[buffer(3)]],
                          constant BondedUniforms &bu [[buffer(4)]],
                          uint a [[thread_position_in_grid]]) {
    if (a >= bu.n_bonded_atoms) {
        return;
    }
    uint p0 = atom_offsets[a];
    uint p1 = atom_offsets[a + 1u];
    float3 gh = float3(0.0f), gl = float3(0.0f);
    for (uint p = p0; p < p1; p++) {
        sum3(gh, gl, float3(slots[atom_slots[p]]));
    }
    device float *r = out + 8u * a;
    r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
    r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    r[6] = 0.0f; r[7] = 0.0f;
}

static inline void dihedral_geom_fast(Atom ai, Atom aj, Atom ak, Atom al,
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
    float bjinv = rsqrt(dot3(rnj, rnj));
    float bkinv = rsqrt(dot3(rnk, rnk));
    bj2inv = bjinv * bjinv;
    bk2inv = bkinv * bkinv;
    float rjk2 = dot3(rjk, rjk);
    float rjkinv = rsqrt(rjk2);
    rjk2inv = rjkinv * rjkinv;
    rjk_len = rjk2 * rjkinv;
    float bb = bjinv * bkinv;
    scp = dot3(rnj, rnk) * bb;
    float sign_v = dot3(rjk, cross3(rnj, rnk));
    sin_phi = sign_v * bb * rjkinv;
}

constant float B_ACC_SCALE = 268435456.0f;
constant float B_ACC_MAX = 1.0e9f;
// Fast 32-bit signed fixed-point accumulator (scale 2^17 = 131072, 1 LSB = 7.63e-6 kcal/mol/A,
// range +/-16384 kcal/mol/A): 1 single hardware atomic per component with exact zero net force;
// forces with |v| > 256 spill into the 64-bit split `f_acc` buffer so overflow never occurs.
constant float B32_SCALE = 131072.0f;
constant float B32_LIM = 256.0f;

static inline bool b32_quant3(float3 v, thread int3 &q) {
    if (!(isfinite(v.x) && isfinite(v.y) && isfinite(v.z)
          && fabs(v.x) <= B32_LIM && fabs(v.y) <= B32_LIM && fabs(v.z) <= B32_LIM)) {
        return false;
    }
    q = int3(int(rint(v.x * B32_SCALE)),
             int(rint(v.y * B32_SCALE)),
             int(rint(v.z * B32_SCALE)));
    return true;
}

static inline void b32_add3(device atomic_int *f_acc32, uint atom, int3 q) {
    uint base = 3u * atom;
    if (q.x != 0) atomic_fetch_add_explicit(f_acc32 + base + 0u, q.x, memory_order_relaxed);
    if (q.y != 0) atomic_fetch_add_explicit(f_acc32 + base + 1u, q.y, memory_order_relaxed);
    if (q.z != 0) atomic_fetch_add_explicit(f_acc32 + base + 2u, q.z, memory_order_relaxed);
}

static inline bool b_quant3(float3 v, thread long3 &q) {
    if (!(isfinite(v.x) && isfinite(v.y) && isfinite(v.z)
          && fabs(v.x) <= B_ACC_MAX && fabs(v.y) <= B_ACC_MAX && fabs(v.z) <= B_ACC_MAX)) {
        return false;
    }
    q = long3(long(rint(v.x * B_ACC_SCALE)),
              long(rint(v.y * B_ACC_SCALE)),
              long(rint(v.z * B_ACC_SCALE)));
    return true;
}

static inline void b_acc_add1(device atomic_uint *f_acc, uint idx, long q) {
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

static inline void b_acc_add3(device atomic_uint *f_acc, uint atom, long3 q) {
    uint base = 3u * atom;
    b_acc_add1(f_acc, base + 0u, q.x);
    b_acc_add1(f_acc, base + 1u, q.y);
    b_acc_add1(f_acc, base + 2u, q.z);
}

__attribute__((noinline))
static void b_spill_bond(float3 fj,
                         uint bi,
                         uint bj,
                         device atomic_uint *f_acc,
                         device atomic_uint *err_flag) {
    long3 q_fj;
    if (!b_quant3(fj, q_fj)) {
        atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);
    } else {
        b_acc_add3(f_acc, bi, -q_fj);
        b_acc_add3(f_acc, bj, q_fj);
    }
}

__attribute__((noinline))
static void b_spill_angle(float3 gi,
                          float3 gk,
                          uint ai,
                          uint aj,
                          uint ak,
                          device atomic_uint *f_acc,
                          device atomic_uint *err_flag) {
    long3 q_gi, q_gk;
    if (!(b_quant3(gi, q_gi) && b_quant3(gk, q_gk))) {
        atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);
    } else {
        b_acc_add3(f_acc, ai, q_gi);
        b_acc_add3(f_acc, aj, -(q_gi + q_gk));
        b_acc_add3(f_acc, ak, q_gk);
    }
}

__attribute__((noinline))
static void b_spill_dihedral(float3 fi,
                             float3 s,
                             float3 fl,
                             uint ai,
                             uint aj,
                             uint ak,
                             uint al,
                             device atomic_uint *f_acc,
                             device atomic_uint *err_flag) {
    long3 q_fi, q_s, q_fl;
    if (!(b_quant3(fi, q_fi) && b_quant3(s, q_s) && b_quant3(fl, q_fl))) {
        atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);
        return;
    }
    b_acc_add3(f_acc, ai, q_fi);
    b_acc_add3(f_acc, aj, q_s - q_fi);
    b_acc_add3(f_acc, ak, -q_s - q_fl);
    b_acc_add3(f_acc, al, q_fl);
}

static inline void dihedral_acc(float dv_eff,
                                float3 rji, float3 rjk, float3 rkl,
                                float3 rnj, float3 rnk,
                                float bj2inv, float bk2inv,
                                float rjk2inv, float rjk_len,
                                uint ai, uint aj, uint ak, uint al,
                                device atomic_int *f_acc32,
                                device atomic_uint *f_acc,
                                device atomic_uint *err_flag) {
    float3 fi = (dv_eff * rjk_len * bj2inv) * rnj;
    float3 fl = -(dv_eff * rjk_len * bk2inv) * rnk;
    float ci = dot3(rji, rjk) * rjk2inv;
    float cl = dot3(rkl, rjk) * rjk2inv;
    float3 s = ci * fi + cl * fl;
    int3 q32_fi, q32_s, q32_fl;
    if (b32_quant3(fi, q32_fi) && b32_quant3(s, q32_s) && b32_quant3(fl, q32_fl)) {
        b32_add3(f_acc32, ai, q32_fi);
        b32_add3(f_acc32, aj, q32_s - q32_fi);
        b32_add3(f_acc32, ak, -q32_s - q32_fl);
        b32_add3(f_acc32, al, q32_fl);
        return;
    }
    b_spill_dihedral(fi, s, fl, ai, aj, ak, al, f_acc, err_flag);
}

static inline void sum1_ds(thread float &h, thread float &l, float t) {
    float s = h + t;
    float b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

// Direct 32-bit fixed-point (with 64-bit `f_acc` spillover) solute bonded kernel for
// the full-GPU / resident path, compiled with `Safe` + `Fast` math functions:
// merged multi-Fourier torsion groups, 1 hardware atomic per component on normal
// forces, exact zero net force.
kernel void bonded_terms_acc(const device Atom *atoms [[buffer(0)]],
                             const device GpuBond *bonds [[buffer(1)]],
                             const device GpuAngle *angles [[buffer(2)]],
                             const device GpuTorsionGroup *tors_groups [[buffer(3)]],
                             const device GpuImproper *impropers [[buffer(4)]],
                             device atomic_uint *f_acc [[buffer(5)]],
                             device atomic_uint *err_flag [[buffer(6)]],
                             constant BondedUniforms &bu [[buffer(7)]],
                             device atomic_int *f_acc32 [[buffer(8)]],
                             const device GpuTorsionTerm *tors_terms [[buffer(9)]],
#if WANT_ENERGIES
                             device float *tg_energies [[buffer(10)]],
                             uint tg_id [[threadgroup_position_in_grid]],
                             uint ltid [[thread_index_in_threadgroup]],
                             ushort simd_lane [[thread_index_in_simdgroup]],
                             ushort simd_id [[simdgroup_index_in_threadgroup]],
#endif
                             uint tid [[thread_position_in_grid]]) {
#if WANT_ENERGIES
    float eb = 0.0f, ea = 0.0f, et = 0.0f, ei = 0.0f;
#endif
    if (tid < bu.nbonds) {
        GpuBond b = bonds[tid];
        float3 r = disp(atoms[b.i], atoms[b.j]);
        float r2 = dot3(r, r);
        float ir = rsqrt(r2);
        float len = r2 * ir;
        float db = len - b.bnd0;
        float dv = b.fk * db * ir;
        float3 fj = r * dv;
        int3 q32;
        if (b32_quant3(fj, q32)) {
            b32_add3(f_acc32, b.i, -q32);
            b32_add3(f_acc32, b.j, q32);
        } else {
            b_spill_bond(fj, b.i, b.j, f_acc, err_flag);
        }
#if WANT_ENERGIES
        float e_term = 0.5f * b.fk * (db * db);
        if (tid < bu.nbonds_true) {
            eb = e_term;
        } else {
            ea = e_term;
        }
#endif
    } else if (tid >= bu.angle_tid0 && tid < bu.angle_tid0 + bu.nangles) {
        uint idx = tid - bu.angle_tid0;
        GpuAngle a = angles[idx];
        Atom ai = atoms[a.i];
        Atom aj = atoms[a.j];
        Atom ak = atoms[a.k];
        float3 rji = disp(aj, ai);
        float3 rjk = disp(aj, ak);
        float bjiinv = rsqrt(dot3(rji, rji));
        float bjkinv = rsqrt(dot3(rjk, rjk));
        float bji2inv = bjiinv * bjiinv;
        float bjk2inv = bjkinv * bjkinv;
        float scp = dot3(rji, rjk) * bjiinv * bjkinv;
        float scp_force = scp;
        float limit = (bu.qgpu_singularity != 0u) ? 0.999f : 1.0f;
        scp = clamp_keep_nan(scp, -limit, limit);
        float angv = acos(scp);
        float da = angv - a.ang0;
        float dv = a.fk * da;
#if WANT_ENERGIES
        ea = 0.5f * a.fk * (da * da);
#endif
        float s2 = (1.0f - scp) * (1.0f + scp);
        float f1;
        float scp_use;
        if (bu.qgpu_singularity != 0u) {
            f1 = -rsqrt(s2);
            scp_use = scp_force;
        } else {
            float s = sqrt(s2);
            if (fabs(s) < 1.0e-12f) {
                f1 = -1.0e12f;
            } else {
                f1 = -1.0f / s;
            }
            scp_use = scp;
        }
        float3 di = f1 * (rjk * bjiinv * bjkinv - scp_use * rji * bji2inv);
        float3 dk = f1 * (rji * bjiinv * bjkinv - scp_use * rjk * bjk2inv);
        float3 gi = dv * di;
        float3 gk = dv * dk;
        int3 q32_gi, q32_gk;
        if (b32_quant3(gi, q32_gi) && b32_quant3(gk, q32_gk)) {
            b32_add3(f_acc32, a.i, q32_gi);
            b32_add3(f_acc32, a.j, -(q32_gi + q32_gk));
            b32_add3(f_acc32, a.k, q32_gk);
        } else {
            b_spill_angle(gi, gk, a.i, a.j, a.k, f_acc, err_flag);
        }
    } else if (tid >= bu.acc_tors_tid0 && tid < bu.acc_tors_tid0 + bu.ntors_groups) {
        uint idx = tid - bu.acc_tors_tid0;
        GpuTorsionGroup g = tors_groups[idx];
        float3 rji, rjk, rkl, rnj, rnk;
        float bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi;
        dihedral_geom_fast(atoms[g.i], atoms[g.j], atoms[g.k], atoms[g.l],
                           rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi);
        float c = clamp_keep_nan(scp, -1.0f, 1.0f);
        float dv_tot = 0.0f;
        bool has_phi = false;
        float phi = 0.0f;
        for (uint ti = g.term_start; ti < g.term_end; ti++) {
            GpuTorsionTerm t = tors_terms[ti];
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
                if (!has_phi) {
                    phi = atan2(sin_phi, c);
                    has_phi = true;
                }
                float arg = t.rmult * phi - t.deltor;
                sin_arg = sin(arg);
                cos_arg = cos(arg);
            }
#if WANT_ENERGIES
            et += t.fk * (1.0f + cos_arg) * t.paths;
#endif
            float dv = -(t.rmult_fk * sin_arg * t.paths);
            float dv_eff;
            if (bu.qgpu_singularity != 0u) {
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
            dv_tot += dv_eff;
        }
        dihedral_acc(dv_tot, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len,
                     g.i, g.j, g.k, g.l, f_acc32, f_acc, err_flag);
    } else if (tid >= bu.acc_imp_tid0 && tid < bu.acc_imp_tid0 + bu.nimps) {
        uint idx = tid - bu.acc_imp_tid0;
        GpuImproper m = impropers[idx];
        float3 rji, rjk, rkl, rnj, rnk;
        float bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi;
        dihedral_geom_fast(atoms[m.i], atoms[m.j], atoms[m.k], atoms[m.l],
                           rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len, scp, sin_phi);
        float c = clamp_keep_nan(scp, -1.0f, 1.0f);
        float dv_eff;
        if (bu.ff_type == 2u) {
            float s2 = 2.0f * sin_phi * c;
            float c2 = c * c - sin_phi * sin_phi;
            float sin_arg = s2 * m.phase_cos - c2 * m.phase_sin;
            float cos_arg = c2 * m.phase_cos + s2 * m.phase_sin;
#if WANT_ENERGIES
            ei = m.fk * (1.0f + cos_arg);
#endif
            float dv = -((2.0f * m.fk) * sin_arg);
            if (bu.qgpu_singularity != 0u) {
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
            arg -= bu.two_pi * round(arg / bu.two_pi);
            float dv = m.fk * arg;
#if WANT_ENERGIES
            ei = 0.5f * dv * arg;
#endif
            if (fabs(sin_phi) < 1.0e-12f) {
                dv_eff = dv * (sin_phi / 1.0e-12f);
            } else {
                dv_eff = dv;
            }
        }
        dihedral_acc(dv_eff, rji, rjk, rkl, rnj, rnk, bj2inv, bk2inv, rjk2inv, rjk_len,
                     m.i, m.j, m.k, m.l, f_acc32, f_acc, err_flag);
    }
#if WANT_ENERGIES
    threadgroup float sh_eh[8u * 4u];
    threadgroup float sh_el[8u * 4u];
    float h0 = eb, l0 = 0.0f;
    float h1 = ea, l1 = 0.0f;
    float h2 = et, l2 = 0.0f;
    float h3 = ei, l3 = 0.0f;
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float oh0 = simd_shuffle_down(h0, off), ol0 = simd_shuffle_down(l0, off);
        sum1_ds(h0, l0, oh0); l0 += ol0;
        float oh1 = simd_shuffle_down(h1, off), ol1 = simd_shuffle_down(l1, off);
        sum1_ds(h1, l1, oh1); l1 += ol1;
        float oh2 = simd_shuffle_down(h2, off), ol2 = simd_shuffle_down(l2, off);
        sum1_ds(h2, l2, oh2); l2 += ol2;
        float oh3 = simd_shuffle_down(h3, off), ol3 = simd_shuffle_down(l3, off);
        sum1_ds(h3, l3, oh3); l3 += ol3;
    }
    if (simd_lane == 0u) {
        sh_eh[4u * simd_id + 0u] = h0; sh_el[4u * simd_id + 0u] = l0;
        sh_eh[4u * simd_id + 1u] = h1; sh_el[4u * simd_id + 1u] = l1;
        sh_eh[4u * simd_id + 2u] = h2; sh_el[4u * simd_id + 2u] = l2;
        sh_eh[4u * simd_id + 3u] = h3; sh_el[4u * simd_id + 3u] = l3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid < 4u) {
        float h = 0.0f;
        float l = 0.0f;
        for (uint k = 0u; k < 8u; k++) {
            sum1_ds(h, l, sh_eh[4u * k + ltid]);
            l += sh_el[4u * k + ltid];
        }
        device float *dst = tg_energies + 8u * tg_id;
        dst[ltid] = h;
        dst[4u + ltid] = l;
    }
#endif
}
