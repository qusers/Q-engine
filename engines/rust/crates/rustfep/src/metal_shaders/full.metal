
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
};

struct LrfCentre {
    packed_float3 hi;
    float phi0_hi;
    packed_float3 lo;
    float phi0_lo;
};

struct FixAtom {
    packed_float3 xtop_hi;
    float fk;
    packed_float3 xtop_lo;
    uint flags;
};

struct AuxQq {
    uint i;
    uint j;
    uint slot_i;
    uint slot_j;
    float c12;
    float c6;
    float rlj2;
    float inv_rlj;
    float k_rep;
    float k_att;
    float qq;
    float rq2;
    float inv_rq;
    float k_el;
    float lam;
    uint overlap_active;
};

struct AuxPos {
    uint atom;
    uint slot;
    packed_float3 x0_hi;
    float fk_x;
    packed_float3 x0_lo;
    float fk_y;
    float fk_z;
    uint pad;
};

struct AuxDist {
    uint i;
    uint j;
    uint slot_i;
    uint slot_j;
    float d1;
    float d2;
    float fk_w;
    uint pad;
};

struct AuxAngle {
    uint i;
    uint j;
    uint k;
    uint slot_i;
    uint slot_j0;
    uint slot_j1;
    uint slot_k;
    float ang_rad;
    float fk_w;
    uint pad;
};

struct AuxWall {
    uint atom;
    uint slot;
    float dw;
    float fk;
    float am;
    float dm;
};

struct AuxUniforms {
    uint n_qq;
    uint n_pos;
    uint n_dist;
    uint n_angle;
    uint n_wall;
    uint pos_tid0;
    uint dist_tid0;
    uint angle_tid0;
    uint wall_tid0;
    uint total_tids;
    uint term_mask;
    uint pad0;
    packed_float3 xwcent_hi;
    float pad1;
    packed_float3 xwcent_lo;
    float pad2;
};

struct GpuShell {
    float rout;
    float dr;
    float cstb;
    float avtheta;
    float avn_insh;
    float theta_corr;
    uint n_insh;
    float energy;
};

struct WpolUniforms {
    uint nwat;
    uint nat_solute;
    uint nsh;
    uint istep;
    uint wpol_frozen;
    float fkwpol;
    float pi_f32;
    float inner;
    packed_float3 xwcent_hi;
    float pad1;
    packed_float3 xwcent_lo;
    float pad2;
    float rout[16];
};

struct GpuThermoState {
    float tscale_solute_hi;
    float tscale_solute_lo;
    float tscale_solvent_hi;
    float tscale_solvent_lo;
    float tscale_excl_hi;
    float tscale_excl_lo;
    float last_tfree_hi;
    float last_tfree_lo;
    float r_eff_hi;
    float r_eff_lo;
    uint pad0;
    uint pad1;
};

struct AtomMeta {
    float winv;
    float mass_hi;
    float mass_lo;
    uint group_flags;
};

struct IntegratorUniforms {
    uint natom;
    uint nat_solute;
    uint n_tg;
    uint has_constraints;
    uint split_excl;
    uint separate_scaling;
    uint detail_temps;
    uint excl_thermo_separate;
    uint has_excl_dof;
    uint has_fk_wsphere;
    uint bonded_active;
    uint bonded_num_tg;
    uint combine_num_tg;
    uint wpol_active;
    uint nsh;
    uint pad0;
    float dt_hi;
    float dt_lo;
    float ratio_hi;
    float ratio_lo;
    float temp0_hi;
    float temp0_lo;
    float ekinmax_hi;
    float ekinmax_lo;
    float rwat_hi;
    float rwat_lo;
    float fk_wsphere_hi;
    float fk_wsphere_lo;
    float boltz;
    float ndegf;
    float ndegfree;
    float ndegfree_solute;
    float ndegfree_solvent;
    float ndeg_excl;
    float inv_dt_hi;
    float inv_dt_lo;
};

struct CombineUniforms {
    uint natom;
    uint nat_solute;
    uint n_bonded_atoms;
    uint pairs_active;
    uint bonded_active;
    uint q_active;
    uint aux_active;
    uint has_lrf;
    uint fix_active;
    uint wpol_active;
    float r_eff_hi;
    float r_eff_lo;
    float fk_wsphere;
    float dwmz;
    float awmz;
    uint use_thermo_reff;
    packed_float3 xwcent_hi;
    float pad1;
    packed_float3 xwcent_lo;
    float pad2;
};

static inline void sum1(thread float &h, thread float &l, float t) {
    float s = h + t;
    float b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

// Kahan compensated accumulation (4 vector ops vs TwoSum's 6; contains only
// additions/subtractions so FMA contraction cannot disturb compensation).
static inline void kahan3(thread float3 &h, thread float3 &c, float3 t) {
    float3 y = t - c;
    float3 s = h + y;
    c = (s - h) - y;
    h = s;
}

static inline void sum3(thread float3 &h, thread float3 &l, float3 t) {
    float3 s = h + t;
    float3 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

static inline float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline float3 disp(Atom a, Atom b) {
    return (float3(b.hi) - float3(a.hi)) + (float3(b.lo) - float3(a.lo));
}

static inline float clamp_keep_nan(float v, float lo, float hi) {
    if (v > hi) {
        return hi;
    } else if (v < lo) {
        return lo;
    }
    return v;
}

// Double-single (hi + lo) IEEE-754 arithmetic for radial/wall `b - r_eff`.
struct Ds {
    float hi;
    float lo;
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

static inline Ds ds_sqrt(Ds a) {
    if (a.hi <= 0.0f) {
        return Ds{0.0f, 0.0f};
    }
    float x = sqrt(a.hi);
    Ds x2 = two_prod(x, x);
    Ds rem = ds_sub(a, x2);
    float corr = (rem.hi + rem.lo) / (2.0f * x);
    return two_sum(x, corr);
}

struct Ds3 {
    Ds x;
    Ds y;
    Ds z;
};

static inline Ds ds_neg(Ds a) {
    return Ds{-a.hi, -a.lo};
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

static inline bool ds_gt(Ds a, Ds b) {
    Ds d = ds_sub(a, b);
    return (d.hi > 0.0f) || (d.hi == 0.0f && d.lo > 0.0f);
}

static inline bool ds_isfinite(Ds a) {
    return isfinite(a.hi) && isfinite(a.lo);
}

static inline Ds3 ds3_from_atom(Atom a) {
    float3 h = float3(a.hi);
    float3 l = float3(a.lo);
    return Ds3{Ds{h.x, l.x}, Ds{h.y, l.y}, Ds{h.z, l.z}};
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

// Fast exact f32-prefiltered water polarisation shell classification and
// monotone orientation ranking key with on-demand double-single (~48-bit)
// fallback near shell boundaries (`<= 1e-3 * max(1, rc)`) and near rank ties.
// Matches CPU `SphereRestraints::watpol` (restraints.rs) to `< 1e-13 A` in
// radius and `< 2e-14 rad` in angle across `[0, pi]`:
//   - `hemi == 0` (`scp >= 0`, `theta in [0, pi/2]`): `key = |u - v|^2 = 4 sin^2(theta/2)`
//   - `hemi == 1` (`scp <  0`, `theta in (pi/2, pi]`): `key = -|u + v|^2 = -4 cos^2(theta/2)`
// Cold exact double-single shell classification fallback for waters inside the
// conservative f32 radial guard band. Out-of-line so `watpol_shells` stays lean.
__attribute__((noinline))
static int wpol_classify_ds_fallback(const device Atom *atoms,
                                     constant WpolUniforms &wu,
                                     Ds3 xwcent_ds,
                                     uint is,
                                     uint o,
                                     Atom ao,
                                     thread uint &out_s_idx) {
    Ds3 ao_ds = ds3_from_atom(ao);
    Ds3 rcu_ds = ds3_sub(ao_ds, xwcent_ds);
    Ds rc2_ds = ds3_dot(rcu_ds, rcu_ds);
    if (!(ds_isfinite(rc2_ds) && rc2_ds.hi > 0.0f)) {
        return -2;
    }
    Ds rc_ds = ds_sqrt(rc2_ds);
    if (!(ds_isfinite(rc_ds) && rc_ds.hi > 0.0f)) {
        return -2;
    }
    if (!ds_gt(rc_ds, Ds{wu.inner, 0.0f})) {
        if (is == 0u) {
            Atom h1 = atoms[o + 1u];
            Atom h2 = atoms[o + 2u];
            float3 rmu_f = (float3(h1.hi) + float3(h2.hi) - 2.0f * float3(ao.hi))
                         + (float3(h1.lo) + float3(h2.lo) - 2.0f * float3(ao.lo));
            float rm2_f = dot3(rmu_f, rmu_f);
            if (!(isfinite(rm2_f) && rm2_f > 0.0f)) {
                return -2;
            }
        }
        return -1;
    }
    uint s = wu.nsh;
    while (s >= 2u && ds_gt(rc_ds, Ds{wu.rout[s - 1u], 0.0f})) {
        s -= 1u;
    }
    out_s_idx = s - 1u;
    return 0;
}

// Fast exact-prefiltered shell classification and f32 monotone orientation key.
// Emits a single monotone `out_key` in [-2, 2] (`-2` at theta=0, `0` at pi/2,
// `+2` at pi) with error <= 1.2e-6 everywhere so Step 3 needs only 1 TG load
// and 1 comparison per water outside the 1.6e-5f Ds guard band.
// Returns `0` = not in shell `is` (healthy), `1` = in shell `is` (outputs set),
// `-1` = inner/fixed water (only zeroed by `is == 0`), `-2` = pre-shell nonfinite
// (only zeroed by `is == 0`), `-3` = in-shell nonfinite (zeroed by owning shell `is`).
static inline int wpol_classify_and_key_fast(const device Atom *atoms,
                                             const device FixAtom *fix_atoms,
                                             constant WpolUniforms &wu,
                                             Ds3 xwcent_ds,
                                             uint is,
                                             uint iw,
                                             thread uint &out_packed_iw,
                                             thread float &out_key) {
    uint o = wu.nat_solute + 3u * iw;
    if ((fix_atoms[o].flags & 1u) != 0u) {
        return -1;
    }
    Atom ao = atoms[o];
    float3 rcu_f = (float3(ao.hi) - float3(wu.xwcent_hi))
                 + (float3(ao.lo) - float3(wu.xwcent_lo));
    float rc2_f = dot3(rcu_f, rcu_f);
    if (!(isfinite(rc2_f) && rc2_f > 0.0f)) {
        return -2;
    }
    float rc_f = sqrt(rc2_f);
    if (!(isfinite(rc_f) && rc_f > 0.0f)) {
        return -2;
    }
    // Conservative guard band (>= 200x worst-case f32 error on `rc_f`):
    // outside this band f32 shell membership is mathematically identical to Ds.
    float guard = 1.0e-4f * max(1.0f, rc_f);
    bool near_bd = fabs(rc_f - wu.inner) <= guard;
    for (uint sb = 1u; sb < wu.nsh; sb++) {
        if (fabs(rc_f - wu.rout[sb]) <= guard) {
            near_bd = true;
        }
    }
    uint s_idx = 0u;
    if (!near_bd) {
        if (rc_f <= wu.inner) {
            if (is == 0u) {
                Atom h1 = atoms[o + 1u];
                Atom h2 = atoms[o + 2u];
                float3 rmu_f = (float3(h1.hi) + float3(h2.hi) - 2.0f * float3(ao.hi))
                             + (float3(h1.lo) + float3(h2.lo) - 2.0f * float3(ao.lo));
                float rm2_f = dot3(rmu_f, rmu_f);
                if (!(isfinite(rm2_f) && rm2_f > 0.0f)) {
                    return -2;
                }
            }
            return -1;
        }
        uint s = wu.nsh;
        while (s >= 2u && rc_f > wu.rout[s - 1u]) {
            s -= 1u;
        }
        s_idx = s - 1u;
    } else {
        int rc_ds = wpol_classify_ds_fallback(atoms, wu, xwcent_ds, is, o, ao, s_idx);
        if (rc_ds != 0) {
            return rc_ds;
        }
    }
    if (s_idx != is) {
        return 0;
    }

    Atom h1 = atoms[o + 1u];
    Atom h2 = atoms[o + 2u];
    float3 rmu_f = (float3(h1.hi) + float3(h2.hi) - 2.0f * float3(ao.hi))
                 + (float3(h1.lo) + float3(h2.lo) - 2.0f * float3(ao.lo));
    float rm2_f = dot3(rmu_f, rmu_f);
    if (!(isfinite(rm2_f) && rm2_f > 0.0f)) {
        return -3;
    }
    float rm_f = sqrt(rm2_f);
    if (!(isfinite(rm_f) && rm_f > 0.0f)) {
        return -3;
    }
    float3 u_f = rmu_f / rm_f;
    float3 v_f = rcu_f / rc_f;
    float scp_f = dot3(u_f, v_f);
    if (!isfinite(scp_f)) {
        return -3;
    }
    uint hemi = (scp_f < 0.0f) ? 1u : 0u;
    float skey;
    if (hemi == 0u) {
        float3 d = u_f - v_f;
        skey = dot3(d, d) - 2.0f;
    } else {
        float3 d = u_f + v_f;
        skey = 2.0f - dot3(d, d);
    }
    if (!isfinite(skey)) {
        return -3;
    }
    out_packed_iw = iw | (hemi << 31u);
    out_key = skey;
    return 1;
}

// On-demand exact double-single (~48-bit) orientation key for resolving near-ties
// in Step 3. Kept out-of-line so the O(n_insh^2) rank loop stays register-light.
__attribute__((noinline))
static void wpol_exact_ds_key(const device Atom *atoms,
                              uint o,
                              Ds3 xwcent_ds,
                              thread uint &out_hemi,
                              thread Ds &out_key) {
    Ds3 ao_ds = ds3_from_atom(atoms[o]);
    Ds3 h1_ds = ds3_from_atom(atoms[o + 1u]);
    Ds3 h2_ds = ds3_from_atom(atoms[o + 2u]);
    Ds3 rcu_ds = ds3_sub(ao_ds, xwcent_ds);
    Ds3 rmu_ds = ds3_sub(ds3_add(h1_ds, h2_ds), ds3_add(ao_ds, ao_ds));
    Ds one = Ds{1.0f, 0.0f};
    Ds3 u_ds = ds3_scale(rmu_ds, ds_div(one, ds_sqrt(ds3_dot(rmu_ds, rmu_ds))));
    Ds3 v_ds = ds3_scale(rcu_ds, ds_div(one, ds_sqrt(ds3_dot(rcu_ds, rcu_ds))));
    Ds scp_ds = ds3_dot(u_ds, v_ds);
    out_hemi = (scp_ds.hi < 0.0f || (scp_ds.hi == 0.0f && scp_ds.lo < 0.0f)) ? 1u : 0u;
    if (out_hemi == 0u) {
        Ds3 d = ds3_sub(u_ds, v_ds);
        out_key = ds3_dot(d, d);
    } else {
        Ds3 d = ds3_add(u_ds, v_ds);
        out_key = ds_neg(ds3_dot(d, d));
    }
}

// Exact total order on `(hemisphere, Ds key, iw)` matching CPU selection sort
// (`tdum[jw] < tmin`, first/smallest `iw` wins on exact tie).
static inline bool wpol_key_less(uint ha, Ds ka, uint iwa,
                                 uint hb, Ds kb, uint iwb) {
    if (ha != hb) {
        return ha < hb;
    }
    Ds d = ds_sub(ka, kb);
    if (d.hi != 0.0f || d.lo != 0.0f) {
        return (d.hi < 0.0f) || (d.hi == 0.0f && d.lo < 0.0f);
    }
    return iwa < iwb;
}

static inline float gapsys_lj_dv(float r2, float ir2, float ir,
                                 float c12, float c6, float rlj2, float inv_rlj,
                                 float k_rep, float k_att) {
    if (c12 == 0.0f && c6 == 0.0f) {
        return 0.0f;
    }
    if (r2 < rlj2) {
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

static inline float gapsys_el_dv_pre(float r2, float ir2, float ir,
                                     float qq, float rq2, float inv_rq, float k_el) {
    if (qq == 0.0f) {
        return 0.0f;
    }
    if (r2 < rq2) {
        float u_s = 1.0f - (r2 * ir) * inv_rq;
        if (u_s < 0.0f) {
            u_s = 0.0f;
        }
        return -(1.0f + 2.0f * u_s) * k_el * ir;
    }
    return -(qq * ir) * ir2;
}

constant float F_ACC_SCALE = 268435456.0f;
constant float F_ACC_INV = 1.0f / 268435456.0f;
constant float Q_F_ACC_INV = 1.0f / 34359738368.0f;
constant float F_ACC_MAX = 1.0e9f;
constant float F_ACC32_INV = 1.0f / 131072.0f;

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

// Phase 1 auxiliary terms: Gapsys Q-Q/Q-solute-in-qq and input restraints,
// accumulated directly into the shared 64-bit split fixed-point `f_acc` buffer.
kernel void aux_terms(const device Atom *atoms [[buffer(0)]],
                      const device AuxQq *qqs [[buffer(1)]],
                      const device AuxPos *poses [[buffer(2)]],
                      const device AuxDist *dists [[buffer(3)]],
                      const device AuxAngle *angles [[buffer(4)]],
                      const device AuxWall *walls [[buffer(5)]],
                      device atomic_uint *f_acc [[buffer(6)]],
                      device atomic_uint *nonfinite_flag [[buffer(7)]],
                      constant AuxUniforms &au [[buffer(8)]],
                      uint tid [[thread_position_in_grid]]) {
    if (tid < au.n_qq) {
        AuxQq t = qqs[tid];
        if ((au.term_mask & 1u) == 0u) {
            return;
        }
        float3 dx = disp(atoms[t.i], atoms[t.j]);
        float r2 = dot3(dx, dx);
        if (!(r2 > 0.0f)) {
            if (t.overlap_active != 0u) {
                atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
            }
            return;
        }
        float ir2 = 1.0f / r2;
        float ir = sqrt(ir2);
        float dv_lj = gapsys_lj_dv(r2, ir2, ir, t.c12, t.c6, t.rlj2, t.inv_rlj,
                                   t.k_rep, t.k_att);
        float dv_el = gapsys_el_dv_pre(r2, ir2, ir, t.qq, t.rq2, t.inv_rq, t.k_el);
        float3 f = ((dv_lj + dv_el) * t.lam) * dx;
        long3 qf;
        if (!f_quant3(f, qf)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        } else {
            f_acc_add3(f_acc, t.i, -qf);
            f_acc_add3(f_acc, t.j, qf);
        }
    } else if (tid >= au.pos_tid0 && tid < au.pos_tid0 + au.n_pos) {
        uint idx = tid - au.pos_tid0;
        AuxPos p = poses[idx];
        if ((au.term_mask & 2u) == 0u) {
            return;
        }
        Atom a = atoms[p.atom];
        float3 dr = (float3(a.hi) - float3(p.x0_hi)) + (float3(a.lo) - float3(p.x0_lo));
        float3 g = float3(p.fk_x, p.fk_y, p.fk_z) * dr;
        long3 qg;
        if (!f_quant3(g, qg)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        } else {
            f_acc_add3(f_acc, p.atom, qg);
        }
    } else if (tid >= au.dist_tid0 && tid < au.dist_tid0 + au.n_dist) {
        uint idx = tid - au.dist_tid0;
        AuxDist d = dists[idx];
        if ((au.term_mask & 2u) == 0u) {
            return;
        }
        float3 dr = disp(atoms[d.i], atoms[d.j]);
        float b = sqrt(dot3(dr, dr));
        float db = (b < d.d1) ? (b - d.d1) : ((b > d.d2) ? (b - d.d2) : 0.0f);
        float3 f = (db != 0.0f) ? ((d.fk_w * db / b) * dr) : float3(0.0f);
        long3 qf;
        if (!f_quant3(f, qf)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        } else {
            f_acc_add3(f_acc, d.i, -qf);
            f_acc_add3(f_acc, d.j, qf);
        }
    } else if (tid >= au.angle_tid0 && tid < au.angle_tid0 + au.n_angle) {
        uint idx = tid - au.angle_tid0;
        AuxAngle a = angles[idx];
        if ((au.term_mask & 2u) == 0u) {
            return;
        }
        Atom ai = atoms[a.i];
        Atom aj = atoms[a.j];
        Atom ak = atoms[a.k];
        float3 dr = disp(aj, ai);
        float3 dr2 = disp(aj, ak);
        float r2ij = dot3(dr, dr);
        float r2jk = dot3(dr2, dr2);
        float rij = sqrt(r2ij);
        float rjk = sqrt(r2jk);
        float scp = clamp_keep_nan(dot3(dr, dr2) / (rij * rjk), -1.0f, 1.0f);
        float theta = acos(scp);
        float db = theta - a.ang_rad;
        float dv = a.fk_w * db;
        float sn = sin(theta);
        float f1 = (fabs(sn) < 1.0e-12f) ? -1.0e12f : (-1.0f / sn);
        float3 di = f1 * (dr2 / (rij * rjk) - scp * dr / r2ij);
        float3 dk = f1 * (dr / (rij * rjk) - scp * dr2 / r2jk);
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
    } else if (tid >= au.wall_tid0 && tid < au.wall_tid0 + au.n_wall) {
        uint idx = tid - au.wall_tid0;
        AuxWall w = walls[idx];
        if ((au.term_mask & 2u) == 0u) {
            return;
        }
        Atom a = atoms[w.atom];
        float3 ah = float3(a.hi);
        float3 al = float3(a.lo);
        float3 wh = float3(au.xwcent_hi);
        float3 wl = float3(au.xwcent_lo);
        Ds dx = ds_sub(Ds{ah.x, al.x}, Ds{wh.x, wl.x});
        Ds dy = ds_sub(Ds{ah.y, al.y}, Ds{wh.y, wl.y});
        Ds dz = ds_sub(Ds{ah.z, al.z}, Ds{wh.z, wl.z});
        Ds r2 = ds_add(ds_add(ds_sqr(dx), ds_sqr(dy)), ds_sqr(dz));
        Ds r = ds_sqrt(r2);
        Ds db_ds = ds_sub(r, Ds{w.dw, 0.0f});
        float db = db_ds.hi + db_ds.lo;
        float3 dr = float3(dx.hi + dx.lo, dy.hi + dy.lo, dz.hi + dz.lo);
        float dv;
        if (db > 0.0f) {
            dv = w.fk * db / r.hi;
        } else {
            float fexp = exp(w.am * db);
            dv = -2.0f * w.dm * w.am * (fexp - fexp * fexp) / r.hi;
        }
        float3 gw = dv * dr;
        long3 qg;
        if (!f_quant3(gw, qg)) {
            atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        } else {
            f_acc_add3(f_acc, w.atom, qg);
        }
    }
}

// Phase 1 fused water polarisation: inline dipole orientation, deterministic
// rank-counting, step-100 `theta_corr` adaptation, and per-water forces
// (one 256-thread TG per shell, overlapped with `pair_forces`).
kernel void watpol_shells(const device Atom *atoms [[buffer(0)]],
                          const device FixAtom *fix_atoms [[buffer(1)]],
                          device GpuShell *shells [[buffer(2)]],
                          device float4 *wpol_out [[buffer(3)]],
                          device atomic_uint *nonfinite_flag [[buffer(4)]],
                          constant WpolUniforms &wu [[buffer(5)]],
                          uint is [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          ushort simd_lane [[thread_index_in_simdgroup]],
                          ushort simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint sh_iw[2048u];
    threadgroup float sh_key[2048u];
    threadgroup uint sh_sg_cnt[8u];
    threadgroup float sh_sum_h[8u];
    threadgroup float sh_sum_l[8u];
    threadgroup float sh_esum_h[8u];
    threadgroup float sh_esum_l[8u];
    threadgroup uint tg_n_insh;
    threadgroup float tg_tcorr;
    if (is >= wu.nsh) {
        return;
    }

    // Step 1: deterministic ascending-iw scan & f32-prefiltered exact shell classification.
    // Threadgroup `is == 0` zeroes `wpol_out` for fixed / inner (`rc <= inner`)
    // waters and checks their finiteness; each shell `is` owns its own waters,
    // so writes to `wpol_out` and `shells[is]` are strictly disjoint.
    uint nwat = wu.nwat;
    uint chunk = (nwat + 255u) / 256u;
    uint c0 = min(tid * chunk, nwat);
    uint c1 = min(c0 + chunk, nwat);
    float3 wh = float3(wu.xwcent_hi);
    float3 wl = float3(wu.xwcent_lo);
    Ds3 xwcent_ds = Ds3{Ds{wh.x, wl.x}, Ds{wh.y, wl.y}, Ds{wh.z, wl.z}};
    uint my_iw[4];
    float my_k[4];
    uint cnt = 0u;
    for (uint iw = c0; iw < c1; iw++) {
        uint packed_iw = 0u;
        float kf = 0.0f;
        int rc_cls = wpol_classify_and_key_fast(atoms, fix_atoms, wu, xwcent_ds,
                                                is, iw, packed_iw, kf);
        if (rc_cls == 1) {
            if (cnt < 4u) {
                my_iw[cnt] = packed_iw;
                my_k[cnt] = kf;
            }
            cnt += 1u;
        } else if (rc_cls == -1) {
            if (is == 0u) {
                wpol_out[3u * iw + 0u] = float4(0.0f);
                wpol_out[3u * iw + 1u] = float4(0.0f);
                wpol_out[3u * iw + 2u] = float4(0.0f);
            }
        } else if (rc_cls == -2) {
            atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
            if (is == 0u) {
                wpol_out[3u * iw + 0u] = float4(0.0f);
                wpol_out[3u * iw + 1u] = float4(0.0f);
                wpol_out[3u * iw + 2u] = float4(0.0f);
            }
        } else if (rc_cls == -3) {
            atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
            wpol_out[3u * iw + 0u] = float4(0.0f);
            wpol_out[3u * iw + 1u] = float4(0.0f);
            wpol_out[3u * iw + 2u] = float4(0.0f);
        }
    }
    uint sg_off = simd_prefix_exclusive_sum(cnt);
    uint sg_tot = simd_sum(cnt);
    if (simd_lane == 0u) {
        sh_sg_cnt[simd_id] = sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint k = 0u; k < 8u; k++) {
            uint v = sh_sg_cnt[k];
            sh_sg_cnt[k] = acc;
            acc += v;
        }
        tg_n_insh = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_insh = tg_n_insh;
    if (n_insh > 2048u) {
        if (tid == 0u) {
            shells[is].n_insh = n_insh;
            atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
        return;
    }
    uint pos = sh_sg_cnt[simd_id] + sg_off;
    if (cnt <= 4u) {
        for (uint k = 0u; k < cnt; k++) {
            sh_iw[pos + k] = my_iw[k];
            sh_key[pos + k] = my_k[k];
        }
    } else {
        for (uint iw = c0; iw < c1; iw++) {
            uint packed_iw = 0u;
            float kf = 0.0f;
            int rc_cls = wpol_classify_and_key_fast(atoms, fix_atoms, wu, xwcent_ds,
                                                    is, iw, packed_iw, kf);
            if (rc_cls == 1) {
                sh_iw[pos] = packed_iw;
                sh_key[pos] = kf;
                pos += 1u;
            }
        }
    }

    // Step 2: step-100 theta_corr update before forces.
    if (tid == 0u) {
        shells[is].n_insh = n_insh;
        shells[is].energy = 0.0f;
        if (wu.istep != 0u && (wu.istep % 100u) == 0u) {
            float avt = shells[is].avtheta / 100.0f;
            if (wu.wpol_frozen == 0u) {
                shells[is].theta_corr = shells[is].theta_corr + avt - acos(shells[is].cstb);
            }
            shells[is].avtheta = 0.0f;
            shells[is].avn_insh = 0.0f;
        }
        tg_tcorr = shells[is].theta_corr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n_insh == 0u) {
        return;
    }

    // Step 3: f32-prefiltered exact double-single rank-counting and forces.
    float my_sum_h = 0.0f, my_sum_l = 0.0f;
    float my_esum_h = 0.0f, my_esum_l = 0.0f;
    float cstb = shells[is].cstb;
    float tcorr = tg_tcorr;
    float fn = float(n_insh);
    for (uint m = tid; m < n_insh; m += 256u) {
        uint pm = sh_iw[m];
        uint hm = pm >> 31u;
        uint iw = pm & 0x7fffffffu;
        float km = sh_key[m];
        bool have_ds_m = false;
        uint hm_ds = 0u;
        Ds km_ds = Ds{0.0f, 0.0f};
        uint k = 0u;
        for (uint j = 0u; j < n_insh; j++) {
            float dk = sh_key[j] - km;
            if (fabs(dk) <= 1.6e-5f && j != m) {
                if (!have_ds_m) {
                    wpol_exact_ds_key(atoms, wu.nat_solute + 3u * iw, xwcent_ds, hm_ds, km_ds);
                    have_ds_m = true;
                }
                uint jw = sh_iw[j] & 0x7fffffffu;
                uint hj_ds = 0u;
                Ds kj_ds = Ds{0.0f, 0.0f};
                wpol_exact_ds_key(atoms, wu.nat_solute + 3u * jw, xwcent_ds, hj_ds, kj_ds);
                k += uint(wpol_key_less(hj_ds, kj_ds, jw, hm_ds, km_ds, iw));
            } else {
                k += uint(dk < 0.0f);
            }
        }
        float il = float(k + 1u);
        float arg = 1.0f + (1.0f - 2.0f * il) / fn;
        float t0 = acos(clamp_keep_nan(arg, -1.0f, 1.0f));
        t0 -= 3.0f * sin(t0) * cstb / 2.0f;
        t0 = clamp_keep_nan(t0, 0.0f, wu.pi_f32);

        uint o = wu.nat_solute + 3u * iw;
        Atom ao = atoms[o];
        Atom h1 = atoms[o + 1u];
        Atom h2 = atoms[o + 2u];
        float3 rmu = (float3(h1.hi) + float3(h2.hi) - 2.0f * float3(ao.hi))
                   + (float3(h1.lo) + float3(h2.lo) - 2.0f * float3(ao.lo));
        float rm = sqrt(dot3(rmu, rmu));
        rmu /= rm;
        float3 rcu = (float3(ao.hi) - float3(wu.xwcent_hi))
                   + (float3(ao.lo) - float3(wu.xwcent_lo));
        float rc = sqrt(dot3(rcu, rcu));
        rcu /= rc;
        float scp = clamp_keep_nan(dot3(rmu, rcu), -1.0f, 1.0f);
        float3 hd = (hm == 0u) ? (rmu - rcu) : (rmu + rcu);
        float half_chord = clamp_keep_nan(0.5f * sqrt(dot3(hd, hd)), 0.0f, 1.0f);
        float th = (hm == 0u) ? (2.0f * asin(half_chord))
                              : (wu.pi_f32 - 2.0f * asin(half_chord));
        sum1(my_sum_h, my_sum_l, th);
        float dev = th - t0 + tcorr;
        sum1(my_esum_h, my_esum_l, 0.5f * wu.fkwpol * (dev * dev));
        float dv = wu.fkwpol * dev;
        float3 p1 = rcu - rmu * scp;
        float3 p2 = rmu - rcu * scp;
        float lp1 = sqrt(dot3(p1, p1));
        float f0;
        float3 g, f1o, f2;
        if (lp1 < 1.0e-4f) {
            float3 u1 = (lp1 > 0.0f) ? (p1 / lp1) : float3(0.0f);
            float lp2 = sqrt(dot3(p2, p2));
            float3 u2 = (lp2 > 0.0f) ? (p2 / lp2) : float3(0.0f);
            f0 = -dv;
            g = u1 / rm;
            f1o = (-2.0f * u1) / rm;
            f2 = u2 / rc;
        } else {
            float s0 = lp1;
            if (s0 < 1.0e-12f) {
                s0 = 1.0e-12f;
            }
            f0 = dv * (-1.0f / s0);
            g = p1 / rm;
            f1o = (-2.0f * p1) / rm;
            f2 = p2 / rc;
        }
        wpol_out[3u * iw + 0u] = float4(f0 * (f1o + f2), 0.0f);
        wpol_out[3u * iw + 1u] = float4(f0 * g, 0.0f);
        wpol_out[3u * iw + 2u] = float4(f0 * g, 0.0f);
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float osh = simd_shuffle_down(my_sum_h, off);
        float osl = simd_shuffle_down(my_sum_l, off);
        sum1(my_sum_h, my_sum_l, osh);
        my_sum_l += osl;
        float oeh = simd_shuffle_down(my_esum_h, off);
        float oel = simd_shuffle_down(my_esum_l, off);
        sum1(my_esum_h, my_esum_l, oeh);
        my_esum_l += oel;
    }
    if (simd_lane == 0u) {
        sh_sum_h[simd_id] = my_sum_h;
        sh_sum_l[simd_id] = my_sum_l;
        sh_esum_h[simd_id] = my_esum_h;
        sh_esum_l[simd_id] = my_esum_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: deterministic compensated reduction & shell state update.
    if (tid == 0u) {
        float sh = 0.0f, sl = 0.0f;
        float eh = 0.0f, el = 0.0f;
        for (uint k = 0u; k < 8u; k++) {
            sum1(sh, sl, sh_sum_h[k]);
            sl += sh_sum_l[k];
            sum1(eh, el, sh_esum_h[k]);
            el += sh_esum_l[k];
        }
        float avtdum = sh + sl;
        float esum = eh + el;
        float new_av = shells[is].avtheta + avtdum / fn;
        float new_n = shells[is].avn_insh + fn;
        shells[is].avtheta = new_av;
        shells[is].avn_insh = new_n;
        shells[is].energy = esum;
        if (!(isfinite(new_av) && isfinite(new_n) && isfinite(esum)
              && isfinite(shells[is].theta_corr))) {
            atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
    }
}

static inline void consume_f_acc32(device int *f_acc32, uint i, thread float3 &gh, thread float3 &gl) {
    device int *ap = f_acc32 + 3u * i;
    int ix = ap[0], iy = ap[1], iz = ap[2];
    if ((ix | iy | iz) != 0) {
        ap[0] = 0; ap[1] = 0; ap[2] = 0;
        float fxf = float(ix), fyf = float(iy), fzf = float(iz);
        float3 ah = float3(fxf, fyf, fzf) * F_ACC32_INV;
        float3 al = float3(float(ix - int(fxf)),
                           float(iy - int(fyf)),
                           float(iz - int(fzf))) * F_ACC32_INV;
        sum3(gh, gl, ah);
        gl += al;
    }
}

static inline void consume_f_acc(device uint *f_acc, uint i, thread float3 &gh, thread float3 &gl) {
    device uint *ap = f_acc + 6u * i;
    uint lx = ap[0], hx = ap[1], ly = ap[2], hy = ap[3], lz = ap[4], hz = ap[5];
    if ((lx | hx | ly | hy | lz | hz) != 0u) {
        ap[0] = 0u; ap[1] = 0u; ap[2] = 0u; ap[3] = 0u; ap[4] = 0u; ap[5] = 0u;
        long vx = long((ulong(hx) << 32u) | ulong(lx));
        long vy = long((ulong(hy) << 32u) | ulong(ly));
        long vz = long((ulong(hz) << 32u) | ulong(lz));
        float fxf = float(vx), fyf = float(vy), fzf = float(vz);
        float3 ah = float3(fxf, fyf, fzf) * F_ACC_INV;
        float3 al = float3(float(vx - long(fxf)),
                           float(vy - long(fyf)),
                           float(vz - long(fzf))) * F_ACC_INV;
        sum3(gh, gl, ah);
        gl += al;
    }
}

static inline void consume_q_f_acc(device uint *q_f_acc, uint qi, thread float3 &gh, thread float3 &gl) {
    device uint *ap = q_f_acc + 6u * qi;
    uint lx = ap[0], hx = ap[1], ly = ap[2], hy = ap[3], lz = ap[4], hz = ap[5];
    if ((lx | hx | ly | hy | lz | hz) != 0u) {
        ap[0] = 0u; ap[1] = 0u; ap[2] = 0u; ap[3] = 0u; ap[4] = 0u; ap[5] = 0u;
        long vx = long((ulong(hx) << 32u) | ulong(lx));
        long vy = long((ulong(hy) << 32u) | ulong(ly));
        long vz = long((ulong(hz) << 32u) | ulong(lz));
        float fxf = float(vx), fyf = float(vy), fzf = float(vz);
        float3 ah = float3(fxf, fyf, fzf) * Q_F_ACC_INV;
        float3 al = float3(float(vx - long(fxf)),
                           float(vy - long(fyf)),
                           float(vz - long(fzf))) * Q_F_ACC_INV;
        sum3(gh, gl, ah);
        gl += al;
    }
}

static inline void accum_q_inline(uint i,
                                  const device float *q_out,
                                  const device ushort *q_atom_reduce_idx,
                                  const device uint4 *q_reduce_slots,
                                  const device float *qp_part,
                                  const device float *qw_part,
                                  thread float3 &gh,
                                  thread float3 &gl) {
    uint qi = uint(q_atom_reduce_idx[i]);
    if (qi == 0xffffu) {
        const device float4 *q4 = reinterpret_cast<const device float4 *>(q_out + 8u * i);
        sum3(gh, gl, q4[0].xyz);
        sum3(gh, gl, float3(q4[0].w, q4[1].x, q4[1].y));
    } else {
        uint4 qs = q_reduce_slots[qi];
        float3 qgh = float3(0.0f), qgl = float3(0.0f);
        if (qs.x != 0xffffffffu) {
            const device float *p = qp_part + 8u * qs.x;
            sum3(qgh, qgl, float3(p[0], p[1], p[2]));
            qgl += float3(p[3], p[4], p[5]);
        }
        if (qs.y != 0xffffffffu) {
            const device float *p = qp_part + 8u * qs.y;
            sum3(qgh, qgl, float3(p[0], p[1], p[2]));
            qgl += float3(p[3], p[4], p[5]);
        }
        if (qs.z != 0xffffffffu) {
            const device float *p = qw_part + 8u * qs.z;
            sum3(qgh, qgl, float3(p[0], p[1], p[2]));
            qgl += float3(p[3], p[4], p[5]);
        }
        if (qs.w != 0xffffffffu) {
            const device float *p = qw_part + 8u * qs.w;
            sum3(qgh, qgl, float3(p[0], p[1], p[2]));
            qgl += float3(p[3], p[4], p[5]);
        }
        sum3(gh, gl, qgh);
        sum3(gh, gl, qgl);
    }
}

// Phase 3: fused total force reduction (direct `f_acc` consume + inline Q reduction) +
// inline LRF/fix/shell/radial + nonfinite detection + optional observed-step non-Q energies.
kernel void combine_forces(const device Atom *atoms [[buffer(0)]],
                           const device float *part [[buffer(1)]],
                           device uint *f_acc [[buffer(2)]],
                           const device float *q_out [[buffer(3)]],
                           const device ushort *q_atom_reduce_idx [[buffer(4)]],
                           const device uint4 *q_reduce_slots [[buffer(5)]],
                           const device float *qp_part [[buffer(6)]],
                           const device float *qw_part [[buffer(7)]],
                           const device uint *lrf_atom_group [[buffer(8)]],
                           const device LrfCentre *lrf_centre [[buffer(9)]],
                           const device float *lrf_phi [[buffer(10)]],
                           const device FixAtom *fix_atoms [[buffer(11)]],
                           const device float4 *wpol_out [[buffer(12)]],
                           device float *f_tot [[buffer(13)]],
                           device atomic_uint *nonfinite_flag [[buffer(14)]],
                           constant CombineUniforms &cu [[buffer(15)]],
                           const device GpuThermoState *thermo [[buffer(16)]],
                           device int *f_acc32 [[buffer(17)]],
                           device uint *q_f_acc [[buffer(18)]],
#if WANT_ENERGIES
                           device float *tg_energies [[buffer(19)]],
                           uint tg_id [[threadgroup_position_in_grid]],
                           uint ltid [[thread_index_in_threadgroup]],
                           ushort simd_lane [[thread_index_in_simdgroup]],
                           ushort simd_id [[simdgroup_index_in_threadgroup]],
#endif
                           uint i [[thread_position_in_grid]]) {
#if WANT_ENERGIES
    float e_h[10];
    float e_l[7];
    for (uint c = 0u; c < 10u; c++) {
        e_h[c] = 0.0f;
    }
    for (uint c = 0u; c < 7u; c++) {
        e_l[c] = 0.0f;
    }
#endif
    if (i < cu.natom) {
        Atom ai = atoms[i];
        float3 x_hi = float3(ai.hi);
        float3 x_lo = float3(ai.lo);
        float3 gh = float3(0.0f), gl = float3(0.0f);

        // 1. Ordinary pair forces (already reduced across LANES in registers).
        if (cu.pairs_active != 0u) {
#if WANT_ENERGIES
            const device float *p = part + 16u * i;
            gh = float3(p[0], p[1], p[2]);
            gl = float3(p[3], p[4], p[5]);
            float2 e0h = float2(p[6], p[7]);
            float2 e0l = float2(p[8], p[9]);
            float2 e1h = float2(p[10], p[11]);
            float2 e1l = float2(p[12], p[13]);
            if (i < cu.nat_solute) {
                e_h[0] = e0h.x; e_l[0] = e0l.x;
                e_h[1] = e0h.y; e_l[1] = e0l.y;
                e_h[2] = e1h.x; e_l[2] = e1l.x;
                e_h[3] = e1h.y; e_l[3] = e1l.y;
            } else {
                e_h[2] = e0h.x; e_l[2] = e0l.x;
                e_h[3] = e0h.y; e_l[3] = e0l.y;
                e_h[4] = e1h.x; e_l[4] = e1l.x;
                e_h[5] = e1h.y; e_l[5] = e1l.y;
            }
#else
            const device float *p = part + 8u * i;
            gh = float3(p[0], p[1], p[2]);
            gl = float3(p[3], p[4], p[5]);
#endif
        }

        // 2 & 4. Direct fixed-point accumulators (32-bit bonded + 64-bit aux/Q/spillover).
        if (cu.bonded_active != 0u && i < cu.n_bonded_atoms) {
            consume_f_acc32(f_acc32, i, gh, gl);
        }
        if ((cu.bonded_active | cu.aux_active) != 0u || cu.q_active == 2u) {
            consume_f_acc(f_acc, i, gh, gl);
        }

        // 3. Q-pair gradient (`q_active == 1`: legacy 2-pass/inline reduce;
        //    `q_active == 2`: 1-pass, Q-atom forces in L1-resident `q_f_acc` at 2^35
        //    with `|f|>16` spills in `f_acc`, and non-Q partner/water forces in `q_out`).
        if (cu.q_active == 1u) {
            accum_q_inline(i, q_out, q_atom_reduce_idx, q_reduce_slots, qp_part, qw_part, gh, gl);
        } else if (cu.q_active == 2u) {
            uint qi = uint(q_atom_reduce_idx[i]);
            if (qi == 0xffffu) {
                const device float4 *q4 = reinterpret_cast<const device float4 *>(q_out + 8u * i);
                sum3(gh, gl, q4[0].xyz);
                sum3(gh, gl, float3(q4[0].w, q4[1].x, q4[1].y));
            } else {
                consume_q_f_acc(q_f_acc, qi, gh, gl);
            }
        }

        // 5. LRF Taylor expansion (20-component symmetric layout).
        if (cu.has_lrf != 0u) {
            uint g = lrf_atom_group[i];
            if (g != 0xffffffffu) {
                LrfCentre lc = lrf_centre[g];
                float3 dr = (float3(lc.hi) - x_hi) + (float3(lc.lo) - x_lo);
                const device float *p = lrf_phi + 20u * g;
                float r2_0 = p[4] * dr.x + p[5] * dr.y + p[6] * dr.z;
                float r2_1 = p[5] * dr.x + p[7] * dr.y + p[8] * dr.z;
                float r2_2 = p[6] * dr.x + p[8] * dr.y + p[9] * dr.z;
                float dx2 = 0.5f * dr.x * dr.x;
                float dy2 = 0.5f * dr.y * dr.y;
                float dz2 = 0.5f * dr.z * dr.z;
                float dxy = dr.x * dr.y;
                float dxz = dr.x * dr.z;
                float dyz = dr.y * dr.z;
                float df0 = p[1] + r2_0
                          + p[10] * dx2 + p[11] * dxy + p[12] * dxz
                          + p[13] * dy2 + p[14] * dyz + p[15] * dz2;
                float df1 = p[2] + r2_1
                          + p[11] * dx2 + p[13] * dxy + p[14] * dxz
                          + p[16] * dy2 + p[17] * dyz + p[18] * dz2;
                float df2 = p[3] + r2_2
                          + p[12] * dx2 + p[14] * dxy + p[15] * dxz
                          + p[17] * dy2 + p[18] * dyz + p[19] * dz2;
                sum3(gh, gl, -ai.q * float3(df0, df1, df2));
#if WANT_ENERGIES
                Ds drx = ds_sub(Ds{lc.hi[0], lc.lo[0]}, Ds{x_hi.x, x_lo.x});
                Ds dry = ds_sub(Ds{lc.hi[1], lc.lo[1]}, Ds{x_hi.y, x_lo.y});
                Ds drz = ds_sub(Ds{lc.hi[2], lc.lo[2]}, Ds{x_hi.z, x_lo.z});
                Ds t1 = ds_add(ds_add(ds_mul(Ds{p[1], 0.0f}, drx),
                                      ds_mul(Ds{p[2], 0.0f}, dry)),
                               ds_mul(Ds{p[3], 0.0f}, drz));
                Ds t2 = ds_add(ds_add(two_prod(0.5f * r2_0, dr.x),
                                      two_prod(0.5f * r2_1, dr.y)),
                               two_prod(0.5f * r2_2, dr.z));
                Ds vij = ds_add(Ds{lc.phi0_hi, lc.phi0_lo}, ds_add(t1, t2));
                Ds et = ds_mul(Ds{0.5f * ai.q, 0.0f}, vij);
                e_h[6] = et.hi;
                e_l[6] = et.lo;
#endif
            }
        }

        // 6 & 7. Sphere fix_shell and double-single radial restraint.
        if (cu.fix_active != 0u) {
            FixAtom fa = fix_atoms[i];
            if ((fa.flags & 3u) != 0u) {
                float3 dr = (x_hi - float3(fa.xtop_hi)) + (x_lo - float3(fa.xtop_lo));
                sum3(gh, gl, fa.fk * dr);
#if WANT_ENERGIES
                float r2 = dot3(dr, dr);
                float erst = 0.5f * fa.fk * r2;
                if ((fa.flags & 1u) != 0u) {
                    e_h[7] = erst;
                }
                if ((fa.flags & 2u) != 0u) {
                    e_h[8] = erst;
                }
#endif
            }
            if ((fa.flags & 4u) != 0u) {
                float3 wh = float3(cu.xwcent_hi);
                float3 wl = float3(cu.xwcent_lo);
                Ds dx = ds_sub(Ds{x_hi.x, x_lo.x}, Ds{wh.x, wl.x});
                Ds dy = ds_sub(Ds{x_hi.y, x_lo.y}, Ds{wh.y, wl.y});
                Ds dz = ds_sub(Ds{x_hi.z, x_lo.z}, Ds{wh.z, wl.z});
                Ds r2 = ds_add(ds_add(ds_sqr(dx), ds_sqr(dy)), ds_sqr(dz));
                Ds b = ds_sqrt(r2);
                float reff_hi = (cu.use_thermo_reff != 0u) ? thermo[0].r_eff_hi : cu.r_eff_hi;
                float reff_lo = (cu.use_thermo_reff != 0u) ? thermo[0].r_eff_lo : cu.r_eff_lo;
                Ds db_ds = ds_sub(b, Ds{reff_hi, reff_lo});
                float db = db_ds.hi + db_ds.lo;
                float3 dr = float3(dx.hi + dx.lo, dy.hi + dy.lo, dz.hi + dz.lo);
                float dv = 0.0f;
#if WANT_ENERGIES
                float erst = 0.0f;
#endif
                if (db > 0.0f) {
                    dv = cu.fk_wsphere * db / b.hi;
#if WANT_ENERGIES
                    erst = 0.5f * cu.fk_wsphere * (db * db) - cu.dwmz;
#endif
                } else if (b.hi > 0.0f) {
                    float fexp = exp(cu.awmz * db);
                    dv = -2.0f * cu.dwmz * cu.awmz * (fexp - fexp * fexp) / b.hi;
#if WANT_ENERGIES
                    erst = cu.dwmz * (fexp * fexp - 2.0f * fexp);
#endif
                }
                sum3(gh, gl, dv * dr);
#if WANT_ENERGIES
                e_h[9] = erst;
#endif
            }
        }

        // 8. Water polarisation.
        if (cu.wpol_active != 0u && i >= cu.nat_solute) {
            sum3(gh, gl, wpol_out[i - cu.nat_solute].xyz);
        }

        // 9 & 10. Write total compensated gradient and check finiteness.
        device float *r = f_tot + 8u * i;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
        if (!(isfinite(gh.x) && isfinite(gh.y) && isfinite(gh.z)
              && isfinite(gl.x) && isfinite(gl.y) && isfinite(gl.z))) {
            atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        }
    }

#if WANT_ENERGIES
    threadgroup float sh_eh[8u * 10u];
    threadgroup float sh_el[8u * 10u];
    for (uint c = 0u; c < 10u; c++) {
        float h = e_h[c];
        float l = (c < 7u) ? e_l[c] : 0.0f;
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            float oh = simd_shuffle_down(h, off);
            float ol = simd_shuffle_down(l, off);
            sum1(h, l, oh);
            l += ol;
        }
        if (simd_lane == 0u) {
            sh_eh[simd_id * 10u + c] = h;
            sh_el[simd_id * 10u + c] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid < 10u) {
        device float *dst = tg_energies + 20u * tg_id;
        float h = 0.0f;
        float l = 0.0f;
        for (uint k = 0u; k < 8u; k++) {
            sum1(h, l, sh_eh[k * 10u + ltid]);
            l += sh_el[k * 10u + ltid];
        }
        dst[ltid] = h;
        dst[10u + ltid] = l;
    }
#endif
}

#if !WANT_ENERGIES
// Fused Phase 3 + Phase 4 for unobserved batch steps (`!obs && !want_grms`):
// computes the exact same total gradient `(gh, gl)` as `combine_forces` (grad-only)
// and immediately executes `leap_frog_save` in registers, eliminating the `f_tot`
// write/read, redundant `atoms` load, and Barrier 3.
kernel void combine_and_leap_grad(device Atom *atoms [[buffer(0)]],
                                  const device float *part [[buffer(1)]],
                                  device uint *f_acc [[buffer(2)]],
                                  const device float *q_out [[buffer(3)]],
                                  const device ushort *q_atom_reduce_idx [[buffer(4)]],
                                  const device uint4 *q_reduce_slots [[buffer(5)]],
                                  const device float *qp_part [[buffer(6)]],
                                  const device float *qw_part [[buffer(7)]],
                                  const device uint *lrf_atom_group [[buffer(8)]],
                                  const device LrfCentre *lrf_centre [[buffer(9)]],
                                  const device float *lrf_phi [[buffer(10)]],
                                  const device FixAtom *fix_atoms [[buffer(11)]],
                                  const device float4 *wpol_out [[buffer(12)]],
                                  device atomic_uint *batch_error_flag [[buffer(13)]],
                                  constant CombineUniforms &cu [[buffer(14)]],
                                  const device GpuThermoState *thermo [[buffer(15)]],
                                  device float4 *x_old_hi [[buffer(16)]],
                                  device float4 *x_old_lo [[buffer(17)]],
                                  device float4 *v_hi [[buffer(18)]],
                                  device float4 *v_lo [[buffer(19)]],
                                  const device AtomMeta *atom_meta [[buffer(20)]],
                                  constant IntegratorUniforms &iu [[buffer(21)]],
                                  device int *f_acc32 [[buffer(22)]],
                                  device uint *q_f_acc [[buffer(23)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i >= cu.natom) {
        return;
    }
    device float4 *atoms_v4 = reinterpret_cast<device float4 *>(atoms);
    float4 ai0 = atoms_v4[2u * i];
    float4 ai1 = atoms_v4[2u * i + 1u];
    float3 x_hi = ai0.xyz;
    float3 x_lo = ai1.xyz;
    float ai_q = ai0.w;
    float ai_typ_f = ai1.w;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    if (cu.pairs_active != 0u) {
        const device float4 *p4 = reinterpret_cast<const device float4 *>(part + 8u * i);
        gh = p4[0].xyz;
        gl = float3(p4[0].w, p4[1].x, p4[1].y);
    }
    if (cu.bonded_active != 0u && i < cu.n_bonded_atoms) {
        consume_f_acc32(f_acc32, i, gh, gl);
    }
    if ((cu.bonded_active | cu.aux_active) != 0u || cu.q_active == 2u) {
        consume_f_acc(f_acc, i, gh, gl);
    }
    if (cu.q_active == 1u) {
        accum_q_inline(i, q_out, q_atom_reduce_idx, q_reduce_slots, qp_part, qw_part, gh, gl);
    } else if (cu.q_active == 2u) {
        uint qi = uint(q_atom_reduce_idx[i]);
        if (qi == 0xffffu) {
            const device float4 *q4 = reinterpret_cast<const device float4 *>(q_out + 8u * i);
            sum3(gh, gl, q4[0].xyz);
            sum3(gh, gl, float3(q4[0].w, q4[1].x, q4[1].y));
        } else {
            consume_q_f_acc(q_f_acc, qi, gh, gl);
        }
    }
    if (cu.has_lrf != 0u) {
        uint g = lrf_atom_group[i];
        if (g != 0xffffffffu) {
            LrfCentre lc = lrf_centre[g];
            float3 dr = (float3(lc.hi) - x_hi) + (float3(lc.lo) - x_lo);
            const device float4 *p4 = reinterpret_cast<const device float4 *>(lrf_phi + 20u * g);
            float4 v0 = p4[0];
            float4 v1 = p4[1];
            float4 v2 = p4[2];
            float4 v3 = p4[3];
            float4 v4 = p4[4];
            float r2_0 = v1.x * dr.x + v1.y * dr.y + v1.z * dr.z;
            float r2_1 = v1.y * dr.x + v1.w * dr.y + v2.x * dr.z;
            float r2_2 = v1.z * dr.x + v2.x * dr.y + v2.y * dr.z;
            float dx2 = 0.5f * dr.x * dr.x;
            float dy2 = 0.5f * dr.y * dr.y;
            float dz2 = 0.5f * dr.z * dr.z;
            float dxy = dr.x * dr.y;
            float dxz = dr.x * dr.z;
            float dyz = dr.y * dr.z;
            float df0 = v0.y + r2_0
                      + v2.z * dx2 + v2.w * dxy + v3.x * dxz
                      + v3.y * dy2 + v3.z * dyz + v3.w * dz2;
            float df1 = v0.z + r2_1
                      + v2.w * dx2 + v3.y * dxy + v3.z * dxz
                      + v4.x * dy2 + v4.y * dyz + v4.z * dz2;
            float df2 = v0.w + r2_2
                      + v3.x * dx2 + v3.z * dxy + v3.w * dxz
                      + v4.y * dy2 + v4.z * dyz + v4.w * dz2;
            sum3(gh, gl, -ai_q * float3(df0, df1, df2));
        }
    }
    if (cu.fix_active != 0u) {
        FixAtom fa = fix_atoms[i];
        if ((fa.flags & 3u) != 0u) {
            float3 dr = (x_hi - float3(fa.xtop_hi)) + (x_lo - float3(fa.xtop_lo));
            sum3(gh, gl, fa.fk * dr);
        }
        if ((fa.flags & 4u) != 0u) {
            float3 wh = float3(cu.xwcent_hi);
            float3 wl = float3(cu.xwcent_lo);
            Ds dx = ds_sub(Ds{x_hi.x, x_lo.x}, Ds{wh.x, wl.x});
            Ds dy = ds_sub(Ds{x_hi.y, x_lo.y}, Ds{wh.y, wl.y});
            Ds dz = ds_sub(Ds{x_hi.z, x_lo.z}, Ds{wh.z, wl.z});
            Ds r2 = ds_add(ds_add(ds_sqr(dx), ds_sqr(dy)), ds_sqr(dz));
            Ds b = ds_sqrt(r2);
            float reff_hi = (cu.use_thermo_reff != 0u) ? thermo[0].r_eff_hi : cu.r_eff_hi;
            float reff_lo = (cu.use_thermo_reff != 0u) ? thermo[0].r_eff_lo : cu.r_eff_lo;
            Ds db_ds = ds_sub(b, Ds{reff_hi, reff_lo});
            float db = db_ds.hi + db_ds.lo;
            float3 dr = float3(dx.hi + dx.lo, dy.hi + dy.lo, dz.hi + dz.lo);
            float dv = 0.0f;
            if (db > 0.0f) {
                dv = cu.fk_wsphere * db / b.hi;
            } else if (b.hi > 0.0f) {
                float fexp = exp(cu.awmz * db);
                dv = -2.0f * cu.dwmz * cu.awmz * (fexp - fexp * fexp) / b.hi;
            }
            sum3(gh, gl, dv * dr);
        }
    }
    if (cu.wpol_active != 0u && i >= cu.nat_solute) {
        sum3(gh, gl, wpol_out[i - cu.nat_solute].xyz);
    }

    if (!(isfinite(gh.x) && isfinite(gh.y) && isfinite(gh.z)
          && isfinite(gl.x) && isfinite(gl.y) && isfinite(gl.z))) {
        atomic_fetch_or_explicit(batch_error_flag, 1u, memory_order_relaxed);
    }

    x_old_hi[i] = float4(x_hi, 0.0f);
    x_old_lo[i] = float4(x_lo, 0.0f);
    Ds fx = two_sum(gh.x, gl.x);
    Ds fy = two_sum(gh.y, gl.y);
    Ds fz = two_sum(gh.z, gl.z);
    AtomMeta m = atom_meta[i];
    GpuThermoState th = thermo[0];
    bool is_solvent = (m.group_flags & 1u) != 0u;
    bool is_excl = (m.group_flags & 2u) != 0u;
    Ds ts;
    if (iu.split_excl != 0u && is_excl) {
        ts = Ds{th.tscale_excl_hi, th.tscale_excl_lo};
    } else if (is_solvent) {
        ts = Ds{th.tscale_solvent_hi, th.tscale_solvent_lo};
    } else {
        ts = Ds{th.tscale_solute_hi, th.tscale_solute_lo};
    }
    Ds dt = Ds{iu.dt_hi, iu.dt_lo};
    Ds w_dt = ds_mul(Ds{m.winv, 0.0f}, dt);
    float4 vh4 = v_hi[i];
    float4 vl4 = v_lo[i];
    Ds vx = ds_mul(ds_sub(Ds{vh4.x, vl4.x}, ds_mul(fx, w_dt)), ts);
    Ds vy = ds_mul(ds_sub(Ds{vh4.y, vl4.y}, ds_mul(fy, w_dt)), ts);
    Ds vz = ds_mul(ds_sub(Ds{vh4.z, vl4.z}, ds_mul(fz, w_dt)), ts);
    Ds nx = ds_add(Ds{x_hi.x, x_lo.x}, ds_mul(vx, dt));
    Ds ny = ds_add(Ds{x_hi.y, x_lo.y}, ds_mul(vy, dt));
    Ds nz = ds_add(Ds{x_hi.z, x_lo.z}, ds_mul(vz, dt));
    atoms_v4[2u * i] = float4(nx.hi, ny.hi, nz.hi, ai_q);
    atoms_v4[2u * i + 1u] = float4(nx.lo, ny.lo, nz.lo, ai_typ_f);
    v_hi[i] = float4(vx.hi, vy.hi, vz.hi, 0.0f);
    v_lo[i] = float4(vx.lo, vy.lo, vz.lo, 0.0f);
}

struct StepSnapUniform {
    uint step_idx;
    int obs_slot;
    int trj_slot;
    uint want_grms;
    uint pad[60];
};

// Fused Phase 3 + Phase 4 for unobserved NEQ batch steps (`!obs && !want_grms && want_snap_x`):
// bit-identical gradient reduction and `Ds` leap-frog update to `combine_and_leap_grad`
// and `combine_forces + leap_frog_save`, while also writing the pre-integration coordinate
// snapshot `snap_x[obs_slot]` (eliminating `f_tot` traffic, redundant `atoms` loads, and Barrier 3).
kernel void combine_and_leap_grad_snap(device Atom *atoms [[buffer(0)]],
                                       const device float *part [[buffer(1)]],
                                       device uint *f_acc [[buffer(2)]],
                                       const device float *q_out [[buffer(3)]],
                                       const device ushort *q_atom_reduce_idx [[buffer(4)]],
                                       const device uint4 *q_reduce_slots [[buffer(5)]],
                                       const device float *qp_part [[buffer(6)]],
                                       const device float *qw_part [[buffer(7)]],
                                       const device uint *lrf_atom_group [[buffer(8)]],
                                       const device LrfCentre *lrf_centre [[buffer(9)]],
                                       const device float *lrf_phi [[buffer(10)]],
                                       const device FixAtom *fix_atoms [[buffer(11)]],
                                       const device float4 *wpol_out [[buffer(12)]],
                                       device atomic_uint *batch_error_flag [[buffer(13)]],
                                       constant CombineUniforms &cu [[buffer(14)]],
                                       const device GpuThermoState *thermo [[buffer(15)]],
                                       device float4 *x_old_hi [[buffer(16)]],
                                       device float4 *x_old_lo [[buffer(17)]],
                                       device float4 *v_hi [[buffer(18)]],
                                       device float4 *v_lo [[buffer(19)]],
                                       const device AtomMeta *atom_meta [[buffer(20)]],
                                       constant IntegratorUniforms &iu [[buffer(21)]],
                                       device int *f_acc32 [[buffer(22)]],
                                       device uint *q_f_acc [[buffer(23)]],
                                       device float4 *snap_x_hi [[buffer(24)]],
                                       device float4 *snap_x_lo [[buffer(25)]],
                                       constant StepSnapUniform &su [[buffer(26)]],
                                       uint i [[thread_position_in_grid]]) {
    if (i >= cu.natom) {
        return;
    }
    device float4 *atoms_v4 = reinterpret_cast<device float4 *>(atoms);
    float4 ai0 = atoms_v4[2u * i];
    float4 ai1 = atoms_v4[2u * i + 1u];
    float3 x_hi = ai0.xyz;
    float3 x_lo = ai1.xyz;
    float ai_q = ai0.w;
    float ai_typ_f = ai1.w;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    if (cu.pairs_active != 0u) {
        const device float4 *p4 = reinterpret_cast<const device float4 *>(part + 8u * i);
        gh = p4[0].xyz;
        gl = float3(p4[0].w, p4[1].x, p4[1].y);
    }
    if (cu.bonded_active != 0u && i < cu.n_bonded_atoms) {
        consume_f_acc32(f_acc32, i, gh, gl);
    }
    if ((cu.bonded_active | cu.aux_active) != 0u || cu.q_active == 2u) {
        consume_f_acc(f_acc, i, gh, gl);
    }
    if (cu.q_active == 1u) {
        accum_q_inline(i, q_out, q_atom_reduce_idx, q_reduce_slots, qp_part, qw_part, gh, gl);
    } else if (cu.q_active == 2u) {
        uint qi = uint(q_atom_reduce_idx[i]);
        if (qi == 0xffffu) {
            const device float4 *q4 = reinterpret_cast<const device float4 *>(q_out + 8u * i);
            sum3(gh, gl, q4[0].xyz);
            sum3(gh, gl, float3(q4[0].w, q4[1].x, q4[1].y));
        } else {
            consume_q_f_acc(q_f_acc, qi, gh, gl);
        }
    }
    if (cu.has_lrf != 0u) {
        uint g = lrf_atom_group[i];
        if (g != 0xffffffffu) {
            LrfCentre lc = lrf_centre[g];
            float3 dr = (float3(lc.hi) - x_hi) + (float3(lc.lo) - x_lo);
            const device float4 *p4 = reinterpret_cast<const device float4 *>(lrf_phi + 20u * g);
            float4 v0 = p4[0];
            float4 v1 = p4[1];
            float4 v2 = p4[2];
            float4 v3 = p4[3];
            float4 v4 = p4[4];
            float r2_0 = v1.x * dr.x + v1.y * dr.y + v1.z * dr.z;
            float r2_1 = v1.y * dr.x + v1.w * dr.y + v2.x * dr.z;
            float r2_2 = v1.z * dr.x + v2.x * dr.y + v2.y * dr.z;
            float dx2 = 0.5f * dr.x * dr.x;
            float dy2 = 0.5f * dr.y * dr.y;
            float dz2 = 0.5f * dr.z * dr.z;
            float dxy = dr.x * dr.y;
            float dxz = dr.x * dr.z;
            float dyz = dr.y * dr.z;
            float df0 = v0.y + r2_0
                      + v2.z * dx2 + v2.w * dxy + v3.x * dxz
                      + v3.y * dy2 + v3.z * dyz + v3.w * dz2;
            float df1 = v0.z + r2_1
                      + v2.w * dx2 + v3.y * dxy + v3.z * dxz
                      + v4.x * dy2 + v4.y * dyz + v4.z * dz2;
            float df2 = v0.w + r2_2
                      + v3.x * dx2 + v3.z * dxy + v3.w * dxz
                      + v4.y * dy2 + v4.z * dyz + v4.w * dz2;
            sum3(gh, gl, -ai_q * float3(df0, df1, df2));
        }
    }
    if (cu.fix_active != 0u) {
        FixAtom fa = fix_atoms[i];
        if ((fa.flags & 3u) != 0u) {
            float3 dr = (x_hi - float3(fa.xtop_hi)) + (x_lo - float3(fa.xtop_lo));
            sum3(gh, gl, fa.fk * dr);
        }
        if ((fa.flags & 4u) != 0u) {
            float3 wh = float3(cu.xwcent_hi);
            float3 wl = float3(cu.xwcent_lo);
            Ds dx = ds_sub(Ds{x_hi.x, x_lo.x}, Ds{wh.x, wl.x});
            Ds dy = ds_sub(Ds{x_hi.y, x_lo.y}, Ds{wh.y, wl.y});
            Ds dz = ds_sub(Ds{x_hi.z, x_lo.z}, Ds{wh.z, wl.z});
            Ds r2 = ds_add(ds_add(ds_sqr(dx), ds_sqr(dy)), ds_sqr(dz));
            Ds b = ds_sqrt(r2);
            float reff_hi = (cu.use_thermo_reff != 0u) ? thermo[0].r_eff_hi : cu.r_eff_hi;
            float reff_lo = (cu.use_thermo_reff != 0u) ? thermo[0].r_eff_lo : cu.r_eff_lo;
            Ds db_ds = ds_sub(b, Ds{reff_hi, reff_lo});
            float db = db_ds.hi + db_ds.lo;
            float3 dr = float3(dx.hi + dx.lo, dy.hi + dy.lo, dz.hi + dz.lo);
            float dv = 0.0f;
            if (db > 0.0f) {
                dv = cu.fk_wsphere * db / b.hi;
            } else if (b.hi > 0.0f) {
                float fexp = exp(cu.awmz * db);
                dv = -2.0f * cu.dwmz * cu.awmz * (fexp - fexp * fexp) / b.hi;
            }
            sum3(gh, gl, dv * dr);
        }
    }
    if (cu.wpol_active != 0u && i >= cu.nat_solute) {
        sum3(gh, gl, wpol_out[i - cu.nat_solute].xyz);
    }

    if (!(isfinite(gh.x) && isfinite(gh.y) && isfinite(gh.z)
          && isfinite(gl.x) && isfinite(gl.y) && isfinite(gl.z))) {
        atomic_fetch_or_explicit(batch_error_flag, 1u, memory_order_relaxed);
    }

    x_old_hi[i] = float4(x_hi, 0.0f);
    x_old_lo[i] = float4(x_lo, 0.0f);
    if (su.obs_slot >= 0) {
        uint base = uint(su.obs_slot) * iu.natom + i;
        snap_x_hi[base] = float4(x_hi, 0.0f);
        snap_x_lo[base] = float4(x_lo, 0.0f);
        if (!(isfinite(x_hi.x) && isfinite(x_hi.y) && isfinite(x_hi.z)
              && isfinite(x_lo.x) && isfinite(x_lo.y) && isfinite(x_lo.z))) {
            atomic_fetch_or_explicit(batch_error_flag, 1u, memory_order_relaxed);
        }
    }
    Ds fx = two_sum(gh.x, gl.x);
    Ds fy = two_sum(gh.y, gl.y);
    Ds fz = two_sum(gh.z, gl.z);
    AtomMeta m = atom_meta[i];
    GpuThermoState th = thermo[0];
    bool is_solvent = (m.group_flags & 1u) != 0u;
    bool is_excl = (m.group_flags & 2u) != 0u;
    Ds ts;
    if (iu.split_excl != 0u && is_excl) {
        ts = Ds{th.tscale_excl_hi, th.tscale_excl_lo};
    } else if (is_solvent) {
        ts = Ds{th.tscale_solvent_hi, th.tscale_solvent_lo};
    } else {
        ts = Ds{th.tscale_solute_hi, th.tscale_solute_lo};
    }
    Ds dt = Ds{iu.dt_hi, iu.dt_lo};
    Ds w_dt = ds_mul(Ds{m.winv, 0.0f}, dt);
    float4 vh4 = v_hi[i];
    float4 vl4 = v_lo[i];
    Ds vx = ds_mul(ds_sub(Ds{vh4.x, vl4.x}, ds_mul(fx, w_dt)), ts);
    Ds vy = ds_mul(ds_sub(Ds{vh4.y, vl4.y}, ds_mul(fy, w_dt)), ts);
    Ds vz = ds_mul(ds_sub(Ds{vh4.z, vl4.z}, ds_mul(fz, w_dt)), ts);
    Ds nx = ds_add(Ds{x_hi.x, x_lo.x}, ds_mul(vx, dt));
    Ds ny = ds_add(Ds{x_hi.y, x_lo.y}, ds_mul(vy, dt));
    Ds nz = ds_add(Ds{x_hi.z, x_lo.z}, ds_mul(vz, dt));
    atoms_v4[2u * i] = float4(nx.hi, ny.hi, nz.hi, ai_q);
    atoms_v4[2u * i + 1u] = float4(nx.lo, ny.lo, nz.lo, ai_typ_f);
    v_hi[i] = float4(vx.hi, vy.hi, vz.hi, 0.0f);
    v_lo[i] = float4(vx.lo, vy.lo, vz.lo, 0.0f);
}
#endif
