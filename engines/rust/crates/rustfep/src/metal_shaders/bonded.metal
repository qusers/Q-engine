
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

// ---------------------------------------------------------------------------
// Double-single (47-bit) primitives for ordinary solute bonds and angles
// (Stage P1a). Safe under both strict `options` and `MTLMathMode::Safe` +
// `Fast` math functions because `#pragma clang fp contract(off)` is active
// and `ds_rsqrt`/`ds_inv`/`ds_acos_with_s` refine via Newton/Halley steps.
// ---------------------------------------------------------------------------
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

static inline Ds ds_neg(Ds a) {
    return Ds{-a.hi, -a.lo};
}

static inline Ds two_prod(float a, float b) {
    float p = a * b;
    float err = fma(a, b, -p);
    return Ds{p, err};
}

static inline Ds ds_mul(Ds a, Ds b) {
    Ds p = two_prod(a.hi, b.hi);
    p.lo = fma(a.hi, b.lo, p.lo);
    p.lo = fma(a.lo, b.hi, p.lo);
    return two_sum(p.hi, p.lo);
}

static inline Ds ds_mul_f(Ds a, float b) {
    Ds p = two_prod(a.hi, b);
    p.lo = fma(a.lo, b, p.lo);
    return two_sum(p.hi, p.lo);
}

static inline Ds ds_sqr(Ds a) {
    Ds p = two_prod(a.hi, a.hi);
    p.lo = fma(2.0f * a.hi, a.lo, p.lo);
    return two_sum(p.hi, p.lo);
}

static inline bool ds_lt(Ds a, Ds b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}

static inline bool ds_gt(Ds a, Ds b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

static inline Ds ds_clamp_keep_nan(Ds v, Ds lo, Ds hi) {
    if (ds_gt(v, hi)) {
        return hi;
    } else if (ds_lt(v, lo)) {
        return lo;
    }
    return v;
}

static inline Ds ds_inv(Ds a) {
    float q1 = 1.0f / a.hi;
    Ds r = ds_sub(Ds{1.0f, 0.0f}, ds_mul_f(a, q1));
    float r1 = r.hi + r.lo;
    float q2 = (q1 * r1) * (1.0f + r1);
    return two_sum(q1, q2);
}

static inline Ds ds_rsqrt(Ds a) {
    if (!(a.hi > 0.0f)) {
        return Ds{NAN, NAN};
    }
    float y0 = rsqrt(a.hi);
    float y1 = y0 * fma(-0.5f * a.hi, y0 * y0, 1.5f);
    Ds r2_y1sq = ds_mul(a, two_prod(y1, y1));
    float err = (1.0f - r2_y1sq.hi) - r2_y1sq.lo;
    return two_sum(y1, (0.5f * y1) * err);
}

static inline Ds ds_sqrt(Ds a) {
    if (a.hi == 0.0f && a.lo == 0.0f) {
        return Ds{0.0f, 0.0f};
    }
    if (!(a.hi > 0.0f)) {
        return Ds{NAN, NAN};
    }
    Ds ir = ds_rsqrt(a);
    return ds_mul(a, ir);
}

constant float4 DS_SINCOS_TBL[17] = {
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

static inline void ds_sincos_f(float y, thread Ds &cy, thread Ds &sy) {
    int k = int(rint(y * 5.092958178940651f)); // 16 / pi
    if (k < 0) k = 0;
    if (k > 16) k = 16;
    Ds pi16 = Ds{1.963495463e-01f, -5.463923536e-09f};
    Ds r = ds_sub(Ds{y, 0.0f}, ds_mul_f(pi16, float(k)));
    Ds r2 = ds_sqr(r);
    Ds r4 = ds_sqr(r2);
    Ds c4 = ds_mul(r4, Ds{4.166666791e-02f, -1.241763470e-09f});
    float c6 = (r4.hi * r2.hi) * (-1.0f / 720.0f);
    Ds cr = ds_add(ds_sub(Ds{1.0f, 0.0f}, ds_mul_f(r2, 0.5f)), ds_add(c4, Ds{c6, 0.0f}));
    Ds r3 = ds_mul(r, r2);
    Ds s3 = ds_mul(r3, Ds{1.666666716e-01f, -4.967053879e-09f});
    float s5 = (r3.hi * r2.hi) * fma(r2.hi, -1.0f / 5040.0f, 1.0f / 120.0f);
    Ds sr = ds_add(ds_sub(r, s3), Ds{s5, 0.0f});
    float4 t = DS_SINCOS_TBL[k];
    Ds ck = Ds{t.x, t.y};
    Ds sk = Ds{t.z, t.w};
    cy = ds_sub(ds_mul(ck, cr), ds_mul(sk, sr));
    sy = ds_add(ds_mul(sk, cr), ds_mul(ck, sr));
}

// 47-bit double-single acos(c) given s = sqrt((1 - c)(1 + c)) in Ds.
// Uses Halley-refined cos(y) = c for |c| <= 0.875 and sin(y) = s for |c| > 0.875
// so there is never a small denominator anywhere in [-1, 1].
static inline Ds ds_acos_with_s(Ds c, Ds s) {
    if (isnan(c.hi) || isnan(s.hi)) {
        return Ds{NAN, NAN};
    }
    if (fabs(c.hi) <= 0.875f) {
        float y0 = acos(c.hi);
        Ds cy0, sy0;
        ds_sincos_f(y0, cy0, sy0);
        Ds diff = ds_sub(cy0, c);
        float t = (diff.hi + diff.lo) / sy0.hi;
        float dy = t * fma(-0.5f * (cy0.hi / sy0.hi), t, 1.0f);
        return two_sum(y0, dy);
    } else {
        float y0 = asin(s.hi);
        Ds cy0, sy0;
        ds_sincos_f(y0, cy0, sy0);
        Ds diff = ds_sub(s, sy0);
        float t = (diff.hi + diff.lo) / cy0.hi;
        float dy = t * fma(0.5f * (sy0.hi / cy0.hi), t, 1.0f);
        Ds y = two_sum(y0, dy);
        if (c.hi > 0.0f) {
            return y;
        }
        return ds_sub(Ds{3.141592741e+00f, -8.742277657e-08f}, y);
    }
}

static inline void bond_force_ds(Atom ai, Atom aj, GpuBond b,
                                 thread Ds &fjx, thread Ds &fjy, thread Ds &fjz,
                                 thread Ds &e_out) {
    Ds rx = ds_sub(Ds{aj.hi[0], aj.lo[0]}, Ds{ai.hi[0], ai.lo[0]});
    Ds ry = ds_sub(Ds{aj.hi[1], aj.lo[1]}, Ds{ai.hi[1], ai.lo[1]});
    Ds rz = ds_sub(Ds{aj.hi[2], aj.lo[2]}, Ds{ai.hi[2], ai.lo[2]});
    Ds r2 = ds_add(ds_add(ds_sqr(rx), ds_sqr(ry)), ds_sqr(rz));
    Ds ir = ds_rsqrt(r2);
    Ds len = ds_mul(r2, ir);
    Ds db = ds_sub(len, Ds{b.bnd0_hi, b.bnd0_lo});
    Ds fk = Ds{b.fk_hi, b.fk_lo};
    Ds fk_db = ds_mul(fk, db);
    Ds dv = ds_mul(fk_db, ir);
    fjx = ds_mul(rx, dv);
    fjy = ds_mul(ry, dv);
    fjz = ds_mul(rz, dv);
    e_out = ds_mul_f(ds_mul(fk_db, db), 0.5f);
}

static inline void angle_force_ds(Atom ai, Atom aj, Atom ak, GpuAngle a,
                                  uint qgpu_singularity,
                                  thread Ds &gix, thread Ds &giy, thread Ds &giz,
                                  thread Ds &gkx, thread Ds &gky, thread Ds &gkz,
                                  thread Ds &e_out) {
    Ds rji_x = ds_sub(Ds{ai.hi[0], ai.lo[0]}, Ds{aj.hi[0], aj.lo[0]});
    Ds rji_y = ds_sub(Ds{ai.hi[1], ai.lo[1]}, Ds{aj.hi[1], aj.lo[1]});
    Ds rji_z = ds_sub(Ds{ai.hi[2], ai.lo[2]}, Ds{aj.hi[2], aj.lo[2]});
    Ds rjk_x = ds_sub(Ds{ak.hi[0], ak.lo[0]}, Ds{aj.hi[0], aj.lo[0]});
    Ds rjk_y = ds_sub(Ds{ak.hi[1], ak.lo[1]}, Ds{aj.hi[1], aj.lo[1]});
    Ds rjk_z = ds_sub(Ds{ak.hi[2], ak.lo[2]}, Ds{aj.hi[2], aj.lo[2]});

    Ds rji2 = ds_add(ds_add(ds_sqr(rji_x), ds_sqr(rji_y)), ds_sqr(rji_z));
    Ds rjk2 = ds_add(ds_add(ds_sqr(rjk_x), ds_sqr(rjk_y)), ds_sqr(rjk_z));
    Ds bjiinv = ds_rsqrt(rji2);
    Ds bjkinv = ds_rsqrt(rjk2);
    Ds bji2inv = ds_sqr(bjiinv);
    Ds bjk2inv = ds_sqr(bjkinv);
    Ds inv_prod = ds_mul(bjiinv, bjkinv);

    Ds dot_ij = ds_add(ds_add(ds_mul(rji_x, rjk_x), ds_mul(rji_y, rjk_y)),
                       ds_mul(rji_z, rjk_z));
    Ds scp_force = ds_mul(dot_ij, inv_prod);
    Ds lim_hi = (qgpu_singularity != 0u)
        ? Ds{9.990000129e-01f, -1.287460361e-08f}
        : Ds{1.0f, 0.0f};
    Ds scp = ds_clamp_keep_nan(scp_force, ds_neg(lim_hi), lim_hi);
    Ds one = Ds{1.0f, 0.0f};
    Ds s2 = ds_mul(ds_sub(one, scp), ds_add(one, scp));
    Ds s = ds_sqrt(s2);
    Ds angv = ds_acos_with_s(scp, s);
    Ds da = ds_sub(angv, Ds{a.ang0_hi, a.ang0_lo});
    Ds fk = Ds{a.fk_hi, a.fk_lo};
    Ds dv = ds_mul(fk, da);
    e_out = ds_mul_f(ds_mul(dv, da), 0.5f);

    Ds f1;
    Ds scp_use;
    if (qgpu_singularity != 0u) {
        f1 = ds_neg(ds_inv(s));
        scp_use = scp_force;
    } else if (fabs(s.hi) < 1.0e-12f) {
        f1 = Ds{-1.0e12f, 0.0f};
        scp_use = scp;
    } else {
        f1 = ds_neg(ds_inv(s));
        scp_use = scp;
    }

    Ds scale = ds_mul(dv, f1);
    Ds ci = ds_mul(scp_use, bji2inv);
    Ds ck = ds_mul(scp_use, bjk2inv);
    gix = ds_mul(scale, ds_sub(ds_mul(rjk_x, inv_prod), ds_mul(ci, rji_x)));
    giy = ds_mul(scale, ds_sub(ds_mul(rjk_y, inv_prod), ds_mul(ci, rji_y)));
    giz = ds_mul(scale, ds_sub(ds_mul(rjk_z, inv_prod), ds_mul(ci, rji_z)));
    gkx = ds_mul(scale, ds_sub(ds_mul(rji_x, inv_prod), ds_mul(ck, rjk_x)));
    gky = ds_mul(scale, ds_sub(ds_mul(rji_y, inv_prod), ds_mul(ck, rjk_y)));
    gkz = ds_mul(scale, ds_sub(ds_mul(rji_z, inv_prod), ds_mul(ck, rjk_z)));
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
        Ds fjx, fjy, fjz, e_term;
        bond_force_ds(atoms[b.i], atoms[b.j], b, fjx, fjy, fjz, e_term);
        float3 fj = float3(fjx.hi + fjx.lo, fjy.hi + fjy.lo, fjz.hi + fjz.lo);
        uint s0 = 2u * tid;
        slots[s0] = packed_float3(-fj);
        slots[s0 + 1u] = packed_float3(fj);
#if WANT_ENERGIES
        float ev = e_term.hi + e_term.lo;
        if (tid < bu.nbonds_true) {
            eb = ev;
        } else {
            ea = ev;
        }
#endif
    } else if (tid >= bu.angle_tid0 && tid < bu.angle_tid0 + bu.nangles) {
        uint idx = tid - bu.angle_tid0;
        GpuAngle a = angles[idx];
        Ds gix, giy, giz, gkx, gky, gkz, e_term;
        angle_force_ds(atoms[a.i], atoms[a.j], atoms[a.k], a, bu.qgpu_singularity,
                       gix, giy, giz, gkx, gky, gkz, e_term);
#if WANT_ENERGIES
        ea = e_term.hi + e_term.lo;
#endif
        float3 gi = float3(gix.hi + gix.lo, giy.hi + giy.lo, giz.hi + giz.lo);
        float3 gk = float3(gkx.hi + gkx.lo, gky.hi + gky.lo, gkz.hi + gkz.lo);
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

static inline bool b_quant1_ds(Ds v, thread long &q) {
    if (!(isfinite(v.hi) && isfinite(v.lo)
          && fabs(v.hi) <= B_ACC_MAX && fabs(v.lo) <= B_ACC_MAX)) {
        return false;
    }
    float hi_s = v.hi * B_ACC_SCALE;
    float hi_r = rint(hi_s);
    float frac = hi_s - hi_r;
    q = long(hi_r) + long(rint(fma(v.lo, B_ACC_SCALE, frac)));
    return true;
}

static inline bool b_quant3_ds(Ds vx, Ds vy, Ds vz, thread long3 &q) {
    long qx, qy, qz;
    if (!(b_quant1_ds(vx, qx) && b_quant1_ds(vy, qy) && b_quant1_ds(vz, qz))) {
        return false;
    }
    q = long3(qx, qy, qz);
    return true;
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
    float eb_h = 0.0f, eb_l = 0.0f, ea_h = 0.0f, ea_l = 0.0f, et = 0.0f, ei = 0.0f;
#endif
    if (tid < bu.nbonds) {
        GpuBond b = bonds[tid];
        Ds fjx, fjy, fjz, e_term;
        bond_force_ds(atoms[b.i], atoms[b.j], b, fjx, fjy, fjz, e_term);
        long3 q_fj;
        if (!b_quant3_ds(fjx, fjy, fjz, q_fj)) {
            atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);
        } else {
            b_acc_add3(f_acc, b.i, -q_fj);
            b_acc_add3(f_acc, b.j, q_fj);
        }
#if WANT_ENERGIES
        if (tid < bu.nbonds_true) {
            eb_h = e_term.hi;
            eb_l = e_term.lo;
        } else {
            ea_h = e_term.hi;
            ea_l = e_term.lo;
        }
#endif
    } else if (tid >= bu.angle_tid0 && tid < bu.angle_tid0 + bu.nangles) {
        uint idx = tid - bu.angle_tid0;
        GpuAngle a = angles[idx];
        Ds gix, giy, giz, gkx, gky, gkz, e_term;
        angle_force_ds(atoms[a.i], atoms[a.j], atoms[a.k], a, bu.qgpu_singularity,
                       gix, giy, giz, gkx, gky, gkz, e_term);
#if WANT_ENERGIES
        ea_h = e_term.hi;
        ea_l = e_term.lo;
#endif
        long3 q_gi, q_gk;
        if (!(b_quant3_ds(gix, giy, giz, q_gi) && b_quant3_ds(gkx, gky, gkz, q_gk))) {
            atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);
        } else {
            b_acc_add3(f_acc, a.i, q_gi);
            b_acc_add3(f_acc, a.j, -(q_gi + q_gk));
            b_acc_add3(f_acc, a.k, q_gk);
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
    float h0 = eb_h, l0 = eb_l;
    float h1 = ea_h, l1 = ea_l;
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
