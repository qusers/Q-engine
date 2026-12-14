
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

struct GpuSolGroup {
    uint switch_atom;
    uint last_atom;
    uint atom_start;
    uint atom_end;
    uint nonq_start;
    uint nonq_end;
    uint excluded;
    uint pad;
};

struct ListUniforms {
    uint natom;
    uint nat_solute;
    uint nwat;
    uint ncgp_solute;
    uint ntypes;
    uint switch_atoms;
    uint has_lrf;
    uint pp_words;
    uint pw_words;
    uint neigh_capacity;
    float rcpp;
    float rcpp2;
    float rcpw2;
    float rcww2;
    float rclrf2;
    uint uniform_water;
};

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

static inline void sum1(thread float &h, thread float &l, float t) {
    float s = h + t;
    float b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

static inline Ds ds_diff(float ah, float al, float bh, float bl) {
    Ds s = two_sum(ah, -bh);
    return Ds{s.hi, s.lo + (al - bl)};
}

static inline Ds ds_sqr_fast(Ds a) {
    float p = a.hi * a.hi;
    float e = fma(a.hi, a.hi, -p);
    return Ds{p, fma(2.0f * a.hi, a.lo, e)};
}

// Scalarized 16-component harmonic multipole accumulator with 47-bit double-single
// displacement, 1/r, and compensated Priest/Knuth accumulation for `p0`, `p1`,
// `p2`, and `p3` so cancellation across neutral solvent molecules and opposite-sign
// charge groups does not cost digits while avoiding full `ds_add` overhead.
static inline void lrf_accum_ds(
    float4 src_hiq, float3 src_lo,
    Ds cx, Ds cy, Ds cz,
    thread float &p0_h, thread float &p0_l,
    thread float &p1x_h, thread float &p1x_l,
    thread float &p1y_h, thread float &p1y_l,
    thread float &p1z_h, thread float &p1z_l,
    thread float &p2xx_h, thread float &p2xx_l,
    thread float &p2xy_h, thread float &p2xy_l,
    thread float &p2xz_h, thread float &p2xz_l,
    thread float &p2yy_h, thread float &p2yy_l,
    thread float &p2yz_h, thread float &p2yz_l,
    thread float &p3xxx_h, thread float &p3xxx_l,
    thread float &p3xxy_h, thread float &p3xxy_l,
    thread float &p3xxz_h, thread float &p3xxz_l,
    thread float &p3xyy_h, thread float &p3xyy_l,
    thread float &p3xyz_h, thread float &p3xyz_l,
    thread float &p3yyy_h, thread float &p3yyy_l,
    thread float &p3yyz_h, thread float &p3yyz_l
) {
    float q = src_hiq.w;
    if (q == 0.0f) {
        return;
    }
    Ds dx = ds_diff(src_hiq.x, src_lo.x, cx.hi, cx.lo);
    Ds dy = ds_diff(src_hiq.y, src_lo.y, cy.hi, cy.lo);
    Ds dz = ds_diff(src_hiq.z, src_lo.z, cz.hi, cz.lo);

    Ds x2 = ds_sqr_fast(dx);
    Ds y2 = ds_sqr_fast(dy);
    Ds z2 = ds_sqr_fast(dz);
    Ds sxy = two_sum(x2.hi, y2.hi);
    Ds r2 = two_sum(sxy.hi, z2.hi);
    r2.lo += sxy.lo + (x2.lo + y2.lo + z2.lo);

    // ~47-bit double-single 1/sqrt(r2): f32 rsqrt + 1 f32 Newton + 1 Ds Newton.
    float y0 = rsqrt(r2.hi);
    float y1 = y0 * fma(-0.5f * r2.hi, y0 * y0, 1.5f);
    float y1sq_h = y1 * y1;
    float y1sq_l = fma(y1, y1, -y1sq_h);
    float p_hi = r2.hi * y1sq_h;
    float p_lo = fma(r2.hi, y1sq_h, -p_hi);
    p_lo = fma(r2.hi, y1sq_l, fma(r2.lo, y1sq_h, p_lo));
    float err = (1.0f - p_hi) - p_lo;
    float ir_lo = (0.5f * y1) * err;

    float qir_h = q * y1;
    float qir_l = fma(q, y1, -qir_h) + q * ir_lo;
    sum1(p0_h, p0_l, qir_h);
    p0_l += qir_l;

    float ir2_h = y1sq_h;
    float ir2_l = fma(2.0f * y1, ir_lo, y1sq_l);
    float f0_h = qir_h * ir2_h;
    float f0_l = fma(qir_h, ir2_h, -f0_h) + fma(qir_h, ir2_l, qir_l * ir2_h);

    float px_h = -f0_h * dx.hi;
    float px_l = fma(-f0_h, dx.hi, -px_h) - fma(f0_h, dx.lo, f0_l * dx.hi);
    sum1(p1x_h, p1x_l, px_h);
    p1x_l += px_l;

    float py_h = -f0_h * dy.hi;
    float py_l = fma(-f0_h, dy.hi, -py_h) - fma(f0_h, dy.lo, f0_l * dy.hi);
    sum1(p1y_h, p1y_l, py_h);
    p1y_l += py_l;

    float pz_h = -f0_h * dz.hi;
    float pz_l = fma(-f0_h, dz.hi, -pz_h) - fma(f0_h, dz.lo, f0_l * dz.hi);
    sum1(p1z_h, p1z_l, pz_h);
    p1z_l += pz_l;

    float f30_h = 3.0f * f0_h;
    float f30_l = fma(3.0f, f0_h, -f30_h) + 3.0f * f0_l;
    float f1_h = f30_h * ir2_h;
    float f1_l = fma(f30_h, ir2_h, -f1_h) + fma(f30_h, ir2_l, f30_l * ir2_h);

    float f1x_h = f1_h * dx.hi;
    float f1x_l = fma(f1_h, dx.hi, -f1x_h) + fma(f1_h, dx.lo, f1_l * dx.hi);
    float f1y_h = f1_h * dy.hi;
    float f1y_l = fma(f1_h, dy.hi, -f1y_h) + fma(f1_h, dy.lo, f1_l * dy.hi);

    float txx_h = f1x_h * dx.hi;
    float txx_l = fma(f1x_h, dx.hi, -txx_h) + fma(f1x_h, dx.lo, f1x_l * dx.hi);
    sum1(p2xx_h, p2xx_l, txx_h);
    sum1(p2xx_h, p2xx_l, -f0_h);
    p2xx_l += txx_l - f0_l;

    float txy_h = f1x_h * dy.hi;
    float txy_l = fma(f1x_h, dy.hi, -txy_h) + fma(f1x_h, dy.lo, f1x_l * dy.hi);
    sum1(p2xy_h, p2xy_l, txy_h);
    p2xy_l += txy_l;

    float txz_h = f1x_h * dz.hi;
    float txz_l = fma(f1x_h, dz.hi, -txz_h) + fma(f1x_h, dz.lo, f1x_l * dz.hi);
    sum1(p2xz_h, p2xz_l, txz_h);
    p2xz_l += txz_l;

    float tyy_h = f1y_h * dy.hi;
    float tyy_l = fma(f1y_h, dy.hi, -tyy_h) + fma(f1y_h, dy.lo, f1y_l * dy.hi);
    sum1(p2yy_h, p2yy_l, tyy_h);
    sum1(p2yy_h, p2yy_l, -f0_h);
    p2yy_l += tyy_l - f0_l;

    float tyz_h = f1y_h * dz.hi;
    float tyz_l = fma(f1y_h, dz.hi, -tyz_h) + fma(f1y_h, dz.lo, f1y_l * dz.hi);
    sum1(p2yz_h, p2yz_l, tyz_h);
    p2yz_l += tyz_l;

    float dxf = dx.hi;
    float dyf = dy.hi;
    float dzf = dz.hi;
    float r2f = r2.hi;
    float f2 = -f1_h * ir2_h;
    float sx = f2 * dxf;
    float sy = f2 * dyf;
    float sz = f2 * dzf;
    float f5x2_r2 = fma(5.0f, x2.hi, -r2f);
    float f5y2_r2 = fma(5.0f, y2.hi, -r2f);
    float r2_2 = 2.0f * r2f;
    sum1(p3xxx_h, p3xxx_l, sx * (f5x2_r2 - r2_2));
    sum1(p3xxy_h, p3xxy_l, sy * f5x2_r2);
    sum1(p3xxz_h, p3xxz_l, sz * f5x2_r2);
    sum1(p3xyy_h, p3xyy_l, sx * f5y2_r2);
    sum1(p3xyz_h, p3xyz_l, sx * (5.0f * dyf * dzf));
    sum1(p3yyy_h, p3yyy_l, sy * (f5y2_r2 - r2_2));
    sum1(p3yyz_h, p3yyz_l, sz * f5y2_r2);
}

// Tiled scalarized 20-component symmetric LRF multipole-field builder:
// 128-thread TG handles 8 target groups (16 SIMD lanes per target group -> 150 TGs
// on thrombin, 15.0 TGs/core), staging tiles of 128 solute atoms and 64 waters
// (`hi+q` and `lo`) in TG memory with 47-bit compensated `p0`/`p1`/`p2` and compensated `p3`.
kernel void build_lrf_fields_fast(const device Atom *atoms [[buffer(0)]],
                                  const device GpuSolGroup *sol_groups [[buffer(1)]],
                                  const device uint *sol_group_nonq [[buffer(2)]],
                                  const device uint *water_excl [[buffer(3)]],
                                  const device uint *pp_field [[buffer(4)]],
                                  const device uint *pw_field [[buffer(5)]],
                                  const device uint *wp_field [[buffer(6)]],
                                  const device uint *ww_field [[buffer(7)]],
                                  device LrfCentre *lrf_centre [[buffer(8)]],
                                  device float *lrf_phi [[buffer(9)]],
                                  constant ListUniforms &u [[buffer(10)]],
                                  const device ushort *sol_nonq_group [[buffer(11)]],
                                  uint tg_id [[threadgroup_position_in_grid]],
                                  uint ltid [[thread_index_in_threadgroup]],
                                  ushort simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 sh_hiq[192u];
    threadgroup packed_float3 sh_lo[192u];
    threadgroup ushort sh_grp[128u];

    uint ng_total = u.ncgp_solute + u.nwat;
    uint g = tg_id * 8u + (ltid >> 4u);
    uint lane = uint(simd_lane) & 15u;
    bool in_range = g < ng_total;
    bool excl = true;
    if (in_range) {
        excl = (g < u.ncgp_solute)
            ? (sol_groups[g].excluded != 0u)
            : (water_excl[g - u.ncgp_solute] != 0u);
    }
    bool active = in_range && !excl;

    Ds cx = Ds{0.0f, 0.0f}, cy = Ds{0.0f, 0.0f}, cz = Ds{0.0f, 0.0f};
    const device uint *s_row = pp_field;
    const device uint *w_row = pw_field;
    if (active) {
        LrfCentre lc = lrf_centre[g];
        cx = Ds{lc.hi[0], lc.lo[0]};
        cy = Ds{lc.hi[1], lc.lo[1]};
        cz = Ds{lc.hi[2], lc.lo[2]};
        s_row = (g < u.ncgp_solute)
            ? (pp_field + g * u.pp_words)
            : (wp_field + (g - u.ncgp_solute) * u.pp_words);
        w_row = (g < u.ncgp_solute)
            ? (pw_field + g * u.pw_words)
            : (ww_field + (g - u.ncgp_solute) * u.pw_words);
    }

    float p0_h = 0.0f, p0_l = 0.0f;
    float p1x_h = 0.0f, p1x_l = 0.0f;
    float p1y_h = 0.0f, p1y_l = 0.0f;
    float p1z_h = 0.0f, p1z_l = 0.0f;
    float p2xx_h = 0.0f, p2xx_l = 0.0f;
    float p2xy_h = 0.0f, p2xy_l = 0.0f;
    float p2xz_h = 0.0f, p2xz_l = 0.0f;
    float p2yy_h = 0.0f, p2yy_l = 0.0f;
    float p2yz_h = 0.0f, p2yz_l = 0.0f;
    float p3xxx_h = 0.0f, p3xxx_l = 0.0f;
    float p3xxy_h = 0.0f, p3xxy_l = 0.0f;
    float p3xxz_h = 0.0f, p3xxz_l = 0.0f;
    float p3xyy_h = 0.0f, p3xyy_l = 0.0f;
    float p3xyz_h = 0.0f, p3xyz_l = 0.0f;
    float p3yyy_h = 0.0f, p3yyy_l = 0.0f;
    float p3yyz_h = 0.0f, p3yyz_l = 0.0f;

    // 1. Solute source atoms tiled 128 at a time through TG memory.
    uint n_sol_nonq = (u.ncgp_solute > 0u) ? sol_groups[u.ncgp_solute - 1u].nonq_end : 0u;
    for (uint k0 = 0u; k0 < n_sol_nonq; k0 += 128u) {
        uint tile_n = min(128u, n_sol_nonq - k0);
        if (ltid < tile_n) {
            Atom a = atoms[sol_group_nonq[k0 + ltid]];
            sh_hiq[ltid] = float4(float3(a.hi), a.q);
            sh_lo[ltid] = a.lo;
            sh_grp[ltid] = sol_nonq_group[k0 + ltid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            uint sg_w0 = uint(sh_grp[0]) >> 5u;
            uint sg_w_last = uint(sh_grp[tile_n - 1u]) >> 5u;
            uint sb0 = s_row[sg_w0];
            uint sb1 = (sg_w0 + 1u < u.pp_words) ? s_row[sg_w0 + 1u] : 0u;
            bool two_words = (sg_w_last <= sg_w0 + 1u);
            uint sb_or = (sg_w_last == sg_w0) ? sb0 : (sb0 | sb1);
            if (!two_words || sb_or != 0u) {
                for (uint m = lane; m < tile_n; m += 16u) {
                    uint sg = uint(sh_grp[m]);
                    uint wd = sg >> 5u;
                    uint bits = (wd == sg_w0) ? sb0 : ((wd == sg_w0 + 1u) ? sb1 : s_row[wd]);
                    if ((bits & (1u << (sg & 31u))) != 0u) {
                        lrf_accum_ds(
                            sh_hiq[m], float3(sh_lo[m]), cx, cy, cz,
                            p0_h, p0_l, p1x_h, p1x_l, p1y_h, p1y_l, p1z_h, p1z_l,
                            p2xx_h, p2xx_l, p2xy_h, p2xy_l, p2xz_h, p2xz_l,
                            p2yy_h, p2yy_l, p2yz_h, p2yz_l,
                            p3xxx_h, p3xxx_l, p3xxy_h, p3xxy_l, p3xxz_h, p3xxz_l,
                            p3xyy_h, p3xyy_l, p3xyz_h, p3xyz_l, p3yyy_h, p3yyy_l,
                            p3yyz_h, p3yyz_l);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Water source molecules tiled 64 waters (192 atoms) at a time through TG memory.
    for (uint w0 = 0u; w0 < u.nwat; w0 += 64u) {
        uint tile_w = min(64u, u.nwat - w0);
        uint n_at = tile_w * 3u;
        uint base_a = u.nat_solute + 3u * w0;
        if (ltid < n_at) {
            Atom a = atoms[base_a + ltid];
            sh_hiq[ltid] = float4(float3(a.hi), a.q);
            sh_lo[ltid] = a.lo;
        }
        if (ltid + 128u < n_at) {
            Atom a = atoms[base_a + ltid + 128u];
            sh_hiq[ltid + 128u] = float4(float3(a.hi), a.q);
            sh_lo[ltid + 128u] = a.lo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            uint wd0 = w0 >> 5u;
            uint wb0 = w_row[wd0];
            uint wb1 = (wd0 + 1u < u.pw_words) ? w_row[wd0 + 1u] : 0u;
            if ((wb0 | wb1) != 0u) {
                for (uint m = lane; m < tile_w; m += 16u) {
                    uint wb = (m < 32u) ? wb0 : wb1;
                    if ((wb & (1u << (m & 31u))) != 0u) {
                        uint bm = 3u * m;
                        lrf_accum_ds(
                            sh_hiq[bm], float3(sh_lo[bm]), cx, cy, cz,
                            p0_h, p0_l, p1x_h, p1x_l, p1y_h, p1y_l, p1z_h, p1z_l,
                            p2xx_h, p2xx_l, p2xy_h, p2xy_l, p2xz_h, p2xz_l,
                            p2yy_h, p2yy_l, p2yz_h, p2yz_l,
                            p3xxx_h, p3xxx_l, p3xxy_h, p3xxy_l, p3xxz_h, p3xxz_l,
                            p3xyy_h, p3xyy_l, p3xyz_h, p3xyz_l, p3yyy_h, p3yyy_l,
                            p3yyz_h, p3yyz_l);
                        lrf_accum_ds(
                            sh_hiq[bm + 1u], float3(sh_lo[bm + 1u]), cx, cy, cz,
                            p0_h, p0_l, p1x_h, p1x_l, p1y_h, p1y_l, p1z_h, p1z_l,
                            p2xx_h, p2xx_l, p2xy_h, p2xy_l, p2xz_h, p2xz_l,
                            p2yy_h, p2yy_l, p2yz_h, p2yz_l,
                            p3xxx_h, p3xxx_l, p3xxy_h, p3xxy_l, p3xxz_h, p3xxz_l,
                            p3xyy_h, p3xyy_l, p3xyz_h, p3xyz_l, p3yyy_h, p3yyy_l,
                            p3yyz_h, p3yyz_l);
                        lrf_accum_ds(
                            sh_hiq[bm + 2u], float3(sh_lo[bm + 2u]), cx, cy, cz,
                            p0_h, p0_l, p1x_h, p1x_l, p1y_h, p1y_l, p1z_h, p1z_l,
                            p2xx_h, p2xx_l, p2xy_h, p2xy_l, p2xz_h, p2xz_l,
                            p2yy_h, p2yy_l, p2yz_h, p2yz_l,
                            p3xxx_h, p3xxx_l, p3xxy_h, p3xxy_l, p3xxz_h, p3xxz_l,
                            p3xyy_h, p3xyy_l, p3xyz_h, p3xyz_l, p3yyy_h, p3yyy_l,
                            p3yyz_h, p3yyz_l);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. 16-lane SIMD reduction (zero TG memory, zero barrier).
    Ds p0 = two_sum(p0_h, p0_l);
    Ds p1x = two_sum(p1x_h, p1x_l);
    Ds p1y = two_sum(p1y_h, p1y_l);
    Ds p1z = two_sum(p1z_h, p1z_l);
    Ds p2xx = two_sum(p2xx_h, p2xx_l);
    Ds p2xy = two_sum(p2xy_h, p2xy_l);
    Ds p2xz = two_sum(p2xz_h, p2xz_l);
    Ds p2yy = two_sum(p2yy_h, p2yy_l);
    Ds p2yz = two_sum(p2yz_h, p2yz_l);
    Ds p3xxx = two_sum(p3xxx_h, p3xxx_l);
    Ds p3xxy = two_sum(p3xxy_h, p3xxy_l);
    Ds p3xxz = two_sum(p3xxz_h, p3xxz_l);
    Ds p3xyy = two_sum(p3xyy_h, p3xyy_l);
    Ds p3xyz = two_sum(p3xyz_h, p3xyz_l);
    Ds p3yyy = two_sum(p3yyy_h, p3yyy_l);
    Ds p3yyz = two_sum(p3yyz_h, p3yyz_l);
    for (ushort off = 8u; off > 0u; off >>= 1u) {
        p0 = ds_add(p0, Ds{simd_shuffle_down(p0.hi, off), simd_shuffle_down(p0.lo, off)});
        p1x = ds_add(p1x, Ds{simd_shuffle_down(p1x.hi, off), simd_shuffle_down(p1x.lo, off)});
        p1y = ds_add(p1y, Ds{simd_shuffle_down(p1y.hi, off), simd_shuffle_down(p1y.lo, off)});
        p1z = ds_add(p1z, Ds{simd_shuffle_down(p1z.hi, off), simd_shuffle_down(p1z.lo, off)});
        p2xx = ds_add(p2xx, Ds{simd_shuffle_down(p2xx.hi, off), simd_shuffle_down(p2xx.lo, off)});
        p2xy = ds_add(p2xy, Ds{simd_shuffle_down(p2xy.hi, off), simd_shuffle_down(p2xy.lo, off)});
        p2xz = ds_add(p2xz, Ds{simd_shuffle_down(p2xz.hi, off), simd_shuffle_down(p2xz.lo, off)});
        p2yy = ds_add(p2yy, Ds{simd_shuffle_down(p2yy.hi, off), simd_shuffle_down(p2yy.lo, off)});
        p2yz = ds_add(p2yz, Ds{simd_shuffle_down(p2yz.hi, off), simd_shuffle_down(p2yz.lo, off)});
        p3xxx = ds_add(p3xxx, Ds{simd_shuffle_down(p3xxx.hi, off), simd_shuffle_down(p3xxx.lo, off)});
        p3xxy = ds_add(p3xxy, Ds{simd_shuffle_down(p3xxy.hi, off), simd_shuffle_down(p3xxy.lo, off)});
        p3xxz = ds_add(p3xxz, Ds{simd_shuffle_down(p3xxz.hi, off), simd_shuffle_down(p3xxz.lo, off)});
        p3xyy = ds_add(p3xyy, Ds{simd_shuffle_down(p3xyy.hi, off), simd_shuffle_down(p3xyy.lo, off)});
        p3xyz = ds_add(p3xyz, Ds{simd_shuffle_down(p3xyz.hi, off), simd_shuffle_down(p3xyz.lo, off)});
        p3yyy = ds_add(p3yyy, Ds{simd_shuffle_down(p3yyy.hi, off), simd_shuffle_down(p3yyy.lo, off)});
        p3yyz = ds_add(p3yyz, Ds{simd_shuffle_down(p3yyz.hi, off), simd_shuffle_down(p3yyz.lo, off)});
    }

    if (in_range && lane == 0u) {
        if (excl) {
            lrf_centre[g].phi0_hi = 0.0f;
            lrf_centre[g].phi0_lo = 0.0f;
            device float *dst = lrf_phi + 20u * g;
            for (uint c = 0u; c < 20u; c++) {
                dst[c] = 0.0f;
            }
        } else {
            Ds p0n = two_sum(p0.hi, p0.lo);
            lrf_centre[g].phi0_hi = p0n.hi;
            lrf_centre[g].phi0_lo = p0n.lo;
            device float *dst = lrf_phi + 20u * g;
            dst[0] = p0n.hi + p0n.lo;
            dst[1] = p1x.hi + p1x.lo;
            dst[2] = p1y.hi + p1y.lo;
            dst[3] = p1z.hi + p1z.lo;
            Ds p2zz = ds_add(p2xx, p2yy);
            dst[4] = p2xx.hi + p2xx.lo;
            dst[5] = p2xy.hi + p2xy.lo;
            dst[6] = p2xz.hi + p2xz.lo;
            dst[7] = p2yy.hi + p2yy.lo;
            dst[8] = p2yz.hi + p2yz.lo;
            dst[9] = -(p2zz.hi + p2zz.lo);
            Ds p3xzz = ds_add(p3xxx, p3xyy);
            Ds p3yzz = ds_add(p3xxy, p3yyy);
            Ds p3zzz = ds_add(p3xxz, p3yyz);
            dst[10] = p3xxx.hi + p3xxx.lo;
            dst[11] = p3xxy.hi + p3xxy.lo;
            dst[12] = p3xxz.hi + p3xxz.lo;
            dst[13] = p3xyy.hi + p3xyy.lo;
            dst[14] = p3xyz.hi + p3xyz.lo;
            dst[15] = -(p3xzz.hi + p3xzz.lo);
            dst[16] = p3yyy.hi + p3yyy.lo;
            dst[17] = p3yyz.hi + p3yyz.lo;
            dst[18] = -(p3yzz.hi + p3yzz.lo);
            dst[19] = -(p3zzz.hi + p3zzz.lo);
        }
    }
}
