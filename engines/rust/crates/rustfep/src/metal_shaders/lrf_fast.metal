
#include <metal_stdlib>
using namespace metal;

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

static inline void sum1(thread float &h, thread float &l, float t) {
    float s = h + t;
    float b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

// Scalarized 16-component harmonic multipole accumulator (`p0` returned, `p1..p3`
// in scalar registers so Apple GPU never spills thread-local arrays).
static inline float lrf_accum_scalar(
    float4 src, float3 c_hi,
    thread float &p1x, thread float &p1y, thread float &p1z,
    thread float &p2xx, thread float &p2xy, thread float &p2xz,
    thread float &p2yy, thread float &p2yz,
    thread float &p3xxx, thread float &p3xxy, thread float &p3xxz,
    thread float &p3xyy, thread float &p3xyz, thread float &p3yyy, thread float &p3yyz
) {
    float q = src.w;
    float3 d = src.xyz - c_hi;
    float x2 = d.x * d.x;
    float y2 = d.y * d.y;
    float r2 = x2 + y2 + d.z * d.z;
    float ir = rsqrt(r2);
    ir = ir * fma(-0.5f * r2, ir * ir, 1.5f);
    float ir2 = ir * ir;
    float qir = q * ir;
    float f0 = qir * ir2;
    float f1 = 3.0f * f0 * ir2;
    float f2 = -f1 * ir2;

    p1x -= f0 * d.x;
    p1y -= f0 * d.y;
    p1z -= f0 * d.z;

    float f1x = f1 * d.x;
    float f1y = f1 * d.y;
    p2xx += f1 * x2 - f0;
    p2xy += f1x * d.y;
    p2xz += f1x * d.z;
    p2yy += f1 * y2 - f0;
    p2yz += f1y * d.z;

    float sx = f2 * d.x;
    float sy = f2 * d.y;
    float sz = f2 * d.z;
    float f5x2_r2 = 5.0f * x2 - r2;
    float f5y2_r2 = 5.0f * y2 - r2;
    float r2_2 = 2.0f * r2;
    p3xxx += sx * (f5x2_r2 - r2_2);
    p3xxy += sy * f5x2_r2;
    p3xxz += sz * f5x2_r2;
    p3xyy += sx * f5y2_r2;
    p3xyz += sx * (5.0f * d.y * d.z);
    p3yyy += sy * (f5y2_r2 - r2_2);
    p3yyz += sz * f5y2_r2;
    return qir;
}

// Tiled scalarized 20-component symmetric LRF multipole-field builder:
// 128-thread TG handles 8 target groups (16 SIMD lanes per target group → 150 TGs
// on thrombin, 15.0 TGs/core), staging tiles of 128 solute atoms and 64 waters in
// TG memory with scalarized accumulators and 2-word tile bitmask caching.
kernel void build_lrf_fields_fast(const device float4 *atoms_f4 [[buffer(0)]],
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
    threadgroup float4 sh_w[192u];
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

    float3 c_hi = float3(0.0f);
    const device uint *s_row = pp_field;
    const device uint *w_row = pw_field;
    if (active) {
        LrfCentre lc = lrf_centre[g];
        c_hi = float3(lc.hi) + float3(lc.lo);
        s_row = (g < u.ncgp_solute)
            ? (pp_field + g * u.pp_words)
            : (wp_field + (g - u.ncgp_solute) * u.pp_words);
        w_row = (g < u.ncgp_solute)
            ? (pw_field + g * u.pw_words)
            : (ww_field + (g - u.ncgp_solute) * u.pw_words);
    }

    float p0h = 0.0f, p0l = 0.0f;
    float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f;
    float p2xx = 0.0f, p2xy = 0.0f, p2xz = 0.0f, p2yy = 0.0f, p2yz = 0.0f;
    float p3xxx = 0.0f, p3xxy = 0.0f, p3xxz = 0.0f, p3xyy = 0.0f, p3xyz = 0.0f;
    float p3yyy = 0.0f, p3yyz = 0.0f;

    // 1. Solute source atoms tiled 128 at a time through TG memory.
    uint n_sol_nonq = (u.ncgp_solute > 0u) ? sol_groups[u.ncgp_solute - 1u].nonq_end : 0u;
    for (uint k0 = 0u; k0 < n_sol_nonq; k0 += 128u) {
        uint tile_n = min(128u, n_sol_nonq - k0);
        if (ltid < tile_n) {
            sh_w[ltid] = atoms_f4[sol_group_nonq[k0 + ltid]];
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
                        float qir = lrf_accum_scalar(
                            sh_w[m], c_hi,
                            p1x, p1y, p1z,
                            p2xx, p2xy, p2xz, p2yy, p2yz,
                            p3xxx, p3xxy, p3xxz, p3xyy, p3xyz, p3yyy, p3yyz);
                        sum1(p0h, p0l, qir);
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
            sh_w[ltid] = atoms_f4[base_a + ltid];
        }
        if (ltid + 128u < n_at) {
            sh_w[ltid + 128u] = atoms_f4[base_a + ltid + 128u];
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
                        float qir_o = lrf_accum_scalar(
                            sh_w[bm], c_hi,
                            p1x, p1y, p1z,
                            p2xx, p2xy, p2xz, p2yy, p2yz,
                            p3xxx, p3xxy, p3xxz, p3xyy, p3xyz, p3yyy, p3yyz);
                        float qir_h1 = lrf_accum_scalar(
                            sh_w[bm + 1u], c_hi,
                            p1x, p1y, p1z,
                            p2xx, p2xy, p2xz, p2yy, p2yz,
                            p3xxx, p3xxy, p3xxz, p3xyy, p3xyz, p3yyy, p3yyz);
                        float qir_h2 = lrf_accum_scalar(
                            sh_w[bm + 2u], c_hi,
                            p1x, p1y, p1z,
                            p2xx, p2xy, p2xz, p2yy, p2yz,
                            p3xxx, p3xxy, p3xxz, p3xyy, p3xyz, p3yyy, p3yyz);
                        sum1(p0h, p0l, (qir_o + qir_h1) + qir_h2);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. 16-lane SIMD reduction (zero TG memory, zero barrier).
    for (ushort off = 8u; off > 0u; off >>= 1u) {
        float oh = simd_shuffle_down(p0h, off);
        float ol = simd_shuffle_down(p0l, off);
        sum1(p0h, p0l, oh);
        p0l += ol;
        p1x += simd_shuffle_down(p1x, off);
        p1y += simd_shuffle_down(p1y, off);
        p1z += simd_shuffle_down(p1z, off);
        p2xx += simd_shuffle_down(p2xx, off);
        p2xy += simd_shuffle_down(p2xy, off);
        p2xz += simd_shuffle_down(p2xz, off);
        p2yy += simd_shuffle_down(p2yy, off);
        p2yz += simd_shuffle_down(p2yz, off);
        p3xxx += simd_shuffle_down(p3xxx, off);
        p3xxy += simd_shuffle_down(p3xxy, off);
        p3xxz += simd_shuffle_down(p3xxz, off);
        p3xyy += simd_shuffle_down(p3xyy, off);
        p3xyz += simd_shuffle_down(p3xyz, off);
        p3yyy += simd_shuffle_down(p3yyy, off);
        p3yyz += simd_shuffle_down(p3yyz, off);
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
            Ds p0 = two_sum(p0h, p0l);
            lrf_centre[g].phi0_hi = p0.hi;
            lrf_centre[g].phi0_lo = p0.lo;
            device float *dst = lrf_phi + 20u * g;
            dst[0] = p0.hi + p0.lo;
            dst[1] = p1x;
            dst[2] = p1y;
            dst[3] = p1z;
            dst[4] = p2xx;
            dst[5] = p2xy;
            dst[6] = p2xz;
            dst[7] = p2yy;
            dst[8] = p2yz;
            dst[9] = -(p2xx + p2yy);
            dst[10] = p3xxx;
            dst[11] = p3xxy;
            dst[12] = p3xxz;
            dst[13] = p3xyy;
            dst[14] = p3xyz;
            dst[15] = -(p3xxx + p3xyy);
            dst[16] = p3yyy;
            dst[17] = p3yyz;
            dst[18] = -(p3xxy + p3yyy);
            dst[19] = -(p3xxz + p3yyz);
        }
    }
}
