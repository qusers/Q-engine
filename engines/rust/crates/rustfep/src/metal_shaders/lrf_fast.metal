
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

static inline void simd_reduce1_hl(thread float &h, thread float &l) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float oh = simd_shuffle_down(h, off);
        float ol = simd_shuffle_down(l, off);
        sum1(h, l, oh);
        l += ol;
    }
}

// Accumulates the 16 independent harmonic multipole components for `q/r`
// (`p0`, `p1[3]`, `p2[5]` without `zz`, `p3[7]` without `xzz, yzz, zzz`);
// the remaining 4 components are exact linear combinations by Laplace's equation
// (`nabla^2 (1/r) = 0`) reconstructed once at threadgroup writeback.
static inline float lrf_accum_f4_ret_p0(float4 src,
                                        float3 c_hi,
                                        thread float *p1,
                                        thread float *p2,
                                        thread float *p3) {
    float q = src.w;
    float3 d = src.xyz - c_hi;
    float x2 = d.x * d.x;
    float y2 = d.y * d.y;
    float r2 = x2 + y2 + d.z * d.z;
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    float qir = q * ir;
    float f0 = qir * ir2;
    float f1 = 3.0f * f0 * ir2;
    float f2 = -f1 * ir2;

    p1[0] -= f0 * d.x;
    p1[1] -= f0 * d.y;
    p1[2] -= f0 * d.z;

    float f1x = f1 * d.x;
    float f1y = f1 * d.y;
    p2[0] += f1 * x2 - f0;
    p2[1] += f1x * d.y;
    p2[2] += f1x * d.z;
    p2[3] += f1 * y2 - f0;
    p2[4] += f1y * d.z;

    float sx = f2 * d.x;
    float sy = f2 * d.y;
    float sz = f2 * d.z;
    float f5x2 = 5.0f * x2;
    float f5y2 = 5.0f * y2;
    float r2_3 = 3.0f * r2;
    p3[0] += sx * (f5x2 - r2_3);
    p3[1] += sy * (f5x2 - r2);
    p3[2] += sz * (f5x2 - r2);
    p3[3] += sx * (f5y2 - r2);
    p3[4] += sx * (5.0f * d.y * d.z);
    p3[5] += sy * (f5y2 - r2_3);
    p3[6] += sz * (f5y2 - r2);
    return qir;
}

static inline void lrf_accum_f4(float4 src,
                                float3 c_hi,
                                thread float &p0h,
                                thread float &p0l,
                                thread float *p1,
                                thread float *p2,
                                thread float *p3) {
    float qir = lrf_accum_f4_ret_p0(src, c_hi, p1, p2, p3);
    sum1(p0h, p0l, qir);
}

// Fast deterministic 20-component symmetric LRF multipole-field builder (64 threads / 2 SIMD groups).
// Uses direct bitmask compaction over `w_row` and `s_row`, 128-bit `float4` loads,
// hardware `rsqrt`, FMA, per-water compensated `p0`, and Laplace harmonicity (`nabla^2(1/r) = 0`).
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
                                  uint g [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  ushort simd_lane [[thread_index_in_simdgroup]],
                                  ushort simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_v[2u * 20u];
    threadgroup float sh_p0l[2u];
    threadgroup uint sh_q[2u * 32u];
    uint ng_total = u.ncgp_solute + u.nwat;
    if (g >= ng_total) {
        return;
    }
    bool excl = (g < u.ncgp_solute)
        ? (sol_groups[g].excluded != 0u)
        : (water_excl[g - u.ncgp_solute] != 0u);
    if (excl) {
        if (tid == 0u) {
            lrf_centre[g].phi0_hi = 0.0f;
            lrf_centre[g].phi0_lo = 0.0f;
        }
        if (tid < 20u) {
            lrf_phi[20u * g + tid] = 0.0f;
        }
        return;
    }
    LrfCentre lc = lrf_centre[g];
    float3 c_hi = float3(lc.hi) + float3(lc.lo);

    float p0h = 0.0f, p0l = 0.0f;
    float p1[3] = {0.0f, 0.0f, 0.0f};
    float p2[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float p3[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint q_base = uint(simd_id) * 32u;

    uint lane_bit = 1u << uint(simd_lane);
    uint low_mask = lane_bit - 1u;

    if (u.ncgp_solute > 0u) {
        const device uint *s_row = (g < u.ncgp_solute)
            ? (pp_field + g * u.pp_words)
            : (wp_field + (g - u.ncgp_solute) * u.pp_words);
        uint q_len = 0u;
        for (uint word = uint(simd_id); word < u.pp_words; word += 2u) {
            uint bits = s_row[word];
            if (bits == 0u) {
                continue;
            }
            bool act = (bits & lane_bit) != 0u;
            uint n_act = popcount(bits);
            uint rank = popcount(bits & low_mask);
            uint sg = word * 32u + uint(simd_lane);
            uint space = 32u - q_len;
            if (act && rank < space) {
                sh_q[q_base + q_len + rank] = sg;
            }
            q_len += n_act;
            if (q_len >= 32u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                GpuSolGroup gs = sol_groups[sh_q[q_base + uint(simd_lane)]];
                for (uint k = gs.nonq_start; k < gs.nonq_end; k++) {
                    lrf_accum_f4(atoms_f4[sol_group_nonq[k]], c_hi, p0h, p0l, p1, p2, p3);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (act && rank >= space) {
                    sh_q[q_base + (rank - space)] = sg;
                }
                q_len -= 32u;
            }
        }
        if (q_len > 0u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (uint(simd_lane) < q_len) {
                GpuSolGroup gs = sol_groups[sh_q[q_base + uint(simd_lane)]];
                for (uint k = gs.nonq_start; k < gs.nonq_end; k++) {
                    lrf_accum_f4(atoms_f4[sol_group_nonq[k]], c_hi, p0h, p0l, p1, p2, p3);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (u.nwat > 0u) {
        const device uint *w_row = (g < u.ncgp_solute)
            ? (pw_field + g * u.pw_words)
            : (ww_field + (g - u.ncgp_solute) * u.pw_words);
        uint q_len = 0u;
        for (uint word = uint(simd_id); word < u.pw_words; word += 2u) {
            uint bits = w_row[word];
            if (bits == 0u) {
                continue;
            }
            bool act = (bits & lane_bit) != 0u;
            uint n_act = popcount(bits);
            uint rank = popcount(bits & low_mask);
            uint sw = word * 32u + uint(simd_lane);
            uint space = 32u - q_len;
            if (act && rank < space) {
                sh_q[q_base + q_len + rank] = sw;
            }
            q_len += n_act;
            if (q_len >= 32u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint o = u.nat_solute + 3u * sh_q[q_base + uint(simd_lane)];
                lrf_accum_f4(atoms_f4[o], c_hi, p0h, p0l, p1, p2, p3);
                lrf_accum_f4(atoms_f4[o + 1u], c_hi, p0h, p0l, p1, p2, p3);
                lrf_accum_f4(atoms_f4[o + 2u], c_hi, p0h, p0l, p1, p2, p3);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (act && rank >= space) {
                    sh_q[q_base + (rank - space)] = sw;
                }
                q_len -= 32u;
            }
        }
        if (q_len > 0u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (uint(simd_lane) < q_len) {
                uint o = u.nat_solute + 3u * sh_q[q_base + uint(simd_lane)];
                lrf_accum_f4(atoms_f4[o], c_hi, p0h, p0l, p1, p2, p3);
                lrf_accum_f4(atoms_f4[o + 1u], c_hi, p0h, p0l, p1, p2, p3);
                lrf_accum_f4(atoms_f4[o + 2u], c_hi, p0h, p0l, p1, p2, p3);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simd_reduce1_hl(p0h, p0l);
    for (uint c = 0u; c < 3u; c++) {
        p1[c] = simd_sum(p1[c]);
    }
    for (uint c = 0u; c < 5u; c++) {
        p2[c] = simd_sum(p2[c]);
    }
    for (uint c = 0u; c < 7u; c++) {
        p3[c] = simd_sum(p3[c]);
    }
    if (simd_lane == 0u) {
        uint base = uint(simd_id) * 20u;
        sh_v[base + 0u] = p0h;
        sh_p0l[simd_id] = p0l;
        sh_v[base + 1u] = p1[0];
        sh_v[base + 2u] = p1[1];
        sh_v[base + 3u] = p1[2];
        sh_v[base + 4u] = p2[0];
        sh_v[base + 5u] = p2[1];
        sh_v[base + 6u] = p2[2];
        sh_v[base + 7u] = p2[3];
        sh_v[base + 8u] = p2[4];
        sh_v[base + 9u] = -(p2[0] + p2[3]);
        sh_v[base + 10u] = p3[0];
        sh_v[base + 11u] = p3[1];
        sh_v[base + 12u] = p3[2];
        sh_v[base + 13u] = p3[3];
        sh_v[base + 14u] = p3[4];
        sh_v[base + 15u] = -(p3[0] + p3[3]);
        sh_v[base + 16u] = p3[5];
        sh_v[base + 17u] = p3[6];
        sh_v[base + 18u] = -(p3[1] + p3[5]);
        sh_v[base + 19u] = -(p3[2] + p3[6]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        Ds acc = ds_add(Ds{sh_v[0], sh_p0l[0]}, Ds{sh_v[20], sh_p0l[1]});
        lrf_centre[g].phi0_hi = acc.hi;
        lrf_centre[g].phi0_lo = acc.lo;
        lrf_phi[20u * g + 0u] = acc.hi;
    } else if (tid < 20u) {
        lrf_phi[20u * g + tid] = sh_v[tid] + sh_v[20u + tid];
    }
}
