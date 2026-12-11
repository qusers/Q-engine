
#include <metal_stdlib>
using namespace metal;

struct TileUniforms {
    uint natom;
    uint nat_solute;
    uint nwat;
    uint ncgp_solute;
    uint n_act;
    uint nt;
    uint pp_words;
    uint pw_words;
    uint is_geometric;
    uint has_lj2;
    float el14;
    float q_ow;
    float q_h1w;
    float q_h2w;
    float cc_oo_x;
    float cc_oo_y;
    float qq_oo;
    float qq_oh1;
    float qq_oh2;
    float qq_h1h1;
    float qq_h1h2;
    float qq_h2h2;
    uint max_pw_waters;
    uint max_ww_partners;
    uint neigh_capacity;
    uint pad0;
    uint pad1;
    uint pad2;
};

// TwoSum compensated sum (exact regardless of `|h|` vs `|t|`; immune to FMA).
static inline void sum3(thread float3 &h, thread float3 &l, float3 t) {
    float3 s = h + t;
    float3 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

#if WANT_ENERGIES
static inline void sum2(thread float2 &h, thread float2 &l, float2 t) {
    float2 s = h + t;
    float2 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}
#endif

// Branchless fixed-point pair-force scale (`2^20`, 1 LSB = 9.537e-7 kcal/mol/A,
// i32 range +/-2048 kcal/mol/A). Each lane sums the exact L1 norm of scaled forces
// `f_l1 += |fs_v.x| + |fs_v.y| + |fs_v.z|`; `P32_L1_LIM = 2.0e9f` (~1907 kcal/mol/A
// per lane/site, 4-8x above normal MD) strictly prevents i32 wraparound for any cutoff
// and catches every close-contact / NaN / Inf (emitting `NAN` for f64 rollback).
constant float P32_SCALE = 1048576.0f;
constant float P32_INV = 1.0f / 1048576.0f;
constant float P32_L1_LIM = 2.0e9f;

static inline long shfl_down_long(long v, ushort off) {
    ulong u = ulong(v);
    uint2 u2 = simd_shuffle_down(uint2(uint(u & 0xffffffffull), uint(u >> 32u)), off);
    return long((ulong(u2.y) << 32u) | ulong(u2.x));
}

static inline long3 shfl_down_long3(long3 v, ushort off) {
    return long3(shfl_down_long(v.x, off),
                 shfl_down_long(v.y, off),
                 shfl_down_long(v.z, off));
}

static inline void long3_to_hl(long3 qtot, thread float3 &gh, thread float3 &gl) {
    float fxf = float(qtot.x), fyf = float(qtot.y), fzf = float(qtot.z);
    gh = float3(fxf, fyf, fzf) * P32_INV;
    gl = float3(float(qtot.x - long(fxf)),
                float(qtot.y - long(fyf)),
                float(qtot.z - long(fzf))) * P32_INV;
}

static inline int3 eval_code1_arith_q(float3 dx, float qq, float2 lji, float2 ljj,
                                      thread float &f_l1
#if WANT_ENERGIES
                                      , thread float2 &eh, thread float2 &el
#endif
) {
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    float vel = qq * ir;
    float sr = (lji.x + ljj.x) * ir;
    float sr2 = sr * sr;
    float sr6 = sr2 * sr2 * sr2;
    float bsr6 = (lji.y * ljj.y) * sr6;
#if WANT_ENERGIES
    sum2(eh, el, float2(vel, bsr6 * (sr6 - 2.0f)));
#endif
    float f_raw = (vel - 12.0f * bsr6 * (1.0f - sr6)) * P32_SCALE;
    f_l1 += fabs(f_raw * ir);
    return int3(rint((ir2 * f_raw) * dx));
}

static inline int3 eval_code1_geom_q(float3 dx, float qq, float2 lji, float2 ljj,
                                     thread float &f_l1
#if WANT_ENERGIES
                                     , thread float2 &eh, thread float2 &el
#endif
) {
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    float ir6 = ir2 * ir2 * ir2;
    float vel = qq * ir;
    float va = (lji.x * ljj.x) * (ir6 * ir6);
    float vb = (lji.y * ljj.y) * ir6;
#if WANT_ENERGIES
    sum2(eh, el, float2(vel, va - vb));
#endif
    float f_raw = (vel + 12.0f * va - 6.0f * vb) * P32_SCALE;
    f_l1 += fabs(f_raw * ir);
    return int3(rint((ir2 * f_raw) * dx));
}

static inline int3 eval_cc_pair_q(float3 dx, float qq, float2 cc,
                                  thread float &f_l1
#if WANT_ENERGIES
                                  , thread float2 &eh, thread float2 &el
#endif
) {
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    float ir6 = ir2 * ir2 * ir2;
    float vel = qq * ir;
    float va = cc.x * (ir6 * ir6);
    float vb = cc.y * ir6;
#if WANT_ENERGIES
    sum2(eh, el, float2(vel, va - vb));
#endif
    float f_raw = (vel + 12.0f * va - 6.0f * vb) * P32_SCALE;
    f_l1 += fabs(f_raw * ir);
    return int3(rint((ir2 * f_raw) * dx));
}

static inline int3 eval_coul_pair_q(float3 dx, float qq,
                                    thread float &f_l1
#if WANT_ENERGIES
                                    , thread float2 &eh, thread float2 &el
#endif
) {
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    float ir = rsqrt(r2);
    float vel_s = (qq * P32_SCALE) * ir;
#if WANT_ENERGIES
    sum2(eh, el, float2(vel_s * P32_INV, 0.0f));
#endif
    f_l1 += fabs(vel_s * ir);
    return int3(rint((vel_s * (ir * ir)) * dx));
}

static inline bool has_rel_pair(uint p,
                                uint q,
                                uint2 near_mask,
                                uint long_lo,
                                uint long_hi,
                                const device uint *long_partners) {
    if (q > p) {
        uint d = q - p;
        if (d <= 32u) {
            return (near_mask.y & (1u << (d - 1u))) != 0u;
        }
    } else {
        uint d = p - q;
        if (d <= 32u) {
            return (near_mask.x & (1u << (d - 1u))) != 0u;
        }
    }
    uint lo = long_lo;
    uint hi = long_hi;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint v = long_partners[mid];
        if (v == q) {
            return true;
        }
        if (v < q) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return false;
}

#if !WANT_ENERGIES
// ---------------------------------------------------------------------------
// Compact GPU Packed-List Builders (replaces count_neigh + prefix_sum + fill_neigh)
// ---------------------------------------------------------------------------

// 1. Compact solute-group -> water list (`group_wrange[ncgp_solute]`, `pw_waters[ushort]`).
//    Single 256-thread TG handles up to 1024 solute charge groups cleanly.
kernel void build_pw_compact(const device uint *pw_near [[buffer(0)]],
                             device uint2 *group_wrange [[buffer(1)]],
                             device ushort *pw_waters [[buffer(2)]],
                             device uint *tile_counts [[buffer(3)]],
                             constant TileUniforms &u [[buffer(4)]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sh_cnt[1024];
    threadgroup uint sh_blk[256];
    threadgroup uint tg_ovf;

    uint ncgp = u.ncgp_solute;
    for (uint ig = tid; ig < ncgp; ig += 256u) {
        const device uint *row = pw_near + ig * u.pw_words;
        uint cnt = 0u;
        for (uint w = 0u; w < u.pw_words; w++) {
            cnt += popcount(row[w]);
        }
        sh_cnt[ig] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b0 = tid * 4u;
    uint b1 = min(b0 + 4u, ncgp);
    uint bsum = 0u;
    for (uint ig = b0; ig < b1; ig++) {
        bsum += sh_cnt[ig];
    }
    sh_blk[tid] = bsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint k = 0u; k < 256u; k++) {
            uint v = sh_blk[k];
            sh_blk[k] = acc;
            acc += v;
        }
        uint ovf = (acc > u.max_pw_waters) ? 1u : 0u;
        tg_ovf = ovf;
        tile_counts[0] = acc;
        tile_counts[2] = ovf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b0 < ncgp) {
        uint off = sh_blk[tid];
        for (uint ig = b0; ig < b1; ig++) {
            uint c = sh_cnt[ig];
            sh_cnt[ig] = off;
            group_wrange[ig] = uint2(off, off + c);
            off += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_ovf != 0u) {
        return;
    }
    for (uint ig = tid; ig < ncgp; ig += 256u) {
        uint pos = sh_cnt[ig];
        const device uint *row = pw_near + ig * u.pw_words;
        for (uint w = 0u; w < u.pw_words; w++) {
            uint bits = row[w];
            while (bits != 0u) {
                uint b = ctz(bits);
                bits &= (bits - 1u);
                pw_waters[pos++] = ushort(w * 32u + b);
            }
        }
    }
}

// 2a. Count + prefix-sum water-water CSR offsets (`ww_offsets[nwat + 1]`).
//     Runs in Stage 3 concurrently with `transpose_pw_to_wp` and `build_pw_compact`.
kernel void count_ww_full_compact(const device uint *ww_near [[buffer(0)]],
                                  device uint *ww_offsets [[buffer(1)]],
                                  device uint *tile_counts [[buffer(2)]],
                                  constant TileUniforms &u [[buffer(3)]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sh_cnt[4096];
    threadgroup uint sh_blk[256];

    uint nwat = u.nwat;
    for (uint w = tid; w < nwat; w += 256u) {
        const device uint *row = ww_near + w * u.pw_words;
        uint cnt = 0u;
        for (uint wd = 0u; wd < u.pw_words; wd++) {
            cnt += popcount(row[wd]);
        }
        sh_cnt[w] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b0 = tid * 16u;
    uint b1 = min(b0 + 16u, nwat);
    uint bsum = 0u;
    for (uint w = b0; w < b1; w++) {
        bsum += sh_cnt[w];
    }
    sh_blk[tid] = bsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint k = 0u; k < 256u; k++) {
            uint v = sh_blk[k];
            sh_blk[k] = acc;
            acc += v;
        }
        ww_offsets[nwat] = acc;
        uint ovf = (acc > u.max_ww_partners) ? 1u : 0u;
        tile_counts[1] = acc;
        tile_counts[3] = ovf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b0 < nwat) {
        uint off = sh_blk[tid];
        for (uint w = b0; w < b1; w++) {
            uint c = sh_cnt[w];
            ww_offsets[w] = off;
            off += c;
        }
    }
}

// 2b. Multi-TG parallel fill of `ww_partners[ushort]` across all GPU cores.
//     Runs in Stage 4 concurrently with `build_lrf_fields_fast` and `finalize_packed_lists`.
kernel void fill_ww_full_compact(const device uint *ww_near [[buffer(0)]],
                                 const device uint *ww_offsets [[buffer(1)]],
                                 device ushort *ww_partners [[buffer(2)]],
                                 const device uint *tile_counts [[buffer(3)]],
                                 constant TileUniforms &u [[buffer(4)]],
                                 uint w [[thread_position_in_grid]]) {
    if (w >= u.nwat || tile_counts[3] != 0u) {
        return;
    }
    uint pos = ww_offsets[w];
    const device uint *row = ww_near + w * u.pw_words;
    for (uint wd = 0u; wd < u.pw_words; wd++) {
        uint bits = row[wd];
        while (bits != 0u) {
            uint b = ctz(bits);
            bits &= (bits - 1u);
            ww_partners[pos++] = ushort(wd * 32u + b);
        }
    }
}

// 3. Finalize compact lists and check capacity overflow (bit 16 in `batch_error_flag`).
kernel void finalize_packed_lists(device uint *tile_counts [[buffer(0)]],
                                  device uint *total_neigh [[buffer(1)]],
                                  device atomic_uint *batch_error_flag [[buffer(2)]],
                                  constant TileUniforms &u [[buffer(3)]],
                                  uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) {
        return;
    }
    uint total_entries = tile_counts[0] + tile_counts[1];
    tile_counts[4] = total_entries;
    if (total_entries > total_neigh[0]) {
        total_neigh[0] = total_entries;
    }
    if (tile_counts[2] != 0u || tile_counts[3] != 0u || total_entries > u.neigh_capacity) {
        atomic_fetch_or_explicit(batch_error_flag, 16u, memory_order_relaxed);
    }
}
#endif

// ---------------------------------------------------------------------------
// Zero-Atomic Packed Group-Contiguous Pair Force Kernels
// ---------------------------------------------------------------------------

// 1. Solute pair kernel (`pp` + `pw`, 8 SIMD lanes per active non-Q solute atom `p`):
//    - Branchless `int3` (`2^18`) accumulation with triangle-inequality overflow guard `f1_acc`.
//    - If any lane exceeds `P32_F1_LIM` (`7500 kcal/mol/A`, 12-30x above normal MD) or sees
//      a close-contact `NaN`/`Inf`, emits `NAN` so the host/resident rollback recomputes in `f64`.
kernel void pair_solute_packed(const device float4 *p_a4 [[buffer(0)]],
                               const device float2 *p_lj [[buffer(1)]],
                               const device float2 *p_pwo [[buffer(2)]],
                               const device ushort *p_typ [[buffer(3)]],
                               const device uint *packed_to_atom [[buffer(4)]],
                               const device ushort *packed_to_group [[buffer(5)]],
                               const device uint2 *group_prange [[buffer(6)]],
                               const device uint *pp_near [[buffer(7)]],
                               const device uint *pp_special_bits [[buffer(8)]],
                               const device uint2 *p_excl_near [[buffer(9)]],
                               const device uint *p_excl_long_off [[buffer(10)]],
                               const device uint *p_excl_long_par [[buffer(11)]],
                               const device uint2 *p_p14_near [[buffer(12)]],
                               const device uint *p_p14_long_off [[buffer(13)]],
                               const device uint *p_p14_long_par [[buffer(14)]],
                               const device uint2 *p_lj2_near [[buffer(15)]],
                               const device uint *p_lj2_long_off [[buffer(16)]],
                               const device uint *p_lj2_long_par [[buffer(17)]],
                               const device float2 *lj [[buffer(18)]],
                               const device float4 *atoms_f4 [[buffer(19)]],
                               const device uint2 *group_wrange [[buffer(20)]],
                               const device ushort *pw_waters [[buffer(21)]],
                               device float *out [[buffer(22)]],
                               constant TileUniforms &u [[buffer(23)]],
                               uint tid [[thread_position_in_grid]],
                               ushort simd_lane [[thread_index_in_simdgroup]]) {
    uint p = tid >> 3u;
    uint lane = uint(simd_lane) & 7u;
    int3 qacc = int3(0);
    float f_chk = 0.0f;
#if WANT_ENERGIES
    float2 e0h = float2(0.0f), e0l = float2(0.0f);
    float2 e1h = float2(0.0f), e1l = float2(0.0f);
#endif
    if (p < u.n_act) {
        float4 a4i = p_a4[p];
        float3 hi = a4i.xyz;
        float qi = a4i.w;
        float2 lji = p_lj[p];
        uint ig = uint(packed_to_group[p]);
        const device uint *pp_row = pp_near + ig * u.pp_words;
        const device uint *sp_row = pp_special_bits + ig * u.pp_words;

        // Phase A: clean partner groups (no self, excl, 1-4, or lj2), merging
        // consecutive clean groups in each 32-bit word into one contiguous atom run
        // to eliminate per-group SIMD tail waste.
        if (u.is_geometric == 0u) {
            for (uint wd = 0u; wd < u.pp_words; wd++) {
                uint clean = pp_row[wd] & ~sp_row[wd];
                uint base = wd * 32u;
                while (clean != 0u) {
                    uint b0 = ctz(clean);
                    uint run = ctz(~(clean >> b0));
                    uint mask = (run == 32u) ? 0xffffffffu : ((1u << run) - 1u);
                    clean &= ~(mask << b0);
                    uint q0 = group_prange[base + b0].x;
                    uint q1 = group_prange[base + b0 + run - 1u].y;
                    for (uint q = q0 + lane; q < q1; q += 8u) {
                        float4 a4j = p_a4[q];
                        float2 ljj = p_lj[q];
                        qacc += eval_code1_arith_q(a4j.xyz - hi, qi * a4j.w, lji, ljj, f_chk
#if WANT_ENERGIES
                                                   , e0h, e0l
#endif
                        );
                    }
                }
            }
        } else {
            for (uint wd = 0u; wd < u.pp_words; wd++) {
                uint clean = pp_row[wd] & ~sp_row[wd];
                uint base = wd * 32u;
                while (clean != 0u) {
                    uint b0 = ctz(clean);
                    uint run = ctz(~(clean >> b0));
                    uint mask = (run == 32u) ? 0xffffffffu : ((1u << run) - 1u);
                    clean &= ~(mask << b0);
                    uint q0 = group_prange[base + b0].x;
                    uint q1 = group_prange[base + b0 + run - 1u].y;
                    for (uint q = q0 + lane; q < q1; q += 8u) {
                        float4 a4j = p_a4[q];
                        float2 ljj = p_lj[q];
                        qacc += eval_code1_geom_q(a4j.xyz - hi, qi * a4j.w, lji, ljj, f_chk
#if WANT_ENERGIES
                                                  , e0h, e0l
#endif
                        );
                    }
                }
            }
        }

        // Phase B: dirty partner groups (self-group, exclusions, 1-4 pairs, or lj2).
        uint2 ex_near = p_excl_near[p];
        uint ex_lo = p_excl_long_off[p];
        uint ex_hi = p_excl_long_off[p + 1u];
        uint2 p14_n = p_p14_near[p];
        uint p14_lo = p_p14_long_off[p];
        uint p14_hi = p_p14_long_off[p + 1u];
        uint ti_row = uint(p_typ[p]) * u.nt;
        for (uint wd = 0u; wd < u.pp_words; wd++) {
            uint dirty = pp_row[wd] & sp_row[wd];
            while (dirty != 0u) {
                uint b = ctz(dirty);
                dirty &= (dirty - 1u);
                uint2 rg = group_prange[wd * 32u + b];
                for (uint q = rg.x + lane; q < rg.y; q += 8u) {
                    if (q == p || has_rel_pair(p, q, ex_near, ex_lo, ex_hi, p_excl_long_par)) {
                        continue;
                    }
                    float4 a4j = p_a4[q];
                    float3 dx = a4j.xyz - hi;
                    if (has_rel_pair(p, q, p14_n, p14_lo, p14_hi, p_p14_long_par)) {
                        float2 cc = lj[(ti_row + uint(p_typ[q])) * 3u + 2u];
                        qacc += eval_cc_pair_q(dx, (qi * a4j.w) * u.el14, cc, f_chk
#if WANT_ENERGIES
                                               , e0h, e0l
#endif
                        );
                    } else if (u.has_lj2 != 0u
                               && has_rel_pair(p, q, p_lj2_near[p], p_lj2_long_off[p],
                                               p_lj2_long_off[p + 1u], p_lj2_long_par)) {
                        float2 cc = lj[(ti_row + uint(p_typ[q])) * 3u + 1u];
                        qacc += eval_cc_pair_q(dx, qi * a4j.w, cc, f_chk
#if WANT_ENERGIES
                                               , e0h, e0l
#endif
                        );
                    } else if (u.is_geometric == 0u) {
                        qacc += eval_code1_arith_q(dx, qi * a4j.w, lji, p_lj[q], f_chk
#if WANT_ENERGIES
                                                   , e0h, e0l
#endif
                        );
                    } else {
                        qacc += eval_code1_geom_q(dx, qi * a4j.w, lji, p_lj[q], f_chk
#if WANT_ENERGIES
                                                  , e0h, e0l
#endif
                        );
                    }
                }
            }
        }

        // Phase C: fused solute-water (`pw`) using compact `group_wrange` + `pw_waters`.
        uint2 wr = group_wrange[ig];
        if (wr.x < wr.y) {
            float2 cco = p_pwo[p];
            float qiqo = qi * u.q_ow;
            float qiqh1 = qi * u.q_h1w;
            float qiqh2 = qi * u.q_h2w;
            if (cco.x != 0.0f || cco.y != 0.0f) {
                for (uint k = wr.x + lane; k < wr.y; k += 8u) {
                    uint o = u.nat_solute + 3u * uint(pw_waters[k]);
                    qacc += eval_cc_pair_q(atoms_f4[o].xyz - hi, qiqo, cco, f_chk
#if WANT_ENERGIES
                                           , e1h, e1l
#endif
                    );
                    qacc += eval_coul_pair_q(atoms_f4[o + 1u].xyz - hi, qiqh1, f_chk
#if WANT_ENERGIES
                                             , e1h, e1l
#endif
                    );
                    qacc += eval_coul_pair_q(atoms_f4[o + 2u].xyz - hi, qiqh2, f_chk
#if WANT_ENERGIES
                                             , e1h, e1l
#endif
                    );
                }
            } else {
                for (uint k = wr.x + lane; k < wr.y; k += 8u) {
                    uint o = u.nat_solute + 3u * uint(pw_waters[k]);
                    qacc += eval_coul_pair_q(atoms_f4[o].xyz - hi, qiqo, f_chk
#if WANT_ENERGIES
                                             , e1h, e1l
#endif
                    );
                    qacc += eval_coul_pair_q(atoms_f4[o + 1u].xyz - hi, qiqh1, f_chk
#if WANT_ENERGIES
                                             , e1h, e1l
#endif
                    );
                    qacc += eval_coul_pair_q(atoms_f4[o + 2u].xyz - hi, qiqh2, f_chk
#if WANT_ENERGIES
                                             , e1h, e1l
#endif
                    );
                }
            }
        }
    }

    uint bad = (f_chk <= P32_L1_LIM) ? 0u : 1u;
    long3 qtot = long3(qacc);
    for (ushort off = 4u; off > 0u; off >>= 1u) {
        qtot += shfl_down_long3(qtot, off);
        bad |= simd_shuffle_down(bad, off);
#if WANT_ENERGIES
        float2 oe0h = simd_shuffle_down(e0h, off);
        float2 oe0l = simd_shuffle_down(e0l, off);
        sum2(e0h, e0l, oe0h);
        e0l += oe0l;
        float2 oe1h = simd_shuffle_down(e1h, off);
        float2 oe1l = simd_shuffle_down(e1l, off);
        sum2(e1h, e1l, oe1h);
        e1l += oe1l;
#endif
    }

    if (lane == 0u && p < u.n_act) {
        float3 gh, gl;
        if (bad == 0u) {
            long3_to_hl(qtot, gh, gl);
        } else {
            gh = float3(NAN);
            gl = float3(0.0f);
        }
        uint orig_i = packed_to_atom[p];
#if WANT_ENERGIES
        device float *r = out + 16u * orig_i;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = e0h.x; r[7] = e0h.y; r[8] = e0l.x; r[9] = e0l.y;
        r[10] = e1h.x; r[11] = e1h.y; r[12] = e1l.x; r[13] = e1l.y;
        r[14] = 0.0f; r[15] = 0.0f;
#else
        device float *r = out + 8u * orig_i;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
#endif
    }
}

// 2. Whole-water pair kernel (`wp` + `ww`, 16 SIMD lanes per water molecule):
//    Branchless `int3` (`2^20`) accumulation for all 3 sites with exact Euclidean
//    norm overflow guard and bit-run merging for `wp`; emits `NAN` on overflow/close-contact.
kernel void pair_water_packed(const device float4 *atoms_f4 [[buffer(0)]],
                              const device float4 *p_a4 [[buffer(1)]],
                              const device float2 *p_pwo [[buffer(2)]],
                              const device uint2 *group_prange [[buffer(3)]],
                              const device uint *wp_near [[buffer(4)]],
                              const device uint *ww_offsets [[buffer(5)]],
                              const device ushort *ww_partners [[buffer(6)]],
                              device float *out [[buffer(7)]],
                              constant TileUniforms &u [[buffer(8)]],
                              uint tid [[thread_position_in_grid]],
                              ushort simd_lane [[thread_index_in_simdgroup]]) {
    uint w = tid >> 4u;
    uint lane = uint(simd_lane) & 15u;
    int3 qo = int3(0), qh1 = int3(0), qh2 = int3(0);
    float f_l1_o = 0.0f, f_l1_1 = 0.0f, f_l1_2 = 0.0f;
#if WANT_ENERGIES
    float2 e0h = float2(0.0f), e0l = float2(0.0f);
    float2 e1h = float2(0.0f), e1l = float2(0.0f);
#endif
    if (w < u.nwat) {
        uint o1 = u.nat_solute + 3u * w;
        float3 ho = atoms_f4[o1].xyz;
        float3 hh1 = atoms_f4[o1 + 1u].xyz;
        float3 hh2 = atoms_f4[o1 + 2u].xyz;

        const device uint *wp_row = wp_near + w * u.pp_words;
        for (uint wd = 0u; wd < u.pp_words; wd++) {
            uint bits = wp_row[wd];
            uint base = wd * 32u;
            while (bits != 0u) {
                uint b0 = ctz(bits);
                uint run = ctz(~(bits >> b0));
                uint mask = (run == 32u) ? 0xffffffffu : ((1u << run) - 1u);
                bits &= ~(mask << b0);
                uint q0 = group_prange[base + b0].x;
                uint q1 = group_prange[base + b0 + run - 1u].y;
                for (uint q = q0 + lane; q < q1; q += 16u) {
                    float4 a4j = p_a4[q];
                    float2 cco = p_pwo[q];
                    qo += eval_cc_pair_q(a4j.xyz - ho, u.q_ow * a4j.w, cco, f_l1_o
#if WANT_ENERGIES
                                         , e0h, e0l
#endif
                    );
                    qh1 += eval_coul_pair_q(a4j.xyz - hh1, u.q_h1w * a4j.w, f_l1_1
#if WANT_ENERGIES
                                            , e0h, e0l
#endif
                    );
                    qh2 += eval_coul_pair_q(a4j.xyz - hh2, u.q_h2w * a4j.w, f_l1_2
#if WANT_ENERGIES
                                            , e0h, e0l
#endif
                    );
                }
            }
        }

        uint b0 = ww_offsets[w];
        uint b1 = ww_offsets[w + 1u];
        float2 ccoo = float2(u.cc_oo_x, u.cc_oo_y);
        for (uint k = b0 + lane; k < b1; k += 16u) {
            uint o2 = u.nat_solute + 3u * uint(ww_partners[k]);
            float3 ho2 = atoms_f4[o2].xyz;
            qo += eval_cc_pair_q(ho2 - ho, u.qq_oo, ccoo, f_l1_o
#if WANT_ENERGIES
                                 , e1h, e1l
#endif
            );
            qh1 += eval_coul_pair_q(ho2 - hh1, u.qq_oh1, f_l1_1
#if WANT_ENERGIES
                                    , e1h, e1l
#endif
            );
            qh2 += eval_coul_pair_q(ho2 - hh2, u.qq_oh2, f_l1_2
#if WANT_ENERGIES
                                    , e1h, e1l
#endif
            );
            float3 hh12 = atoms_f4[o2 + 1u].xyz;
            qo += eval_coul_pair_q(hh12 - ho, u.qq_oh1, f_l1_o
#if WANT_ENERGIES
                                   , e1h, e1l
#endif
            );
            qh1 += eval_coul_pair_q(hh12 - hh1, u.qq_h1h1, f_l1_1
#if WANT_ENERGIES
                                    , e1h, e1l
#endif
            );
            qh2 += eval_coul_pair_q(hh12 - hh2, u.qq_h1h2, f_l1_2
#if WANT_ENERGIES
                                    , e1h, e1l
#endif
            );
            float3 hh22 = atoms_f4[o2 + 2u].xyz;
            qo += eval_coul_pair_q(hh22 - ho, u.qq_oh2, f_l1_o
#if WANT_ENERGIES
                                   , e1h, e1l
#endif
            );
            qh1 += eval_coul_pair_q(hh22 - hh1, u.qq_h1h2, f_l1_1
#if WANT_ENERGIES
                                    , e1h, e1l
#endif
            );
            qh2 += eval_coul_pair_q(hh22 - hh2, u.qq_h2h2, f_l1_2
#if WANT_ENERGIES
                                    , e1h, e1l
#endif
            );
        }
    }

    uint bad = (f_l1_o <= P32_L1_LIM && f_l1_1 <= P32_L1_LIM && f_l1_2 <= P32_L1_LIM) ? 0u : 1u;
    long3 lqo = long3(qo), lqh1 = long3(qh1), lqh2 = long3(qh2);
    for (ushort off = 8u; off > 0u; off >>= 1u) {
        lqo += shfl_down_long3(lqo, off);
        lqh1 += shfl_down_long3(lqh1, off);
        lqh2 += shfl_down_long3(lqh2, off);
        bad |= simd_shuffle_down(bad, off);
#if WANT_ENERGIES
        float2 oe0h = simd_shuffle_down(e0h, off);
        float2 oe0l = simd_shuffle_down(e0l, off);
        sum2(e0h, e0l, oe0h);
        e0l += oe0l;
        float2 oe1h = simd_shuffle_down(e1h, off);
        float2 oe1l = simd_shuffle_down(e1l, off);
        sum2(e1h, e1l, oe1h);
        e1l += oe1l;
#endif
    }

    if (lane == 0u && w < u.nwat) {
        float3 gho, glo, ghh1, glh1, ghh2, glh2;
        if (bad == 0u) {
            long3_to_hl(lqo, gho, glo);
            long3_to_hl(lqh1, ghh1, glh1);
            long3_to_hl(lqh2, ghh2, glh2);
        } else {
            gho = float3(NAN); glo = float3(0.0f);
            ghh1 = float3(NAN); glh1 = float3(0.0f);
            ghh2 = float3(NAN); glh2 = float3(0.0f);
        }
        uint o1 = u.nat_solute + 3u * w;
#if WANT_ENERGIES
        device float *r0 = out + 16u * o1;
        r0[0] = gho.x; r0[1] = gho.y; r0[2] = gho.z;
        r0[3] = glo.x; r0[4] = glo.y; r0[5] = glo.z;
        r0[6] = e0h.x; r0[7] = e0h.y; r0[8] = e0l.x; r0[9] = e0l.y;
        r0[10] = e1h.x; r0[11] = e1h.y; r0[12] = e1l.x; r0[13] = e1l.y;
        r0[14] = 0.0f; r0[15] = 0.0f;

        device float *r1 = out + 16u * (o1 + 1u);
        r1[0] = ghh1.x; r1[1] = ghh1.y; r1[2] = ghh1.z;
        r1[3] = glh1.x; r1[4] = glh1.y; r1[5] = glh1.z;
        for (uint k = 6u; k < 16u; k++) r1[k] = 0.0f;

        device float *r2 = out + 16u * (o1 + 2u);
        r2[0] = ghh2.x; r2[1] = ghh2.y; r2[2] = ghh2.z;
        r2[3] = glh2.x; r2[4] = glh2.y; r2[5] = glh2.z;
        for (uint k = 6u; k < 16u; k++) r2[k] = 0.0f;
#else
        device float *r0 = out + 8u * o1;
        r0[0] = gho.x; r0[1] = gho.y; r0[2] = gho.z;
        r0[3] = glo.x; r0[4] = glo.y; r0[5] = glo.z;
        r0[6] = 0.0f; r0[7] = 0.0f;

        device float *r1 = out + 8u * (o1 + 1u);
        r1[0] = ghh1.x; r1[1] = ghh1.y; r1[2] = ghh1.z;
        r1[3] = glh1.x; r1[4] = glh1.y; r1[5] = glh1.z;
        r1[6] = 0.0f; r1[7] = 0.0f;

        device float *r2 = out + 8u * (o1 + 2u);
        r2[0] = ghh2.x; r2[1] = ghh2.y; r2[2] = ghh2.z;
        r2[3] = glh2.x; r2[4] = glh2.y; r2[5] = glh2.z;
        r2[6] = 0.0f; r2[7] = 0.0f;
#endif
    }
}
