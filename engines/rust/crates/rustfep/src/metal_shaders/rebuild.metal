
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

struct GpuGroupBound {
    packed_float3 lo;
    float rad;
    packed_float3 hi;
    float pad1;
    packed_float3 c_hi;
    float pad2;
    packed_float3 c_lo;
    float pad3;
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

static inline Ds ds_rsqrt(Ds a) {
    a = two_sum(a.hi, a.lo);
    if (a.hi <= 0.0f) {
        return Ds{0.0f, 0.0f};
    }
    float y0 = 1.0f / sqrt(a.hi);
    Ds r = ds_sub(Ds{1.0f, 0.0f}, ds_mul(a, two_prod(y0, y0)));
    float dy = 0.5f * y0 * r.hi;
    return two_sum(y0, dy);
}

static inline void sum1(thread float &h, thread float &l, float t) {
    float s = h + t;
    float b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

static inline float d2_hi_lo(float3 a_hi, float3 a_lo, float3 b_hi, float3 b_lo) {
    float3 d = (a_hi - b_hi) + (a_lo - b_lo);
    return d.x * d.x + d.y * d.y + d.z * d.z;
}

static inline Ds d2_ds(float3 a_hi, float3 a_lo, float3 b_hi, float3 b_lo) {
    Ds dx = ds_sub(Ds{a_hi.x, a_lo.x}, Ds{b_hi.x, b_lo.x});
    Ds dy = ds_sub(Ds{a_hi.y, a_lo.y}, Ds{b_hi.y, b_lo.y});
    Ds dz = ds_sub(Ds{a_hi.z, a_lo.z}, Ds{b_hi.z, b_lo.z});
    return ds_add(ds_add(ds_sqr(dx), ds_sqr(dy)), ds_sqr(dz));
}

static inline bool ds_le_f(Ds v, float c) {
    return (v.hi < c) || (v.hi == c && v.lo <= 0.0f);
}

static inline bool ds_gt_f(Ds v, float c) {
    return (v.hi > c) || (v.hi == c && v.lo > 0.0f);
}

static inline bool aabb_beyond_f3(float3 p, GpuGroupBound b, float rc2) {
    if (!(isfinite(p.x) && isfinite(p.y) && isfinite(p.z))) {
        return false;
    }
    float3 g = max(max(float3(b.lo) - p, p - float3(b.hi)), float3(0.0f));
    return (g.x * g.x + g.y * g.y + g.z * g.z) > rc2;
}

static inline bool aabb_beyond(float3 p_hi, float3 p_lo, GpuGroupBound b, float rc2) {
    return aabb_beyond_f3(p_hi + p_lo, b, rc2);
}

static inline bool has_rel_pair(uint i,
                                uint j,
                                uint2 near_mask,
                                uint long_lo,
                                uint long_hi,
                                const device uint *long_partners) {
    if (j > i) {
        uint d = j - i;
        if (d <= 32u) {
            return (near_mask.y & (1u << (d - 1u))) != 0u;
        }
    } else {
        uint d = i - j;
        if (d <= 32u) {
            return (near_mask.x & (1u << (d - 1u))) != 0u;
        }
    }
    uint lo = long_lo;
    uint hi = long_hi;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint v = long_partners[mid];
        if (v == j) {
            return true;
        }
        if (v < j) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return false;
}

// 1. Charge-group Ds centroids, AABBs, bounding-sphere radii, and contiguous
//    per-group f32 positions (`sol_group_f4`) for exact-preserving shell scans.
kernel void rebuild_group_bounds(const device Atom *atoms [[buffer(0)]],
                                 const device GpuSolGroup *sol_groups [[buffer(1)]],
                                 const device uint *sol_group_atoms [[buffer(2)]],
                                 device GpuGroupBound *sol_bounds [[buffer(3)]],
                                 device LrfCentre *lrf_centre [[buffer(4)]],
                                 device atomic_uint *batch_error_flag [[buffer(5)]],
                                 constant ListUniforms &u [[buffer(6)]],
                                 device float4 *sol_group_f4 [[buffer(7)]],
                                 uint g [[thread_position_in_grid]]) {
    uint ng_total = u.ncgp_solute + u.nwat;
    if (g >= ng_total) {
        return;
    }
    if (g < u.ncgp_solute) {
        GpuSolGroup sg = sol_groups[g];
        uint n = sg.atom_end - sg.atom_start;
        Ds sx = Ds{0.0f, 0.0f}, sy = Ds{0.0f, 0.0f}, sz = Ds{0.0f, 0.0f};
        float3 lo = float3(INFINITY);
        float3 hi = float3(-INFINITY);
        for (uint k = sg.atom_start; k < sg.atom_end; k++) {
            Atom a = atoms[sol_group_atoms[k]];
            float3 ah = float3(a.hi);
            float3 al = float3(a.lo);
            if (!(isfinite(ah.x) && isfinite(ah.y) && isfinite(ah.z)
                  && isfinite(al.x) && isfinite(al.y) && isfinite(al.z))) {
                atomic_fetch_or_explicit(batch_error_flag, 1u, memory_order_relaxed);
            }
            sx = ds_add(sx, Ds{ah.x, al.x});
            sy = ds_add(sy, Ds{ah.y, al.y});
            sz = ds_add(sz, Ds{ah.z, al.z});
            float3 p = ah + al;
            sol_group_f4[k] = float4(p, 0.0f);
            lo = min(lo, p);
            hi = max(hi, p);
        }
        Ds fn = Ds{float(n), 0.0f};
        Ds cx = ds_div(sx, fn);
        Ds cy = ds_div(sy, fn);
        Ds cz = ds_div(sz, fn);
        float3 c_hi = float3(cx.hi, cy.hi, cz.hi);
        float3 c_lo = float3(cx.lo, cy.lo, cz.lo);
        lrf_centre[g].hi = packed_float3(c_hi);
        lrf_centre[g].lo = packed_float3(c_lo);
        if (u.has_lrf == 0u) {
            lrf_centre[g].phi0_hi = 0.0f;
            lrf_centre[g].phi0_lo = 0.0f;
        }
        float max_dr2 = 0.0f;
        for (uint k = sg.atom_start; k < sg.atom_end; k++) {
            Atom a = atoms[sol_group_atoms[k]];
            float dr2 = d2_hi_lo(float3(a.hi), float3(a.lo), c_hi, c_lo);
            if (dr2 > max_dr2) {
                max_dr2 = dr2;
            }
        }
        // Pad AABB and bounding sphere slightly outward so pre-filters never reject
        // any pair within the exact hi+lo cutoff (preserves exact (ig, jg) symmetry).
        float rad = sqrt(max_dr2) * (1.0f + 1.0e-5f) + 1.0e-4f;
        lo -= float3(1.0e-4f);
        hi += float3(1.0e-4f);
        sol_bounds[g] = GpuGroupBound{
            packed_float3(lo), rad,
            packed_float3(hi), 0.0f,
            packed_float3(c_hi), 0.0f,
            packed_float3(c_lo), 0.0f
        };
    } else {
        uint w = g - u.ncgp_solute;
        uint o = u.nat_solute + 3u * w;
        Ds sx = Ds{0.0f, 0.0f}, sy = Ds{0.0f, 0.0f}, sz = Ds{0.0f, 0.0f};
        for (uint k = 0u; k < 3u; k++) {
            Atom a = atoms[o + k];
            float3 ah = float3(a.hi);
            float3 al = float3(a.lo);
            if (!(isfinite(ah.x) && isfinite(ah.y) && isfinite(ah.z)
                  && isfinite(al.x) && isfinite(al.y) && isfinite(al.z))) {
                atomic_fetch_or_explicit(batch_error_flag, 1u, memory_order_relaxed);
            }
            sx = ds_add(sx, Ds{ah.x, al.x});
            sy = ds_add(sy, Ds{ah.y, al.y});
            sz = ds_add(sz, Ds{ah.z, al.z});
        }
        Ds f3 = Ds{3.0f, 0.0f};
        Ds cx = ds_div(sx, f3);
        Ds cy = ds_div(sy, f3);
        Ds cz = ds_div(sz, f3);
        lrf_centre[g].hi = packed_float3(cx.hi, cy.hi, cz.hi);
        lrf_centre[g].lo = packed_float3(cx.lo, cy.lo, cz.lo);
        if (u.has_lrf == 0u) {
            lrf_centre[g].phi0_hi = 0.0f;
            lrf_centre[g].phi0_lo = 0.0f;
        }
    }
}

// 2. Water-water near and LRF-field bitmasks (symmetric, high-occupancy 1 thread
//    per `(w, word)` with exact-preserving `atoms_f4` fast-filter).
kernel void rebuild_ww_shells(const device Atom *atoms [[buffer(0)]],
                              const device uint *water_excl [[buffer(1)]],
                              device uint *ww_near [[buffer(2)]],
                              device uint *ww_field [[buffer(3)]],
                              constant ListUniforms &u [[buffer(4)]],
                              const device float4 *atoms_f4 [[buffer(5)]],
                              uint tid [[thread_position_in_grid]]) {
    uint total = u.nwat * u.pw_words;
    if (tid >= total) {
        return;
    }
    uint w = tid / u.pw_words;
    uint word = tid % u.pw_words;
    if (water_excl[w] != 0u) {
        ww_near[tid] = 0u;
        ww_field[tid] = 0u;
        return;
    }
    uint oa = u.nat_solute + 3u * w;
    float3 hi_f4 = atoms_f4[oa].xyz;
    uint jw0 = word * 32u;
    uint lim = min(32u, u.nwat - jw0);
    uint near_m = 0u;
    uint field_m = 0u;
    bool loaded_exact_i = false;
    float3 hi_ex = float3(0.0f), lo_ex = float3(0.0f);
    for (uint b = 0u; b < lim; b++) {
        uint jw = jw0 + b;
        if (jw == w || water_excl[jw] != 0u) {
            continue;
        }
        uint ob = u.nat_solute + 3u * jw;
        float3 d = hi_f4 - atoms_f4[ob].xyz;
        float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
        float eps = 1.0e-3f * r2 + 1.0e-2f;
        if (isfinite(r2)
            && fabs(r2 - u.rcww2) > eps
            && (u.has_lrf == 0u || fabs(r2 - u.rclrf2) > eps)) {
            if (r2 <= u.rcww2) {
                near_m |= (1u << b);
            } else if (u.has_lrf != 0u && !(r2 > u.rclrf2)) {
                field_m |= (1u << b);
            }
        } else {
            if (!loaded_exact_i) {
                Atom ao = atoms[oa];
                hi_ex = float3(ao.hi);
                lo_ex = float3(ao.lo);
                loaded_exact_i = true;
            }
            Atom aj = atoms[ob];
            Ds r2_ex = d2_ds(hi_ex, lo_ex, float3(aj.hi), float3(aj.lo));
            if (ds_le_f(r2_ex, u.rcww2)) {
                near_m |= (1u << b);
            } else if (u.has_lrf != 0u && !(ds_gt_f(r2_ex, u.rclrf2) || isnan(r2_ex.hi))) {
                field_m |= (1u << b);
            }
        }
    }
    ww_near[tid] = near_m;
    ww_field[tid] = field_m;
}

__attribute__((noinline))
static bool pp_exact_near_check(const device Atom *atoms,
                                const device uint *sol_group_atoms,
                                uint idx_i,
                                uint idx_j,
                                float rc2) {
    Atom a = atoms[sol_group_atoms[idx_i]];
    Atom b = atoms[sol_group_atoms[idx_j]];
    return ds_le_f(d2_ds(float3(a.hi), float3(a.lo), float3(b.hi), float3(b.lo)), rc2);
}

__attribute__((noinline))
static bool pw_exact_near_check(const device Atom *atoms,
                                const device uint *sol_group_atoms,
                                uint idx_i,
                                uint ow,
                                float rc2) {
    Atom a = atoms[sol_group_atoms[idx_i]];
    Atom ao = atoms[ow];
    return ds_le_f(d2_ds(float3(a.hi), float3(a.lo), float3(ao.hi), float3(ao.lo)), rc2);
}

// 3. Solute-solute charge-group near and LRF-field bitmasks (symmetric, simd_ballot,
//    contiguous `sol_group_f4` fast-filter with out-of-line exact hi+lo guard band).
kernel void rebuild_pp_shells(const device Atom *atoms [[buffer(0)]],
                              const device GpuSolGroup *sol_groups [[buffer(1)]],
                              const device uint *sol_group_atoms [[buffer(2)]],
                              const device GpuGroupBound *sol_bounds [[buffer(3)]],
                              device uint *pp_near [[buffer(4)]],
                              device uint *pp_field [[buffer(5)]],
                              constant ListUniforms &u [[buffer(6)]],
                              const device float4 *sol_group_f4 [[buffer(7)]],
                              uint ig [[threadgroup_position_in_grid]],
                              uint ltid [[thread_index_in_threadgroup]],
                              ushort simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 sh_p[128];
    if (ig >= u.ncgp_solute) {
        return;
    }
    GpuSolGroup gi = sol_groups[ig];
    if (gi.excluded != 0u) {
        for (uint w = ltid; w < u.pp_words; w += 256u) {
            pp_near[ig * u.pp_words + w] = 0u;
            pp_field[ig * u.pp_words + w] = 0u;
        }
        return;
    }
    uint n_mi = gi.atom_end - gi.atom_start;
    bool cached = (u.switch_atoms == 0u && n_mi <= 128u);
    if (cached) {
        if (ltid < n_mi) {
            sh_p[ltid] = sol_group_f4[gi.atom_start + ltid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    GpuGroupBound bi = sol_bounds[ig];
    Atom a_si = atoms[gi.switch_atom];
    Atom a_last_i = atoms[gi.last_atom];
    float3 si_hi = float3(a_si.hi), si_lo = float3(a_si.lo);
    float3 li_hi = float3(a_last_i.hi), li_lo = float3(a_last_i.lo);
    float rclrf = (u.has_lrf != 0u) ? sqrt(u.rclrf2) : 0.0f;

    for (uint jg_base = 0u; jg_base < u.ncgp_solute; jg_base += 256u) {
        uint jg = jg_base + ltid;
        bool is_near = false;
        bool is_field = false;
        if (jg < u.ncgp_solute) {
            GpuSolGroup gj = sol_groups[jg];
            if (gj.excluded == 0u) {
                if (jg == ig) {
                    is_near = true;
                } else if (u.switch_atoms != 0u) {
                    Atom a_sj = atoms[gj.switch_atom];
                    Ds r2 = d2_ds(si_hi, si_lo, float3(a_sj.hi), float3(a_sj.lo));
                    is_near = ds_le_f(r2, u.rcpp2) || isnan(r2.hi);
                    is_field = (u.has_lrf != 0u) && !is_near && !(ds_gt_f(r2, u.rclrf2) || isnan(r2.hi));
                } else {
                    GpuGroupBound bj = sol_bounds[jg];
                    float sum_rad = bi.rad + bj.rad;
                    float lim = u.rcpp + sum_rad;
                    float c_r2 = d2_hi_lo(float3(bi.c_hi), float3(bi.c_lo),
                                          float3(bj.c_hi), float3(bj.c_lo));
                    float inner_lim = u.rcpp - sum_rad - 1.0e-3f;
                    if (inner_lim > 0.0f && c_r2 <= inner_lim * inner_lim) {
                        is_near = true;
                    } else if (!(c_r2 > lim * lim)) {
                        float3 gg = max(max(float3(bi.lo) - float3(bj.hi),
                                            float3(bj.lo) - float3(bi.hi)),
                                        float3(0.0f));
                        if (!(gg.x * gg.x + gg.y * gg.y + gg.z * gg.z > u.rcpp2)) {
                            for (uint mk = 0u; mk < n_mi && !is_near; mk++) {
                                float3 pi = cached ? sh_p[mk].xyz : sol_group_f4[gi.atom_start + mk].xyz;
                                if (aabb_beyond_f3(pi, bj, u.rcpp2)) {
                                    continue;
                                }
                                for (uint nk = gj.atom_start; nk < gj.atom_end; nk++) {
                                    float3 d = pi - sol_group_f4[nk].xyz;
                                    float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
                                    float eps = 1.0e-3f * r2 + 1.0e-2f;
                                    if (r2 < u.rcpp2 - eps) {
                                        is_near = true;
                                        break;
                                    }
                                    if (!(r2 > u.rcpp2 + eps)) {
                                        if (pp_exact_near_check(atoms, sol_group_atoms,
                                                                gi.atom_start + mk, nk, u.rcpp2)) {
                                            is_near = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (!is_near && u.has_lrf != 0u) {
                        float lim_safe = lim + 1.0e-3f;
                        float lrf_in = rclrf - sum_rad - 1.0e-3f;
                        float lrf_out = rclrf + sum_rad + 1.0e-3f;
                        if (c_r2 > lim_safe * lim_safe && lrf_in > 0.0f && c_r2 <= lrf_in * lrf_in) {
                            is_field = true;
                        } else if (c_r2 > lrf_out * lrf_out) {
                            is_field = false;
                        } else {
                            Atom a_last_j = atoms[gj.last_atom];
                            Ds r2 = d2_ds(li_hi, li_lo, float3(a_last_j.hi), float3(a_last_j.lo));
                            is_field = !(ds_le_f(r2, u.rcpp2) || ds_gt_f(r2, u.rclrf2) || isnan(r2.hi));
                        }
                    }
                }
            }
        }
        uint near_bits = uint(simd_vote::vote_t(simd_ballot(is_near)));
        uint field_bits = uint(simd_vote::vote_t(simd_ballot(is_field)));
        uint word = jg >> 5u;
        if (simd_lane == 0u && word < u.pp_words) {
            pp_near[ig * u.pp_words + word] = near_bits;
            pp_field[ig * u.pp_words + word] = field_bits;
        }
    }
}

// 4. Solute-water near and LRF-field bitmasks (simd_ballot, TG-cached solute group,
//    contiguous `sol_group_f4` + `atoms_f4` fast-filter with exact hi+lo guard band).
kernel void rebuild_pw_shells(const device Atom *atoms [[buffer(0)]],
                              const device GpuSolGroup *sol_groups [[buffer(1)]],
                              const device uint *sol_group_atoms [[buffer(2)]],
                              const device GpuGroupBound *sol_bounds [[buffer(3)]],
                              const device uint *water_excl [[buffer(4)]],
                              device uint *pw_near [[buffer(5)]],
                              device uint *pw_field [[buffer(6)]],
                              constant ListUniforms &u [[buffer(7)]],
                              const device float4 *sol_group_f4 [[buffer(8)]],
                              const device float4 *atoms_f4 [[buffer(9)]],
                              uint ig [[threadgroup_position_in_grid]],
                              uint ltid [[thread_index_in_threadgroup]],
                              ushort simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 sh_p[64];
    if (ig >= u.ncgp_solute) {
        return;
    }
    GpuSolGroup gi = sol_groups[ig];
    if (gi.excluded != 0u) {
        for (uint w = ltid; w < u.pw_words; w += 256u) {
            pw_near[ig * u.pw_words + w] = 0u;
            pw_field[ig * u.pw_words + w] = 0u;
        }
        return;
    }
    uint n_mi = gi.atom_end - gi.atom_start;
    bool cached = (u.switch_atoms == 0u && n_mi <= 64u);
    if (cached) {
        if (ltid < n_mi) {
            sh_p[ltid] = sol_group_f4[gi.atom_start + ltid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    GpuGroupBound bi = sol_bounds[ig];
    Atom a_si = atoms[gi.switch_atom];
    Atom a_last_i = atoms[gi.last_atom];
    float3 si_hi = float3(a_si.hi), si_lo = float3(a_si.lo);
    float3 li_hi = float3(a_last_i.hi), li_lo = float3(a_last_i.lo);
    float3 li_f = li_hi + li_lo;

    for (uint w_base = 0u; w_base < u.nwat; w_base += 256u) {
        uint w = w_base + ltid;
        bool is_near = false;
        bool is_field = false;
        if (w < u.nwat && water_excl[w] == 0u) {
            uint ow = u.nat_solute + 3u * w;
            if (u.switch_atoms != 0u) {
                Atom ao = atoms[ow];
                Ds r2 = d2_ds(si_hi, si_lo, float3(ao.hi), float3(ao.lo));
                is_near = ds_le_f(r2, u.rcpw2) || isnan(r2.hi);
                is_field = (u.has_lrf != 0u) && !is_near && !(ds_gt_f(r2, u.rclrf2) || isnan(r2.hi));
            } else {
                float3 po = atoms_f4[ow].xyz;
                if (!aabb_beyond_f3(po, bi, u.rcpw2)) {
                    for (uint mk = 0u; mk < n_mi; mk++) {
                        float3 pi = cached ? sh_p[mk].xyz : sol_group_f4[gi.atom_start + mk].xyz;
                        float3 d = pi - po;
                        float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
                        float eps = 1.0e-3f * r2 + 1.0e-2f;
                        if (r2 < u.rcpw2 - eps) {
                            is_near = true;
                            break;
                        }
                        if (!(r2 > u.rcpw2 + eps)) {
                            if (pw_exact_near_check(atoms, sol_group_atoms,
                                                    gi.atom_start + mk, ow, u.rcpw2)) {
                                is_near = true;
                                break;
                            }
                        }
                    }
                }
                if (!is_near && u.has_lrf != 0u) {
                    float3 dl = li_f - po;
                    float r2 = dl.x * dl.x + dl.y * dl.y + dl.z * dl.z;
                    float eps = 1.0e-3f * r2 + 1.0e-2f;
                    if (isfinite(r2)
                        && fabs(r2 - u.rcpw2) > eps
                        && fabs(r2 - u.rclrf2) > eps) {
                        is_field = (r2 > u.rcpw2) && !(r2 > u.rclrf2);
                    } else {
                        Atom ao = atoms[ow];
                        Ds r2_ex = d2_ds(li_hi, li_lo, float3(ao.hi), float3(ao.lo));
                        is_field = !(ds_le_f(r2_ex, u.rcpw2) || ds_gt_f(r2_ex, u.rclrf2) || isnan(r2_ex.hi));
                    }
                }
            }
        }
        uint near_bits = uint(simd_vote::vote_t(simd_ballot(is_near)));
        uint field_bits = uint(simd_vote::vote_t(simd_ballot(is_field)));
        uint word = w >> 5u;
        if (simd_lane == 0u && word < u.pw_words) {
            pw_near[ig * u.pw_words + word] = near_bits;
            pw_field[ig * u.pw_words + word] = field_bits;
        }
    }
}

// 5. Transpose solute-water masks into water-solute masks.
kernel void transpose_pw_to_wp(const device uint *pw_near [[buffer(0)]],
                               const device uint *pw_field [[buffer(1)]],
                               device uint *wp_near [[buffer(2)]],
                               device uint *wp_field [[buffer(3)]],
                               constant ListUniforms &u [[buffer(4)]],
                               uint tid [[thread_position_in_grid]]) {
    uint total = u.nwat * u.pp_words;
    if (tid >= total) {
        return;
    }
    uint w = tid / u.pp_words;
    uint word = tid % u.pp_words;
    uint w_word = w >> 5u;
    uint w_bit = 1u << (w & 31u);
    uint ig0 = word * 32u;
    uint lim = min(32u, u.ncgp_solute - ig0);
    uint near_m = 0u;
    uint field_m = 0u;
    for (uint b = 0u; b < lim; b++) {
        uint idx = (ig0 + b) * u.pw_words + w_word;
        if ((pw_near[idx] & w_bit) != 0u) {
            near_m |= (1u << b);
        }
        if (u.has_lrf != 0u && (pw_field[idx] & w_bit) != 0u) {
            field_m |= (1u << b);
        }
    }
    wp_near[tid] = near_m;
    if (u.has_lrf != 0u) {
        wp_field[tid] = field_m;
    }
}

// 6. Per-atom Segment A & Segment B neighbour counts.
kernel void count_neigh(const device Atom *atoms [[buffer(0)]],
                        const device GpuSolGroup *sol_groups [[buffer(1)]],
                        const device uint *sol_group_nonq [[buffer(2)]],
                        const device uint *atom_sol_group [[buffer(3)]],
                        const device uint *water_excl [[buffer(4)]],
                        const device uint *atom_iac [[buffer(5)]],
                        const device uint *ljcod_table [[buffer(6)]],
                        const device uint2 *excl_near [[buffer(7)]],
                        const device uint *excl_long_offsets [[buffer(8)]],
                        const device uint *excl_long_partners [[buffer(9)]],
                        const device uint *pp_near [[buffer(10)]],
                        const device uint *pw_near [[buffer(11)]],
                        const device uint *wp_near [[buffer(12)]],
                        const device uint *ww_near [[buffer(13)]],
                        device uint2 *atom_counts [[buffer(14)]],
                        constant ListUniforms &u [[buffer(15)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= u.natom) {
        return;
    }
    if (i < u.nat_solute) {
        uint ig = atom_sol_group[i];
        if (ig == 0xffffffffu) {
            atom_counts[i] = uint2(0u, 0u);
            return;
        }
        uint ti = atom_iac[i];
        float qi = atoms[i].q;
        uint2 ex_m = excl_near[i];
        uint ex_lo = excl_long_offsets[i];
        uint ex_hi = excl_long_offsets[i + 1u];
        uint na = 0u;
        const device uint *pp_row = pp_near + ig * u.pp_words;
        if (u.switch_atoms == 0u) {
            for (uint word = 0u; word < u.pp_words; word++) {
                uint bits = pp_row[word];
                while (bits != 0u) {
                    uint b = ctz(bits);
                    bits &= (bits - 1u);
                    GpuSolGroup gj = sol_groups[word * 32u + b];
                    na += gj.nonq_end - gj.nonq_start;
                }
            }
            if ((pp_row[ig >> 5u] & (1u << (ig & 31u))) != 0u) {
                na -= 1u;
            }
            uint m_lo = ex_m.x;
            while (m_lo != 0u) {
                uint d = ctz(m_lo) + 1u;
                m_lo &= (m_lo - 1u);
                uint j = i - d;
                uint jg = atom_sol_group[j];
                if (jg != 0xffffffffu && (pp_row[jg >> 5u] & (1u << (jg & 31u))) != 0u) {
                    na -= 1u;
                }
            }
            uint m_hi = ex_m.y;
            while (m_hi != 0u) {
                uint d = ctz(m_hi) + 1u;
                m_hi &= (m_hi - 1u);
                uint j = i + d;
                uint jg = atom_sol_group[j];
                if (jg != 0xffffffffu && (pp_row[jg >> 5u] & (1u << (jg & 31u))) != 0u) {
                    na -= 1u;
                }
            }
            for (uint ek = ex_lo; ek < ex_hi; ek++) {
                uint j = excl_long_partners[ek];
                if (j < u.nat_solute) {
                    uint jg = atom_sol_group[j];
                    if (jg != 0xffffffffu && (pp_row[jg >> 5u] & (1u << (jg & 31u))) != 0u) {
                        na -= 1u;
                    }
                }
            }
        } else {
            for (uint word = 0u; word < u.pp_words; word++) {
                uint bits = pp_row[word];
                while (bits != 0u) {
                    uint b = ctz(bits);
                    bits &= (bits - 1u);
                    GpuSolGroup gj = sol_groups[word * 32u + b];
                    for (uint k = gj.nonq_start; k < gj.nonq_end; k++) {
                        uint j = sol_group_nonq[k];
                        if (j == i) {
                            continue;
                        }
                        uint entry = ljcod_table[ti * u.ntypes + atom_iac[j]];
                        if ((entry >> 8u) != 0u && qi * atoms[j].q == 0.0f) {
                            continue;
                        }
                        if (has_rel_pair(i, j, ex_m, ex_lo, ex_hi, excl_long_partners)) {
                            continue;
                        }
                        na += 1u;
                    }
                }
            }
        }
        uint nb = 0u;
        const device uint *pw_row = pw_near + ig * u.pw_words;
        if (u.switch_atoms == 0u) {
            for (uint word = 0u; word < u.pw_words; word++) {
                nb += 3u * popcount(pw_row[word]);
            }
        } else {
            for (uint word = 0u; word < u.pw_words; word++) {
                uint bits = pw_row[word];
                while (bits != 0u) {
                    uint b = ctz(bits);
                    bits &= (bits - 1u);
                    uint o = u.nat_solute + 3u * (word * 32u + b);
                    for (uint site = 0u; site < 3u; site++) {
                        uint j = o + site;
                        uint entry = ljcod_table[ti * u.ntypes + atom_iac[j]];
                        if ((entry >> 8u) != 0u && qi * atoms[j].q == 0.0f) {
                            continue;
                        }
                        nb += 1u;
                    }
                }
            }
        }
        atom_counts[i] = uint2(na, nb);
    } else {
        uint rel = i - u.nat_solute;
        uint w = rel / 3u;
        uint k_site = rel % 3u;
        if (water_excl[w] != 0u) {
            atom_counts[i] = uint2(0u, 0u);
            return;
        }
        uint na = 0u;
        const device uint *wp_row = wp_near + w * u.pp_words;
        if (u.switch_atoms == 0u) {
            for (uint word = 0u; word < u.pp_words; word++) {
                uint bits = wp_row[word];
                while (bits != 0u) {
                    uint b = ctz(bits);
                    bits &= (bits - 1u);
                    GpuSolGroup gs = sol_groups[word * 32u + b];
                    na += gs.nonq_end - gs.nonq_start;
                }
            }
        } else {
            uint ti = atom_iac[i];
            float qi = atoms[i].q;
            for (uint word = 0u; word < u.pp_words; word++) {
                uint bits = wp_row[word];
                while (bits != 0u) {
                    uint b = ctz(bits);
                    bits &= (bits - 1u);
                    GpuSolGroup gs = sol_groups[word * 32u + b];
                    for (uint m = gs.nonq_start; m < gs.nonq_end; m++) {
                        uint j = sol_group_nonq[m];
                        uint entry = ljcod_table[atom_iac[j] * u.ntypes + ti];
                        if ((entry >> 8u) != 0u && atoms[j].q * qi == 0.0f) {
                            continue;
                        }
                        na += 1u;
                    }
                }
            }
        }
        uint nb = 0u;
        if (k_site == 0u) {
            const device uint *ww_row = ww_near + w * u.pw_words;
            for (uint word = 0u; word < u.pw_words; word++) {
                nb += popcount(ww_row[word]);
            }
        }
        atom_counts[i] = uint2(na, nb);
    }
}

// 7. Parallel block prefix sum into `offsets`, keeping each water's 3 atoms in one thread.
kernel void prefix_sum_offsets(const device uint2 *atom_counts [[buffer(0)]],
                               device uint4 *offsets [[buffer(1)]],
                               device atomic_uint *total_neigh [[buffer(2)]],
                               device atomic_uint *batch_error_flag [[buffer(3)]],
                               constant ListUniforms &u [[buffer(4)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sh_sum[256];
    threadgroup uint tg_total;
    uint n_units = u.nat_solute + u.nwat;
    uint chunk = (n_units + 255u) / 256u;
    uint u0 = min(tid * chunk, n_units);
    uint u1 = min(u0 + chunk, n_units);
    uint local_sum = 0u;
    for (uint idx = u0; idx < u1; idx++) {
        if (idx < u.nat_solute) {
            uint2 c = atom_counts[idx];
            local_sum += c.x + c.y;
        } else {
            uint o = u.nat_solute + 3u * (idx - u.nat_solute);
            uint2 c0 = atom_counts[o];
            uint2 c1 = atom_counts[o + 1u];
            uint2 c2 = atom_counts[o + 2u];
            local_sum += c0.x + c0.y + c1.x + c2.x;
        }
    }
    sh_sum[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint k = 0u; k < 256u; k++) {
            uint v = sh_sum[k];
            sh_sum[k] = acc;
            acc += v;
        }
        tg_total = acc;
        atomic_fetch_max_explicit(total_neigh, acc, memory_order_relaxed);
        if (acc > u.neigh_capacity) {
            atomic_fetch_or_explicit(batch_error_flag, 16u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_total > u.neigh_capacity) {
        for (uint idx = u0; idx < u1; idx++) {
            if (idx < u.nat_solute) {
                offsets[idx] = uint4(0u);
            } else {
                uint o = u.nat_solute + 3u * (idx - u.nat_solute);
                offsets[o] = uint4(0u);
                offsets[o + 1u] = uint4(0u);
                offsets[o + 2u] = uint4(0u);
            }
        }
        return;
    }
    uint cur = sh_sum[tid];
    for (uint idx = u0; idx < u1; idx++) {
        if (idx < u.nat_solute) {
            uint2 c = atom_counts[idx];
            uint a0 = cur;
            uint a1 = a0 + c.x;
            uint b1 = a1 + c.y;
            offsets[idx] = uint4(a0, a1, a1, b1);
            cur = b1;
        } else {
            uint o = u.nat_solute + 3u * (idx - u.nat_solute);
            uint2 c0 = atom_counts[o];
            uint2 c1 = atom_counts[o + 1u];
            uint2 c2 = atom_counts[o + 2u];
            uint a0 = cur;
            uint wb0 = a0 + c0.x;
            uint wb1 = wb0 + c0.y;
            offsets[o] = uint4(a0, wb0, wb0, wb1);
            cur = wb1;
            uint h1_0 = cur;
            uint h1_1 = h1_0 + c1.x;
            offsets[o + 1u] = uint4(h1_0, h1_1, wb0, wb1);
            cur = h1_1;
            uint h2_0 = cur;
            uint h2_1 = h2_0 + c2.x;
            offsets[o + 2u] = uint4(h2_0, h2_1, wb0, wb1);
            cur = h2_1;
        }
    }
}

static inline Ds simd_sum_ds(Ds v) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float oh = simd_shuffle_down(v.hi, off);
        float ol = simd_shuffle_down(v.lo, off);
        v = ds_add(v, Ds{oh, ol});
    }
    return v;
}

static inline void simd_reduce1_hl(thread float &h, thread float &l) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float oh = simd_shuffle_down(h, off);
        float ol = simd_shuffle_down(l, off);
        sum1(h, l, oh);
        l += ol;
    }
}

static inline void lrf_accum_source(Atom src,
                                    float3 c_hi,
                                    float3 c_lo,
                                    thread float &p0h,
                                    thread float &p0l,
                                    thread float *p1,
                                    thread float *p2,
                                    thread float *p3) {
    float q = src.q;
    if (q == 0.0f) {
        return;
    }
    float3 d = (float3(src.hi) - c_hi) + (float3(src.lo) - c_lo);
    float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
    float ir = 1.0f / sqrt(r2);
    float ir2 = ir * ir;
    sum1(p0h, p0l, q * ir);
    float f0 = (q * ir) * ir2;
    float f1 = 3.0f * f0 * ir2;
    float f2 = -f1 * ir2;

    p1[0] -= f0 * d.x;
    p1[1] -= f0 * d.y;
    p1[2] -= f0 * d.z;

    float f1x = f1 * d.x;
    float f1y = f1 * d.y;
    p2[0] += f1x * d.x - f0;
    p2[1] += f1x * d.y;
    p2[2] += f1x * d.z;
    p2[3] += f1y * d.y - f0;
    p2[4] += f1y * d.z;
    p2[5] += f1 * (d.z * d.z) - f0;

    float x2 = d.x * d.x;
    float y2 = d.y * d.y;
    float z2 = d.z * d.z;
    float sx = f2 * d.x;
    float sy = f2 * d.y;
    float sz = f2 * d.z;
    float f5x2 = 5.0f * x2;
    float f5y2 = 5.0f * y2;
    float f5z2 = 5.0f * z2;
    float r2_3 = 3.0f * r2;
    p3[0] += sx * (f5x2 - r2_3);
    p3[1] += sy * (f5x2 - r2);
    p3[2] += sz * (f5x2 - r2);
    p3[3] += sx * (f5y2 - r2);
    p3[4] += sx * (5.0f * d.y * d.z);
    p3[5] += sx * (f5z2 - r2);
    p3[6] += sy * (f5y2 - r2_3);
    p3[7] += sz * (f5y2 - r2);
    p3[8] += sy * (f5z2 - r2);
    p3[9] += sz * (f5z2 - r2_3);
}

// 8. Deterministic 20-component symmetric LRF multipole-field accumulation (128 threads/group).
kernel void build_lrf_fields(const device Atom *atoms [[buffer(0)]],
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
    threadgroup float sh_v[4u * 20u];
    threadgroup float sh_p0l[4u];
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
    float3 c_hi = float3(lc.hi);
    float3 c_lo = float3(lc.lo);

    float p0h = 0.0f, p0l = 0.0f;
    float p1[3] = {0.0f, 0.0f, 0.0f};
    float p2[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float p3[10] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (u.ncgp_solute > 0u) {
        const device uint *s_row = (g < u.ncgp_solute)
            ? (pp_field + g * u.pp_words)
            : (wp_field + (g - u.ncgp_solute) * u.pp_words);
        for (uint sg = tid; sg < u.ncgp_solute; sg += 128u) {
            if ((s_row[sg >> 5u] & (1u << (sg & 31u))) != 0u) {
                GpuSolGroup gs = sol_groups[sg];
                for (uint k = gs.nonq_start; k < gs.nonq_end; k++) {
                    lrf_accum_source(atoms[sol_group_nonq[k]], c_hi, c_lo,
                                     p0h, p0l, p1, p2, p3);
                }
            }
        }
    }
    if (u.nwat > 0u) {
        const device uint *w_row = (g < u.ncgp_solute)
            ? (pw_field + g * u.pw_words)
            : (ww_field + (g - u.ncgp_solute) * u.pw_words);
        for (uint sw = tid; sw < u.nwat; sw += 128u) {
            if ((w_row[sw >> 5u] & (1u << (sw & 31u))) != 0u) {
                uint o = u.nat_solute + 3u * sw;
                lrf_accum_source(atoms[o], c_hi, c_lo, p0h, p0l, p1, p2, p3);
                lrf_accum_source(atoms[o + 1u], c_hi, c_lo, p0h, p0l, p1, p2, p3);
                lrf_accum_source(atoms[o + 2u], c_hi, c_lo, p0h, p0l, p1, p2, p3);
            }
        }
    }

    simd_reduce1_hl(p0h, p0l);
    for (uint c = 0u; c < 3u; c++) {
        p1[c] = simd_sum(p1[c]);
    }
    for (uint c = 0u; c < 6u; c++) {
        p2[c] = simd_sum(p2[c]);
    }
    for (uint c = 0u; c < 10u; c++) {
        p3[c] = simd_sum(p3[c]);
    }
    if (simd_lane == 0u) {
        uint base = uint(simd_id) * 20u;
        sh_v[base + 0u] = p0h;
        sh_p0l[simd_id] = p0l;
        for (uint c = 0u; c < 3u; c++) {
            sh_v[base + 1u + c] = p1[c];
        }
        for (uint c = 0u; c < 6u; c++) {
            sh_v[base + 4u + c] = p2[c];
        }
        for (uint c = 0u; c < 10u; c++) {
            sh_v[base + 10u + c] = p3[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        Ds acc = Ds{sh_v[0], sh_p0l[0]};
        for (uint s = 1u; s < 4u; s++) {
            acc = ds_add(acc, Ds{sh_v[s * 20u], sh_p0l[s]});
        }
        lrf_centre[g].phi0_hi = acc.hi;
        lrf_centre[g].phi0_lo = acc.lo;
        lrf_phi[20u * g + 0u] = acc.hi;
    } else if (tid < 20u) {
        float acc = sh_v[tid] + sh_v[20u + tid] + sh_v[40u + tid] + sh_v[60u + tid];
        lrf_phi[20u * g + tid] = acc;
    }
}

// 9. Fill per-atom Segment A & Segment B neighbour entries in deterministic ascending order:
// 8 lanes per solute atom and 8 lanes per whole water molecule (4 items per 32-lane SIMD group),
// using direct 8-bit `byte_m` + `popcount` on `pw_row`/`ww_row` (zero `simd_ballot`!) and
// hoisted uniform-water `ljcod` masks.
kernel void fill_neigh(const device Atom *atoms [[buffer(0)]],
                       const device GpuSolGroup *sol_groups [[buffer(1)]],
                       const device uint *sol_group_nonq [[buffer(2)]],
                       const device uint *atom_sol_group [[buffer(3)]],
                       const device uint *water_excl [[buffer(4)]],
                       const device uint *atom_iac [[buffer(5)]],
                       const device uint *ljcod_table [[buffer(6)]],
                       const device uint2 *excl_near [[buffer(7)]],
                       const device uint *excl_long_offsets [[buffer(8)]],
                       const device uint *excl_long_partners [[buffer(9)]],
                       const device uint2 *p14_near [[buffer(10)]],
                       const device uint *p14_long_offsets [[buffer(11)]],
                       const device uint *p14_long_partners [[buffer(12)]],
                       const device uint *pp_near [[buffer(13)]],
                       const device uint *pw_near [[buffer(14)]],
                       const device uint *wp_near [[buffer(15)]],
                       const device uint *ww_near [[buffer(16)]],
                       const device uint4 *offsets [[buffer(17)]],
                       device uint *neigh [[buffer(18)]],
                       const device atomic_uint *batch_error_flag [[buffer(19)]],
                       constant ListUniforms &u [[buffer(20)]],
                       uint t [[thread_position_in_grid]],
                       ushort simd_lane [[thread_index_in_simdgroup]]) {
    if ((atomic_load_explicit(batch_error_flag, memory_order_relaxed) & 16u) != 0u) {
        return;
    }
    uint lane = t & 7u;
    uint sg_base = uint(simd_lane) & ~7u;
    uint sol_threads = ((u.nat_solute * 8u + 31u) / 32u) * 32u;

    if (t < sol_threads) {
        uint i = t >> 3u;
        if (i >= u.nat_solute) {
            return;
        }
        uint ig = atom_sol_group[i];
        if (ig == 0xffffffffu) {
            return;
        }
        uint4 off = offsets[i];
        uint ti = atom_iac[i];
        uint2 ex_m = excl_near[i];
        uint ex_lo = excl_long_offsets[i];
        uint ex_hi = excl_long_offsets[i + 1u];
        uint2 p14_m = p14_near[i];
        uint p14_lo = p14_long_offsets[i];
        uint p14_hi = p14_long_offsets[i + 1u];
        const device uint *pp_row = pp_near + ig * u.pp_words;
        const device uint *pw_row = pw_near + ig * u.pw_words;

        if (u.switch_atoms == 0u) {
            uint a_cur = off.x;
            for (uint word = 0u; word < u.pp_words; word++) {
                uint bits = pp_row[word];
                while (bits != 0u) {
                    uint b = ctz(bits);
                    bits &= (bits - 1u);
                    GpuSolGroup gj = sol_groups[word * 32u + b];
                    uint n_m = gj.nonq_end - gj.nonq_start;
                    for (uint m0 = 0u; m0 < n_m; m0 += 8u) {
                        uint m = m0 + lane;
                        bool ok = m < n_m;
                        uint j = 0u;
                        if (ok) {
                            j = sol_group_nonq[gj.nonq_start + m];
                            if (j == i || has_rel_pair(i, j, ex_m, ex_lo, ex_hi, excl_long_partners)) {
                                ok = false;
                            }
                        }
                        uint mask8 = (uint(simd_vote::vote_t(simd_ballot(ok))) >> sg_base) & 0xffu;
                        if (ok) {
                            uint rank = popcount(mask8 & ((1u << lane) - 1u));
                            uint code = has_rel_pair(i, j, p14_m, p14_lo, p14_hi, p14_long_partners)
                                ? 3u
                                : (ljcod_table[ti * u.ntypes + atom_iac[j]] & 0xffu);
                            neigh[a_cur + rank] = j | ((code - 1u) << 30u);
                        }
                        a_cur += popcount(mask8);
                    }
                }
            }

            uint b_cur = off.z;
            uint lane_bit = 1u << lane;
            uint low_mask = lane_bit - 1u;
            if (u.uniform_water != 0u && u.nwat > 0u) {
                uint o0 = u.nat_solute;
                uint m0 = ((ljcod_table[ti * u.ntypes + atom_iac[o0]] & 0xffu) - 1u) << 30u;
                uint m1 = ((ljcod_table[ti * u.ntypes + atom_iac[o0 + 1u]] & 0xffu) - 1u) << 30u;
                uint m2 = ((ljcod_table[ti * u.ntypes + atom_iac[o0 + 2u]] & 0xffu) - 1u) << 30u;
                for (uint word = 0u; word < u.pw_words; word++) {
                    uint bits = pw_row[word];
                    if (bits == 0u) {
                        continue;
                    }
                    for (uint sub = 0u; sub < 32u; sub += 8u) {
                        uint byte_m = (bits >> sub) & 0xffu;
                        if (byte_m == 0u) {
                            continue;
                        }
                        if ((byte_m & lane_bit) != 0u) {
                            uint w_id = word * 32u + sub + lane;
                            uint rank = popcount(byte_m & low_mask);
                            uint o = u.nat_solute + 3u * w_id;
                            uint base = b_cur + 3u * rank;
                            neigh[base + 0u] = o | m0;
                            neigh[base + 1u] = (o + 1u) | m1;
                            neigh[base + 2u] = (o + 2u) | m2;
                        }
                        b_cur += 3u * popcount(byte_m);
                    }
                }
            } else {
                for (uint word = 0u; word < u.pw_words; word++) {
                    uint bits = pw_row[word];
                    if (bits == 0u) {
                        continue;
                    }
                    for (uint sub = 0u; sub < 32u; sub += 8u) {
                        uint byte_m = (bits >> sub) & 0xffu;
                        if (byte_m == 0u) {
                            continue;
                        }
                        if ((byte_m & lane_bit) != 0u) {
                            uint w_id = word * 32u + sub + lane;
                            uint rank = popcount(byte_m & low_mask);
                            uint o = u.nat_solute + 3u * w_id;
                            uint base = b_cur + 3u * rank;
                            uint c0 = ljcod_table[ti * u.ntypes + atom_iac[o]] & 0xffu;
                            uint c1 = ljcod_table[ti * u.ntypes + atom_iac[o + 1u]] & 0xffu;
                            uint c2 = ljcod_table[ti * u.ntypes + atom_iac[o + 2u]] & 0xffu;
                            neigh[base + 0u] = o | ((c0 - 1u) << 30u);
                            neigh[base + 1u] = (o + 1u) | ((c1 - 1u) << 30u);
                            neigh[base + 2u] = (o + 2u) | ((c2 - 1u) << 30u);
                        }
                        b_cur += 3u * popcount(byte_m);
                    }
                }
            }
        } else if (lane == 0u) {
            float qi = atoms[i].q;
            uint a_cur = off.x;
            for (uint word = 0u; word < u.pp_words; word++) {
                uint bits = pp_row[word];
                while (bits != 0u) {
                    uint b = ctz(bits);
                    bits &= (bits - 1u);
                    GpuSolGroup gj = sol_groups[word * 32u + b];
                    for (uint k = gj.nonq_start; k < gj.nonq_end; k++) {
                        uint j = sol_group_nonq[k];
                        if (j == i) {
                            continue;
                        }
                        uint entry = ljcod_table[ti * u.ntypes + atom_iac[j]];
                        if ((entry >> 8u) != 0u && qi * atoms[j].q == 0.0f) {
                            continue;
                        }
                        if (has_rel_pair(i, j, ex_m, ex_lo, ex_hi, excl_long_partners)) {
                            continue;
                        }
                        uint code = has_rel_pair(i, j, p14_m, p14_lo, p14_hi, p14_long_partners)
                            ? 3u
                            : (entry & 0xffu);
                        neigh[a_cur++] = j | ((code - 1u) << 30u);
                    }
                }
            }
            uint b_cur = off.z;
            for (uint word = 0u; word < u.pw_words; word++) {
                uint bits = pw_row[word];
                while (bits != 0u) {
                    uint b = ctz(bits);
                    bits &= (bits - 1u);
                    uint o = u.nat_solute + 3u * (word * 32u + b);
                    for (uint site = 0u; site < 3u; site++) {
                        uint j = o + site;
                        uint entry = ljcod_table[ti * u.ntypes + atom_iac[j]];
                        if ((entry >> 8u) != 0u && qi * atoms[j].q == 0.0f) {
                            continue;
                        }
                        uint code = entry & 0xffu;
                        neigh[b_cur++] = j | ((code - 1u) << 30u);
                    }
                }
            }
        }
    } else {
        uint w = (t - sol_threads) >> 3u;
        if (w >= u.nwat || water_excl[w] != 0u) {
            return;
        }
        uint o = u.nat_solute + 3u * w;
        const device uint *wp_row = wp_near + w * u.pp_words;
        const device uint *ww_row = ww_near + w * u.pw_words;

        if (u.switch_atoms == 0u) {
            uint a_o = offsets[o].x;
            uint a_h1 = offsets[o + 1u].x;
            uint a_h2 = offsets[o + 2u].x;
            uint to = atom_iac[o];
            uint th1 = atom_iac[o + 1u];
            uint th2 = atom_iac[o + 2u];
            for (uint word = 0u; word < u.pp_words; word++) {
                uint bits = wp_row[word];
                while (bits != 0u) {
                    uint b = ctz(bits);
                    bits &= (bits - 1u);
                    GpuSolGroup gs = sol_groups[word * 32u + b];
                    uint n_m = gs.nonq_end - gs.nonq_start;
                    for (uint m = lane; m < n_m; m += 8u) {
                        uint j = sol_group_nonq[gs.nonq_start + m];
                        uint row = atom_iac[j] * u.ntypes;
                        uint c_o = ljcod_table[row + to] & 0xffu;
                        uint c_h1 = ljcod_table[row + th1] & 0xffu;
                        uint c_h2 = ljcod_table[row + th2] & 0xffu;
                        neigh[a_o + m] = j | ((c_o - 1u) << 30u);
                        neigh[a_h1 + m] = j | ((c_h1 - 1u) << 30u);
                        neigh[a_h2 + m] = j | ((c_h2 - 1u) << 30u);
                    }
                    a_o += n_m;
                    a_h1 += n_m;
                    a_h2 += n_m;
                }
            }
        } else if (lane < 3u) {
            uint i = o + lane;
            uint ti = atom_iac[i];
            float qi = atoms[i].q;
            uint a_cur = offsets[i].x;
            for (uint word = 0u; word < u.pp_words; word++) {
                uint bits = wp_row[word];
                while (bits != 0u) {
                    uint b = ctz(bits);
                    bits &= (bits - 1u);
                    GpuSolGroup gs = sol_groups[word * 32u + b];
                    for (uint m = gs.nonq_start; m < gs.nonq_end; m++) {
                        uint j = sol_group_nonq[m];
                        uint entry = ljcod_table[atom_iac[j] * u.ntypes + ti];
                        if ((entry >> 8u) != 0u && atoms[j].q * qi == 0.0f) {
                            continue;
                        }
                        uint code = entry & 0xffu;
                        neigh[a_cur++] = j | ((code - 1u) << 30u);
                    }
                }
            }
        }

        uint b_cur = offsets[o].z;
        uint lane_bit = 1u << lane;
        uint low_mask = lane_bit - 1u;
        for (uint word = 0u; word < u.pw_words; word++) {
            uint bits = ww_row[word];
            if (bits == 0u) {
                continue;
            }
            for (uint sub = 0u; sub < 32u; sub += 8u) {
                uint byte_m = (bits >> sub) & 0xffu;
                if (byte_m == 0u) {
                    continue;
                }
                if ((byte_m & lane_bit) != 0u) {
                    uint jw = word * 32u + sub + lane;
                    uint rank = popcount(byte_m & low_mask);
                    neigh[b_cur + rank] = u.nat_solute + 3u * jw;
                }
                b_cur += popcount(byte_m);
            }
        }
    }
}
