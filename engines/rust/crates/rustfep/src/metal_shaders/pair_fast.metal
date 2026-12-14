
#include <metal_stdlib>
using namespace metal;

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
};

struct Uniforms {
    uint natom;
    uint nat_solute;
    uint nt;
    uint ww_base;
    uint ww_nt;
    float el14;
    uint spc_water_zero_h_lj;
    uint pad;
};

// Compensated sums (two-sum): contains only additions and subtractions, so FMA
// contraction cannot disturb TwoSum error compensation.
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

static inline float3 pair_force_lj_q(float3 hi, float4 a0, float2 cc, float qq_scale
#if WANT_ENERGIES
                                     , thread float2 &eh, thread float2 &el
#endif
) {
    float3 dx = a0.xyz - hi;
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    float ir6 = ir2 * ir2 * ir2;
    float vel = qq_scale * ir;
    float va = cc.x * (ir6 * ir6);
    float vb = cc.y * ir6;
#if WANT_ENERGIES
    sum2(eh, el, float2(vel, va - vb));
#endif
    float dv = ir2 * (-vel - 12.0f * va + 6.0f * vb);
    return -dv * dx;
}

static inline float3 pair_force_coul_q(float3 hi, float3 hj, float qq
#if WANT_ENERGIES
                                       , thread float2 &eh, thread float2 &el
#endif
) {
    float3 dx = hj - hi;
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    float ir = rsqrt(r2);
    float vel = qq * ir;
#if WANT_ENERGIES
    sum2(eh, el, float2(vel, 0.0f));
#endif
    float dv = -vel * (ir * ir);
    return -dv * dx;
}

// Fast SPC/TIP3P solute pair kernel (`i < nat_solute`), dispatched concurrently
// with `pair_water_fast`: 128-bit `float4` loads, FMA, `rsqrt`, triplet-strided
// solute-water (1 `neigh` + 1 `lj` load + hoisted water charges per water),
// compensated `sum3` per partner atom / per partner water.
kernel void pair_solute_fast(const device float4 *atoms_f4 [[buffer(0)]],
                             const device uint *offsets [[buffer(1)]],
                             const device uint *neigh [[buffer(2)]],
                             const device float2 *lj [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             constant Uniforms &u [[buffer(5)]],
                             const device ushort *atom_typ [[buffer(6)]],
                             uint t [[thread_position_in_grid]],
                             ushort simd_lane [[thread_index_in_simdgroup]]) {
    uint i = t / SOL_LANES;
    uint lane = uint(simd_lane) % SOL_LANES;
    float3 gh = float3(0.0f), gl = float3(0.0f);
#if WANT_ENERGIES
    float2 e0h = float2(0.0f), e0l = float2(0.0f);
    float2 e1h = float2(0.0f), e1l = float2(0.0f);
#endif
    if (i < u.nat_solute) {
        uint a0 = offsets[4u * i], a1 = offsets[4u * i + 1u];
        uint b0 = offsets[4u * i + 2u], b1 = offsets[4u * i + 3u];
        if (a0 < a1 || b0 < b1) {
            float4 ai0 = atoms_f4[i];
            float3 hi = ai0.xyz;
            float qi = ai0.w;
            uint row = uint(atom_typ[i]) * u.nt;
            for (uint k = a0 + lane; k < a1; k += SOL_LANES) {
                uint n = neigh[k];
                uint c = n >> 30u;
                uint j = n & 0x3fffffffu;
                float4 aj0 = atoms_f4[j];
                uint jtyp = uint(atom_typ[j]);
                float2 cc = lj[(row + jtyp) * 3u + c];
                float scale = (c == 2u) ? u.el14 : 1.0f;
                sum3(gh, gl, pair_force_lj_q(hi, aj0, cc, (qi * aj0.w) * scale
#if WANT_ENERGIES
                                             , e0h, e0l
#endif
                ));
            }
            if (b0 < b1) {
                uint n0 = neigh[b0];
                uint c0 = n0 >> 30u;
                uint o0 = n0 & 0x3fffffffu;
                uint otyp = uint(atom_typ[o0]);
                float2 cc_o = lj[(row + otyp) * 3u + c0];
                float scale_o = (c0 == 2u) ? u.el14 : 1.0f;
                float qiqo = (qi * atoms_f4[o0].w) * scale_o;
                float qiqh1 = qi * atoms_f4[o0 + 1u].w;
                float qiqh2 = qi * atoms_f4[o0 + 2u].w;
                bool o_has_lj = (cc_o.x != 0.0f || cc_o.y != 0.0f);
                if (o_has_lj) {
                    for (uint k = b0 + 3u * lane; k < b1; k += 3u * SOL_LANES) {
                        uint o = neigh[k] & 0x3fffffffu;
                        sum3(gh, gl, pair_force_lj_q(hi, atoms_f4[o], cc_o, qiqo
#if WANT_ENERGIES
                                                     , e1h, e1l
#endif
                        ));
                        sum3(gh, gl, pair_force_coul_q(hi, atoms_f4[o + 1u].xyz, qiqh1
#if WANT_ENERGIES
                                                       , e1h, e1l
#endif
                        ));
                        sum3(gh, gl, pair_force_coul_q(hi, atoms_f4[o + 2u].xyz, qiqh2
#if WANT_ENERGIES
                                                       , e1h, e1l
#endif
                        ));
                    }
                } else {
                    for (uint k = b0 + 3u * lane; k < b1; k += 3u * SOL_LANES) {
                        uint o = neigh[k] & 0x3fffffffu;
                        sum3(gh, gl, pair_force_coul_q(hi, atoms_f4[o].xyz, qiqo
#if WANT_ENERGIES
                                                       , e1h, e1l
#endif
                        ));
                        sum3(gh, gl, pair_force_coul_q(hi, atoms_f4[o + 1u].xyz, qiqh1
#if WANT_ENERGIES
                                                       , e1h, e1l
#endif
                        ));
                        sum3(gh, gl, pair_force_coul_q(hi, atoms_f4[o + 2u].xyz, qiqh2
#if WANT_ENERGIES
                                                       , e1h, e1l
#endif
                        ));
                    }
                }
            }
        }
    }
    for (ushort offset = SOL_LANES / 2u; offset > 0u; offset >>= 1u) {
        float3 oh = simd_shuffle_down(gh, offset);
        float3 ol = simd_shuffle_down(gl, offset);
        sum3(gh, gl, oh);
        gl += ol;
#if WANT_ENERGIES
        float2 oe0h = simd_shuffle_down(e0h, offset);
        float2 oe0l = simd_shuffle_down(e0l, offset);
        sum2(e0h, e0l, oe0h);
        e0l += oe0l;
        float2 oe1h = simd_shuffle_down(e1h, offset);
        float2 oe1l = simd_shuffle_down(e1l, offset);
        sum2(e1h, e1l, oe1h);
        e1l += oe1l;
#endif
    }
    if (lane == 0u && i < u.nat_solute) {
#if WANT_ENERGIES
        device float *r = out + 16u * i;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = e0h.x; r[7] = e0h.y; r[8] = e0l.x; r[9] = e0l.y;
        r[10] = e1h.x; r[11] = e1h.y; r[12] = e1l.x; r[13] = e1l.y;
        r[14] = 0.0f; r[15] = 0.0f;
#else
        device float *r = out + 8u * i;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
#endif
    }
}

// Fast SPC/TIP3P whole-water pair kernel (`w < nwat`), dispatched concurrently
// with `pair_solute_fast`: `WAT_LANES` threads share one water molecule (O, H1, H2),
// loading each solute partner and each partner water ONCE instead of 3 times,
// hoisting `cc_oo` and the 3 water-water `qq` products, skipping all water-H LJ,
// and accumulating per-partner-water forces with compensated `sum3`.
kernel void pair_water_fast(const device float4 *atoms_f4 [[buffer(0)]],
                            const device uint *offsets [[buffer(1)]],
                            const device uint *neigh [[buffer(2)]],
                            const device float2 *lj [[buffer(3)]],
                            device float *out [[buffer(4)]],
                            constant Uniforms &u [[buffer(5)]],
                            const device ushort *atom_typ [[buffer(6)]],
                            uint t [[thread_position_in_grid]],
                            ushort simd_lane [[thread_index_in_simdgroup]]) {
    uint w_idx = t / WAT_LANES;
    uint lane = t % WAT_LANES;
    uint nwat = (u.natom - u.nat_solute) / 3u;
    float3 gho = float3(0.0f), glo = float3(0.0f);
    float3 ghh1 = float3(0.0f), glh1 = float3(0.0f);
    float3 ghh2 = float3(0.0f), glh2 = float3(0.0f);
#if WANT_ENERGIES
    float2 e0h = float2(0.0f), e0l = float2(0.0f);
    float2 e1h = float2(0.0f), e1l = float2(0.0f);
#endif
    if (w_idx < nwat) {
        uint o = u.nat_solute + 3u * w_idx;
        float4 ao0 = atoms_f4[o];
        float4 ah10 = atoms_f4[o + 1u];
        float4 ah20 = atoms_f4[o + 2u];
        float3 ho = ao0.xyz, hh1 = ah10.xyz, hh2 = ah20.xyz;
        float qo = ao0.w, qh1 = ah10.w, qh2 = ah20.w;
        uint row_o = uint(atom_typ[o]) * u.nt;
        uint a0 = offsets[4u * o], a1 = offsets[4u * o + 1u];
        uint b0 = offsets[4u * o + 2u], b1 = offsets[4u * o + 3u];
        for (uint k = a0 + lane; k < a1; k += WAT_LANES) {
            uint n = neigh[k];
            uint c = n >> 30u;
            uint j = n & 0x3fffffffu;
            float4 aj0 = atoms_f4[j];
            uint jtyp = uint(atom_typ[j]);
            float2 cc = lj[(row_o + jtyp) * 3u + c];
            float scale = (c == 2u) ? u.el14 : 1.0f;
            sum3(gho, glo, pair_force_lj_q(ho, aj0, cc, (qo * aj0.w) * scale
#if WANT_ENERGIES
                                           , e0h, e0l
#endif
            ));
            sum3(ghh1, glh1, pair_force_coul_q(hh1, aj0.xyz, qh1 * aj0.w
#if WANT_ENERGIES
                                               , e0h, e0l
#endif
            ));
            sum3(ghh2, glh2, pair_force_coul_q(hh2, aj0.xyz, qh2 * aj0.w
#if WANT_ENERGIES
                                               , e0h, e0l
#endif
            ));
        }
        uint bi_idx = u.natom + o;
        float qbo = atoms_f4[bi_idx].w;
        float qbh1 = atoms_f4[bi_idx + 1u].w;
        float qbh2 = atoms_f4[bi_idx + 2u].w;
        float qq_oo = qbo * qbo;
        float qq_oh1 = qbo * qbh1;
        float qq_oh2 = qbo * qbh2;
        float qq_h1h1 = qbh1 * qbh1;
        float qq_h1h2 = qbh1 * qbh2;
        float qq_h2h2 = qbh2 * qbh2;
        uint bi_typ = uint(atom_typ[bi_idx]);
        float2 cc_oo = lj[u.ww_base + bi_typ * u.ww_nt + bi_typ];
        for (uint k = b0 + lane; k < b1; k += WAT_LANES) {
            uint po = u.natom + neigh[k];
            float4 p0 = atoms_f4[po];
            float3 p1 = atoms_f4[po + 1u].xyz;
            float3 p2 = atoms_f4[po + 2u].xyz;
            sum3(gho, glo, pair_force_lj_q(ho, p0, cc_oo, qq_oo
#if WANT_ENERGIES
                                           , e1h, e1l
#endif
            ));
            sum3(gho, glo, pair_force_coul_q(ho, p1, qq_oh1
#if WANT_ENERGIES
                                             , e1h, e1l
#endif
            ));
            sum3(gho, glo, pair_force_coul_q(ho, p2, qq_oh2
#if WANT_ENERGIES
                                             , e1h, e1l
#endif
            ));
            sum3(ghh1, glh1, pair_force_coul_q(hh1, p0.xyz, qq_oh1
#if WANT_ENERGIES
                                               , e1h, e1l
#endif
            ));
            sum3(ghh1, glh1, pair_force_coul_q(hh1, p1, qq_h1h1
#if WANT_ENERGIES
                                               , e1h, e1l
#endif
            ));
            sum3(ghh1, glh1, pair_force_coul_q(hh1, p2, qq_h1h2
#if WANT_ENERGIES
                                               , e1h, e1l
#endif
            ));
            sum3(ghh2, glh2, pair_force_coul_q(hh2, p0.xyz, qq_oh2
#if WANT_ENERGIES
                                               , e1h, e1l
#endif
            ));
            sum3(ghh2, glh2, pair_force_coul_q(hh2, p1, qq_h1h2
#if WANT_ENERGIES
                                               , e1h, e1l
#endif
            ));
            sum3(ghh2, glh2, pair_force_coul_q(hh2, p2, qq_h2h2
#if WANT_ENERGIES
                                               , e1h, e1l
#endif
            ));
        }
    }
    for (ushort offset = WAT_LANES / 2u; offset > 0u; offset >>= 1u) {
        float3 oho = simd_shuffle_down(gho, offset);
        float3 olo = simd_shuffle_down(glo, offset);
        sum3(gho, glo, oho);
        glo += olo;
        float3 oh1 = simd_shuffle_down(ghh1, offset);
        float3 ol1 = simd_shuffle_down(glh1, offset);
        sum3(ghh1, glh1, oh1);
        glh1 += ol1;
        float3 oh2 = simd_shuffle_down(ghh2, offset);
        float3 ol2 = simd_shuffle_down(glh2, offset);
        sum3(ghh2, glh2, oh2);
        glh2 += ol2;
#if WANT_ENERGIES
        float2 oe0h = simd_shuffle_down(e0h, offset);
        float2 oe0l = simd_shuffle_down(e0l, offset);
        sum2(e0h, e0l, oe0h);
        e0l += oe0l;
        float2 oe1h = simd_shuffle_down(e1h, offset);
        float2 oe1l = simd_shuffle_down(e1l, offset);
        sum2(e1h, e1l, oe1h);
        e1l += oe1l;
#endif
    }
    if (lane == 0u && w_idx < nwat) {
        uint o = u.nat_solute + 3u * w_idx;
#if WANT_ENERGIES
        device float *r0 = out + 16u * o;
        r0[0] = gho.x; r0[1] = gho.y; r0[2] = gho.z;
        r0[3] = glo.x; r0[4] = glo.y; r0[5] = glo.z;
        r0[6] = e0h.x; r0[7] = e0h.y; r0[8] = e0l.x; r0[9] = e0l.y;
        r0[10] = e1h.x; r0[11] = e1h.y; r0[12] = e1l.x; r0[13] = e1l.y;
        r0[14] = 0.0f; r0[15] = 0.0f;

        device float *r1 = out + 16u * (o + 1u);
        r1[0] = ghh1.x; r1[1] = ghh1.y; r1[2] = ghh1.z;
        r1[3] = glh1.x; r1[4] = glh1.y; r1[5] = glh1.z;
        for (uint k = 6u; k < 16u; k++) r1[k] = 0.0f;

        device float *r2 = out + 16u * (o + 2u);
        r2[0] = ghh2.x; r2[1] = ghh2.y; r2[2] = ghh2.z;
        r2[3] = glh2.x; r2[4] = glh2.y; r2[5] = glh2.z;
        for (uint k = 6u; k < 16u; k++) r2[k] = 0.0f;
#else
        device float *r0 = out + 8u * o;
        r0[0] = gho.x; r0[1] = gho.y; r0[2] = gho.z;
        r0[3] = glo.x; r0[4] = glo.y; r0[5] = glo.z;
        r0[6] = 0.0f; r0[7] = 0.0f;

        device float *r1 = out + 8u * (o + 1u);
        r1[0] = ghh1.x; r1[1] = ghh1.y; r1[2] = ghh1.z;
        r1[3] = glh1.x; r1[4] = glh1.y; r1[5] = glh1.z;
        r1[6] = 0.0f; r1[7] = 0.0f;

        device float *r2 = out + 8u * (o + 2u);
        r2[0] = ghh2.x; r2[1] = ghh2.y; r2[2] = ghh2.z;
        r2[3] = glh2.x; r2[4] = glh2.y; r2[5] = glh2.z;
        r2[6] = 0.0f; r2[7] = 0.0f;
#endif
    }
}
