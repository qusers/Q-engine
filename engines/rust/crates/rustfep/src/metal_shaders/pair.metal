
#include <metal_stdlib>
using namespace metal;

// No fused multiply-add unless written: the two evaluations of a pair are
// inlined at different places and must round alike (exact antisymmetry).
#pragma clang fp contract(off)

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
};

// Compensated sums (two-sum): h + l carries the exact sum of the terms up
// to the rounding of l. Needs IEEE semantics (fast math is disabled).
static inline void sum3(thread float3 &h, thread float3 &l, float3 t) {
    float3 s = h + t;
    float3 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

static inline void sum2(thread float2 &h, thread float2 &l, float2 t) {
    float2 s = h + t;
    float2 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

// One pair term seen from atom i: Q's `dv = r2*(-Vel - 12*V_a + 6*V_b)`,
// gradient of i `-dv*dx` with `dx = x_j - x_i`. `cc` = (c12, c6).
// Compiled twice with `WANT_ENERGIES` = 1 (observed steps) and 0 (unobserved
// steps) so the gradient arithmetic and summation order cannot drift apart.
static inline void pair_term(float3 hi, float3 lo, float qi, Atom aj, float2 cc, float scale,
                             thread float3 &gh, thread float3 &gl
#if WANT_ENERGIES
                             , thread float2 &eh, thread float2 &el
#endif
) {
    float3 dx = (float3(aj.hi) - hi) + (float3(aj.lo) - lo);
    float ir2 = 1.0f / (dx.x * dx.x + dx.y * dx.y + dx.z * dx.z);
    float ir = sqrt(ir2);
    float ir6 = ir2 * ir2 * ir2;
    float vel = (qi * aj.q) * ir * scale;
    float va = cc.x * (ir6 * ir6);
    float vb = cc.y * ir6;
    float dv = ir2 * (-vel - 12.0f * va + 6.0f * vb);
    sum3(gh, gl, -dv * dx);
#if WANT_ENERGIES
    sum2(eh, el, float2(vel, va - vb));
#endif
}

// LANES consecutive threads share one atom: lane w sums the entries w,
// w + LANES, w + 2 LANES, ... of each of the atom's segments, then reduces
// across the atom's LANES lanes in exact lane order (0..LANES) in registers
// via `simd_shuffle` and writes directly to `out` (zero `part` DRAM round-trip,
// bit-identical to `reduce_lanes`).
kernel void pair_forces(const device Atom *atoms [[buffer(0)]],
                        const device uint *offsets [[buffer(1)]],
                        const device uint *neigh [[buffer(2)]],
                        const device float2 *lj [[buffer(3)]],
                        device float *out [[buffer(4)]],
                        constant Uniforms &u [[buffer(5)]],
                        uint t [[thread_position_in_grid]],
                        ushort simd_lane [[thread_index_in_simdgroup]]) {
    uint i = t / LANES;
    uint lane = t % LANES;
    float3 gh = float3(0.0f), gl = float3(0.0f);
#if WANT_ENERGIES
    float2 e0h = float2(0.0f), e0l = float2(0.0f);
    float2 e1h = float2(0.0f), e1l = float2(0.0f);
#endif
    if (i < u.natom) {
        Atom ai = atoms[i];
        float3 hi = float3(ai.hi);
        float3 lo = float3(ai.lo);
        uint a0 = offsets[4 * i], a1 = offsets[4 * i + 1];
        uint b0 = offsets[4 * i + 2], b1 = offsets[4 * i + 3];
        // Segment A: solute partners (atom, LJ code).
        uint row = ai.typ * u.nt;
        for (uint k = a0 + lane; k < a1; k += LANES) {
            uint n = neigh[k];
            uint c = n >> 30;
            Atom aj = atoms[n & 0x3fffffffu];
            float2 cc = lj[(row + aj.typ) * 3 + c];
            pair_term(hi, lo, ai.q, aj, cc, c == 2 ? u.el14 : 1.0f, gh, gl
#if WANT_ENERGIES
                      , e0h, e0l
#endif
            );
        }
        if (i < u.nat_solute) {
            // Segment B of a solute atom: water atoms (atom, LJ code).
            for (uint k = b0 + lane; k < b1; k += LANES) {
                uint n = neigh[k];
                uint c = n >> 30;
                Atom aj = atoms[n & 0x3fffffffu];
                float2 cc = lj[(row + aj.typ) * 3 + c];
                pair_term(hi, lo, ai.q, aj, cc, c == 2 ? u.el14 : 1.0f, gh, gl
#if WANT_ENERGIES
                          , e1h, e1l
#endif
                );
            }
        } else {
            // Segment B of a water atom: partner waters (first atom); the
            // water-water parameters are the second half of `atoms`.
            Atom bi = atoms[u.natom + i];
            uint base = u.ww_base + bi.typ * u.ww_nt;
            for (uint k = b0 + lane; k < b1; k += LANES) {
                uint o = u.natom + neigh[k];
                for (uint b = 0; b < 3; b++) {
                    Atom aj = atoms[o + b];
                    pair_term(hi, lo, bi.q, aj, lj[base + aj.typ], 1.0f, gh, gl
#if WANT_ENERGIES
                              , e1h, e1l
#endif
                    );
                }
            }
        }
    }
    ushort base = (simd_lane / LANES) * LANES;
    float3 th = gh, tl = gl;
#if WANT_ENERGIES
    float2 te0h = e0h, te0l = e0l;
    float2 te1h = e1h, te1l = e1l;
#endif
    for (ushort w = 1u; w < LANES; w++) {
        float3 oh = simd_shuffle(gh, base + w);
        float3 ol = simd_shuffle(gl, base + w);
        if (lane == 0u) {
            sum3(th, tl, oh);
            tl += ol;
        }
#if WANT_ENERGIES
        float2 oe0h = simd_shuffle(e0h, base + w);
        float2 oe0l = simd_shuffle(e0l, base + w);
        float2 oe1h = simd_shuffle(e1h, base + w);
        float2 oe1l = simd_shuffle(e1l, base + w);
        if (lane == 0u) {
            sum2(te0h, te0l, oe0h);
            te0l += oe0l;
            sum2(te1h, te1l, oe1h);
            te1l += oe1l;
        }
#endif
    }
    if (lane == 0u && i < u.natom) {
#if WANT_ENERGIES
        device float *r = out + 16 * i;
        r[0] = th.x; r[1] = th.y; r[2] = th.z;
        r[3] = tl.x; r[4] = tl.y; r[5] = tl.z;
        r[6] = te0h.x; r[7] = te0h.y; r[8] = te0l.x; r[9] = te0l.y;
        r[10] = te1h.x; r[11] = te1h.y; r[12] = te1l.x; r[13] = te1l.y;
        r[14] = 0.0f; r[15] = 0.0f;
#else
        device float *r = out + 8 * i;
        r[0] = th.x; r[1] = th.y; r[2] = th.z;
        r[3] = tl.x; r[4] = tl.y; r[5] = tl.z;
        r[6] = 0.0f; r[7] = 0.0f;
#endif
    }
}

// Per atom: the compensated sum of its lanes' compensated sums, in lane
// order (two-sum of the high words; the low words are added to the low
// word).
kernel void reduce_lanes(const device float *part [[buffer(0)]],
                         device float *out [[buffer(1)]],
                         constant Uniforms &u [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= u.natom) {
        return;
    }
    float3 gh = float3(0.0f), gl = float3(0.0f);
#if WANT_ENERGIES
    float2 e0h = float2(0.0f), e0l = float2(0.0f);
    float2 e1h = float2(0.0f), e1l = float2(0.0f);
    for (uint w = 0; w < LANES; w++) {
        const device float *p = part + 16 * (i * LANES + w);
        sum3(gh, gl, float3(p[0], p[1], p[2]));
        gl += float3(p[3], p[4], p[5]);
        sum2(e0h, e0l, float2(p[6], p[7]));
        e0l += float2(p[8], p[9]);
        sum2(e1h, e1l, float2(p[10], p[11]));
        e1l += float2(p[12], p[13]);
    }
    device float *r = out + 16 * i;
    r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
    r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    r[6] = e0h.x; r[7] = e0h.y; r[8] = e0l.x; r[9] = e0l.y;
    r[10] = e1h.x; r[11] = e1h.y; r[12] = e1l.x; r[13] = e1l.y;
    r[14] = 0.0f; r[15] = 0.0f;
#else
    for (uint w = 0; w < LANES; w++) {
        const device float *p = part + 8 * (i * LANES + w);
        sum3(gh, gl, float3(p[0], p[1], p[2]));
        gl += float3(p[3], p[4], p[5]);
    }
    device float *r = out + 8 * i;
    r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
    r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    r[6] = 0.0f; r[7] = 0.0f;
#endif
}
