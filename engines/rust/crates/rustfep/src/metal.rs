//! Opt-in Metal GPU path for the solute–solute, solute–water and
//! water–water pair kernels of sphere runs (`RUSTFEP_METAL=1`, cargo feature
//! `metal`, macOS). Design, precision scheme, error bound and acceptance
//! policy: `docs/metal.md` (T10). Q reference `ebb00769`.
//!
//! The CPU builds Q's pair lists as always and turns them into a per-atom
//! neighbour table (`crate::neighbours`: each pair under both of its
//! atoms), which [`MetalPairs::build_lists`] writes into the buffer shared
//! with the GPU. `LANES` GPU threads share the listed terms of one atom
//! (every `LANES`-th entry each) and a second kernel combines their sums
//! in lane order, so no sum depends on scheduling and each pair is
//! evaluated from both sides, the two evaluations being exact negatives
//! of each other.
//!
//! Precision (Apple GPUs have no f64):
//! - positions: relative to a local origin in f64, then split into two f32
//!   words `hi + lo` (about 48 bits); the pair vector
//!   `(hi_j − hi_i) + (lo_j − lo_i)` has full f32 relative precision;
//! - charges: Q's own f32 values; LJ coefficients: Q's f64 per-type-pair
//!   values rounded to f32;
//! - pair arithmetic: f32, with fast math disabled and no fused
//!   multiply-add (IEEE semantics, one rounding per operation);
//! - per-atom sums of gradient and energies: compensated f32 pairs
//!   (two-sum; the low word is a plain f32 sum of the exact rounding
//!   errors, so about 38 bits for a thousand terms), converted to f64 on
//!   the CPU, where everything else happens.
//!
//! `unsafe` is confined to [`Shared`] (views of buffer memory shared with
//! the GPU) and to the buffer binding in [`MetalPairs::submit`]; each block
//! states why it is sound. The crate denies `unsafe_code` elsewhere.

// Index loops over parallel per-atom and per-type arrays, as in `md.rs`.
#![allow(clippy::needless_range_loop)]

use crate::bonded::{BondedTerms, FF_AMBER, FF_CHARMM, FF_GROMOS};
use crate::fep::{PI_F32, SoftcoreMethod};
use crate::lincs::{FATAL_ERROR as LINCS_FATAL_ERROR, Lincs};
use crate::lrf::Lrf;
use crate::md::{BOLTZ, ExcludedThermostat, Temperatures};
use crate::neighbours::{ATOM_MASK, NeighbourTable};
use crate::nonbonded::{Pair, SolutePairs};
use crate::prestrain::InputRestraints;
use crate::qnonbonded::{QPPair, QPairs};
use crate::restraints::{Shell, SphereRestraints};
use crate::settle::Settle;
use crate::shake::Shake;
use crate::softcore::lj_pair;
use crate::solvent::Solvent;
use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceOptions, MTLSize,
};
use std::marker::PhantomData;
use std::time::Instant;

// `MTLCreateSystemDefaultDevice` needs CoreGraphics linked (objc2-metal's
// documentation). The block declares no items, so nothing unsafe can be
// called through it; `unsafe extern` is only the syntax a link attribute
// needs.
#[allow(unsafe_code)]
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// GPU threads per atom (see the kernel). Part of the result's bits: the
/// order of every sum depends on it. 4, 8 and 16 gave the same kernel
/// time on thrombin (docs/perf-metal.md, D1).
const LANES: usize = 8;

const SOL_FAST_LANES: usize = 8;
const WAT_FAST_LANES: usize = 4;

/// Maximum MD steps encoded into one GPU-resident command buffer (up to 20 × 25-step epochs).
pub const MAX_BATCH_STEPS: usize = 500;
/// Maximum pre-integration observed + post-integration trajectory snapshots in one batch.
pub const MAX_BATCH_SNAPS: usize = 80;
/// Maximum LINCS constraints, atoms, and sparse couplings in one connected component.
pub const MAX_COMP_CONSTR: usize = 16;
pub const MAX_COMP_ATOMS: usize = 17;
pub const MAX_COMP_COUPLINGS: usize = 64;

/// The compute kernel (Metal Shading Language). The arithmetic follows
/// Q's pair kernels term by term in f32; see the module documentation.
const SHADER: &str = r#"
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
"#;

/// Fast Gapsys ordinary pair compute kernel (Metal Shading Language, Increment 9).
/// Used ONLY by the Gapsys full-force / GPU-resident paths when `fast_kernels` is
/// enabled; `submit_step` (Beutler and linear) stays on `SHADER` (`pipeline` /
/// `pipeline_grad`). Enables FMA contraction, hardware `rsqrt(r2)`, plain `float3`
/// per-lane sums (compensated across `LANES` via `simd_shuffle`), SIMD-aligned
/// solute / water-O / water-H dispatch groups, and the SPC zero-H-LJ fast path.
const PAIR_FAST_SHADER: &str = r#"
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
"#;

/// Gapsys Q-atom pair compute kernels (Metal Shading Language, Increments 1 & 5).
/// Runs in the same two-phase concurrent compute encoder as the ordinary pair
/// and solute bonded passes on unobserved steps (`System::needs_energies` false):
/// - Phase 1: `qp_forces_gapsys` (writes non-Q solute partner slots of `q_out`),
///   `qp_q_forces_gapsys` (writes per-Q-state `qp_part`), `qw_forces_gapsys`
///   (writes non-Q water slots of `q_out`), `qw_q_forces_gapsys` (writes
///   per-Q-state `qw_part`).
/// - Phase 2 (after one buffer barrier): `q_reduce_gapsys` reduces `qp_part`
///   and `qw_part` into Q-atom slots of `q_out` with compensated f32 two-sum,
///   leaving non-Q partner/water slots of `q_out` untouched.
const Q_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
};

// Flattened by active (Q atom, state) so inner loops have no per-state array
// indexing or dynamic state branches and stay register-light.
struct QpQState {
    uint atom;
    uint lj_row;
    float q;
    float lam;
    float qf;
    float sigma_qi;
    uint pad0;
    uint pad1;
};

struct QpLj {
    float c12;
    float c6;
    float rlj2;
    float inv_rlj;
};

struct QpSoft {
    float k_rep;
    float k_att;
};

struct QpPartner {
    uint atom;
    uint ctyp;
    float qj_abs;
    uint pad;
};

struct QwQState {
    uint atom;
    uint h_has_lj;
    float lam;
    uint pad0;
    float o_c12;
    float o_c6;
    float o_rlj2;
    float o_inv_rlj;
    float o_k_rep;
    float o_k_att;
    float o_qq;
    float o_rq2;
    float o_inv_rq;
    float o_k_el;
    float h_qq;
    float h_rq2;
    float h_inv_rq;
    float h_k_el;
    uint pad1;
    uint pad2;
};

struct QUniforms {
    uint natom;
    uint n_qp_q;
    uint n_qp_partners;
    uint n_qp_types;
    uint n_qw_q;
    uint n_qw_waters;
    uint n_qw_o_sg;
    uint n_qw_sg;
    uint n_q_reduce;
    uint n_qw_h_base;
    uint any_h_has_lj;
    uint pad2;
};

static inline void sum3(thread float3 &h, thread float3 &l, float3 t) {
    float3 s = h + t;
    float3 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

static inline float3 shfl_down3(float3 v, ushort off) {
    return float3(simd_shuffle_down(v.x, off),
                  simd_shuffle_down(v.y, off),
                  simd_shuffle_down(v.z, off));
}

// Compensated binary-tree reduction across a SIMD group into lane 0.
static inline void simd_reduce3_hl(thread float3 &h, thread float3 &l, ushort simd_w) {
    for (ushort off = simd_w >> 1; off > 0; off >>= 1) {
        float3 oh = shfl_down3(h, off);
        float3 ol = shfl_down3(l, off);
        sum3(h, l, oh);
        l += ol;
    }
}

// Cancellation-free Gapsys LJ radial force factor dV/dr/r (s = 1 - r/r_lj).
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

// Cancellation-free Gapsys Coulomb radial force factor dV/dr/r (s = 1 - r/r_q).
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

// Shared Q-solute pair force evaluation (exact antisymmetry between partner and Q passes).
static inline float3 qp_pair_force(float3 hj, float qj, float qj_abs, uint ctyp,
                                   float3 hi, float qq_q, float lam, float qf,
                                   float sigma_qi, const device QpLj *lj_row,
                                   const device QpSoft *soft_row) {
    float3 dx = hj - hi;
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    if (!(r2 > 0.0f)) {
        return float3(NAN);
    }
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    QpLj l = lj_row[ctyp];
    float dv_lj = 0.0f;
    if (l.c12 != 0.0f || l.c6 != 0.0f) {
        if (r2 < l.rlj2) {
            QpSoft sf = soft_row[ctyp];
            float u_s = 1.0f - (r2 * ir) * l.inv_rlj;
            if (u_s < 0.0f) {
                u_s = 0.0f;
            }
            dv_lj = (-(12.0f + 156.0f * u_s) * sf.k_rep
                     + (6.0f + 42.0f * u_s) * sf.k_att) * ir;
        } else {
            float ir6 = ir2 * ir2 * ir2;
            float va = l.c12 * (ir6 * ir6);
            float vb = l.c6 * ir6;
            dv_lj = (-12.0f * va + 6.0f * vb) * ir2;
        }
    }
    float qq = qq_q * qj;
    float dv_el = 0.0f;
    if (qq != 0.0f) {
        if (qf > 0.0f) {
            float rq = qf * (1.0f + sigma_qi * qj_abs);
            if (r2 < rq * rq) {
                float inv_rq = 1.0f / rq;
                float u_s = 1.0f - (r2 * ir) * inv_rq;
                if (u_s < 0.0f) {
                    u_s = 0.0f;
                }
                dv_el = -qq * (1.0f + 2.0f * u_s) * (inv_rq * inv_rq) * ir;
            } else {
                dv_el = -(qq * ir) * ir2;
            }
        } else {
            dv_el = -(qq * ir) * ir2;
        }
    }
    return ((dv_lj + dv_el) * lam) * dx;
}

// Gapsys Q-solute partner forces: 128-thread TG cooperatively tiles 64 Q-states
// + Q-atom positions in threadgroup memory, eliminating 128x redundant device reads;
// overwrites `q_out[partner]`.
kernel void qp_forces_gapsys(const device float4 *atoms_f4 [[buffer(0)]],
                             const device QpQState *qstates [[buffer(1)]],
                             const device QpLj *qp_lj [[buffer(2)]],
                             const device QpSoft *qp_soft [[buffer(3)]],
                             const device QpPartner *partners [[buffer(4)]],
                             device float *q_out [[buffer(5)]],
                             constant QUniforms &qu [[buffer(6)]],
                             uint tg_id [[threadgroup_position_in_grid]],
                             uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QpQState sh_qs[64u];
    threadgroup float3 sh_hi[64u];

    uint tid = tg_id * 128u + ltid;
    bool active = tid < qu.n_qp_partners;
    uint patom = 0u;
    uint ctyp = 0u;
    float qj_abs = 0.0f;
    float3 hj = float3(0.0f);
    float qj = 0.0f;
    if (active) {
        QpPartner pt = partners[tid];
        patom = pt.atom;
        ctyp = pt.ctyp;
        qj_abs = pt.qj_abs;
        float4 aj0 = atoms_f4[patom];
        hj = aj0.xyz;
        qj = aj0.w;
    }
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint k0 = 0u; k0 < qu.n_qp_q; k0 += 64u) {
        uint tile_n = min(64u, qu.n_qp_q - k0);
        if (ltid < tile_n) {
            QpQState qa = qstates[k0 + ltid];
            sh_qs[ltid] = qa;
            sh_hi[ltid] = atoms_f4[qa.atom].xyz;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint m = 0u; m < tile_n; m++) {
                QpQState qa = sh_qs[m];
                uint base = qa.lj_row * qu.n_qp_types;
                sum3(gh, gl, qp_pair_force(hj, qj, qj_abs, ctyp,
                                           sh_hi[m], qa.q, qa.lam,
                                           qa.qf, qa.sigma_qi, qp_lj + base, qp_soft + base));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        device float *r = q_out + 8u * patom;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
    }
}

// Gapsys Q-solute Q-atom forces: 128 threads (4 SIMD groups) per active Q-state `k`,
// lanes stride over `partners` and reduce deterministically into `qp_part[k]`.
kernel void qp_q_forces_gapsys(const device float4 *atoms_f4 [[buffer(0)]],
                               const device QpQState *qstates [[buffer(1)]],
                               const device QpLj *qp_lj [[buffer(2)]],
                               const device QpSoft *qp_soft [[buffer(3)]],
                               const device QpPartner *partners [[buffer(4)]],
                               device float *qp_part [[buffer(5)]],
                               constant QUniforms &qu [[buffer(6)]],
                               uint k [[threadgroup_position_in_grid]],
                               uint ltid [[thread_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort simd_id [[simdgroup_index_in_threadgroup]],
                               ushort simd_w [[threads_per_simdgroup]]) {
    threadgroup float3 sh_gh[4u];
    threadgroup float3 sh_gl[4u];
    if (k >= qu.n_qp_q) {
        return;
    }
    QpQState qa = qstates[k];
    float3 hi = atoms_f4[qa.atom].xyz;
    const device QpLj *lj_row = qp_lj + qa.lj_row * qu.n_qp_types;
    const device QpSoft *soft_row = qp_soft + qa.lj_row * qu.n_qp_types;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint j = ltid; j < qu.n_qp_partners; j += 128u) {
        QpPartner pt = partners[j];
        float4 aj0 = atoms_f4[pt.atom];
        sum3(gh, gl, -qp_pair_force(aj0.xyz, aj0.w, pt.qj_abs, pt.ctyp,
                                    hi, qa.q, qa.lam, qa.qf, qa.sigma_qi, lj_row, soft_row));
    }
    simd_reduce3_hl(gh, gl, simd_w);
    if (lane == 0u) {
        sh_gh[simd_id] = gh;
        sh_gl[simd_id] = gl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid == 0u) {
        float3 th = sh_gh[0], tl = sh_gl[0];
        for (uint s = 1u; s < 4u; s++) {
            sum3(th, tl, sh_gh[s]);
            tl += sh_gl[s];
        }
        device float *dst = qp_part + 8u * k;
        dst[0] = th.x; dst[1] = th.y; dst[2] = th.z;
        dst[3] = tl.x; dst[4] = tl.y; dst[5] = tl.z;
        dst[6] = 0.0f; dst[7] = 0.0f;
    }
}

// Gapsys Q-water partner forces: 128-thread TG cooperatively tiles 32 Q-states
// + Q-atom positions in threadgroup memory; O atoms packed into the first
// `n_qw_o_sg` TGs and H1/H2 atoms into the remaining TGs (uniform `is_o` per TG).
kernel void qw_forces_gapsys(const device float4 *atoms_f4 [[buffer(0)]],
                             const device QwQState *qstates [[buffer(1)]],
                             const device QpLj *qw_h_lj [[buffer(2)]],
                             const device QpSoft *qw_h_soft [[buffer(3)]],
                             const device uint *qw_atoms [[buffer(4)]],
                             device float *q_out [[buffer(5)]],
                             constant QUniforms &qu [[buffer(6)]],
                             uint tg_id [[threadgroup_position_in_grid]],
                             uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QwQState sh_qs[32u];
    threadgroup float4 sh_hq[64u];
    threadgroup float sh_lam[64u];
    threadgroup float3 sh_hi[64u];

    uint tid = tg_id * 128u + ltid;
    uint watom = qw_atoms[tid];
    bool active = watom != 0xffffffffu;
    bool is_o = tg_id < qu.n_qw_o_sg;
    float3 hj = active ? atoms_f4[watom].xyz : float3(0.0f);
    float3 gh = float3(0.0f), gl = float3(0.0f);

    if (is_o) {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 32u) {
            uint tile_n = min(32u, qu.n_qw_q - k0);
            if (ltid < tile_n) {
                QwQState qa = qstates[k0 + ltid];
                sh_qs[ltid] = qa;
                sh_hi[ltid] = atoms_f4[qa.atom].xyz;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint m = 0u; m < tile_n; m++) {
                    QwQState qa = sh_qs[m];
                    float3 dx = hj - sh_hi[m];
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    if (!(r2 > 0.0f)) {
                        gh = float3(NAN);
                    } else {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv_lj = gapsys_lj_dv(r2, ir2, ir,
                                                   qa.o_c12, qa.o_c6, qa.o_rlj2, qa.o_inv_rlj,
                                                   qa.o_k_rep, qa.o_k_att);
                        float dv_el = gapsys_el_dv_pre(r2, ir2, ir,
                                                       qa.o_qq, qa.o_rq2, qa.o_inv_rq, qa.o_k_el);
                        sum3(gh, gl, ((dv_lj + dv_el) * qa.lam) * dx);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (qu.any_h_has_lj == 0u) {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 64u) {
            uint tile_n = min(64u, qu.n_qw_q - k0);
            if (ltid < tile_n) {
                const device QwQState &qa = qstates[k0 + ltid];
                sh_hq[ltid] = float4(qa.h_qq, qa.h_rq2, qa.h_inv_rq, qa.h_k_el);
                sh_lam[ltid] = qa.lam;
                sh_hi[ltid] = atoms_f4[qa.atom].xyz;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint m = 0u; m < tile_n; m++) {
                    float4 hq = sh_hq[m];
                    float3 dx = hj - sh_hi[m];
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    if (!(r2 > 0.0f)) {
                        gh = float3(NAN);
                    } else {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv_el = gapsys_el_dv_pre(r2, ir2, ir, hq.x, hq.y, hq.z, hq.w);
                        sum3(gh, gl, (dv_el * sh_lam[m]) * dx);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 32u) {
            uint tile_n = min(32u, qu.n_qw_q - k0);
            if (ltid < tile_n) {
                QwQState qa = qstates[k0 + ltid];
                sh_qs[ltid] = qa;
                sh_hi[ltid] = atoms_f4[qa.atom].xyz;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint m = 0u; m < tile_n; m++) {
                    QwQState qa = sh_qs[m];
                    float3 dx = hj - sh_hi[m];
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    if (!(r2 > 0.0f)) {
                        gh = float3(NAN);
                    } else {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv_el = gapsys_el_dv_pre(r2, ir2, ir,
                                                       qa.h_qq, qa.h_rq2, qa.h_inv_rq, qa.h_k_el);
                        float dv_lj = 0.0f;
                        if (qa.h_has_lj != 0u) {
                            QpLj l = qw_h_lj[k0 + m];
                            QpSoft sf = qw_h_soft[k0 + m];
                            dv_lj = gapsys_lj_dv(r2, ir2, ir,
                                                 l.c12, l.c6, l.rlj2, l.inv_rlj,
                                                 sf.k_rep, sf.k_att);
                        }
                        sum3(gh, gl, ((dv_lj + dv_el) * qa.lam) * dx);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (active) {
        device float *r = q_out + 8u * watom;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
    }
}

// Gapsys Q-water Q-atom forces: 256 threads (8 SIMD groups) per active Q-state `k`,
// lanes stride over water oxygens `o = qw_atoms[i]` and evaluate O, H1 (`o+1`), H2 (`o+2`)
// together for contiguous cache-line access, then reduce deterministically into `qw_part[k]`.
kernel void qw_q_forces_gapsys(const device float4 *atoms_f4 [[buffer(0)]],
                               const device QwQState *qstates [[buffer(1)]],
                               const device QpLj *qw_h_lj [[buffer(2)]],
                               const device QpSoft *qw_h_soft [[buffer(3)]],
                               const device uint *qw_atoms [[buffer(4)]],
                               device float *qw_part [[buffer(5)]],
                               constant QUniforms &qu [[buffer(6)]],
                               uint k [[threadgroup_position_in_grid]],
                               uint ltid [[thread_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort simd_id [[simdgroup_index_in_threadgroup]],
                               ushort simd_w [[threads_per_simdgroup]]) {
    threadgroup float3 sh_gh[8u];
    threadgroup float3 sh_gl[8u];
    if (k >= qu.n_qw_q) {
        return;
    }
    const device QwQState &qa = qstates[k];
    float3 hi = atoms_f4[qa.atom].xyz;
    float lam = qa.lam;
    float o_c12 = qa.o_c12, o_c6 = qa.o_c6, o_rlj2 = qa.o_rlj2, o_inv_rlj = qa.o_inv_rlj;
    float o_k_rep = qa.o_k_rep, o_k_att = qa.o_k_att;
    float o_qq = qa.o_qq, o_rq2 = qa.o_rq2, o_inv_rq = qa.o_inv_rq, o_k_el = qa.o_k_el;
    float h_qq = qa.h_qq, h_rq2 = qa.h_rq2, h_inv_rq = qa.h_inv_rq, h_k_el = qa.h_k_el;
    uint h_has_lj = qa.h_has_lj;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    if (h_has_lj == 0u) {
        for (uint i = ltid; i < qu.n_qw_waters; i += 256u) {
            uint o = qw_atoms[i];
            float3 dxo = atoms_f4[o].xyz - hi;
            float r2o = dxo.x * dxo.x + dxo.y * dxo.y + dxo.z * dxo.z;
            if (!(r2o > 0.0f)) {
                gh = float3(NAN);
            } else {
                float ir = rsqrt(r2o);
                float ir2 = ir * ir;
                float dv_lj = gapsys_lj_dv(r2o, ir2, ir, o_c12, o_c6, o_rlj2, o_inv_rlj,
                                           o_k_rep, o_k_att);
                float dv_el = gapsys_el_dv_pre(r2o, ir2, ir, o_qq, o_rq2, o_inv_rq, o_k_el);
                sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxo);
            }
            for (uint s = 1u; s <= 2u; s++) {
                float3 dxh = atoms_f4[o + s].xyz - hi;
                float r2h = dxh.x * dxh.x + dxh.y * dxh.y + dxh.z * dxh.z;
                if (!(r2h > 0.0f)) {
                    gh = float3(NAN);
                } else {
                    float ir = rsqrt(r2h);
                    float ir2 = ir * ir;
                    float dv_el = gapsys_el_dv_pre(r2h, ir2, ir, h_qq, h_rq2, h_inv_rq, h_k_el);
                    sum3(gh, gl, -(dv_el * lam) * dxh);
                }
            }
        }
    } else {
        QpLj hl = qw_h_lj[k];
        QpSoft hs = qw_h_soft[k];
        for (uint i = ltid; i < qu.n_qw_waters; i += 256u) {
            uint o = qw_atoms[i];
            float3 dxo = atoms_f4[o].xyz - hi;
            float r2o = dxo.x * dxo.x + dxo.y * dxo.y + dxo.z * dxo.z;
            if (!(r2o > 0.0f)) {
                gh = float3(NAN);
            } else {
                float ir = rsqrt(r2o);
                float ir2 = ir * ir;
                float dv_lj = gapsys_lj_dv(r2o, ir2, ir, o_c12, o_c6, o_rlj2, o_inv_rlj,
                                           o_k_rep, o_k_att);
                float dv_el = gapsys_el_dv_pre(r2o, ir2, ir, o_qq, o_rq2, o_inv_rq, o_k_el);
                sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxo);
            }
            for (uint s = 1u; s <= 2u; s++) {
                float3 dxh = atoms_f4[o + s].xyz - hi;
                float r2h = dxh.x * dxh.x + dxh.y * dxh.y + dxh.z * dxh.z;
                if (!(r2h > 0.0f)) {
                    gh = float3(NAN);
                } else {
                    float ir = rsqrt(r2h);
                    float ir2 = ir * ir;
                    float dv_el = gapsys_el_dv_pre(r2h, ir2, ir, h_qq, h_rq2, h_inv_rq, h_k_el);
                    float dv_lj = gapsys_lj_dv(r2h, ir2, ir, hl.c12, hl.c6, hl.rlj2, hl.inv_rlj,
                                               hs.k_rep, hs.k_att);
                    sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxh);
                }
            }
        }
    }

    simd_reduce3_hl(gh, gl, simd_w);
    if (lane == 0u) {
        sh_gh[simd_id] = gh;
        sh_gl[simd_id] = gl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid == 0u) {
        float3 th = sh_gh[0], tl = sh_gl[0];
        for (uint s = 1u; s < 8u; s++) {
            sum3(th, tl, sh_gh[s]);
            tl += sh_gl[s];
        }
        device float *dst = qw_part + 8u * k;
        dst[0] = th.x; dst[1] = th.y; dst[2] = th.z;
        dst[3] = tl.x; dst[4] = tl.y; dst[5] = tl.z;
        dst[6] = 0.0f; dst[7] = 0.0f;
    }
}

// Phase 2 Q-atom reduction: reduces `qp_part` and `qw_part` into Q-atom slots
// of `q_out` with compensated f32 two-sum, leaving non-Q partner/water slots
// untouched.
kernel void q_reduce_gapsys(const device uint4 *q_reduce_slots [[buffer(0)]],
                            const device uint *q_reduce_atoms [[buffer(1)]],
                            const device float *qp_part [[buffer(2)]],
                            const device float *qw_part [[buffer(3)]],
                            device float *q_out [[buffer(4)]],
                            constant QUniforms &qu [[buffer(5)]],
                            uint idx [[thread_position_in_grid]]) {
    if (idx >= qu.n_q_reduce) {
        return;
    }
    uint atom = q_reduce_atoms[idx];
    uint4 qs = q_reduce_slots[idx];
    float3 qgh = float3(0.0f), qgl = float3(0.0f);
    if (qs.x != 0xffffffffu && qu.n_qp_partners > 0u) {
        const device float *p = qp_part + 8u * qs.x;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    if (qs.y != 0xffffffffu && qu.n_qp_partners > 0u) {
        const device float *p = qp_part + 8u * qs.y;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    if (qs.z != 0xffffffffu && qu.n_qw_waters > 0u) {
        const device float *p = qw_part + 8u * qs.z;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    if (qs.w != 0xffffffffu && qu.n_qw_waters > 0u) {
        const device float *p = qw_part + 8u * qs.w;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    device float *qr = q_out + 8u * atom;
    qr[0] = qgh.x; qr[1] = qgh.y; qr[2] = qgh.z;
    qr[3] = qgl.x; qr[4] = qgl.y; qr[5] = qgl.z;
    qr[6] = 0.0f;  qr[7] = 0.0f;
}
"#;

/// Solute bonded compute kernels (Metal Shading Language, Increments 4 & 5).
/// Runs in the same two-phase concurrent compute encoder as the pair pass on
/// unobserved steps (`System::needs_energies` false): `bonded_terms` evaluates
/// solute bonds, angles (plus Urey–Bradley for CHARMM), torsions and impropers
/// in f32 into per-term output slots; `bonded_reduce` sums each atom's fixed
/// CSR slice with compensated f32 two-sum. No float atomics; order is
/// independent of scheduling.
const BONDED_SHADER: &str = r#"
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
"#;

/// Full-force GPU kernels (Metal Shading Language, Increment 6):
/// - Phase 1: `aux_terms` (Gapsys Q-Q + input restraints `seq0`/`pos`/`dist`/`angle`/`wall`),
///   `watpol_shells` (fused per-water dipole orientation + deterministic rank-counting
///   polarisation shells + step-100 update, overlapped with `pair_forces`).
/// - Phase 3: `combine_forces` (fuses pair lanes, bonded CSR, Q-pair `q_out`, aux CSR,
///   inline LRF Taylor, `fix_shell`, double-single `radial`, and `wpol_out` into one
///   compensated `f_tot` buffer + GPU `nonfinite_flag` + optional observed non-Q energies).
const FULL_SHADER: &str = r#"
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

// Phase 1 auxiliary terms: Gapsys Q-Q/Q-solute-in-qq and input restraints.
kernel void aux_terms(const device Atom *atoms [[buffer(0)]],
                      const device AuxQq *qqs [[buffer(1)]],
                      const device AuxPos *poses [[buffer(2)]],
                      const device AuxDist *dists [[buffer(3)]],
                      const device AuxAngle *angles [[buffer(4)]],
                      const device AuxWall *walls [[buffer(5)]],
                      device packed_float3 *slots [[buffer(6)]],
                      device atomic_uint *nonfinite_flag [[buffer(7)]],
                      constant AuxUniforms &au [[buffer(8)]],
                      uint tid [[thread_position_in_grid]]) {
    if (tid < au.n_qq) {
        AuxQq t = qqs[tid];
        if ((au.term_mask & 1u) == 0u) {
            slots[t.slot_i] = packed_float3(0.0f, 0.0f, 0.0f);
            slots[t.slot_j] = packed_float3(0.0f, 0.0f, 0.0f);
            return;
        }
        float3 dx = disp(atoms[t.i], atoms[t.j]);
        float r2 = dot3(dx, dx);
        if (!(r2 > 0.0f)) {
            if (t.overlap_active != 0u) {
                atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
                slots[t.slot_i] = packed_float3(NAN, NAN, NAN);
                slots[t.slot_j] = packed_float3(NAN, NAN, NAN);
            } else {
                slots[t.slot_i] = packed_float3(0.0f, 0.0f, 0.0f);
                slots[t.slot_j] = packed_float3(0.0f, 0.0f, 0.0f);
            }
            return;
        }
        float ir2 = 1.0f / r2;
        float ir = sqrt(ir2);
        float dv_lj = gapsys_lj_dv(r2, ir2, ir, t.c12, t.c6, t.rlj2, t.inv_rlj,
                                   t.k_rep, t.k_att);
        float dv_el = gapsys_el_dv_pre(r2, ir2, ir, t.qq, t.rq2, t.inv_rq, t.k_el);
        float3 f = ((dv_lj + dv_el) * t.lam) * dx;
        slots[t.slot_i] = packed_float3(-f);
        slots[t.slot_j] = packed_float3(f);
    } else if (tid >= au.pos_tid0 && tid < au.pos_tid0 + au.n_pos) {
        uint idx = tid - au.pos_tid0;
        AuxPos p = poses[idx];
        if ((au.term_mask & 2u) == 0u) {
            slots[p.slot] = packed_float3(0.0f, 0.0f, 0.0f);
            return;
        }
        Atom a = atoms[p.atom];
        float3 dr = (float3(a.hi) - float3(p.x0_hi)) + (float3(a.lo) - float3(p.x0_lo));
        float3 g = float3(p.fk_x, p.fk_y, p.fk_z) * dr;
        slots[p.slot] = packed_float3(g);
    } else if (tid >= au.dist_tid0 && tid < au.dist_tid0 + au.n_dist) {
        uint idx = tid - au.dist_tid0;
        AuxDist d = dists[idx];
        if ((au.term_mask & 2u) == 0u) {
            slots[d.slot_i] = packed_float3(0.0f, 0.0f, 0.0f);
            slots[d.slot_j] = packed_float3(0.0f, 0.0f, 0.0f);
            return;
        }
        float3 dr = disp(atoms[d.i], atoms[d.j]);
        float b = sqrt(dot3(dr, dr));
        float db = (b < d.d1) ? (b - d.d1) : ((b > d.d2) ? (b - d.d2) : 0.0f);
        float3 f = (db != 0.0f) ? ((d.fk_w * db / b) * dr) : float3(0.0f);
        slots[d.slot_i] = packed_float3(-f);
        slots[d.slot_j] = packed_float3(f);
    } else if (tid >= au.angle_tid0 && tid < au.angle_tid0 + au.n_angle) {
        uint idx = tid - au.angle_tid0;
        AuxAngle a = angles[idx];
        if ((au.term_mask & 2u) == 0u) {
            slots[a.slot_i] = packed_float3(0.0f, 0.0f, 0.0f);
            slots[a.slot_j0] = packed_float3(0.0f, 0.0f, 0.0f);
            slots[a.slot_j1] = packed_float3(0.0f, 0.0f, 0.0f);
            slots[a.slot_k] = packed_float3(0.0f, 0.0f, 0.0f);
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
        slots[a.slot_i] = packed_float3(gi);
        slots[a.slot_j0] = packed_float3(-gi);
        slots[a.slot_j1] = packed_float3(-gk);
        slots[a.slot_k] = packed_float3(gk);
    } else if (tid >= au.wall_tid0 && tid < au.wall_tid0 + au.n_wall) {
        uint idx = tid - au.wall_tid0;
        AuxWall w = walls[idx];
        if ((au.term_mask & 2u) == 0u) {
            slots[w.slot] = packed_float3(0.0f, 0.0f, 0.0f);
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
        slots[w.slot] = packed_float3(dv * dr);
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
    threadgroup float sh_theta[2048u];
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

    // Step 1: deterministic ascending-iw scan & shell classification.
    // Threadgroup `is == 0` zeroes `wpol_out` for fixed / inner (`rc <= inner`)
    // waters and checks their finiteness; each shell `is` owns its own waters,
    // so writes to `wpol_out` and `shells[is]` are strictly disjoint.
    uint nwat = wu.nwat;
    uint chunk = (nwat + 255u) / 256u;
    uint c0 = min(tid * chunk, nwat);
    uint c1 = min(c0 + chunk, nwat);
    float inner_safe = max(0.0f, wu.inner - 1.0e-3f);
    float inner_safe2 = inner_safe * inner_safe;
    uint my_iw[16];
    float my_th[16];
    uint cnt = 0u;
    for (uint iw = c0; iw < c1; iw++) {
        uint o = wu.nat_solute + 3u * iw;
        if ((fix_atoms[o].flags & 1u) != 0u) {
            if (is == 0u) {
                wpol_out[3u * iw + 0u] = float4(0.0f);
                wpol_out[3u * iw + 1u] = float4(0.0f);
                wpol_out[3u * iw + 2u] = float4(0.0f);
            }
            continue;
        }
        Atom ao = atoms[o];
        float3 rcu = (float3(ao.hi) - float3(wu.xwcent_hi))
                   + (float3(ao.lo) - float3(wu.xwcent_lo));
        float rc2 = dot3(rcu, rcu);
        if (rc2 <= inner_safe2) {
            if (is == 0u) {
                wpol_out[3u * iw + 0u] = float4(0.0f);
                wpol_out[3u * iw + 1u] = float4(0.0f);
                wpol_out[3u * iw + 2u] = float4(0.0f);
                Atom h1 = atoms[o + 1u];
                Atom h2 = atoms[o + 2u];
                float3 rmu = (float3(h1.hi) + float3(h2.hi) - 2.0f * float3(ao.hi))
                           + (float3(h1.lo) + float3(h2.lo) - 2.0f * float3(ao.lo));
                float rm2 = dot3(rmu, rmu);
                if (!(isfinite(rc2) && rc2 > 0.0f && isfinite(rm2) && rm2 > 0.0f)) {
                    atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
                }
            }
            continue;
        }
        float rc = sqrt(rc2);
        if (!(rc > wu.inner)) {
            if (is == 0u) {
                wpol_out[3u * iw + 0u] = float4(0.0f);
                wpol_out[3u * iw + 1u] = float4(0.0f);
                wpol_out[3u * iw + 2u] = float4(0.0f);
                Atom h1 = atoms[o + 1u];
                Atom h2 = atoms[o + 2u];
                float3 rmu = (float3(h1.hi) + float3(h2.hi) - 2.0f * float3(ao.hi))
                           + (float3(h1.lo) + float3(h2.lo) - 2.0f * float3(ao.lo));
                float rm2 = dot3(rmu, rmu);
                if (!(isfinite(rc) && rc > 0.0f && isfinite(rm2) && rm2 > 0.0f)) {
                    atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
                }
            }
            continue;
        }
        uint s = wu.nsh;
        while (s >= 2u && rc > wu.rout[s - 1u]) {
            s -= 1u;
        }
        if (s - 1u == is) {
            Atom h1 = atoms[o + 1u];
            Atom h2 = atoms[o + 2u];
            float3 rmu = (float3(h1.hi) + float3(h2.hi) - 2.0f * float3(ao.hi))
                       + (float3(h1.lo) + float3(h2.lo) - 2.0f * float3(ao.lo));
            float rm = sqrt(dot3(rmu, rmu));
            float scp = clamp_keep_nan(dot3(rmu / rm, rcu / rc), -1.0f, 1.0f);
            float th = acos(scp);
            if (!(isfinite(th) && isfinite(rc) && isfinite(rm))) {
                atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
                wpol_out[3u * iw + 0u] = float4(0.0f);
                wpol_out[3u * iw + 1u] = float4(0.0f);
                wpol_out[3u * iw + 2u] = float4(0.0f);
                continue;
            }
            if (cnt < 16u) {
                my_iw[cnt] = iw;
                my_th[cnt] = th;
            }
            cnt += 1u;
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
    if (cnt <= 16u) {
        for (uint k = 0u; k < cnt; k++) {
            sh_iw[pos + k] = my_iw[k];
            sh_theta[pos + k] = my_th[k];
        }
    } else {
        for (uint iw = c0; iw < c1; iw++) {
            uint o = wu.nat_solute + 3u * iw;
            if ((fix_atoms[o].flags & 1u) != 0u) {
                continue;
            }
            Atom ao = atoms[o];
            float3 rcu = (float3(ao.hi) - float3(wu.xwcent_hi))
                       + (float3(ao.lo) - float3(wu.xwcent_lo));
            float rc = sqrt(dot3(rcu, rcu));
            if (!(rc > wu.inner)) {
                continue;
            }
            uint s = wu.nsh;
            while (s >= 2u && rc > wu.rout[s - 1u]) {
                s -= 1u;
            }
            if (int(s - 1u) != int(is)) {
                continue;
            }
            Atom h1 = atoms[o + 1u];
            Atom h2 = atoms[o + 2u];
            float3 rmu = (float3(h1.hi) + float3(h2.hi) - 2.0f * float3(ao.hi))
                       + (float3(h1.lo) + float3(h2.lo) - 2.0f * float3(ao.lo));
            float rm = sqrt(dot3(rmu, rmu));
            rmu /= rm;
            rcu /= rc;
            float scp = clamp_keep_nan(dot3(rmu, rcu), -1.0f, 1.0f);
            float th = acos(scp);
            if (!(isfinite(th) && isfinite(rc) && isfinite(rm))) {
                continue;
            }
            sh_iw[pos] = iw;
            sh_theta[pos] = th;
            pos += 1u;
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

    // Step 3: exact rank-counting and forces.
    float my_sum_h = 0.0f, my_sum_l = 0.0f;
    float my_esum_h = 0.0f, my_esum_l = 0.0f;
    float cstb = shells[is].cstb;
    float tcorr = tg_tcorr;
    float fn = float(n_insh);
    for (uint m = tid; m < n_insh; m += 256u) {
        uint iw = sh_iw[m];
        float th = sh_theta[m];
        uint k = 0u;
        uint j = 0u;
        for (; j + 4u <= n_insh; j += 4u) {
            float t0 = sh_theta[j];
            float t1 = sh_theta[j + 1u];
            float t2 = sh_theta[j + 2u];
            float t3 = sh_theta[j + 3u];
            k += uint(t0 < th || (t0 == th && sh_iw[j] < iw));
            k += uint(t1 < th || (t1 == th && sh_iw[j + 1u] < iw));
            k += uint(t2 < th || (t2 == th && sh_iw[j + 2u] < iw));
            k += uint(t3 < th || (t3 == th && sh_iw[j + 3u] < iw));
        }
        for (; j < n_insh; j++) {
            float tj = sh_theta[j];
            k += uint(tj < th || (tj == th && sh_iw[j] < iw));
        }
        float il = float(k + 1u);
        float arg = 1.0f + (1.0f - 2.0f * il) / fn;
        float t0 = acos(clamp_keep_nan(arg, -1.0f, 1.0f));
        t0 -= 3.0f * sin(t0) * cstb / 2.0f;
        t0 = clamp_keep_nan(t0, 0.0f, wu.pi_f32);
        sum1(my_sum_h, my_sum_l, th);
        float dev = th - t0 + tcorr;
        sum1(my_esum_h, my_esum_l, 0.5f * wu.fkwpol * (dev * dev));
        float dv = wu.fkwpol * dev;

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

// Phase 3: fused total force reduction + inline LRF/fix/shell/radial +
// nonfinite detection + optional observed-step non-Q energy reduction.
kernel void combine_forces(const device Atom *atoms [[buffer(0)]],
                           const device float *part [[buffer(1)]],
                           const device uint *bonded_offsets [[buffer(2)]],
                           const device uint *bonded_atom_slots [[buffer(3)]],
                           const device packed_float3 *bonded_slots [[buffer(4)]],
                           const device float *q_out [[buffer(5)]],
                           const device uint *aux_offsets [[buffer(6)]],
                           const device uint *aux_atom_slots [[buffer(7)]],
                           const device packed_float3 *aux_slots [[buffer(8)]],
                           const device uint *lrf_atom_group [[buffer(9)]],
                           const device LrfCentre *lrf_centre [[buffer(10)]],
                           const device float *lrf_phi [[buffer(11)]],
                           const device FixAtom *fix_atoms [[buffer(12)]],
                           const device float4 *wpol_out [[buffer(13)]],
                           device float *f_tot [[buffer(14)]],
                           device atomic_uint *nonfinite_flag [[buffer(15)]],
                           constant CombineUniforms &cu [[buffer(16)]],
                           const device GpuThermoState *thermo [[buffer(17)]],
#if WANT_ENERGIES
                           device float *tg_energies [[buffer(18)]],
                           uint tg_id [[threadgroup_position_in_grid]],
                           uint ltid [[thread_index_in_threadgroup]],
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

        // 2. Solute bonded CSR slots.
        if (cu.bonded_active != 0u && i < cu.n_bonded_atoms) {
            uint p0 = bonded_offsets[i];
            uint p1 = bonded_offsets[i + 1u];
            for (uint k = p0; k < p1; k++) {
                sum3(gh, gl, float3(bonded_slots[bonded_atom_slots[k]]));
            }
        }

        // 3. Gapsys Q-pair gradient (`q_out`).
        if (cu.q_active != 0u) {
            const device float *qp = q_out + 8u * i;
            sum3(gh, gl, float3(qp[0], qp[1], qp[2]));
            sum3(gh, gl, float3(qp[3], qp[4], qp[5]));
        }

        // 4. Aux CSR slots (Gapsys Q-Q + input restraints).
        if (cu.aux_active != 0u) {
            uint a0 = aux_offsets[i];
            uint a1 = aux_offsets[i + 1u];
            for (uint k = a0; k < a1; k++) {
                sum3(gh, gl, float3(aux_slots[aux_atom_slots[k]]));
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
                float vij_rest = p[1] * dr.x + p[2] * dr.y + p[3] * dr.z
                               + 0.5f * r2_0 * dr.x + 0.5f * r2_1 * dr.y + 0.5f * r2_2 * dr.z;
                float qh = 0.5f * ai.q;
                Ds e0 = two_prod(qh, lc.phi0_hi);
                e0.lo += qh * lc.phi0_lo;
                e0 = two_sum(e0.hi, e0.lo);
                Ds er = two_prod(qh, vij_rest);
                Ds et = ds_add(e0, er);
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
    threadgroup float sh_eh[256u * 10u];
    threadgroup float sh_el[256u * 7u];
    for (uint c = 0u; c < 10u; c++) {
        sh_eh[ltid * 10u + c] = e_h[c];
    }
    for (uint c = 0u; c < 7u; c++) {
        sh_el[ltid * 7u + c] = e_l[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid < 10u) {
        float h = 0.0f;
        float l = 0.0f;
        for (uint k = 0u; k < 256u; k++) {
            float th = sh_eh[k * 10u + ltid];
            float s = h + th;
            float b = s - h;
            l += (h - (s - b)) + (th - b);
            h = s;
            if (ltid < 7u) {
                l += sh_el[k * 7u + ltid];
            }
        }
        device float *dst = tg_energies + 20u * tg_id;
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
                                  const device uint *bonded_offsets [[buffer(2)]],
                                  const device uint *bonded_atom_slots [[buffer(3)]],
                                  const device packed_float3 *bonded_slots [[buffer(4)]],
                                  const device float *q_out [[buffer(5)]],
                                  const device uint *aux_offsets [[buffer(6)]],
                                  const device uint *aux_atom_slots [[buffer(7)]],
                                  const device packed_float3 *aux_slots [[buffer(8)]],
                                  const device uint *lrf_atom_group [[buffer(9)]],
                                  const device LrfCentre *lrf_centre [[buffer(10)]],
                                  const device float *lrf_phi [[buffer(11)]],
                                  const device FixAtom *fix_atoms [[buffer(12)]],
                                  const device float4 *wpol_out [[buffer(13)]],
                                  device atomic_uint *batch_error_flag [[buffer(14)]],
                                  constant CombineUniforms &cu [[buffer(15)]],
                                  const device GpuThermoState *thermo [[buffer(16)]],
                                  device float4 *x_old_hi [[buffer(17)]],
                                  device float4 *x_old_lo [[buffer(18)]],
                                  device float4 *v_hi [[buffer(19)]],
                                  device float4 *v_lo [[buffer(20)]],
                                  const device AtomMeta *atom_meta [[buffer(21)]],
                                  constant IntegratorUniforms &iu [[buffer(22)]],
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
        uint p0 = bonded_offsets[i];
        uint p1 = bonded_offsets[i + 1u];
        for (uint k = p0; k < p1; k++) {
            sum3(gh, gl, float3(bonded_slots[bonded_atom_slots[k]]));
        }
    }
    if (cu.q_active != 0u) {
        const device float4 *q4 = reinterpret_cast<const device float4 *>(q_out + 8u * i);
        sum3(gh, gl, q4[0].xyz);
        sum3(gh, gl, float3(q4[0].w, q4[1].x, q4[1].y));
    }
    if (cu.aux_active != 0u) {
        uint a0 = aux_offsets[i];
        uint a1 = aux_offsets[i + 1u];
        for (uint k = a0; k < a1; k++) {
            sum3(gh, gl, float3(aux_slots[aux_atom_slots[k]]));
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
#endif
"#;

/// GPU-resident integrator, constraints (`LINCS`, `SETTLE`), Berendsen
/// thermostat, and observed-energy reduction kernels (Metal Shading Language,
/// Increment 7). All integration and constraint arithmetic executes in
/// double-single (`Ds`, ~48-bit) IEEE-754 precision (`MTLMathMode::Safe`,
/// `MTLMathFloatingPointFunctions::Precise`, `#pragma clang fp contract(off)`).
const RESIDENT_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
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

struct AtomMeta {
    float winv;
    float mass_hi;
    float mass_lo;
    uint group_flags;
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

struct StepIntUniform {
    uint step_idx;
    int obs_slot;
    int trj_slot;
    uint want_grms;
    uint pad[60];
};

struct GpuStepTemp {
    float temp_hi;
    float temp_lo;
    float tfree_hi;
    float tfree_lo;
    float tfree_solute_hi;
    float tfree_solute_lo;
    float tfree_solvent_hi;
    float tfree_solvent_lo;
    float kinetic_hi;
    float kinetic_lo;
    float kinetic_free_hi;
    float kinetic_free_lo;
    float texcl_hi;
    float texcl_lo;
    float tscale_solute_hi;
    float tscale_solute_lo;
    float tscale_solvent_hi;
    float tscale_solvent_lo;
    float grms_sq_hi;
    float grms_sq_lo;
};

struct GpuObsEnergies {
    float hi[16];
    float lo[16];
};

struct GpuLincsComp {
    uint atom_offset;
    uint n_atoms;
    uint constr_offset;
    uint n_constr;
    uint coup_offset;
    uint n_couplings;
};

struct GpuLincsAtom {
    uint global_atom;
    float inv_m_hi;
    float inv_m_lo;
    uint pad;
};

struct GpuLincsConstr {
    uint local_i;
    uint local_j;
    uint coup_start;
    uint coup_end;
    float target_hi;
    float target_lo;
    float scale_hi;
    float scale_lo;
};

struct GpuLincsCoup {
    uint col_local;
    uint pad;
    float pre_hi;
    float pre_lo;
};

struct LincsUniforms {
    uint n_comps;
    uint n_single;
    uint n_star2;
    uint n_star3;
    uint expansion_order;
    uint rotations;
    uint max_rotations;
    uint pad0;
    float tol_hi;
    float tol_lo;
    float fatal_hi;
    float fatal_lo;
};

struct SettleUniforms {
    uint n_waters;
    uint pad0;
    float mass_o_hi;
    float mass_o_lo;
    float mass_h_hi;
    float mass_h_lo;
    float inv_total_mass_hi;
    float inv_total_mass_lo;
    float ra_hi;
    float ra_lo;
    float rb_hi;
    float rb_lo;
    float rc_hi;
    float rc_lo;
    float d_hh_hi;
    float d_hh_lo;
};

// Double-single (~48-bit) IEEE-754 helpers.
struct Ds {
    float hi;
    float lo;
};

struct Ds3 {
    Ds x;
    Ds y;
    Ds z;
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

static inline Ds ds_neg(Ds a) {
    return Ds{-a.hi, -a.lo};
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

static inline bool ds_isfinite(Ds a) {
    return isfinite(a.hi) && isfinite(a.lo);
}

static inline bool ds3_isfinite(Ds3 v) {
    return ds_isfinite(v.x) && ds_isfinite(v.y) && ds_isfinite(v.z);
}

static inline Ds ds_sqrt(Ds a) {
    a = two_sum(a.hi, a.lo);
    if (a.hi <= 0.0f) {
        return Ds{0.0f, 0.0f};
    }
    float x0 = sqrt(a.hi);
    Ds r1 = ds_sub(a, two_prod(x0, x0));
    float dx = r1.hi / (2.0f * x0);
    return two_sum(x0, dx);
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

static inline Ds ds_abs(Ds a) {
    Ds n = two_sum(a.hi, a.lo);
    return (n.hi < 0.0f || (n.hi == 0.0f && n.lo < 0.0f)) ? Ds{-n.hi, -n.lo} : n;
}

static inline bool ds_lt(Ds a, Ds b) {
    Ds d = ds_sub(a, b);
    return d.hi < 0.0f || (d.hi == 0.0f && d.lo < 0.0f);
}

static inline bool ds_le(Ds a, Ds b) {
    Ds d = ds_sub(a, b);
    return d.hi < 0.0f || (d.hi == 0.0f && d.lo <= 0.0f);
}

static inline bool ds_gt(Ds a, Ds b) {
    Ds d = ds_sub(a, b);
    return d.hi > 0.0f || (d.hi == 0.0f && d.lo > 0.0f);
}

static inline Ds ds_max_zero(Ds a) {
    Ds n = two_sum(a.hi, a.lo);
    if (n.hi < 0.0f || (n.hi == 0.0f && n.lo < 0.0f)) {
        return Ds{0.0f, 0.0f};
    }
    return n;
}

static inline Ds ds_clamp_unit(Ds v) {
    Ds one = Ds{1.0f, 0.0f};
    Ds neg_one = Ds{-1.0f, 0.0f};
    if (ds_gt(v, one)) {
        return one;
    }
    if (ds_lt(v, neg_one)) {
        return neg_one;
    }
    return v;
}

static inline Ds3 ds3_add(Ds3 a, Ds3 b) {
    return Ds3{ds_add(a.x, b.x), ds_add(a.y, b.y), ds_add(a.z, b.z)};
}

static inline Ds3 ds3_sub(Ds3 a, Ds3 b) {
    return Ds3{ds_sub(a.x, b.x), ds_sub(a.y, b.y), ds_sub(a.z, b.z)};
}

static inline Ds3 ds3_scale(Ds3 v, Ds s) {
    return Ds3{ds_mul(v.x, s), ds_mul(v.y, s), ds_mul(v.z, s)};
}

static inline Ds3 ds3_div(Ds3 v, Ds s) {
    return Ds3{ds_div(v.x, s), ds_div(v.y, s), ds_div(v.z, s)};
}

static inline Ds ds3_dot(Ds3 a, Ds3 b) {
    return ds_add(ds_add(ds_mul(a.x, b.x), ds_mul(a.y, b.y)), ds_mul(a.z, b.z));
}

static inline Ds3 ds3_cross(Ds3 a, Ds3 b) {
    return Ds3{
        ds_sub(ds_mul(a.y, b.z), ds_mul(a.z, b.y)),
        ds_sub(ds_mul(a.z, b.x), ds_mul(a.x, b.z)),
        ds_sub(ds_mul(a.x, b.y), ds_mul(a.y, b.x))
    };
}

static inline Ds3 load_atom_ds3(const device Atom *atoms, uint i) {
    Atom a = atoms[i];
    float3 h = float3(a.hi);
    float3 l = float3(a.lo);
    return Ds3{Ds{h.x, l.x}, Ds{h.y, l.y}, Ds{h.z, l.z}};
}

static inline Ds3 load_f4_ds3(const device float4 *hi_buf, const device float4 *lo_buf, uint i) {
    float4 h = hi_buf[i];
    float4 l = lo_buf[i];
    return Ds3{Ds{h.x, l.x}, Ds{h.y, l.y}, Ds{h.z, l.z}};
}

// Phase 4 (concurrent with `leap_frog_save` on observed steps): reduces GPU
// non-Q threadgroup energy tables and `wpol_shells` into `snap_energies[obs_slot]`.
kernel void reduce_obs_energies(const device float *combine_tg [[buffer(0)]],
                                const device float *bonded_tg [[buffer(1)]],
                                const device GpuShell *wpol_shells [[buffer(2)]],
                                device GpuObsEnergies *snap_energies [[buffer(3)]],
                                device atomic_uint *batch_error_flag [[buffer(4)]],
                                constant IntegratorUniforms &iu [[buffer(5)]],
                                constant StepIntUniform &su [[buffer(6)]],
                                uint ltid [[thread_index_in_threadgroup]]) {
    if (su.obs_slot < 0 || ltid >= 16u) {
        return;
    }
    uint slot = uint(su.obs_slot);
    Ds acc = Ds{0.0f, 0.0f};
    if (ltid < 10u) {
        for (uint tg = 0u; tg < iu.combine_num_tg; tg++) {
            const device float *r = combine_tg + 20u * tg;
            Ds v = two_sum(r[ltid], r[10u + ltid]);
            acc = ds_add(acc, v);
        }
        if (ltid < 6u) {
            acc = ds_mul(acc, Ds{0.5f, 0.0f});
        }
    } else if (ltid < 14u) {
        if (iu.bonded_active != 0u) {
            uint c = ltid - 10u;
            for (uint tg = 0u; tg < iu.bonded_num_tg; tg++) {
                const device float *r = bonded_tg + 8u * tg;
                Ds v = two_sum(r[c], r[4u + c]);
                acc = ds_add(acc, v);
            }
        }
    } else if (ltid == 14u) {
        if (iu.wpol_active != 0u) {
            for (uint is = 0u; is < iu.nsh; is++) {
                acc = ds_add(acc, Ds{wpol_shells[is].energy, 0.0f});
            }
        }
    }
    if (!ds_isfinite(acc)) {
        atomic_fetch_or_explicit(batch_error_flag, 1u, memory_order_relaxed);
    }
    snap_energies[slot].hi[ltid] = acc.hi;
    snap_energies[slot].lo[ltid] = acc.lo;
}

// Phase 4: saves `x_old` (and optional pre-integration `snap_x[obs_slot]`),
// optional `grms` partial sum, and performs double-single leap-frog update.
kernel void leap_frog_save(device Atom *atoms [[buffer(0)]],
                           device float4 *x_old_hi [[buffer(1)]],
                           device float4 *x_old_lo [[buffer(2)]],
                           device float4 *v_hi [[buffer(3)]],
                           device float4 *v_lo [[buffer(4)]],
                           const device float *f_tot [[buffer(5)]],
                           const device AtomMeta *atom_meta [[buffer(6)]],
                           const device GpuThermoState *thermo [[buffer(7)]],
                           device float4 *snap_x_hi [[buffer(8)]],
                           device float4 *snap_x_lo [[buffer(9)]],
                           device float2 *grms_tg [[buffer(10)]],
                           constant IntegratorUniforms &iu [[buffer(11)]],
                           constant StepIntUniform &su [[buffer(12)]],
                           uint tg_id [[threadgroup_position_in_grid]],
                           uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_gh[256u];
    threadgroup float sh_gl[256u];

    uint i = tg_id * 256u + ltid;
    Ds f_sq = Ds{0.0f, 0.0f};
    if (i < iu.natom) {
        Atom a = atoms[i];
        float3 xh = float3(a.hi);
        float3 xl = float3(a.lo);
        x_old_hi[i] = float4(xh, 0.0f);
        x_old_lo[i] = float4(xl, 0.0f);
        if (su.obs_slot >= 0) {
            uint base = uint(su.obs_slot) * iu.natom + i;
            snap_x_hi[base] = float4(xh, 0.0f);
            snap_x_lo[base] = float4(xl, 0.0f);
        }
        const device float *fp = f_tot + 8u * i;
        Ds fx = two_sum(fp[0], fp[3]);
        Ds fy = two_sum(fp[1], fp[4]);
        Ds fz = two_sum(fp[2], fp[5]);
        if (su.want_grms != 0u) {
            f_sq = ds_add(ds_add(ds_sqr(fx), ds_sqr(fy)), ds_sqr(fz));
        }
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
        Ds nx = ds_add(Ds{xh.x, xl.x}, ds_mul(vx, dt));
        Ds ny = ds_add(Ds{xh.y, xl.y}, ds_mul(vy, dt));
        Ds nz = ds_add(Ds{xh.z, xl.z}, ds_mul(vz, dt));
        atoms[i].hi = packed_float3(nx.hi, ny.hi, nz.hi);
        atoms[i].lo = packed_float3(nx.lo, ny.lo, nz.lo);
        v_hi[i] = float4(vx.hi, vy.hi, vz.hi, 0.0f);
        v_lo[i] = float4(vx.lo, vy.lo, vz.lo, 0.0f);
    }
    if (su.want_grms != 0u) {
        sh_gh[ltid] = f_sq.hi;
        sh_gl[ltid] = f_sq.lo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ltid == 0u) {
            Ds acc = Ds{0.0f, 0.0f};
            for (uint k = 0u; k < 256u; k++) {
                acc = ds_add(acc, Ds{sh_gh[k], sh_gl[k]});
            }
            grms_tg[tg_id] = float2(acc.hi, acc.lo);
        }
    }
}

static inline void lincs_solve_expansion(thread Ds *rhs_a,
                                         thread Ds *rhs_b,
                                         thread Ds *sol,
                                         const thread Ds *coup,
                                         const device GpuLincsConstr *constrs,
                                         const device GpuLincsCoup *coups,
                                         uint c_off,
                                         uint n_constr,
                                         uint coup_off,
                                         uint n_couplings,
                                         uint expansion_order) {
    for (uint k = 0u; k < n_constr; k++) {
        sol[k] = rhs_a[k];
    }
    if (n_couplings == 0u) {
        return;
    }
    for (uint order = 1u; order <= expansion_order; order++) {
        if ((order & 1u) == 1u) {
            for (uint row = 0u; row < n_constr; row++) {
                GpuLincsConstr c = constrs[c_off + row];
                Ds val = Ds{0.0f, 0.0f};
                for (uint p = c.coup_start; p < c.coup_end; p++) {
                    val = ds_add(val, ds_mul(coup[p - coup_off], rhs_a[coups[p].col_local]));
                }
                rhs_b[row] = val;
                sol[row] = ds_add(sol[row], val);
            }
        } else {
            for (uint row = 0u; row < n_constr; row++) {
                GpuLincsConstr c = constrs[c_off + row];
                Ds val = Ds{0.0f, 0.0f};
                for (uint p = c.coup_start; p < c.coup_end; p++) {
                    val = ds_add(val, ds_mul(coup[p - coup_off], rhs_b[coups[p].col_local]));
                }
                rhs_a[row] = val;
                sol[row] = ds_add(sol[row], val);
            }
        }
    }
}

static inline void lincs_apply_solution(thread Ds3 *x_new,
                                        const thread Ds *inv_m,
                                        const thread Ds3 *dir,
                                        const thread Ds *sol,
                                        const device GpuLincsConstr *constrs,
                                        uint c_off,
                                        uint n_constr) {
    for (uint k = 0u; k < n_constr; k++) {
        GpuLincsConstr c = constrs[c_off + k];
        Ds sf = ds_mul(Ds{c.scale_hi, c.scale_lo}, sol[k]);
        Ds3 corr = ds3_scale(dir[k], sf);
        x_new[c.local_i] = ds3_sub(x_new[c.local_i], ds3_scale(corr, inv_m[c.local_i]));
        x_new[c.local_j] = ds3_add(x_new[c.local_j], ds3_scale(corr, inv_m[c.local_j]));
    }
}

static inline bool lincs_within_tol(const thread Ds3 *x_new,
                                    const device GpuLincsConstr *constrs,
                                    uint c_off,
                                    uint n_constr,
                                    Ds tol,
                                    thread bool &within) {
    within = true;
    Ds zero = Ds{0.0f, 0.0f};
    for (uint k = 0u; k < n_constr; k++) {
        GpuLincsConstr c = constrs[c_off + k];
        Ds3 b = ds3_sub(x_new[c.local_i], x_new[c.local_j]);
        Ds l2 = ds3_dot(b, b);
        if (!ds_isfinite(l2) || ds_lt(l2, zero)) {
            return false;
        }
        Ds len = ds_sqrt(l2);
        Ds target = Ds{c.target_hi, c.target_lo};
        Ds diff = ds_abs(ds_sub(len, target));
        if (!ds_isfinite(diff)) {
            return false;
        }
        if (ds_gt(diff, ds_mul(tol, target))) {
            within = false;
        }
    }
    return true;
}

// Phase 5a: LINCS connected-component constraint solver in double-single precision.
// Templated by max component bounds so small H-bond clusters (<= 3 bonds, <= 4 atoms,
// <= 6 couplings) stay register-resident without spilling 1.8 KB/thread to device memory.
template <uint MAX_A, uint MAX_C, uint MAX_P>
static inline void lincs_solve_component(device Atom *atoms,
                                         const device float4 *x_old_hi,
                                         const device float4 *x_old_lo,
                                         const device GpuLincsComp *comps,
                                         const device GpuLincsAtom *comp_atoms,
                                         const device GpuLincsConstr *constrs,
                                         const device GpuLincsCoup *coups,
                                         device atomic_uint *batch_error_flag,
                                         constant LincsUniforms &lu,
                                         uint cid) {
    if (cid >= lu.n_comps) {
        return;
    }
    GpuLincsComp comp = comps[cid];
    uint a_off = comp.atom_offset;
    uint n_atoms = comp.n_atoms;
    uint c_off = comp.constr_offset;
    uint n_constr = comp.n_constr;
    uint coup_off = comp.coup_offset;
    uint n_couplings = comp.n_couplings;
    if (n_constr == 0u || n_constr > MAX_C || n_atoms > MAX_A || n_couplings > MAX_P) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }

    Ds3 x_new[MAX_A];
    Ds inv_m[MAX_A];
    Ds3 dir[MAX_C];
    Ds coup[MAX_P];
    Ds rhs_a[MAX_C];
    Ds rhs_b[MAX_C];
    Ds sol[MAX_C];

    for (uint a = 0u; a < n_atoms; a++) {
        GpuLincsAtom la = comp_atoms[a_off + a];
        x_new[a] = load_atom_ds3(atoms, la.global_atom);
        inv_m[a] = Ds{la.inv_m_hi, la.inv_m_lo};
    }

    // 1. Linear step: bond directions from x_old, coupling matrix, Neumann solve.
    Ds min_pos = Ds{1.0e-30f, 0.0f};
    for (uint k = 0u; k < n_constr; k++) {
        GpuLincsConstr c = constrs[c_off + k];
        uint gi = comp_atoms[a_off + c.local_i].global_atom;
        uint gj = comp_atoms[a_off + c.local_j].global_atom;
        Ds3 oi = load_f4_ds3(x_old_hi, x_old_lo, gi);
        Ds3 oj = load_f4_ds3(x_old_hi, x_old_lo, gj);
        Ds3 b = ds3_sub(oi, oj);
        Ds l2 = ds3_dot(b, b);
        if (!ds_isfinite(l2) || ds_le(l2, min_pos)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        Ds inv_s = ds_rsqrt(l2);
        dir[k] = ds3_scale(b, inv_s);
    }
    for (uint row = 0u; row < n_constr; row++) {
        GpuLincsConstr c = constrs[c_off + row];
        for (uint p = c.coup_start; p < c.coup_end; p++) {
            GpuLincsCoup cp = coups[p];
            Ds val = ds_mul(Ds{cp.pre_hi, cp.pre_lo}, ds3_dot(dir[row], dir[cp.col_local]));
            if (!ds_isfinite(val)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            coup[p - coup_off] = val;
        }
    }
    for (uint k = 0u; k < n_constr; k++) {
        GpuLincsConstr c = constrs[c_off + k];
        Ds3 b = ds3_sub(x_new[c.local_i], x_new[c.local_j]);
        Ds proj = ds3_dot(dir[k], b);
        Ds r = ds_mul(Ds{c.scale_hi, c.scale_lo}, ds_sub(proj, Ds{c.target_hi, c.target_lo}));
        if (!ds_isfinite(r)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        rhs_a[k] = r;
    }
    lincs_solve_expansion(rhs_a, rhs_b, sol, coup, constrs, coups,
                          c_off, n_constr, coup_off, n_couplings, lu.expansion_order);
    for (uint k = 0u; k < n_constr; k++) {
        if (!ds_isfinite(sol[k])) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
    }
    lincs_apply_solution(x_new, inv_m, dir, sol, constrs, c_off, n_constr);

    // 2. Nonlinear rotational corrections.
    Ds tol = Ds{lu.tol_hi, lu.tol_lo};
    Ds fatal = Ds{lu.fatal_hi, lu.fatal_lo};
    Ds final_lim = ds_lt(fatal, tol) ? fatal : tol;
    Ds dom_tol = Ds{1.0e-12f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    bool within = false;
    bool finite = true;
    for (uint iter = 1u; iter <= lu.max_rotations; iter++) {
        for (uint k = 0u; k < n_constr; k++) {
            GpuLincsConstr c = constrs[c_off + k];
            Ds3 b = ds3_sub(x_new[c.local_i], x_new[c.local_j]);
            Ds l2 = ds3_dot(b, b);
            Ds t = Ds{c.target_hi, c.target_lo};
            Ds t2 = ds_sqr(t);
            Ds rad = ds_sub(ds_mul(two, t2), l2);
            Ds neg_lim = ds_neg(ds_mul(dom_tol, t2));
            if (!ds_isfinite(l2) || !ds_isfinite(rad) || ds_lt(rad, neg_lim)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            Ds proj = ds_sqrt(ds_max_zero(rad));
            rhs_a[k] = ds_mul(Ds{c.scale_hi, c.scale_lo}, ds_sub(t, proj));
        }
        lincs_solve_expansion(rhs_a, rhs_b, sol, coup, constrs, coups,
                              c_off, n_constr, coup_off, n_couplings, lu.expansion_order);
        for (uint k = 0u; k < n_constr; k++) {
            if (!ds_isfinite(sol[k])) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
        }
        lincs_apply_solution(x_new, inv_m, dir, sol, constrs, c_off, n_constr);
        if (iter >= lu.rotations) {
            finite = lincs_within_tol(x_new, constrs, c_off, n_constr, tol, within);
            if (!finite) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            if (within) {
                break;
            }
        }
    }
    if (lu.max_rotations == 0u || ds_lt(fatal, tol)) {
        finite = lincs_within_tol(x_new, constrs, c_off, n_constr, final_lim, within);
    }
    if (!finite || !within) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    for (uint a = 0u; a < n_atoms; a++) {
        if (!ds3_isfinite(x_new[a])) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
    }
    for (uint a = 0u; a < n_atoms; a++) {
        uint ga = comp_atoms[a_off + a].global_atom;
        atoms[ga].hi = packed_float3(x_new[a].x.hi, x_new[a].y.hi, x_new[a].z.hi);
        atoms[ga].lo = packed_float3(x_new[a].x.lo, x_new[a].y.lo, x_new[a].z.lo);
    }
}

// Register-only bit-identical Ds LINCS solver for isolated single-bond
// components (`n_constr == 1 && n_atoms == 2 && n_couplings == 0`, e.g. N-H,
// C-H, O-H pairs), avoiding dynamically indexed stack arrays.
static inline void lincs_solve_single(device Atom *atoms,
                                      const device float4 *x_old_hi,
                                      const device float4 *x_old_lo,
                                      const device GpuLincsAtom *comp_atoms,
                                      const device GpuLincsConstr *constrs,
                                      device atomic_uint *batch_error_flag,
                                      constant LincsUniforms &lu,
                                      uint a_off,
                                      uint c_off) {
    GpuLincsConstr c = constrs[c_off];
    GpuLincsAtom lai = comp_atoms[a_off + c.local_i];
    GpuLincsAtom laj = comp_atoms[a_off + c.local_j];
    uint gi = lai.global_atom;
    uint gj = laj.global_atom;
    Ds inv_mi = Ds{lai.inv_m_hi, lai.inv_m_lo};
    Ds inv_mj = Ds{laj.inv_m_hi, laj.inv_m_lo};
    Ds3 xi = load_atom_ds3(atoms, gi);
    Ds3 xj = load_atom_ds3(atoms, gj);
    Ds3 oi = load_f4_ds3(x_old_hi, x_old_lo, gi);
    Ds3 oj = load_f4_ds3(x_old_hi, x_old_lo, gj);
    Ds3 b0 = ds3_sub(oi, oj);
    Ds l2_0 = ds3_dot(b0, b0);
    Ds min_pos = Ds{1.0e-30f, 0.0f};
    if (!ds_isfinite(l2_0) || ds_le(l2_0, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 dir = ds3_scale(b0, ds_rsqrt(l2_0));
    Ds scale = Ds{c.scale_hi, c.scale_lo};
    Ds target = Ds{c.target_hi, c.target_lo};

    // 1. Linear step.
    Ds3 b = ds3_sub(xi, xj);
    Ds proj = ds3_dot(dir, b);
    Ds sol = ds_mul(scale, ds_sub(proj, target));
    if (!ds_isfinite(sol)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds sf = ds_mul(scale, sol);
    Ds3 corr = ds3_scale(dir, sf);
    xi = ds3_sub(xi, ds3_scale(corr, inv_mi));
    xj = ds3_add(xj, ds3_scale(corr, inv_mj));

    // 2. Nonlinear rotational corrections.
    Ds tol = Ds{lu.tol_hi, lu.tol_lo};
    Ds fatal = Ds{lu.fatal_hi, lu.fatal_lo};
    Ds final_lim = ds_lt(fatal, tol) ? fatal : tol;
    Ds dom_tol = Ds{1.0e-12f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    Ds zero = Ds{0.0f, 0.0f};
    Ds t2 = ds_sqr(target);
    Ds two_t2 = ds_mul(two, t2);
    Ds neg_lim = ds_neg(ds_mul(dom_tol, t2));
    Ds tol_t = ds_mul(tol, target);
    bool within = false;
    bool finite = true;
    for (uint iter = 1u; iter <= lu.max_rotations; iter++) {
        Ds3 br = ds3_sub(xi, xj);
        Ds l2 = ds3_dot(br, br);
        Ds rad = ds_sub(two_t2, l2);
        if (!ds_isfinite(l2) || !ds_isfinite(rad) || ds_lt(rad, neg_lim)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        Ds pr = ds_sqrt(ds_max_zero(rad));
        Ds rsol = ds_mul(scale, ds_sub(target, pr));
        if (!ds_isfinite(rsol)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        Ds rsf = ds_mul(scale, rsol);
        Ds3 rcorr = ds3_scale(dir, rsf);
        xi = ds3_sub(xi, ds3_scale(rcorr, inv_mi));
        xj = ds3_add(xj, ds3_scale(rcorr, inv_mj));
        if (iter >= lu.rotations) {
            Ds3 bc = ds3_sub(xi, xj);
            Ds cl2 = ds3_dot(bc, bc);
            if (!ds_isfinite(cl2) || ds_lt(cl2, zero)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            Ds diff = ds_abs(ds_sub(ds_sqrt(cl2), target));
            if (!ds_isfinite(diff)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            within = !ds_gt(diff, tol_t);
            if (within) {
                break;
            }
        }
    }
    if (lu.max_rotations == 0u || ds_lt(fatal, tol)) {
        Ds3 bc = ds3_sub(xi, xj);
        Ds cl2 = ds3_dot(bc, bc);
        if (!ds_isfinite(cl2) || ds_lt(cl2, zero)) {
            finite = false;
        } else {
            Ds diff = ds_abs(ds_sub(ds_sqrt(cl2), target));
            if (!ds_isfinite(diff)) {
                finite = false;
            } else {
                within = !ds_gt(diff, ds_mul(final_lim, target));
            }
        }
    }
    if (!finite || !within || !ds3_isfinite(xi) || !ds3_isfinite(xj)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    atoms[gi].hi = packed_float3(xi.x.hi, xi.y.hi, xi.z.hi);
    atoms[gi].lo = packed_float3(xi.x.lo, xi.y.lo, xi.z.lo);
    atoms[gj].hi = packed_float3(xj.x.hi, xj.y.hi, xj.z.hi);
    atoms[gj].lo = packed_float3(xj.x.lo, xj.y.lo, xj.z.lo);
}

kernel void lincs_single_components(device Atom *atoms [[buffer(0)]],
                                    const device float4 *x_old_hi [[buffer(1)]],
                                    const device float4 *x_old_lo [[buffer(2)]],
                                    const device GpuLincsComp *comps [[buffer(3)]],
                                    const device GpuLincsAtom *comp_atoms [[buffer(4)]],
                                    const device GpuLincsConstr *constrs [[buffer(5)]],
                                    const device GpuLincsCoup *coups [[buffer(6)]],
                                    device atomic_uint *batch_error_flag [[buffer(7)]],
                                    constant LincsUniforms &lu [[buffer(8)]],
                                    uint cid [[thread_position_in_grid]]) {
    (void)coups;
    if (cid >= lu.n_single) {
        return;
    }
    GpuLincsComp comp = comps[cid];
    lincs_solve_single(atoms, x_old_hi, x_old_lo, comp_atoms, constrs,
                       batch_error_flag, lu, comp.atom_offset, comp.constr_offset);
}

// Register-only bit-identical Ds LINCS solver for canonical 2-bond star components
// (`n_atoms == 3, n_constr == 2, n_couplings == 2`, bonds `(0,1)` and `(0,2)`, e.g. CH2/NH2).
kernel void lincs_star2_components(device Atom *atoms [[buffer(0)]],
                                   const device float4 *x_old_hi [[buffer(1)]],
                                   const device float4 *x_old_lo [[buffer(2)]],
                                   const device GpuLincsComp *comps [[buffer(3)]],
                                   const device GpuLincsAtom *comp_atoms [[buffer(4)]],
                                   const device GpuLincsConstr *constrs [[buffer(5)]],
                                   const device GpuLincsCoup *coups [[buffer(6)]],
                                   device atomic_uint *batch_error_flag [[buffer(7)]],
                                   constant LincsUniforms &lu [[buffer(8)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid >= lu.n_star2) {
        return;
    }
    GpuLincsComp comp = comps[lu.n_single + tid];
    uint a_off = comp.atom_offset;
    uint c_off = comp.constr_offset;
    GpuLincsAtom la0 = comp_atoms[a_off + 0u];
    GpuLincsAtom la1 = comp_atoms[a_off + 1u];
    GpuLincsAtom la2 = comp_atoms[a_off + 2u];
    uint g0 = la0.global_atom, g1 = la1.global_atom, g2 = la2.global_atom;
    Ds im0 = Ds{la0.inv_m_hi, la0.inv_m_lo};
    Ds im1 = Ds{la1.inv_m_hi, la1.inv_m_lo};
    Ds im2 = Ds{la2.inv_m_hi, la2.inv_m_lo};
    Ds3 x0 = load_atom_ds3(atoms, g0);
    Ds3 x1 = load_atom_ds3(atoms, g1);
    Ds3 x2 = load_atom_ds3(atoms, g2);
    Ds3 o0 = load_f4_ds3(x_old_hi, x_old_lo, g0);
    Ds3 o1 = load_f4_ds3(x_old_hi, x_old_lo, g1);
    Ds3 o2 = load_f4_ds3(x_old_hi, x_old_lo, g2);
    Ds min_pos = Ds{1.0e-30f, 0.0f};
    Ds3 b0 = ds3_sub(o0, o1);
    Ds3 b1 = ds3_sub(o0, o2);
    Ds l2_0 = ds3_dot(b0, b0);
    Ds l2_1 = ds3_dot(b1, b1);
    if (!ds_isfinite(l2_0) || ds_le(l2_0, min_pos) || !ds_isfinite(l2_1) || ds_le(l2_1, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 d0 = ds3_scale(b0, ds_rsqrt(l2_0));
    Ds3 d1 = ds3_scale(b1, ds_rsqrt(l2_1));
    GpuLincsConstr c0 = constrs[c_off + 0u];
    GpuLincsConstr c1 = constrs[c_off + 1u];
    Ds sc0 = Ds{c0.scale_hi, c0.scale_lo}, sc1 = Ds{c1.scale_hi, c1.scale_lo};
    Ds t0 = Ds{c0.target_hi, c0.target_lo}, t1 = Ds{c1.target_hi, c1.target_lo};
    GpuLincsCoup cp01 = coups[c0.coup_start];
    GpuLincsCoup cp10 = coups[c1.coup_start];
    Ds d01 = ds3_dot(d0, d1);
    Ds a01 = ds_mul(Ds{cp01.pre_hi, cp01.pre_lo}, d01);
    Ds a10 = ds_mul(Ds{cp10.pre_hi, cp10.pre_lo}, d01);
    if (!ds_isfinite(a01) || !ds_isfinite(a10)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    // 1. Linear step.
    Ds ra0 = ds_mul(sc0, ds_sub(ds3_dot(d0, ds3_sub(x0, x1)), t0));
    Ds ra1 = ds_mul(sc1, ds_sub(ds3_dot(d1, ds3_sub(x0, x2)), t1));
    if (!ds_isfinite(ra0) || !ds_isfinite(ra1)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds s0 = ra0, s1 = ra1;
    Ds rb0 = Ds{0.0f, 0.0f}, rb1 = Ds{0.0f, 0.0f};
    for (uint order = 1u; order <= lu.expansion_order; order++) {
        if ((order & 1u) == 1u) {
            rb0 = ds_mul(a01, ra1);
            rb1 = ds_mul(a10, ra0);
            s0 = ds_add(s0, rb0);
            s1 = ds_add(s1, rb1);
        } else {
            ra0 = ds_mul(a01, rb1);
            ra1 = ds_mul(a10, rb0);
            s0 = ds_add(s0, ra0);
            s1 = ds_add(s1, ra1);
        }
    }
    if (!ds_isfinite(s0) || !ds_isfinite(s1)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 corr0 = ds3_scale(d0, ds_mul(sc0, s0));
    x0 = ds3_sub(x0, ds3_scale(corr0, im0));
    x1 = ds3_add(x1, ds3_scale(corr0, im1));
    Ds3 corr1 = ds3_scale(d1, ds_mul(sc1, s1));
    x0 = ds3_sub(x0, ds3_scale(corr1, im0));
    x2 = ds3_add(x2, ds3_scale(corr1, im2));

    // 2. Rotational corrections.
    Ds tol = Ds{lu.tol_hi, lu.tol_lo};
    Ds fatal = Ds{lu.fatal_hi, lu.fatal_lo};
    Ds final_lim = ds_lt(fatal, tol) ? fatal : tol;
    Ds dom_tol = Ds{1.0e-12f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    Ds zero = Ds{0.0f, 0.0f};
    Ds t0_2 = ds_sqr(t0), t1_2 = ds_sqr(t1);
    Ds two_t0 = ds_mul(two, t0_2), two_t1 = ds_mul(two, t1_2);
    Ds neg0 = ds_neg(ds_mul(dom_tol, t0_2)), neg1 = ds_neg(ds_mul(dom_tol, t1_2));
    bool within = false;
    bool finite = true;
    for (uint iter = 1u; iter <= lu.max_rotations; iter++) {
        Ds3 br0 = ds3_sub(x0, x1);
        Ds3 br1 = ds3_sub(x0, x2);
        Ds cl0 = ds3_dot(br0, br0);
        Ds cl1 = ds3_dot(br1, br1);
        Ds rad0 = ds_sub(two_t0, cl0);
        Ds rad1 = ds_sub(two_t1, cl1);
        if (!ds_isfinite(cl0) || !ds_isfinite(rad0) || ds_lt(rad0, neg0)
            || !ds_isfinite(cl1) || !ds_isfinite(rad1) || ds_lt(rad1, neg1)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra0 = ds_mul(sc0, ds_sub(t0, ds_sqrt(ds_max_zero(rad0))));
        ra1 = ds_mul(sc1, ds_sub(t1, ds_sqrt(ds_max_zero(rad1))));
        s0 = ra0; s1 = ra1;
        for (uint order = 1u; order <= lu.expansion_order; order++) {
            if ((order & 1u) == 1u) {
                rb0 = ds_mul(a01, ra1);
                rb1 = ds_mul(a10, ra0);
                s0 = ds_add(s0, rb0);
                s1 = ds_add(s1, rb1);
            } else {
                ra0 = ds_mul(a01, rb1);
                ra1 = ds_mul(a10, rb0);
                s0 = ds_add(s0, ra0);
                s1 = ds_add(s1, ra1);
            }
        }
        if (!ds_isfinite(s0) || !ds_isfinite(s1)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        corr0 = ds3_scale(d0, ds_mul(sc0, s0));
        x0 = ds3_sub(x0, ds3_scale(corr0, im0));
        x1 = ds3_add(x1, ds3_scale(corr0, im1));
        corr1 = ds3_scale(d1, ds_mul(sc1, s1));
        x0 = ds3_sub(x0, ds3_scale(corr1, im0));
        x2 = ds3_add(x2, ds3_scale(corr1, im2));
        if (iter >= lu.rotations) {
            Ds3 bc0 = ds3_sub(x0, x1);
            Ds3 bc1 = ds3_sub(x0, x2);
            Ds l0 = ds3_dot(bc0, bc0);
            Ds l1 = ds3_dot(bc1, bc1);
            if (!ds_isfinite(l0) || ds_lt(l0, zero) || !ds_isfinite(l1) || ds_lt(l1, zero)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            Ds df0 = ds_abs(ds_sub(ds_sqrt(l0), t0));
            Ds df1 = ds_abs(ds_sub(ds_sqrt(l1), t1));
            if (!ds_isfinite(df0) || !ds_isfinite(df1)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            within = !ds_gt(df0, ds_mul(tol, t0)) && !ds_gt(df1, ds_mul(tol, t1));
            if (within) {
                break;
            }
        }
    }
    if (lu.max_rotations == 0u || ds_lt(fatal, tol)) {
        Ds3 bc0 = ds3_sub(x0, x1);
        Ds3 bc1 = ds3_sub(x0, x2);
        Ds l0 = ds3_dot(bc0, bc0);
        Ds l1 = ds3_dot(bc1, bc1);
        if (!ds_isfinite(l0) || ds_lt(l0, zero) || !ds_isfinite(l1) || ds_lt(l1, zero)) {
            finite = false;
        } else {
            Ds df0 = ds_abs(ds_sub(ds_sqrt(l0), t0));
            Ds df1 = ds_abs(ds_sub(ds_sqrt(l1), t1));
            if (!ds_isfinite(df0) || !ds_isfinite(df1)) {
                finite = false;
            } else {
                within = !ds_gt(df0, ds_mul(final_lim, t0)) && !ds_gt(df1, ds_mul(final_lim, t1));
            }
        }
    }
    if (!finite || !within || !ds3_isfinite(x0) || !ds3_isfinite(x1) || !ds3_isfinite(x2)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    atoms[g0].hi = packed_float3(x0.x.hi, x0.y.hi, x0.z.hi);
    atoms[g0].lo = packed_float3(x0.x.lo, x0.y.lo, x0.z.lo);
    atoms[g1].hi = packed_float3(x1.x.hi, x1.y.hi, x1.z.hi);
    atoms[g1].lo = packed_float3(x1.x.lo, x1.y.lo, x1.z.lo);
    atoms[g2].hi = packed_float3(x2.x.hi, x2.y.hi, x2.z.hi);
    atoms[g2].lo = packed_float3(x2.x.lo, x2.y.lo, x2.z.lo);
}

// Register-slim bit-identical Ds LINCS solver for canonical 3-bond star components
// (`n_atoms == 4, n_constr == 3, n_couplings == 6`, bonds `(0,1),(0,2),(0,3)`, e.g. CH3/NH3+):
// reloads static `comp_atoms`/`constrs` from L1 instead of holding 24 extra live registers.
kernel void lincs_star3_components(device Atom *atoms [[buffer(0)]],
                                   const device float4 *x_old_hi [[buffer(1)]],
                                   const device float4 *x_old_lo [[buffer(2)]],
                                   const device GpuLincsComp *comps [[buffer(3)]],
                                   const device GpuLincsAtom *comp_atoms [[buffer(4)]],
                                   const device GpuLincsConstr *constrs [[buffer(5)]],
                                   const device GpuLincsCoup *coups [[buffer(6)]],
                                   device atomic_uint *batch_error_flag [[buffer(7)]],
                                   constant LincsUniforms &lu [[buffer(8)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid >= lu.n_star3) {
        return;
    }
    GpuLincsComp comp = comps[lu.n_single + lu.n_star2 + tid];
    uint a_off = comp.atom_offset;
    uint c_off = comp.constr_offset;
    Ds3 x0 = load_atom_ds3(atoms, comp_atoms[a_off + 0u].global_atom);
    Ds3 x1 = load_atom_ds3(atoms, comp_atoms[a_off + 1u].global_atom);
    Ds3 x2 = load_atom_ds3(atoms, comp_atoms[a_off + 2u].global_atom);
    Ds3 x3 = load_atom_ds3(atoms, comp_atoms[a_off + 3u].global_atom);
    Ds3 o0 = load_f4_ds3(x_old_hi, x_old_lo, comp_atoms[a_off + 0u].global_atom);
    Ds min_pos = Ds{1.0e-30f, 0.0f};
    Ds3 b_tmp = ds3_sub(o0, load_f4_ds3(x_old_hi, x_old_lo, comp_atoms[a_off + 1u].global_atom));
    Ds l2_tmp = ds3_dot(b_tmp, b_tmp);
    if (!ds_isfinite(l2_tmp) || ds_le(l2_tmp, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 d0 = ds3_scale(b_tmp, ds_rsqrt(l2_tmp));
    b_tmp = ds3_sub(o0, load_f4_ds3(x_old_hi, x_old_lo, comp_atoms[a_off + 2u].global_atom));
    l2_tmp = ds3_dot(b_tmp, b_tmp);
    if (!ds_isfinite(l2_tmp) || ds_le(l2_tmp, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 d1 = ds3_scale(b_tmp, ds_rsqrt(l2_tmp));
    b_tmp = ds3_sub(o0, load_f4_ds3(x_old_hi, x_old_lo, comp_atoms[a_off + 3u].global_atom));
    l2_tmp = ds3_dot(b_tmp, b_tmp);
    if (!ds_isfinite(l2_tmp) || ds_le(l2_tmp, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 d2 = ds3_scale(b_tmp, ds_rsqrt(l2_tmp));
    GpuLincsCoup p01 = coups[constrs[c_off + 0u].coup_start];
    GpuLincsCoup p02 = coups[constrs[c_off + 0u].coup_start + 1u];
    GpuLincsCoup p12 = coups[constrs[c_off + 1u].coup_start + 1u];
    Ds a01 = ds_mul(Ds{p01.pre_hi, p01.pre_lo}, ds3_dot(d0, d1));
    Ds a02 = ds_mul(Ds{p02.pre_hi, p02.pre_lo}, ds3_dot(d0, d2));
    Ds a12 = ds_mul(Ds{p12.pre_hi, p12.pre_lo}, ds3_dot(d1, d2));
    if (!ds_isfinite(a01) || !ds_isfinite(a02) || !ds_isfinite(a12)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }

    // 1. Linear step.
    GpuLincsConstr c0 = constrs[c_off + 0u];
    GpuLincsConstr c1 = constrs[c_off + 1u];
    GpuLincsConstr c2 = constrs[c_off + 2u];
    Ds ra0 = ds_mul(Ds{c0.scale_hi, c0.scale_lo}, ds_sub(ds3_dot(d0, ds3_sub(x0, x1)), Ds{c0.target_hi, c0.target_lo}));
    Ds ra1 = ds_mul(Ds{c1.scale_hi, c1.scale_lo}, ds_sub(ds3_dot(d1, ds3_sub(x0, x2)), Ds{c1.target_hi, c1.target_lo}));
    Ds ra2 = ds_mul(Ds{c2.scale_hi, c2.scale_lo}, ds_sub(ds3_dot(d2, ds3_sub(x0, x3)), Ds{c2.target_hi, c2.target_lo}));
    if (!ds_isfinite(ra0) || !ds_isfinite(ra1) || !ds_isfinite(ra2)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds s0 = ra0, s1 = ra1, s2 = ra2;
    Ds rb0 = Ds{0.0f, 0.0f}, rb1 = Ds{0.0f, 0.0f}, rb2 = Ds{0.0f, 0.0f};
    for (uint order = 1u; order <= lu.expansion_order; order++) {
        if ((order & 1u) == 1u) {
            rb0 = ds_add(ds_mul(a01, ra1), ds_mul(a02, ra2));
            rb1 = ds_add(ds_mul(a01, ra0), ds_mul(a12, ra2));
            rb2 = ds_add(ds_mul(a02, ra0), ds_mul(a12, ra1));
            s0 = ds_add(s0, rb0);
            s1 = ds_add(s1, rb1);
            s2 = ds_add(s2, rb2);
        } else {
            ra0 = ds_add(ds_mul(a01, rb1), ds_mul(a02, rb2));
            ra1 = ds_add(ds_mul(a01, rb0), ds_mul(a12, rb2));
            ra2 = ds_add(ds_mul(a02, rb0), ds_mul(a12, rb1));
            s0 = ds_add(s0, ra0);
            s1 = ds_add(s1, ra1);
            s2 = ds_add(s2, ra2);
        }
    }
    if (!ds_isfinite(s0) || !ds_isfinite(s1) || !ds_isfinite(s2)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds im0 = Ds{comp_atoms[a_off + 0u].inv_m_hi, comp_atoms[a_off + 0u].inv_m_lo};
    Ds3 corr = ds3_scale(d0, ds_mul(Ds{c0.scale_hi, c0.scale_lo}, s0));
    x0 = ds3_sub(x0, ds3_scale(corr, im0));
    x1 = ds3_add(x1, ds3_scale(corr, Ds{comp_atoms[a_off + 1u].inv_m_hi, comp_atoms[a_off + 1u].inv_m_lo}));
    corr = ds3_scale(d1, ds_mul(Ds{c1.scale_hi, c1.scale_lo}, s1));
    x0 = ds3_sub(x0, ds3_scale(corr, im0));
    x2 = ds3_add(x2, ds3_scale(corr, Ds{comp_atoms[a_off + 2u].inv_m_hi, comp_atoms[a_off + 2u].inv_m_lo}));
    corr = ds3_scale(d2, ds_mul(Ds{c2.scale_hi, c2.scale_lo}, s2));
    x0 = ds3_sub(x0, ds3_scale(corr, im0));
    x3 = ds3_add(x3, ds3_scale(corr, Ds{comp_atoms[a_off + 3u].inv_m_hi, comp_atoms[a_off + 3u].inv_m_lo}));

    // 2. Rotational corrections.
    Ds tol = Ds{lu.tol_hi, lu.tol_lo};
    Ds fatal = Ds{lu.fatal_hi, lu.fatal_lo};
    Ds final_lim = ds_lt(fatal, tol) ? fatal : tol;
    Ds dom_tol = Ds{1.0e-12f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    Ds zero = Ds{0.0f, 0.0f};
    bool within = false;
    bool finite = true;
    for (uint iter = 1u; iter <= lu.max_rotations; iter++) {
        Ds3 br = ds3_sub(x0, x1);
        Ds cl = ds3_dot(br, br);
        Ds tk = Ds{constrs[c_off + 0u].target_hi, constrs[c_off + 0u].target_lo};
        Ds tk2 = ds_sqr(tk);
        Ds rad = ds_sub(ds_mul(two, tk2), cl);
        if (!ds_isfinite(cl) || !ds_isfinite(rad) || ds_lt(rad, ds_neg(ds_mul(dom_tol, tk2)))) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra0 = ds_mul(Ds{constrs[c_off + 0u].scale_hi, constrs[c_off + 0u].scale_lo}, ds_sub(tk, ds_sqrt(ds_max_zero(rad))));

        br = ds3_sub(x0, x2);
        cl = ds3_dot(br, br);
        tk = Ds{constrs[c_off + 1u].target_hi, constrs[c_off + 1u].target_lo};
        tk2 = ds_sqr(tk);
        rad = ds_sub(ds_mul(two, tk2), cl);
        if (!ds_isfinite(cl) || !ds_isfinite(rad) || ds_lt(rad, ds_neg(ds_mul(dom_tol, tk2)))) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra1 = ds_mul(Ds{constrs[c_off + 1u].scale_hi, constrs[c_off + 1u].scale_lo}, ds_sub(tk, ds_sqrt(ds_max_zero(rad))));

        br = ds3_sub(x0, x3);
        cl = ds3_dot(br, br);
        tk = Ds{constrs[c_off + 2u].target_hi, constrs[c_off + 2u].target_lo};
        tk2 = ds_sqr(tk);
        rad = ds_sub(ds_mul(two, tk2), cl);
        if (!ds_isfinite(cl) || !ds_isfinite(rad) || ds_lt(rad, ds_neg(ds_mul(dom_tol, tk2)))) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra2 = ds_mul(Ds{constrs[c_off + 2u].scale_hi, constrs[c_off + 2u].scale_lo}, ds_sub(tk, ds_sqrt(ds_max_zero(rad))));

        s0 = ra0; s1 = ra1; s2 = ra2;
        for (uint order = 1u; order <= lu.expansion_order; order++) {
            if ((order & 1u) == 1u) {
                rb0 = ds_add(ds_mul(a01, ra1), ds_mul(a02, ra2));
                rb1 = ds_add(ds_mul(a01, ra0), ds_mul(a12, ra2));
                rb2 = ds_add(ds_mul(a02, ra0), ds_mul(a12, ra1));
                s0 = ds_add(s0, rb0);
                s1 = ds_add(s1, rb1);
                s2 = ds_add(s2, rb2);
            } else {
                ra0 = ds_add(ds_mul(a01, rb1), ds_mul(a02, rb2));
                ra1 = ds_add(ds_mul(a01, rb0), ds_mul(a12, rb2));
                ra2 = ds_add(ds_mul(a02, rb0), ds_mul(a12, rb1));
                s0 = ds_add(s0, ra0);
                s1 = ds_add(s1, ra1);
                s2 = ds_add(s2, ra2);
            }
        }
        if (!ds_isfinite(s0) || !ds_isfinite(s1) || !ds_isfinite(s2)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        Ds im0_r = Ds{comp_atoms[a_off + 0u].inv_m_hi, comp_atoms[a_off + 0u].inv_m_lo};
        corr = ds3_scale(d0, ds_mul(Ds{constrs[c_off + 0u].scale_hi, constrs[c_off + 0u].scale_lo}, s0));
        x0 = ds3_sub(x0, ds3_scale(corr, im0_r));
        x1 = ds3_add(x1, ds3_scale(corr, Ds{comp_atoms[a_off + 1u].inv_m_hi, comp_atoms[a_off + 1u].inv_m_lo}));
        corr = ds3_scale(d1, ds_mul(Ds{constrs[c_off + 1u].scale_hi, constrs[c_off + 1u].scale_lo}, s1));
        x0 = ds3_sub(x0, ds3_scale(corr, im0_r));
        x2 = ds3_add(x2, ds3_scale(corr, Ds{comp_atoms[a_off + 2u].inv_m_hi, comp_atoms[a_off + 2u].inv_m_lo}));
        corr = ds3_scale(d2, ds_mul(Ds{constrs[c_off + 2u].scale_hi, constrs[c_off + 2u].scale_lo}, s2));
        x0 = ds3_sub(x0, ds3_scale(corr, im0_r));
        x3 = ds3_add(x3, ds3_scale(corr, Ds{comp_atoms[a_off + 3u].inv_m_hi, comp_atoms[a_off + 3u].inv_m_lo}));
        if (iter >= lu.rotations) {
            Ds t0c = Ds{constrs[c_off + 0u].target_hi, constrs[c_off + 0u].target_lo};
            Ds t1c = Ds{constrs[c_off + 1u].target_hi, constrs[c_off + 1u].target_lo};
            Ds t2c = Ds{constrs[c_off + 2u].target_hi, constrs[c_off + 2u].target_lo};
            Ds3 bc0 = ds3_sub(x0, x1);
            Ds3 bc1 = ds3_sub(x0, x2);
            Ds3 bc2 = ds3_sub(x0, x3);
            Ds l0 = ds3_dot(bc0, bc0);
            Ds l1 = ds3_dot(bc1, bc1);
            Ds l2 = ds3_dot(bc2, bc2);
            if (!ds_isfinite(l0) || ds_lt(l0, zero)
                || !ds_isfinite(l1) || ds_lt(l1, zero)
                || !ds_isfinite(l2) || ds_lt(l2, zero)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            Ds df0 = ds_abs(ds_sub(ds_sqrt(l0), t0c));
            Ds df1 = ds_abs(ds_sub(ds_sqrt(l1), t1c));
            Ds df2 = ds_abs(ds_sub(ds_sqrt(l2), t2c));
            if (!ds_isfinite(df0) || !ds_isfinite(df1) || !ds_isfinite(df2)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            within = !ds_gt(df0, ds_mul(tol, t0c))
                  && !ds_gt(df1, ds_mul(tol, t1c))
                  && !ds_gt(df2, ds_mul(tol, t2c));
            if (within) {
                break;
            }
        }
    }
    if (lu.max_rotations == 0u || ds_lt(fatal, tol)) {
        Ds t0c = Ds{constrs[c_off + 0u].target_hi, constrs[c_off + 0u].target_lo};
        Ds t1c = Ds{constrs[c_off + 1u].target_hi, constrs[c_off + 1u].target_lo};
        Ds t2c = Ds{constrs[c_off + 2u].target_hi, constrs[c_off + 2u].target_lo};
        Ds3 bc0 = ds3_sub(x0, x1);
        Ds3 bc1 = ds3_sub(x0, x2);
        Ds3 bc2 = ds3_sub(x0, x3);
        Ds l0 = ds3_dot(bc0, bc0);
        Ds l1 = ds3_dot(bc1, bc1);
        Ds l2 = ds3_dot(bc2, bc2);
        if (!ds_isfinite(l0) || ds_lt(l0, zero)
            || !ds_isfinite(l1) || ds_lt(l1, zero)
            || !ds_isfinite(l2) || ds_lt(l2, zero)) {
            finite = false;
        } else {
            Ds df0 = ds_abs(ds_sub(ds_sqrt(l0), t0c));
            Ds df1 = ds_abs(ds_sub(ds_sqrt(l1), t1c));
            Ds df2 = ds_abs(ds_sub(ds_sqrt(l2), t2c));
            if (!ds_isfinite(df0) || !ds_isfinite(df1) || !ds_isfinite(df2)) {
                finite = false;
            } else {
                within = !ds_gt(df0, ds_mul(final_lim, t0c))
                      && !ds_gt(df1, ds_mul(final_lim, t1c))
                      && !ds_gt(df2, ds_mul(final_lim, t2c));
            }
        }
    }
    if (!finite || !within
        || !ds3_isfinite(x0) || !ds3_isfinite(x1) || !ds3_isfinite(x2) || !ds3_isfinite(x3)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    uint g0 = comp_atoms[a_off + 0u].global_atom;
    uint g1 = comp_atoms[a_off + 1u].global_atom;
    uint g2 = comp_atoms[a_off + 2u].global_atom;
    uint g3 = comp_atoms[a_off + 3u].global_atom;
    atoms[g0].hi = packed_float3(x0.x.hi, x0.y.hi, x0.z.hi);
    atoms[g0].lo = packed_float3(x0.x.lo, x0.y.lo, x0.z.lo);
    atoms[g1].hi = packed_float3(x1.x.hi, x1.y.hi, x1.z.hi);
    atoms[g1].lo = packed_float3(x1.x.lo, x1.y.lo, x1.z.lo);
    atoms[g2].hi = packed_float3(x2.x.hi, x2.y.hi, x2.z.hi);
    atoms[g2].lo = packed_float3(x2.x.lo, x2.y.lo, x2.z.lo);
    atoms[g3].hi = packed_float3(x3.x.hi, x3.y.hi, x3.z.hi);
    atoms[g3].lo = packed_float3(x3.x.lo, x3.y.lo, x3.z.lo);
}

kernel void lincs_small_components(device Atom *atoms [[buffer(0)]],
                                   const device float4 *x_old_hi [[buffer(1)]],
                                   const device float4 *x_old_lo [[buffer(2)]],
                                   const device GpuLincsComp *comps [[buffer(3)]],
                                   const device GpuLincsAtom *comp_atoms [[buffer(4)]],
                                   const device GpuLincsConstr *constrs [[buffer(5)]],
                                   const device GpuLincsCoup *coups [[buffer(6)]],
                                   device atomic_uint *batch_error_flag [[buffer(7)]],
                                   constant LincsUniforms &lu [[buffer(8)]],
                                   uint tid [[thread_position_in_grid]]) {
    lincs_solve_component<4u, 3u, 6u>(atoms, x_old_hi, x_old_lo, comps, comp_atoms, constrs,
                                      coups, batch_error_flag, lu,
                                      lu.n_single + lu.n_star2 + lu.n_star3 + tid);
}

kernel void lincs_components(device Atom *atoms [[buffer(0)]],
                             const device float4 *x_old_hi [[buffer(1)]],
                             const device float4 *x_old_lo [[buffer(2)]],
                             const device GpuLincsComp *comps [[buffer(3)]],
                             const device GpuLincsAtom *comp_atoms [[buffer(4)]],
                             const device GpuLincsConstr *constrs [[buffer(5)]],
                             const device GpuLincsCoup *coups [[buffer(6)]],
                             device atomic_uint *batch_error_flag [[buffer(7)]],
                             constant LincsUniforms &lu [[buffer(8)]],
                             uint tid [[thread_position_in_grid]]) {
    lincs_solve_component<17u, 16u, 64u>(atoms, x_old_hi, x_old_lo, comps, comp_atoms, constrs,
                                         coups, batch_error_flag, lu,
                                         lu.n_single + lu.n_star2 + lu.n_star3 + tid);
}

// Phase 5b: SETTLE rigid three-site water constraint solver in double-single precision.
kernel void settle_waters(device Atom *atoms [[buffer(0)]],
                          const device float4 *x_old_hi [[buffer(1)]],
                          const device float4 *x_old_lo [[buffer(2)]],
                          const device uint *oxygens [[buffer(3)]],
                          device atomic_uint *batch_error_flag [[buffer(4)]],
                          constant SettleUniforms &su [[buffer(5)]],
                          uint wid [[thread_position_in_grid]]) {
    if (wid >= su.n_waters) {
        return;
    }
    uint o = oxygens[wid];
    Ds3 old_o = load_f4_ds3(x_old_hi, x_old_lo, o);
    Ds3 old_h1 = load_f4_ds3(x_old_hi, x_old_lo, o + 1u);
    Ds3 old_h2 = load_f4_ds3(x_old_hi, x_old_lo, o + 2u);
    Ds3 new_o = load_atom_ds3(atoms, o);
    Ds3 new_h1 = load_atom_ds3(atoms, o + 1u);
    Ds3 new_h2 = load_atom_ds3(atoms, o + 2u);

    Ds3 d_o = ds3_sub(new_o, old_o);
    Ds3 d_h1 = ds3_sub(new_h1, old_h1);
    Ds3 d_h2 = ds3_sub(new_h2, old_h2);
    Ds3 old_oh1 = ds3_sub(old_h1, old_o);
    Ds3 old_oh2 = ds3_sub(old_h2, old_o);

    Ds mo = Ds{su.mass_o_hi, su.mass_o_lo};
    Ds mh = Ds{su.mass_h_hi, su.mass_h_lo};
    Ds inv = Ds{su.inv_total_mass_hi, su.inv_total_mass_lo};
    Ds3 s1 = ds3_add(old_oh1, d_h1);
    Ds3 s2 = ds3_add(old_oh2, d_h2);
    Ds3 center = ds3_scale(
        ds3_add(ds3_add(ds3_scale(d_o, mo), ds3_scale(s1, mh)), ds3_scale(s2, mh)),
        inv);

    Ds3 a1 = ds3_sub(d_o, center);
    Ds3 b1 = ds3_sub(s1, center);
    Ds3 c1 = ds3_sub(s2, center);

    Ds3 axis_z = ds3_cross(old_oh1, old_oh2);
    Ds3 axis_x = ds3_cross(a1, axis_z);
    Ds3 axis_y = ds3_cross(axis_z, axis_x);
    Ds l2x = ds3_dot(axis_x, axis_x);
    Ds l2y = ds3_dot(axis_y, axis_y);
    Ds l2z = ds3_dot(axis_z, axis_z);
    Ds min_pos = Ds{1.0e-30f, 0.0f};
    if (!ds_isfinite(l2x) || !ds_isfinite(l2y) || !ds_isfinite(l2z)
        || ds_le(l2x, min_pos) || ds_le(l2y, min_pos) || ds_le(l2z, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    axis_x = ds3_scale(axis_x, ds_rsqrt(l2x));
    axis_y = ds3_scale(axis_y, ds_rsqrt(l2y));
    axis_z = ds3_scale(axis_z, ds_rsqrt(l2z));

    Ds xb0 = ds3_dot(axis_x, old_oh1);
    Ds yb0 = ds3_dot(axis_y, old_oh1);
    Ds xc0 = ds3_dot(axis_x, old_oh2);
    Ds yc0 = ds3_dot(axis_y, old_oh2);
    Ds za1 = ds3_dot(axis_z, a1);
    Ds xb1 = ds3_dot(axis_x, b1);
    Ds yb1 = ds3_dot(axis_y, b1);
    Ds zb1 = ds3_dot(axis_z, b1);
    Ds xc1 = ds3_dot(axis_x, c1);
    Ds yc1 = ds3_dot(axis_y, c1);
    Ds zc1 = ds3_dot(axis_z, c1);

    Ds ra = Ds{su.ra_hi, su.ra_lo};
    Ds rb = Ds{su.rb_hi, su.rb_lo};
    Ds rc = Ds{su.rc_hi, su.rc_lo};
    Ds dhh = Ds{su.d_hh_hi, su.d_hh_lo};
    Ds one = Ds{1.0f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    Ds four = Ds{4.0f, 0.0f};
    Ds half_v = Ds{0.5f, 0.0f};
    Ds tol = Ds{1.0e-12f, 0.0f};
    Ds unit_lim = ds_add(one, tol);

    Ds sin_phi = ds_div(za1, ra);
    if (!ds_isfinite(sin_phi) || ds_gt(ds_abs(sin_phi), unit_lim)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    sin_phi = ds_clamp_unit(sin_phi);
    Ds cos_phi = ds_sqrt(ds_max_zero(ds_sub(one, ds_sqr(sin_phi))));
    if (!ds_isfinite(cos_phi) || ds_le(cos_phi, tol)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    Ds sin_psi = ds_div(ds_sub(zb1, zc1), ds_mul(ds_mul(two, rc), cos_phi));
    if (!ds_isfinite(sin_psi) || ds_gt(ds_abs(sin_psi), unit_lim)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    sin_psi = ds_clamp_unit(sin_psi);
    Ds cos_psi = ds_sqrt(ds_max_zero(ds_sub(one, ds_sqr(sin_psi))));

    Ds ya2 = ds_mul(ra, cos_phi);
    Ds xb2 = ds_neg(ds_mul(rc, cos_psi));
    Ds neg_rb_cphi = ds_neg(ds_mul(rb, cos_phi));
    Ds rc_sp_sf = ds_mul(ds_mul(rc, sin_psi), sin_phi);
    Ds yb2 = ds_sub(neg_rb_cphi, rc_sp_sf);
    Ds yc2 = ds_add(neg_rb_cphi, rc_sp_sf);

    Ds xb2_4 = ds_mul(four, ds_sqr(xb2));
    Ds hh2 = ds_add(ds_add(xb2_4, ds_sqr(ds_sub(yb2, yc2))), ds_sqr(ds_sub(zb1, zc1)));
    Ds dhh2 = ds_sqr(dhh);
    Ds rad1 = ds_add(ds_sub(xb2_4, hh2), dhh2);
    if (!ds_isfinite(rad1) || ds_lt(rad1, ds_neg(ds_mul(tol, dhh2)))) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    Ds delta_x = ds_add(ds_mul(two, xb2), ds_sqrt(ds_max_zero(rad1)));
    xb2 = ds_sub(xb2, ds_mul(half_v, delta_x));

    Ds alpha = ds_add(ds_add(ds_mul(xb2, ds_sub(xb0, xc0)), ds_mul(yb0, yb2)), ds_mul(yc0, yc2));
    Ds beta = ds_add(ds_add(ds_mul(xb2, ds_sub(yc0, yb0)), ds_mul(xb0, yb2)), ds_mul(xc0, yc2));
    Ds gamma = ds_sub(ds_add(ds_sub(ds_mul(xb0, yb1), ds_mul(xb1, yb0)), ds_mul(xc0, yc1)),
                      ds_mul(xc1, yc0));
    Ds ab2 = ds_add(ds_sqr(alpha), ds_sqr(beta));
    if (!ds_isfinite(ab2) || ds_le(ab2, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    Ds rad2 = ds_sub(ab2, ds_sqr(gamma));
    if (!ds_isfinite(rad2) || ds_lt(rad2, ds_neg(ds_mul(tol, ab2)))) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    Ds sin_theta = ds_div(ds_sub(ds_mul(alpha, gamma), ds_mul(beta, ds_sqrt(ds_max_zero(rad2)))),
                          ab2);
    if (!ds_isfinite(sin_theta) || ds_gt(ds_abs(sin_theta), unit_lim)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    sin_theta = ds_clamp_unit(sin_theta);
    Ds cos_theta = ds_sqrt(ds_max_zero(ds_sub(one, ds_sqr(sin_theta))));

    Ds3 base_pos = ds3_add(old_o, center);
    Ds3 local_pos[3];
    local_pos[0] = Ds3{ds_neg(ds_mul(ya2, sin_theta)), ds_mul(ya2, cos_theta), za1};
    local_pos[1] = Ds3{
        ds_sub(ds_mul(xb2, cos_theta), ds_mul(yb2, sin_theta)),
        ds_add(ds_mul(xb2, sin_theta), ds_mul(yb2, cos_theta)),
        zb1
    };
    local_pos[2] = Ds3{
        ds_sub(ds_neg(ds_mul(xb2, cos_theta)), ds_mul(yc2, sin_theta)),
        ds_add(ds_neg(ds_mul(xb2, sin_theta)), ds_mul(yc2, cos_theta)),
        zc1
    };

    Ds3 world_pos[3];
    for (uint a = 0u; a < 3u; a++) {
        Ds3 r = ds3_add(
            ds3_add(ds3_scale(axis_x, local_pos[a].x), ds3_scale(axis_y, local_pos[a].y)),
            ds3_scale(axis_z, local_pos[a].z));
        world_pos[a] = ds3_add(base_pos, r);
        if (!ds3_isfinite(world_pos[a])) {
            atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
            return;
        }
    }
    for (uint a = 0u; a < 3u; a++) {
        uint ga = o + a;
        atoms[ga].hi = packed_float3(world_pos[a].x.hi, world_pos[a].y.hi, world_pos[a].z.hi);
        atoms[ga].lo = packed_float3(world_pos[a].x.lo, world_pos[a].y.lo, world_pos[a].z.lo);
    }
}

// Phase 6: mirrors water coordinates to `atoms[natom + i]`, writes optional
// post-integration trajectory snapshot, updates `v = (x - x_old) / dt` when
// constraints exist, checks hot atoms (`k > ekinmax`), and reduces 4 kinetic
// energy channels per threadgroup in double-single precision.
kernel void vel_and_ekin(device Atom *atoms [[buffer(0)]],
                         const device float4 *x_old_hi [[buffer(1)]],
                         const device float4 *x_old_lo [[buffer(2)]],
                         device float4 *v_hi [[buffer(3)]],
                         device float4 *v_lo [[buffer(4)]],
                         const device AtomMeta *atom_meta [[buffer(5)]],
                         device float4 *snap_x_hi [[buffer(6)]],
                         device float4 *snap_x_lo [[buffer(7)]],
                         device float *ke_tg [[buffer(8)]],
                         device atomic_uint *batch_error_flag [[buffer(9)]],
                         constant IntegratorUniforms &iu [[buffer(10)]],
                         constant StepIntUniform &su [[buffer(11)]],
                         device float4 *atoms_f4 [[buffer(12)]],
                         uint tg_id [[threadgroup_position_in_grid]],
                         uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_kh[256u * 4u];
    threadgroup float sh_kl[256u * 4u];

    uint i = tg_id * 256u + ltid;
    Ds k_ch[4];
    for (uint c = 0u; c < 4u; c++) {
        k_ch[c] = Ds{0.0f, 0.0f};
    }
    if (i < iu.natom) {
        Atom a = atoms[i];
        float3 xh = float3(a.hi);
        atoms_f4[i] = float4(xh, a.q);
        if (i >= iu.nat_solute) {
            atoms[iu.natom + i].hi = a.hi;
            atoms[iu.natom + i].lo = a.lo;
            atoms_f4[iu.natom + i] = float4(xh, atoms[iu.natom + i].q);
        }
        float3 xl = float3(a.lo);
        if (su.trj_slot >= 0) {
            uint base = uint(su.trj_slot) * iu.natom + i;
            snap_x_hi[base] = float4(xh, 0.0f);
            snap_x_lo[base] = float4(xl, 0.0f);
        }
        Ds3 x_new = Ds3{Ds{xh.x, xl.x}, Ds{xh.y, xl.y}, Ds{xh.z, xl.z}};
        Ds3 v_new;
        if (iu.has_constraints != 0u) {
            Ds3 x_old = load_f4_ds3(x_old_hi, x_old_lo, i);
            Ds inv_dt = Ds{iu.inv_dt_hi, iu.inv_dt_lo};
            v_new = ds3_scale(ds3_sub(x_new, x_old), inv_dt);
            v_hi[i] = float4(v_new.x.hi, v_new.y.hi, v_new.z.hi, 0.0f);
            v_lo[i] = float4(v_new.x.lo, v_new.y.lo, v_new.z.lo, 0.0f);
        } else {
            v_new = load_f4_ds3(v_hi, v_lo, i);
        }
        AtomMeta m = atom_meta[i];
        Ds mass = Ds{m.mass_hi, m.mass_lo};
        Ds v2 = ds3_dot(v_new, v_new);
        Ds k = ds_mul(ds_mul(Ds{0.5f, 0.0f}, mass), v2);
        Ds ekinmax = Ds{iu.ekinmax_hi, iu.ekinmax_lo};
        if (!ds3_isfinite(x_new) || !ds3_isfinite(v_new) || !ds_isfinite(k) || ds_gt(k, ekinmax)) {
            atomic_fetch_or_explicit(batch_error_flag, 8u, memory_order_relaxed);
        } else {
            uint is_solvent = m.group_flags & 1u;
            uint is_excl = (m.group_flags >> 1u) & 1u;
            uint ch = (is_excl << 1u) | is_solvent;
            k_ch[ch] = k;
        }
    }
    for (uint c = 0u; c < 4u; c++) {
        sh_kh[4u * ltid + c] = k_ch[c].hi;
        sh_kl[4u * ltid + c] = k_ch[c].lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (ltid < stride) {
            uint a = 4u * ltid;
            uint b = 4u * (ltid + stride);
            for (uint c = 0u; c < 4u; c++) {
                Ds s = ds_add(Ds{sh_kh[a + c], sh_kl[a + c]}, Ds{sh_kh[b + c], sh_kl[b + c]});
                sh_kh[a + c] = s.hi;
                sh_kl[a + c] = s.lo;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ltid < 4u) {
        device float *dst = ke_tg + 8u * tg_id;
        dst[2u * ltid] = sh_kh[ltid];
        dst[2u * ltid + 1u] = sh_kl[ltid];
    }
}

static inline Ds ds_sqrt_checked(Ds arg, thread bool &ok) {
    arg = two_sum(arg.hi, arg.lo);
    if (!ds_isfinite(arg) || arg.hi < 0.0f) {
        ok = false;
        return Ds{0.0f, 0.0f};
    }
    return ds_sqrt(arg);
}

// Phase 7: deterministic 32-lane SIMD kinetic-energy reduction, Berendsen thermostat
// update, `r_eff` update for step `s + 1`, and per-step `step_temps[step_idx]` write.
static inline Ds simd_sum_ds(Ds v) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float o_hi = simd_shuffle_down(v.hi, off);
        float o_lo = simd_shuffle_down(v.lo, off);
        v = ds_add(v, Ds{o_hi, o_lo});
    }
    return v;
}

kernel void temp_update(const device float *ke_tg [[buffer(0)]],
                        const device float2 *grms_tg [[buffer(1)]],
                        device GpuThermoState *thermo [[buffer(2)]],
                        device GpuStepTemp *step_temps [[buffer(3)]],
                        device atomic_uint *batch_error_flag [[buffer(4)]],
                        constant IntegratorUniforms &iu [[buffer(5)]],
                        constant StepIntUniform &su [[buffer(6)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    Ds ch0 = Ds{0.0f, 0.0f};
    Ds ch1 = Ds{0.0f, 0.0f};
    Ds ch2 = Ds{0.0f, 0.0f};
    Ds ch3 = Ds{0.0f, 0.0f};
    Ds grms_sq = Ds{0.0f, 0.0f};
    for (uint tg = tid; tg < iu.n_tg; tg += 32u) {
        const device float *p = ke_tg + 8u * tg;
        ch0 = ds_add(ch0, Ds{p[0], p[1]});
        ch1 = ds_add(ch1, Ds{p[2], p[3]});
        ch2 = ds_add(ch2, Ds{p[4], p[5]});
        ch3 = ds_add(ch3, Ds{p[6], p[7]});
        if (su.want_grms != 0u) {
            float2 g = grms_tg[tg];
            grms_sq = ds_add(grms_sq, Ds{g.x, g.y});
        }
    }
    Ds ke_sol_free = simd_sum_ds(ch0);
    Ds ke_wat_free = simd_sum_ds(ch1);
    Ds ke_sol_excl = simd_sum_ds(ch2);
    Ds ke_wat_excl = simd_sum_ds(ch3);
    if (su.want_grms != 0u) {
        grms_sq = simd_sum_ds(grms_sq);
    }
    if (tid != 0u) {
        return;
    }
    Ds kinetic_free = ds_add(ke_wat_free, ke_sol_free);
    Ds kinetic = ds_add(ds_add(ke_sol_free, ke_sol_excl), ds_add(ke_wat_free, ke_wat_excl));

    Ds zero = Ds{0.0f, 0.0f};
    Ds one = Ds{1.0f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    Ds boltz = Ds{iu.boltz, 0.0f};

    Ds tfree = ds_div(ds_mul(two, kinetic_free), ds_mul(boltz, Ds{iu.ndegfree, 0.0f}));
    Ds temp = ds_div(ds_mul(two, kinetic), ds_mul(boltz, Ds{iu.ndegf, 0.0f}));
    Ds tfs = ke_sol_free;
    Ds tfw = ke_wat_free;
    if (iu.detail_temps != 0u) {
        tfs = ds_div(ds_mul(two, ke_sol_free), ds_mul(boltz, Ds{iu.ndegfree_solute, 0.0f}));
        tfw = ds_div(ds_mul(two, ke_wat_free), ds_mul(boltz, Ds{iu.ndegfree_solvent, 0.0f}));
    }

    GpuThermoState th = thermo[0];
    Ds tsu = Ds{th.tscale_solute_hi, th.tscale_solute_lo};
    Ds tsw = Ds{th.tscale_solvent_hi, th.tscale_solvent_lo};
    Ds ratio = Ds{iu.ratio_hi, iu.ratio_lo};
    Ds temp0 = Ds{iu.temp0_hi, iu.temp0_lo};
    bool ok = true;
    if (iu.separate_scaling != 0u) {
        if (tfw.hi != 0.0f || tfw.lo != 0.0f) {
            tsw = ds_sub(ds_div(temp0, tfw), one);
        }
        tsw = ds_sqrt_checked(ds_add(one, ds_mul(ratio, tsw)), ok);
        if (tfs.hi != 0.0f || tfs.lo != 0.0f) {
            tsu = ds_sub(ds_div(temp0, tfs), one);
        }
        tsu = ds_sqrt_checked(ds_add(one, ds_mul(ratio, tsu)), ok);
    } else {
        if (tfree.hi != 0.0f || tfree.lo != 0.0f) {
            tsw = ds_sub(ds_div(temp0, tfree), one);
        }
        tsw = ds_sqrt_checked(ds_add(one, ds_mul(ratio, tsw)), ok);
        tsu = tsw;
    }

    Ds texcl = zero;
    Ds tscale_excl = one;
    if (iu.has_excl_dof != 0u) {
        texcl = ds_div(ds_mul(two, ds_add(ke_sol_excl, ke_wat_excl)),
                       ds_mul(boltz, Ds{iu.ndeg_excl, 0.0f}));
        if (iu.excl_thermo_separate != 0u && ds_gt(texcl, zero)) {
            tscale_excl = ds_sqrt_checked(
                ds_add(one, ds_mul(ratio, ds_sub(ds_div(temp0, texcl), one))), ok);
        }
    }

    Ds r_eff = Ds{iu.rwat_hi, iu.rwat_lo};
    if (iu.has_fk_wsphere != 0u) {
        Ds shift = ds_sqrt_checked(
            ds_div(ds_mul(boltz, tfree), Ds{iu.fk_wsphere_hi, iu.fk_wsphere_lo}), ok);
        r_eff = ds_sub(r_eff, shift);
    }

    if (!ok || !ds_isfinite(temp) || !ds_isfinite(tfree) || !ds_isfinite(tfs) || !ds_isfinite(tfw)
        || !ds_isfinite(kinetic) || !ds_isfinite(kinetic_free) || !ds_isfinite(texcl)
        || !ds_isfinite(tsu) || !ds_isfinite(tsw) || !ds_isfinite(tscale_excl)
        || !ds_isfinite(r_eff) || !ds_isfinite(grms_sq)) {
        atomic_fetch_or_explicit(batch_error_flag, 8u, memory_order_relaxed);
    }

    thermo[0].tscale_solute_hi = tsu.hi;
    thermo[0].tscale_solute_lo = tsu.lo;
    thermo[0].tscale_solvent_hi = tsw.hi;
    thermo[0].tscale_solvent_lo = tsw.lo;
    thermo[0].tscale_excl_hi = tscale_excl.hi;
    thermo[0].tscale_excl_lo = tscale_excl.lo;
    thermo[0].last_tfree_hi = tfree.hi;
    thermo[0].last_tfree_lo = tfree.lo;
    thermo[0].r_eff_hi = r_eff.hi;
    thermo[0].r_eff_lo = r_eff.lo;

    GpuStepTemp out;
    out.temp_hi = temp.hi;
    out.temp_lo = temp.lo;
    out.tfree_hi = tfree.hi;
    out.tfree_lo = tfree.lo;
    out.tfree_solute_hi = tfs.hi;
    out.tfree_solute_lo = tfs.lo;
    out.tfree_solvent_hi = tfw.hi;
    out.tfree_solvent_lo = tfw.lo;
    out.kinetic_hi = kinetic.hi;
    out.kinetic_lo = kinetic.lo;
    out.kinetic_free_hi = kinetic_free.hi;
    out.kinetic_free_lo = kinetic_free.lo;
    out.texcl_hi = texcl.hi;
    out.texcl_lo = texcl.lo;
    out.tscale_solute_hi = tsu.hi;
    out.tscale_solute_lo = tsu.lo;
    out.tscale_solvent_hi = tsw.hi;
    out.tscale_solvent_lo = tsw.lo;
    out.grms_sq_hi = grms_sq.hi;
    out.grms_sq_lo = grms_sq.lo;
    step_temps[su.step_idx] = out;
}
"#;

/// GPU sphere pair-list, per-atom neighbour-table, and 20-component symmetric
/// LRF multipole-field rebuild kernels (Metal Shading Language, Increment 8).
/// All kernels are strictly deterministic, symmetric across `(i, j)`, and
/// encoded directly inside multi-epoch GPU-resident command buffers before
/// any `istep % nb_cycle == 0` step.
const REBUILD_SHADER: &str = r#"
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

static inline bool aabb_beyond(float3 p_hi, float3 p_lo, GpuGroupBound b, float rc2) {
    float3 p = p_hi + p_lo;
    if (!(isfinite(p.x) && isfinite(p.y) && isfinite(p.z))) {
        return false;
    }
    float3 g = max(max(float3(b.lo) - p, p - float3(b.hi)), float3(0.0f));
    return (g.x * g.x + g.y * g.y + g.z * g.z) > rc2;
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

// 1. Charge-group Ds centroids, AABBs, and bounding-sphere radii.
kernel void rebuild_group_bounds(const device Atom *atoms [[buffer(0)]],
                                 const device GpuSolGroup *sol_groups [[buffer(1)]],
                                 const device uint *sol_group_atoms [[buffer(2)]],
                                 device GpuGroupBound *sol_bounds [[buffer(3)]],
                                 device LrfCentre *lrf_centre [[buffer(4)]],
                                 device atomic_uint *batch_error_flag [[buffer(5)]],
                                 constant ListUniforms &u [[buffer(6)]],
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

// 2. Water-water near and LRF-field bitmasks (symmetric).
kernel void rebuild_ww_shells(const device Atom *atoms [[buffer(0)]],
                              const device uint *water_excl [[buffer(1)]],
                              device uint *ww_near [[buffer(2)]],
                              device uint *ww_field [[buffer(3)]],
                              constant ListUniforms &u [[buffer(4)]],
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
    Atom ao = atoms[u.nat_solute + 3u * w];
    float3 hi = float3(ao.hi);
    float3 lo = float3(ao.lo);
    uint near_m = 0u;
    uint field_m = 0u;
    uint jw0 = word * 32u;
    uint lim = min(32u, u.nwat - jw0);
    for (uint b = 0u; b < lim; b++) {
        uint jw = jw0 + b;
        if (jw == w || water_excl[jw] != 0u) {
            continue;
        }
        Atom aj = atoms[u.nat_solute + 3u * jw];
        float r2 = d2_hi_lo(hi, lo, float3(aj.hi), float3(aj.lo));
        if (r2 <= u.rcww2) {
            near_m |= (1u << b);
        } else if (u.has_lrf != 0u && !(r2 > u.rclrf2 || isnan(r2))) {
            field_m |= (1u << b);
        }
    }
    ww_near[tid] = near_m;
    ww_field[tid] = field_m;
}

// 3. Solute-solute charge-group near and LRF-field bitmasks (symmetric, simd_ballot).
kernel void rebuild_pp_shells(const device Atom *atoms [[buffer(0)]],
                              const device GpuSolGroup *sol_groups [[buffer(1)]],
                              const device uint *sol_group_atoms [[buffer(2)]],
                              const device GpuGroupBound *sol_bounds [[buffer(3)]],
                              device uint *pp_near [[buffer(4)]],
                              device uint *pp_field [[buffer(5)]],
                              constant ListUniforms &u [[buffer(6)]],
                              uint ig [[threadgroup_position_in_grid]],
                              uint ltid [[thread_index_in_threadgroup]],
                              ushort simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup packed_float3 sh_hi[128];
    threadgroup packed_float3 sh_lo[128];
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
            Atom a = atoms[sol_group_atoms[gi.atom_start + ltid]];
            sh_hi[ltid] = a.hi;
            sh_lo[ltid] = a.lo;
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
                    float r2 = d2_hi_lo(si_hi, si_lo, float3(a_sj.hi), float3(a_sj.lo));
                    is_near = (r2 <= u.rcpp2) || isnan(r2);
                    is_field = (u.has_lrf != 0u) && !is_near && !(r2 > u.rclrf2 || isnan(r2));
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
                            if (cached) {
                                for (uint nk = gj.atom_start; nk < gj.atom_end && !is_near; nk++) {
                                    Atom b = atoms[sol_group_atoms[nk]];
                                    float3 bh = float3(b.hi), bl = float3(b.lo);
                                    if (aabb_beyond(bh, bl, bi, u.rcpp2)) {
                                        continue;
                                    }
                                    for (uint mk = 0u; mk < n_mi; mk++) {
                                        if (d2_hi_lo(float3(sh_hi[mk]), float3(sh_lo[mk]), bh, bl) <= u.rcpp2) {
                                            is_near = true;
                                            break;
                                        }
                                    }
                                }
                            } else {
                                for (uint mk = 0u; mk < n_mi && !is_near; mk++) {
                                    Atom a = atoms[sol_group_atoms[gi.atom_start + mk]];
                                    float3 ah = float3(a.hi), al = float3(a.lo);
                                    if (aabb_beyond(ah, al, bj, u.rcpp2)) {
                                        continue;
                                    }
                                    for (uint nk = gj.atom_start; nk < gj.atom_end; nk++) {
                                        Atom b = atoms[sol_group_atoms[nk]];
                                        if (d2_hi_lo(ah, al, float3(b.hi), float3(b.lo)) <= u.rcpp2) {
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
                            float r2 = d2_hi_lo(li_hi, li_lo, float3(a_last_j.hi), float3(a_last_j.lo));
                            is_field = !(r2 <= u.rcpp2 || r2 > u.rclrf2 || isnan(r2));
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

// 4. Solute-water near and LRF-field bitmasks (simd_ballot, TG-cached solute group).
kernel void rebuild_pw_shells(const device Atom *atoms [[buffer(0)]],
                              const device GpuSolGroup *sol_groups [[buffer(1)]],
                              const device uint *sol_group_atoms [[buffer(2)]],
                              const device GpuGroupBound *sol_bounds [[buffer(3)]],
                              const device uint *water_excl [[buffer(4)]],
                              device uint *pw_near [[buffer(5)]],
                              device uint *pw_field [[buffer(6)]],
                              constant ListUniforms &u [[buffer(7)]],
                              uint ig [[threadgroup_position_in_grid]],
                              uint ltid [[thread_index_in_threadgroup]],
                              ushort simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup packed_float3 sh_hi[64];
    threadgroup packed_float3 sh_lo[64];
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
            Atom a = atoms[sol_group_atoms[gi.atom_start + ltid]];
            sh_hi[ltid] = a.hi;
            sh_lo[ltid] = a.lo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    GpuGroupBound bi = sol_bounds[ig];
    Atom a_si = atoms[gi.switch_atom];
    Atom a_last_i = atoms[gi.last_atom];
    float3 si_hi = float3(a_si.hi), si_lo = float3(a_si.lo);
    float3 li_hi = float3(a_last_i.hi), li_lo = float3(a_last_i.lo);

    for (uint w_base = 0u; w_base < u.nwat; w_base += 256u) {
        uint w = w_base + ltid;
        bool is_near = false;
        bool is_field = false;
        if (w < u.nwat && water_excl[w] == 0u) {
            Atom ao = atoms[u.nat_solute + 3u * w];
            float3 oh = float3(ao.hi), ol = float3(ao.lo);
            if (u.switch_atoms != 0u) {
                float r2 = d2_hi_lo(si_hi, si_lo, oh, ol);
                is_near = (r2 <= u.rcpw2) || isnan(r2);
                is_field = (u.has_lrf != 0u) && !is_near && !(r2 > u.rclrf2 || isnan(r2));
            } else {
                if (!aabb_beyond(oh, ol, bi, u.rcpw2)) {
                    for (uint mk = 0u; mk < n_mi; mk++) {
                        float3 ah, al;
                        if (cached) {
                            ah = float3(sh_hi[mk]);
                            al = float3(sh_lo[mk]);
                        } else {
                            Atom a = atoms[sol_group_atoms[gi.atom_start + mk]];
                            ah = float3(a.hi);
                            al = float3(a.lo);
                        }
                        if (d2_hi_lo(ah, al, oh, ol) <= u.rcpw2) {
                            is_near = true;
                            break;
                        }
                    }
                }
                if (!is_near && u.has_lrf != 0u) {
                    float r2 = d2_hi_lo(li_hi, li_lo, oh, ol);
                    is_field = !(r2 <= u.rcpw2 || r2 > u.rclrf2 || isnan(r2));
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
"#;

/// Fast FMA + `rsqrt` + SIMD-compacted 20-component LRF field builder (Increment 9).
/// Compiled separately from `REBUILD_SHADER` without `#pragma clang fp contract(off)`
/// so FMA contraction applies across the 20-component multipole expansion while `sum1`
/// preserves compensated `phi0` accuracy (`phi0_rel <= 1e-6`, `LRF force rel <= 1e-5`).
const LRF_FAST_SHADER: &str = r#"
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
"#;

/// Element types of [`Shared`] buffers: plain `f32`/`u32` data without
/// padding, valid for every bit pattern (implemented below only for such
/// types; the trait is private to this module).
trait Plain: Copy {}
impl Plain for u16 {}
impl Plain for u32 {}
impl Plain for i32 {}
impl Plain for f32 {}
impl Plain for [u32; 2] {}
impl Plain for [u32; 4] {}
impl Plain for [f32; 2] {}
impl Plain for [f32; 3] {}
impl Plain for [f32; 4] {}
impl Plain for [f32; 8] {}
impl Plain for [f32; 16] {}
impl Plain for [f32; 20] {}
impl Plain for AtomRecord {}
impl Plain for Uniforms {}
impl Plain for QpQState {}
impl Plain for QpLj {}
impl Plain for QpSoft {}
impl Plain for QpPartner {}
impl Plain for QwQState {}
impl Plain for QUniforms {}
impl Plain for GpuBond {}
impl Plain for GpuAngle {}
impl Plain for GpuTorsion {}
impl Plain for GpuImproper {}
impl Plain for BondedUniforms {}
impl Plain for LrfCentre {}
impl Plain for FixAtom {}
impl Plain for AuxQq {}
impl Plain for AuxPos {}
impl Plain for AuxDist {}
impl Plain for AuxAngle {}
impl Plain for AuxWall {}
impl Plain for AuxUniforms {}
impl Plain for GpuShell {}
impl Plain for WpolUniforms {}
impl Plain for WpolUniformSlot {}
impl Plain for CombineUniforms {}
impl Plain for AtomMeta {}
impl Plain for GpuThermoState {}
impl Plain for IntegratorUniforms {}
impl Plain for StepIntUniform {}
impl Plain for GpuStepTemp {}
impl Plain for GpuObsEnergies {}
impl Plain for GpuLincsComp {}
impl Plain for GpuLincsAtom {}
impl Plain for GpuLincsConstr {}
impl Plain for GpuLincsCoup {}
impl Plain for LincsUniforms {}
impl Plain for SettleUniforms {}
impl Plain for GpuSolGroup {}
impl Plain for GpuGroupBound {}
impl Plain for ListUniforms {}

/// The shader's `Atom`: position words, charge and type (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AtomRecord {
    hi: [f32; 3],
    q: f32,
    lo: [f32; 3],
    typ: u32,
}

/// The shader's `Uniforms` (padded to 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct Uniforms {
    natom: u32,
    nat_solute: u32,
    nt: u32,
    ww_base: u32,
    ww_nt: u32,
    el14: f32,
    spc_water_zero_h_lj: u32,
    pad: u32,
}

/// One active `(Q atom, state)` record for `qp_forces_gapsys` (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct QpQState {
    atom: u32,
    lj_row: u32,
    q: f32,
    lam: f32,
    qf: f32,
    sigma_qi: f32,
    pad0: u32,
    pad1: u32,
}

/// Hot per-(active Q-atom state, compacted solute type) LJ data (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct QpLj {
    c12: f32,
    c6: f32,
    rlj2: f32,
    inv_rlj: f32,
}

/// Cold soft-interior LJ coefficients (8 bytes), read only when `r² < r_lj²`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct QpSoft {
    k_rep: f32,
    k_att: f32,
}

/// Solute partner record for `qp_forces_gapsys` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct QpPartner {
    atom: u32,
    ctyp: u32,
    qj_abs: f32,
    pad: u32,
}

/// One active `(Q atom, state)` water parameter record for `qw_forces_gapsys`
/// (80 bytes; H LJ coefficients live in `qw_h_lj`/`qw_h_soft` and are read
/// only when `h_has_lj != 0`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QwQState {
    atom: u32,
    h_has_lj: u32,
    lam: f32,
    pad0: u32,
    o_c12: f32,
    o_c6: f32,
    o_rlj2: f32,
    o_inv_rlj: f32,
    o_k_rep: f32,
    o_k_att: f32,
    o_qq: f32,
    o_rq2: f32,
    o_inv_rq: f32,
    o_k_el: f32,
    h_qq: f32,
    h_rq2: f32,
    h_inv_rq: f32,
    h_k_el: f32,
    pad1: u32,
    pad2: u32,
}

/// Uniforms for the Gapsys Q-pair kernels (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct QUniforms {
    natom: u32,
    n_qp_q: u32,
    n_qp_partners: u32,
    n_qp_types: u32,
    n_qw_q: u32,
    n_qw_waters: u32,
    n_qw_o_sg: u32,
    n_qw_sg: u32,
    n_q_reduce: u32,
    n_qw_h_base: u32,
    any_h_has_lj: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GpuBond {
    i: u32,
    j: u32,
    fk: f32,
    bnd0: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GpuAngle {
    i: u32,
    j: u32,
    k: u32,
    fk: f32,
    ang0: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GpuTorsion {
    i: u32,
    j: u32,
    k: u32,
    l: u32,
    rmult: f32,
    deltor: f32,
    paths: f32,
    rmult_fk: f32,
    limit_k: f32,
    phase_sin: f32,
    phase_cos: f32,
    rmult_int: u32,
    fk: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GpuImproper {
    i: u32,
    j: u32,
    k: u32,
    l: u32,
    fk: f32,
    imp0: f32,
    phase_sin: f32,
    phase_cos: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct BondedUniforms {
    nbonds: u32,
    nangles: u32,
    ntors: u32,
    nimps: u32,
    angle_tid0: u32,
    tors_tid0: u32,
    imp_tid0: u32,
    total_tids: u32,
    angle_slot0: u32,
    tors_slot0: u32,
    imp_slot0: u32,
    n_bonded_atoms: u32,
    ff_type: u32,
    qgpu_singularity: u32,
    two_pi: f32,
    nbonds_true: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct LrfCentre {
    hi: [f32; 3],
    phi0_hi: f32,
    lo: [f32; 3],
    phi0_lo: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct FixAtom {
    xtop_hi: [f32; 3],
    fk: f32,
    xtop_lo: [f32; 3],
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxQq {
    i: u32,
    j: u32,
    slot_i: u32,
    slot_j: u32,
    c12: f32,
    c6: f32,
    rlj2: f32,
    inv_rlj: f32,
    k_rep: f32,
    k_att: f32,
    qq: f32,
    rq2: f32,
    inv_rq: f32,
    k_el: f32,
    lam: f32,
    overlap_active: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxPos {
    atom: u32,
    slot: u32,
    x0_hi: [f32; 3],
    fk_x: f32,
    x0_lo: [f32; 3],
    fk_y: f32,
    fk_z: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxDist {
    i: u32,
    j: u32,
    slot_i: u32,
    slot_j: u32,
    d1: f32,
    d2: f32,
    fk_w: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxAngle {
    i: u32,
    j: u32,
    k: u32,
    slot_i: u32,
    slot_j0: u32,
    slot_j1: u32,
    slot_k: u32,
    ang_rad: f32,
    fk_w: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxWall {
    atom: u32,
    slot: u32,
    dw: f32,
    fk: f32,
    am: f32,
    dm: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct AuxUniforms {
    n_qq: u32,
    n_pos: u32,
    n_dist: u32,
    n_angle: u32,
    n_wall: u32,
    pos_tid0: u32,
    dist_tid0: u32,
    angle_tid0: u32,
    wall_tid0: u32,
    total_tids: u32,
    term_mask: u32,
    pad0: u32,
    xwcent_hi: [f32; 3],
    pad1: f32,
    xwcent_lo: [f32; 3],
    pad2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuShell {
    rout: f32,
    dr: f32,
    cstb: f32,
    avtheta: f32,
    avn_insh: f32,
    theta_corr: f32,
    n_insh: u32,
    energy: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct WpolUniforms {
    nwat: u32,
    nat_solute: u32,
    nsh: u32,
    istep: u32,
    wpol_frozen: u32,
    fkwpol: f32,
    pi_f32: f32,
    inner: f32,
    xwcent_hi: [f32; 3],
    pad1: f32,
    xwcent_lo: [f32; 3],
    pad2: f32,
    rout: [f32; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct WpolUniformSlot {
    inner: WpolUniforms,
    pad: [u32; 32],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct CombineUniforms {
    natom: u32,
    nat_solute: u32,
    n_bonded_atoms: u32,
    pairs_active: u32,
    bonded_active: u32,
    q_active: u32,
    aux_active: u32,
    has_lrf: u32,
    fix_active: u32,
    wpol_active: u32,
    r_eff_hi: f32,
    r_eff_lo: f32,
    fk_wsphere: f32,
    dwmz: f32,
    awmz: f32,
    use_thermo_reff: u32,
    xwcent_hi: [f32; 3],
    pad1: f32,
    xwcent_lo: [f32; 3],
    pad2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AtomMeta {
    winv: f32,
    mass_hi: f32,
    mass_lo: f32,
    group_flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuThermoState {
    tscale_solute_hi: f32,
    tscale_solute_lo: f32,
    tscale_solvent_hi: f32,
    tscale_solvent_lo: f32,
    tscale_excl_hi: f32,
    tscale_excl_lo: f32,
    last_tfree_hi: f32,
    last_tfree_lo: f32,
    r_eff_hi: f32,
    r_eff_lo: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct IntegratorUniforms {
    natom: u32,
    nat_solute: u32,
    n_tg: u32,
    has_constraints: u32,
    split_excl: u32,
    separate_scaling: u32,
    detail_temps: u32,
    excl_thermo_separate: u32,
    has_excl_dof: u32,
    has_fk_wsphere: u32,
    bonded_active: u32,
    bonded_num_tg: u32,
    combine_num_tg: u32,
    wpol_active: u32,
    nsh: u32,
    pad0: u32,
    dt_hi: f32,
    dt_lo: f32,
    ratio_hi: f32,
    ratio_lo: f32,
    temp0_hi: f32,
    temp0_lo: f32,
    ekinmax_hi: f32,
    ekinmax_lo: f32,
    rwat_hi: f32,
    rwat_lo: f32,
    fk_wsphere_hi: f32,
    fk_wsphere_lo: f32,
    boltz: f32,
    ndegf: f32,
    ndegfree: f32,
    ndegfree_solute: f32,
    ndegfree_solvent: f32,
    ndeg_excl: f32,
    inv_dt_hi: f32,
    inv_dt_lo: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct StepIntUniform {
    step_idx: u32,
    obs_slot: i32,
    trj_slot: i32,
    want_grms: u32,
    pad: [u32; 60],
}

impl Default for StepIntUniform {
    fn default() -> Self {
        Self {
            step_idx: 0,
            obs_slot: -1,
            trj_slot: -1,
            want_grms: 0,
            pad: [0; 60],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuStepTemp {
    temp_hi: f32,
    temp_lo: f32,
    tfree_hi: f32,
    tfree_lo: f32,
    tfree_solute_hi: f32,
    tfree_solute_lo: f32,
    tfree_solvent_hi: f32,
    tfree_solvent_lo: f32,
    kinetic_hi: f32,
    kinetic_lo: f32,
    kinetic_free_hi: f32,
    kinetic_free_lo: f32,
    texcl_hi: f32,
    texcl_lo: f32,
    tscale_solute_hi: f32,
    tscale_solute_lo: f32,
    tscale_solvent_hi: f32,
    tscale_solvent_lo: f32,
    grms_sq_hi: f32,
    grms_sq_lo: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuObsEnergies {
    hi: [f32; 16],
    lo: [f32; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuLincsComp {
    atom_offset: u32,
    n_atoms: u32,
    constr_offset: u32,
    n_constr: u32,
    coup_offset: u32,
    n_couplings: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuLincsAtom {
    global_atom: u32,
    inv_m_hi: f32,
    inv_m_lo: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuLincsConstr {
    local_i: u32,
    local_j: u32,
    coup_start: u32,
    coup_end: u32,
    target_hi: f32,
    target_lo: f32,
    scale_hi: f32,
    scale_lo: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuLincsCoup {
    col_local: u32,
    pad: u32,
    pre_hi: f32,
    pre_lo: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct LincsUniforms {
    n_comps: u32,
    n_single: u32,
    n_star2: u32,
    n_star3: u32,
    expansion_order: u32,
    rotations: u32,
    max_rotations: u32,
    pad0: u32,
    tol_hi: f32,
    tol_lo: f32,
    fatal_hi: f32,
    fatal_lo: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct SettleUniforms {
    n_waters: u32,
    pad0: u32,
    mass_o_hi: f32,
    mass_o_lo: f32,
    mass_h_hi: f32,
    mass_h_lo: f32,
    inv_total_mass_hi: f32,
    inv_total_mass_lo: f32,
    ra_hi: f32,
    ra_lo: f32,
    rb_hi: f32,
    rb_lo: f32,
    rc_hi: f32,
    rc_lo: f32,
    d_hh_hi: f32,
    d_hh_lo: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuSolGroup {
    switch_atom: u32,
    last_atom: u32,
    atom_start: u32,
    atom_end: u32,
    nonq_start: u32,
    nonq_end: u32,
    excluded: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuGroupBound {
    lo: [f32; 3],
    rad: f32,
    hi: [f32; 3],
    pad1: f32,
    c_hi: [f32; 3],
    pad2: f32,
    c_lo: [f32; 3],
    pad3: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ListUniforms {
    natom: u32,
    nat_solute: u32,
    nwat: u32,
    ncgp_solute: u32,
    ntypes: u32,
    switch_atoms: u32,
    has_lrf: u32,
    pp_words: u32,
    pw_words: u32,
    neigh_capacity: u32,
    rcpp: f32,
    rcpp2: f32,
    rcpw2: f32,
    rcww2: f32,
    rclrf2: f32,
    uniform_water: u32,
}

// Metal constant-buffer offset alignment (256 bytes on macOS) and struct size checks.
const _: () = assert!(size_of::<WpolUniforms>() == 128);
const _: () = assert!(size_of::<WpolUniformSlot>() == 256);
const _: () = assert!(size_of::<StepIntUniform>() == 256);
const _: () = assert!(size_of::<AtomMeta>() == 16);
const _: () = assert!(size_of::<GpuThermoState>() == 48);
const _: () = assert!(size_of::<IntegratorUniforms>() == 144);
const _: () = assert!(size_of::<GpuStepTemp>() == 80);
const _: () = assert!(size_of::<GpuObsEnergies>() == 128);
const _: () = assert!(size_of::<SettleUniforms>() == 64);
const _: () = assert!(size_of::<GpuSolGroup>() == 32);
const _: () = assert!(size_of::<GpuGroupBound>() == 64);
const _: () = assert!(size_of::<ListUniforms>() == 64);

/// Non-Q potential energies collected on the GPU during an observed full-GPU step.
#[derive(Debug, Clone, Copy, Default)]
pub struct FullGpuEnergies {
    pub pairs: [f64; 6],
    pub bonded: [f64; 4],
    pub lrf: f64,
    pub fix: f64,
    pub shell: f64,
    pub radial: f64,
    pub water_pol: f64,
}

/// A buffer of `len` elements in memory shared by the CPU and the GPU
/// (`MTLStorageModeShared`; Apple silicon has unified memory, so nothing
/// is copied).
struct Shared<T: Plain> {
    buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    _t: PhantomData<T>,
}

impl<T: Plain> Shared<T> {
    fn new(device: &ProtocolObject<dyn MTLDevice>, len: usize) -> Result<Self, String> {
        let bytes = len.max(1) * size_of::<T>();
        let buf = device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| format!("Metal: cannot allocate a {bytes}-byte buffer"))?;
        assert!(buf.length() >= bytes);
        Ok(Shared {
            buf,
            len,
            _t: PhantomData,
        })
    }

    #[allow(unsafe_code)]
    fn as_slice(&self) -> &[T] {
        // SAFETY: `contents` is the start of `length >= len * size_of::<T>()`
        // bytes (checked in `new`) of page-aligned memory that the buffer
        // owns and that lives as long as `self`. Metal zero-fills a new
        // buffer and `T: Plain` is valid for every bit pattern. The GPU
        // writes only to the output buffer and only between `commit` and
        // `waitUntilCompleted`; `MetalPairs` reads that buffer only after
        // the wait (`finish` takes the pending command buffer first).
        unsafe { std::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<T>(), self.len) }
    }

    #[allow(unsafe_code)]
    fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as in `as_slice`; `&mut self` makes this the only CPU
        // view, and `MetalPairs` writes its buffers only while no command
        // buffer is pending (`submit` and `build_lists` assert it), so the
        // GPU is not reading them.
        unsafe {
            std::slice::from_raw_parts_mut(self.buf.contents().as_ptr().cast::<T>(), self.len)
        }
    }
}

/// Accumulated timings of the Metal path (seconds) and counts, for
/// `RUSTFEP_PROFILE` and the benchmark breakdown; they do not affect
/// results.
#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    pub calls: usize,
    /// Force calls that ran the gradient-only pair pass (unobserved steps).
    pub calls_grad_only: usize,
    pub rebuilds: usize,
    /// Neighbour-table build and upload.
    pub lists: f64,
    /// Parameter check before a force call ([`MetalPairs::sync`]).
    pub sync: f64,
    /// Position upload, encoding and commit.
    pub submit: f64,
    /// Time blocked in `waitUntilCompleted`.
    pub wait: f64,
    /// Kernel execution on the GPU (`GPUEndTime − GPUStartTime`).
    pub gpu: f64,
    /// Commit to completion as seen by the CPU.
    pub turnaround: f64,
    /// Reading the output and forming the f64 sums.
    pub read: f64,
    /// Directed neighbour entries (atom entries, water entries) of the
    /// current table.
    pub entries: (usize, usize),
    /// Force calls with a nonfinite GPU result, recomputed on the CPU.
    pub nonfinite: usize,
    /// Force calls on which GPU solute bonded kernels ran (unobserved steps).
    pub bonded_calls: usize,
    /// Force calls whose GPU solute bonded gradient was nonfinite and fell back to f64.
    pub bonded_nonfinite: usize,
    /// Rebuilds of the GPU solute bonded tables and atom CSR.
    pub bonded_rebuilds: usize,
    /// Active solute bonded terms on the GPU: `(bonds, angles, torsions, impropers)`.
    pub bonded_terms: [usize; 4],
    /// Force calls on which GPU Gapsys Q-pair kernels ran (unobserved steps).
    pub q_calls: usize,
    /// Force calls whose GPU Gapsys Q-pair gradient was nonfinite and fell back to f64.
    pub q_nonfinite: usize,
    /// Gapsys Q-pair GPU counts: `(solute partners, CPU fallback pairs, waters)`.
    pub q_entries: (usize, usize, usize),
    /// Force calls that ran the Increment 6 full-GPU force pass (`f_tot`).
    pub full_calls: usize,
    /// Full-GPU force calls that also evaluated non-Q energies on GPU.
    pub full_calls_energies: usize,
    /// Full-GPU force calls whose `f_tot` / energy check was nonfinite and fell back to f64.
    pub full_nonfinite: usize,
    /// Multi-step GPU-resident batches completed (Increment 7).
    pub resident_batches: usize,
    /// Total MD steps completed across GPU-resident batches.
    pub resident_steps: usize,
    /// GPU kernel execution time across GPU-resident batches (seconds).
    pub resident_gpu: f64,
    /// Host commit-to-completion turnaround across GPU-resident batches (seconds).
    pub resident_turnaround: f64,
    /// GPU-resident batches rolled back and replayed via single-step path.
    pub resident_rollbacks: usize,
    /// On-GPU pair-list + neighbour-table + LRF rebuilds executed inside GPU batches (Increment 8).
    pub gpu_list_rebuilds: usize,
}

/// Outcome of [`MetalPairs::finish_step`].
#[derive(Debug, Clone, Copy)]
pub struct Finish {
    /// `Some(Some(energies))` on observed steps, `Some(None)` on gradient-only
    /// steps, or `None` if the ordinary pair pass produced a nonfinite result.
    pub pairs: Option<Option<[f64; 6]>>,
    /// `true` if GPU solute bonded ran in this pass and produced a nonfinite
    /// gradient (recompute solute bonded in f64 on the CPU).
    pub bonded_nonfinite: bool,
    /// `true` if GPU Gapsys Q-pairs ran in this pass and produced a nonfinite
    /// gradient (recompute GPU-covered Q-pairs in f64 on the CPU).
    pub q_nonfinite: bool,
}

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

struct Pending {
    command: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    committed: Instant,
    energies: bool,
    with_bonded: bool,
    with_q: bool,
    with_wpol: bool,
    nsh: usize,
}

/// Everything the GPU Gapsys Q-pair tables are derived from ([`MetalPairs::sync_q`]).
#[derive(Debug, Clone, PartialEq)]
struct QKey {
    tables_id: u64,
    nat_solute: usize,
    natom: usize,
    crg_ow: u32,
    crg_hw: u32,
    lambdas: [u64; 2],
    table_lambdas: Vec<u64>,
    list_gen: u64,
}

/// GPU-side Gapsys Q-atom pair pipelines, buffers and host mirrors.
struct QState {
    qp_pipe: Pipeline,
    qp_q_pipe: Pipeline,
    qw_pipe: Pipeline,
    qw_q_pipe: Pipeline,
    q_reduce_pipe: Pipeline,
    q_out: Shared<[f32; 8]>,
    qp_qstates: Shared<QpQState>,
    qp_lj: Shared<QpLj>,
    qp_soft: Shared<QpSoft>,
    qp_partners: Shared<QpPartner>,
    qp_part: Shared<[f32; 8]>,
    qw_qstates: Shared<QwQState>,
    qw_h_lj: Shared<QpLj>,
    qw_h_soft: Shared<QpSoft>,
    qw_atoms: Shared<u32>,
    qw_part: Shared<[f32; 8]>,
    /// Compacted Q-atom indices (`n_q_reduce`) and their `[qp0, qp1, qw0, qw1]`
    /// partial slots (`u32::MAX` if absent), read by `q_reduce_gapsys`.
    q_reduce_atoms: Shared<u32>,
    q_reduce_slots: Shared<[u32; 4]>,
    uniforms: Shared<QUniforms>,
    uni: QUniforms,
    /// Host mirror of GPU-covered solute partners and waters.
    host_qp_partners: Vec<u32>,
    host_qw_waters: Vec<u32>,
    cpu_qp_fallback_len: usize,
    list_gen: u64,
    key: Option<QKey>,
    active: bool,
}

/// Cheap bit-exact identity of `BondedTerms` checked before every force call
/// (`sync_bonded`): all scalars, all parameter tables (as bits so NaN matches
/// itself), and the `(ptr, len)` of the four term vectors.
#[derive(Debug, Clone, PartialEq)]
struct BondedKey {
    ff_type: i32,
    qgpu_singularity: bool,
    counts: [usize; 4],
    ptrs: [(usize, usize); 4],
    bond_params: Vec<[u64; 2]>,
    angle_params: Vec<[u64; 4]>,
    torsion_params: Vec<[u32; 4]>,
    improper_params: Vec<[u32; 2]>,
}

impl BondedKey {
    fn new(b: &BondedTerms) -> Self {
        Self {
            ff_type: b.ff_type,
            qgpu_singularity: b.qgpu_singularity,
            counts: [
                b.nbonds_solute,
                b.nangles_solute,
                b.ntors_solute,
                b.nimps_solute,
            ],
            ptrs: [
                (b.bonds.as_ptr() as usize, b.bonds.len()),
                (b.angles.as_ptr() as usize, b.angles.len()),
                (b.torsions.as_ptr() as usize, b.torsions.len()),
                (b.impropers.as_ptr() as usize, b.impropers.len()),
            ],
            bond_params: b
                .bond_params
                .iter()
                .map(|&(fk, r0)| [fk.to_bits(), r0.to_bits()])
                .collect(),
            angle_params: b
                .angle_params
                .iter()
                .map(|p| {
                    [
                        p.fk.to_bits(),
                        p.ang0.to_bits(),
                        p.ureyfk.to_bits(),
                        p.ureyr0.to_bits(),
                    ]
                })
                .collect(),
            torsion_params: b
                .torsion_params
                .iter()
                .map(|p| {
                    [
                        p.fk.to_bits(),
                        p.rmult.to_bits(),
                        p.deltor.to_bits(),
                        p.paths.to_bits(),
                    ]
                })
                .collect(),
            improper_params: b
                .improper_params
                .iter()
                .map(|p| [p.fk.to_bits(), p.imp0.to_bits()])
                .collect(),
        }
    }

    fn matches(&self, b: &BondedTerms) -> bool {
        if self.ff_type != b.ff_type
            || self.qgpu_singularity != b.qgpu_singularity
            || self.counts
                != [
                    b.nbonds_solute,
                    b.nangles_solute,
                    b.ntors_solute,
                    b.nimps_solute,
                ]
            || self.ptrs
                != [
                    (b.bonds.as_ptr() as usize, b.bonds.len()),
                    (b.angles.as_ptr() as usize, b.angles.len()),
                    (b.torsions.as_ptr() as usize, b.torsions.len()),
                    (b.impropers.as_ptr() as usize, b.impropers.len()),
                ]
            || self.bond_params.len() != b.bond_params.len()
            || self.angle_params.len() != b.angle_params.len()
            || self.torsion_params.len() != b.torsion_params.len()
            || self.improper_params.len() != b.improper_params.len()
        {
            return false;
        }
        self.bond_params
            .iter()
            .zip(&b.bond_params)
            .all(|(&a, &(fk, r0))| a == [fk.to_bits(), r0.to_bits()])
            && self
                .angle_params
                .iter()
                .zip(&b.angle_params)
                .all(|(&a, p)| {
                    a == [
                        p.fk.to_bits(),
                        p.ang0.to_bits(),
                        p.ureyfk.to_bits(),
                        p.ureyr0.to_bits(),
                    ]
                })
            && self
                .torsion_params
                .iter()
                .zip(&b.torsion_params)
                .all(|(&a, p)| {
                    a == [
                        p.fk.to_bits(),
                        p.rmult.to_bits(),
                        p.deltor.to_bits(),
                        p.paths.to_bits(),
                    ]
                })
            && self
                .improper_params
                .iter()
                .zip(&b.improper_params)
                .all(|(&a, p)| a == [p.fk.to_bits(), p.imp0.to_bits()])
    }
}

/// GPU buffers for the solute bonded terms and their deterministic atom CSR.
struct GpuBonded {
    bonds: Shared<GpuBond>,
    angles: Shared<GpuAngle>,
    torsions: Shared<GpuTorsion>,
    impropers: Shared<GpuImproper>,
    slots: Shared<[f32; 3]>,
    atom_offsets: Shared<u32>,
    atom_slots: Shared<u32>,
    out: Shared<[f32; 8]>,
    tg_energies: Shared<[f32; 8]>,
    num_tg: usize,
    uniforms: Shared<BondedUniforms>,
    uni: BondedUniforms,
}

impl GpuBonded {
    /// Validates `b` and builds the GPU term buffers and deterministic atom
    /// CSR. Returns `Ok(None)` when P7 requires leaving bonded terms on the
    /// CPU (unsupported `ff_type`, out-of-range index, or nonfinite f32
    /// parameter).
    fn build(
        device: &ProtocolObject<dyn MTLDevice>,
        natom: usize,
        b: &BondedTerms,
    ) -> Result<Option<Self>, String> {
        if !matches!(b.ff_type, FF_GROMOS | FF_AMBER | FF_CHARMM) {
            return Ok(None);
        }
        if b.nbonds_solute > b.bonds.len()
            || b.nangles_solute > b.angles.len()
            || b.ntors_solute > b.torsions.len()
            || b.nimps_solute > b.impropers.len()
        {
            return Ok(None);
        }
        let mut max_atom: Option<usize> = None;
        let mut touch = |a: usize| -> bool {
            if a >= natom {
                return false;
            }
            max_atom = Some(max_atom.map_or(a, |m| m.max(a)));
            true
        };

        let mut bonds = Vec::with_capacity(b.nbonds_solute);
        for t in &b.bonds[..b.nbonds_solute] {
            if !touch(t.i) || !touch(t.j) || t.cod < 1 {
                return Ok(None);
            }
            let Some(&(fk64, bnd064)) = b.bond_params.get(t.cod as usize - 1) else {
                return Ok(None);
            };
            let (fk, bnd0) = (fk64 as f32, bnd064 as f32);
            if !fk.is_finite() || !bnd0.is_finite() {
                return Ok(None);
            }
            bonds.push(GpuBond {
                i: t.i as u32,
                j: t.j as u32,
                fk,
                bnd0,
            });
        }

        let nbonds_true = bonds.len();
        let mut angles = Vec::with_capacity(b.nangles_solute);
        for t in &b.angles[..b.nangles_solute] {
            if !touch(t.i) || !touch(t.j) || !touch(t.k) || t.cod < 1 {
                return Ok(None);
            }
            let Some(&p) = b.angle_params.get(t.cod as usize - 1) else {
                return Ok(None);
            };
            let (fk, ang0) = (p.fk as f32, p.ang0 as f32);
            if !fk.is_finite() || !ang0.is_finite() {
                return Ok(None);
            }
            if b.ff_type == FF_CHARMM {
                if !p.ureyfk.is_finite() {
                    return Ok(None);
                }
                if p.ureyfk > 0.0 {
                    let (fk2, ur0) = ((2.0 * p.ureyfk) as f32, p.ureyr0 as f32);
                    if !fk2.is_finite() || !ur0.is_finite() {
                        return Ok(None);
                    }
                    // CHARMM Urey-Bradley `du = 2 * ureyfk * (dik - ureyr0) / dik`
                    // is identical to a harmonic bond between `i` and `k` with `fk = 2*ureyfk`.
                    bonds.push(GpuBond {
                        i: t.i as u32,
                        j: t.k as u32,
                        fk: fk2,
                        bnd0: ur0,
                    });
                }
            }
            angles.push(GpuAngle {
                i: t.i as u32,
                j: t.j as u32,
                k: t.k as u32,
                fk,
                ang0,
            });
        }

        let mut torsions = Vec::with_capacity(b.ntors_solute);
        for t in &b.torsions[..b.ntors_solute] {
            if t.cod < 1 {
                return Ok(None);
            }
            let Some(&p) = b.torsion_params.get(t.cod as usize - 1) else {
                return Ok(None);
            };
            if p.fk == 0.0 {
                continue;
            }
            if !touch(t.i) || !touch(t.j) || !touch(t.k) || !touch(t.l) {
                return Ok(None);
            }
            if !p.fk.is_finite()
                || !p.rmult.is_finite()
                || !p.deltor.is_finite()
                || !p.paths.is_finite()
            {
                return Ok(None);
            }
            let rmult_fk = p.rmult * p.fk;
            let limit_k = p.fk * (p.rmult * p.rmult) * p.paths;
            if !rmult_fk.is_finite() || !limit_k.is_finite() {
                return Ok(None);
            }
            let rmult_int = if (1.0..=6.0).contains(&p.rmult) && p.rmult == p.rmult.round() {
                p.rmult as u32
            } else {
                0
            };
            let (ps, pc) = crate::bonded::sin_cos(f64::from(p.deltor));
            torsions.push(GpuTorsion {
                i: t.i as u32,
                j: t.j as u32,
                k: t.k as u32,
                l: t.l as u32,
                rmult: p.rmult,
                deltor: p.deltor,
                paths: p.paths,
                rmult_fk,
                limit_k,
                phase_sin: ps as f32,
                phase_cos: pc as f32,
                rmult_int,
                fk: p.fk,
            });
        }

        let mut impropers = Vec::with_capacity(b.nimps_solute);
        for t in &b.impropers[..b.nimps_solute] {
            if !touch(t.i) || !touch(t.j) || !touch(t.k) || !touch(t.l) || t.cod < 1 {
                return Ok(None);
            }
            let Some(&p) = b.improper_params.get(t.cod as usize - 1) else {
                return Ok(None);
            };
            if !p.fk.is_finite() || !p.imp0.is_finite() {
                return Ok(None);
            }
            if b.ff_type == FF_AMBER && (!(2.0 * p.fk).is_finite() || !(4.0 * p.fk).is_finite()) {
                return Ok(None);
            }
            let (ps, pc) = crate::bonded::sin_cos(f64::from(p.imp0));
            impropers.push(GpuImproper {
                i: t.i as u32,
                j: t.j as u32,
                k: t.k as u32,
                l: t.l as u32,
                fk: p.fk,
                imp0: p.imp0,
                phase_sin: ps as f32,
                phase_cos: pc as f32,
            });
        }

        let nbonds = bonds.len();
        let nangles = angles.len();
        let ntors = torsions.len();
        let nimps = impropers.len();
        let angle_slot0 = 2 * nbonds;
        let tors_slot0 = angle_slot0 + 4 * nangles;
        let imp_slot0 = tors_slot0 + 6 * ntors;
        let total_slots = imp_slot0 + 6 * nimps;
        let round32 = |n: usize| n.div_ceil(32) * 32;
        let angle_tid0 = round32(nbonds);
        let tors_tid0 = angle_tid0 + round32(nangles);
        let imp_tid0 = tors_tid0 + round32(ntors);
        let total_tids = if nimps > 0 {
            imp_tid0 + nimps
        } else if ntors > 0 {
            tors_tid0 + ntors
        } else if nangles > 0 {
            angle_tid0 + nangles
        } else {
            nbonds
        };
        let n_bonded_atoms = max_atom.map_or(0, |m| m + 1);
        if total_slots > (u32::MAX as usize / 2)
            || total_tids > (u32::MAX as usize / 2)
            || n_bonded_atoms > (1 << 27)
        {
            return Ok(None);
        }

        // Build per-atom CSR in strictly ascending slot order (bonds, angles,
        // torsions, impropers). Each atom's reduction order is fixed and
        // independent of GPU scheduling or CPU thread count.
        let mut counts = vec![0u32; n_bonded_atoms];
        for t in &bonds {
            counts[t.i as usize] += 1;
            counts[t.j as usize] += 1;
        }
        for t in &angles {
            counts[t.i as usize] += 1;
            counts[t.j as usize] += 2;
            counts[t.k as usize] += 1;
        }
        for t in &torsions {
            counts[t.i as usize] += 1;
            counts[t.j as usize] += 2;
            counts[t.k as usize] += 2;
            counts[t.l as usize] += 1;
        }
        for t in &impropers {
            counts[t.i as usize] += 1;
            counts[t.j as usize] += 2;
            counts[t.k as usize] += 2;
            counts[t.l as usize] += 1;
        }
        let mut atom_offsets = vec![0u32; n_bonded_atoms + 1];
        for a in 0..n_bonded_atoms {
            atom_offsets[a + 1] = atom_offsets[a] + counts[a];
        }
        let mut cursor = atom_offsets[..n_bonded_atoms].to_vec();
        let mut atom_slots = vec![0u32; total_slots];
        let mut push_slot = |atom: u32, slot: usize| {
            let p = cursor[atom as usize] as usize;
            atom_slots[p] = slot as u32;
            cursor[atom as usize] += 1;
        };
        for (idx, t) in bonds.iter().enumerate() {
            let s0 = 2 * idx;
            push_slot(t.i, s0);
            push_slot(t.j, s0 + 1);
        }
        for (idx, t) in angles.iter().enumerate() {
            let s0 = angle_slot0 + 4 * idx;
            push_slot(t.i, s0);
            push_slot(t.j, s0 + 1);
            push_slot(t.j, s0 + 2);
            push_slot(t.k, s0 + 3);
        }
        for (idx, t) in torsions.iter().enumerate() {
            let s0 = tors_slot0 + 6 * idx;
            push_slot(t.i, s0);
            push_slot(t.j, s0 + 1);
            push_slot(t.j, s0 + 2);
            push_slot(t.k, s0 + 3);
            push_slot(t.k, s0 + 4);
            push_slot(t.l, s0 + 5);
        }
        for (idx, t) in impropers.iter().enumerate() {
            let s0 = imp_slot0 + 6 * idx;
            push_slot(t.i, s0);
            push_slot(t.j, s0 + 1);
            push_slot(t.j, s0 + 2);
            push_slot(t.k, s0 + 3);
            push_slot(t.k, s0 + 4);
            push_slot(t.l, s0 + 5);
        }

        let uni = BondedUniforms {
            nbonds: nbonds as u32,
            nangles: nangles as u32,
            ntors: ntors as u32,
            nimps: nimps as u32,
            angle_tid0: angle_tid0 as u32,
            tors_tid0: tors_tid0 as u32,
            imp_tid0: imp_tid0 as u32,
            total_tids: total_tids as u32,
            angle_slot0: angle_slot0 as u32,
            tors_slot0: tors_slot0 as u32,
            imp_slot0: imp_slot0 as u32,
            n_bonded_atoms: n_bonded_atoms as u32,
            ff_type: b.ff_type as u32,
            qgpu_singularity: u32::from(b.qgpu_singularity),
            two_pi: (2.0 * f64::from(PI_F32)) as f32,
            nbonds_true: nbonds_true as u32,
        };

        let mut sh_bonds = Shared::new(device, bonds.len())?;
        sh_bonds.as_mut_slice().copy_from_slice(&bonds);
        let mut sh_angles = Shared::new(device, angles.len())?;
        sh_angles.as_mut_slice().copy_from_slice(&angles);
        let mut sh_torsions = Shared::new(device, torsions.len())?;
        sh_torsions.as_mut_slice().copy_from_slice(&torsions);
        let mut sh_impropers = Shared::new(device, impropers.len())?;
        sh_impropers.as_mut_slice().copy_from_slice(&impropers);
        let mut sh_offsets = Shared::new(device, atom_offsets.len())?;
        sh_offsets.as_mut_slice().copy_from_slice(&atom_offsets);
        let mut sh_atom_slots = Shared::new(device, atom_slots.len())?;
        sh_atom_slots.as_mut_slice().copy_from_slice(&atom_slots);
        let mut sh_uni = Shared::new(device, 1)?;
        sh_uni.as_mut_slice()[0] = uni;
        let num_tg = total_tids.div_ceil(256);

        Ok(Some(GpuBonded {
            bonds: sh_bonds,
            angles: sh_angles,
            torsions: sh_torsions,
            impropers: sh_impropers,
            slots: Shared::new(device, total_slots)?,
            atom_offsets: sh_offsets,
            atom_slots: sh_atom_slots,
            out: Shared::new(device, n_bonded_atoms)?,
            tg_energies: Shared::new(device, num_tg.max(1))?,
            num_tg,
            uniforms: sh_uni,
            uni,
        }))
    }
}

struct MetalBonded {
    key: BondedKey,
    gpu: Option<GpuBonded>,
}

#[derive(Debug, Clone, PartialEq)]
struct LrfKey {
    lrf_gen: u64,
    phi_ptr: usize,
    ng: usize,
    group_ptr: usize,
    tables_id: u64,
    excl: Vec<bool>,
    is_q: Vec<bool>,
}

#[derive(Debug, Clone, PartialEq)]
struct LrfTopoKey {
    tables_id: u64,
    ng: usize,
    has_lrf: bool,
    excl: Vec<bool>,
    is_q: Vec<bool>,
}

struct LrfState {
    atom_group: Shared<u32>,
    centre: Shared<LrfCentre>,
    phi: Shared<f32>,
    has_lrf: bool,
    key: Option<LrfKey>,
    topo_key: Option<LrfTopoKey>,
}

#[derive(Debug, Clone, PartialEq)]
struct FixKey {
    excl: Vec<bool>,
    shell: Vec<bool>,
    solvent_switch: Vec<usize>,
    nwat: usize,
    xtop_ptr: usize,
    xtop_len: usize,
    fk_pshell: u64,
    xwcent: [u64; 3],
    rwat: u64,
    fk_wsphere: u64,
    dwmz: u64,
    awmz: u64,
}

struct FixState {
    fix_atoms: Shared<FixAtom>,
    xwcent_hi: [f32; 3],
    xwcent_lo: [f32; 3],
    fk_wsphere: f32,
    dwmz: f32,
    awmz: f32,
    key: Option<FixKey>,
}

#[derive(Debug, Clone, PartialEq)]
struct AuxKey {
    tables_id: u64,
    el14: u64,
    lambdas: Vec<u64>,
    nl_table_lambdas: Vec<u64>,
    qq_ptrs: Vec<(usize, usize)>,
    seq: Vec<(usize, usize, u64, bool, i32)>,
    pos: Vec<(usize, [u64; 3], [u64; 3], usize)>,
    dist: Vec<(usize, usize, u64, u64, u64, usize)>,
    angle: Vec<(usize, usize, usize, u64, u64, usize)>,
    wall: Vec<(usize, usize, u64, u64, u64, u64, bool)>,
    xwcent: [u64; 3],
}

struct AuxState {
    qqs: Shared<AuxQq>,
    poses: Shared<AuxPos>,
    dists: Shared<AuxDist>,
    angles: Shared<AuxAngle>,
    walls: Shared<AuxWall>,
    slots: Shared<[f32; 3]>,
    atom_offsets: Shared<u32>,
    atom_slots: Shared<u32>,
    uniforms: Shared<AuxUniforms>,
    uni: AuxUniforms,
    key: Option<AuxKey>,
}

struct WpolState {
    shells: Shared<GpuShell>,
    out: Shared<[f32; 4]>,
    uniforms: Shared<WpolUniforms>,
    last_shells: Vec<Shell>,
}

struct FullState {
    aux_pipe: Pipeline,
    wpol_shells_pipe: Pipeline,
    combine_pipe_grad: Pipeline,
    combine_leap_pipe: Pipeline,
    combine_pipe_en: Pipeline,
    f_tot: Shared<[f32; 8]>,
    nonfinite_flag: Shared<u32>,
    tg_energies: Shared<[f32; 20]>,
    combine_uniforms: Shared<CombineUniforms>,
    dummy_u32: Shared<u32>,
    dummy_f32_3: Shared<[f32; 3]>,
    lrf: LrfState,
    fix: FixState,
    aux: AuxState,
    wpol: WpolState,
    combine_num_tg: usize,
    aux_width: usize,
    combine_grad_width: usize,
    combine_leap_width: usize,
}

/// Which per-term isolation check to run in [`MetalPairs::check_full_isolated`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FullTerm {
    Lrf,
    Restraints,
    Watpol,
    Qq,
}

fn split_hi_lo(v: f64) -> (f32, f32) {
    let hi = v as f32;
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}

fn split_vec3(v: [f64; 3], origin: [f64; 3]) -> ([f32; 3], [f32; 3]) {
    let mut hi = [0.0f32; 3];
    let mut lo = [0.0f32; 3];
    for c in 0..3 {
        (hi[c], lo[c]) = split_hi_lo(v[c] - origin[c]);
    }
    (hi, lo)
}

fn shells_match(a: &[Shell], b: &[Shell]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.rout.to_bits() == y.rout.to_bits()
                && x.dr.to_bits() == y.dr.to_bits()
                && x.cstb.to_bits() == y.cstb.to_bits()
                && x.avtheta.to_bits() == y.avtheta.to_bits()
                && x.avn_insh.to_bits() == y.avn_insh.to_bits()
                && x.theta_corr.to_bits() == y.theta_corr.to_bits()
                && x.n_insh == y.n_insh
        })
}

/// Input parameters for [`MetalPairs::sync_integrator`].
pub struct IntegratorParams<'a> {
    pub dt: f64,
    pub tau_t: f64,
    pub temp0: f64,
    pub ekinmax: f64,
    pub separate_scaling: bool,
    pub detail_temps: bool,
    pub split_excl: bool,
    pub excluded_thermostat: ExcludedThermostat,
    pub shake: &'a Shake,
    pub mass: &'a [f64],
    pub excl: &'a [bool],
    pub restraints: &'a SphereRestraints,
    pub lincs: Option<&'a Lincs>,
    pub settle: Option<&'a Settle>,
}

/// Per-step request passed to [`MetalPairs::submit_gpu_batch`].
#[derive(Debug, Clone, Copy)]
pub struct BatchStepRequest {
    pub istep: usize,
    pub observed: bool,
    pub want_trj: bool,
    pub want_grms: bool,
    pub rebuild_lists: bool,
}

/// Outcome of [`MetalPairs::finish_gpu_batch`].
pub enum BatchFinish {
    Ok(BatchOutcome),
    /// `neigh` buffer capacity was exceeded during a GPU list rebuild; carries
    /// the maximum required entry count across the batch for transparent growth + retry.
    CapacityOverflow(usize),
    /// Physics / nonfinite / constraint / hot-atom error requiring single-step rollback.
    Error,
}

/// Diagnostic snapshot returned by [`MetalPairs::rebuild_lists_isolated`].
#[derive(Debug, Clone)]
pub struct GpuRebuildCheck {
    pub offsets: Vec<[u32; 4]>,
    pub neigh: Vec<u32>,
    pub total_neigh: usize,
    pub lrf_centres: Vec<[f64; 3]>,
    pub lrf_phi0: Vec<f64>,
    pub lrf_phi20: Vec<[f32; 20]>,
}

/// Per-step GPU output returned by [`MetalPairs::finish_gpu_batch`].
#[derive(Debug, Clone)]
pub struct BatchStepResult {
    pub temperatures: Temperatures,
    pub energies: Option<FullGpuEnergies>,
    pub obs_x: Option<Vec<f64>>,
    pub trj_x: Option<Vec<f64>>,
    pub grms: f64,
}

/// Result of [`MetalPairs::finish_gpu_batch`].
pub struct BatchOutcome {
    pub steps: Vec<BatchStepResult>,
    pub tscale: (f64, f64),
    pub tscale_excl: f64,
    pub last_tfree: f64,
}

#[derive(Debug, Clone, PartialEq)]
struct LincsKey {
    len: usize,
    expansion_order: usize,
    rotations: usize,
    max_rotations: usize,
    tolerance: u64,
    atom_i: Vec<usize>,
    atom_j: Vec<usize>,
    target: Vec<u64>,
    inverse_mass: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq)]
struct SettleKey {
    scalars: [u64; 6],
    oxygens: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
struct IntegratorKey {
    scalars: [u64; 6],
    flags: [bool; 4],
    dofs: [i64; 4],
    mass: Vec<u64>,
    winv: Vec<u32>,
    excl: Vec<bool>,
    lincs: Option<LincsKey>,
    settle: Option<SettleKey>,
}

impl IntegratorKey {
    fn matches(&self, p: &IntegratorParams<'_>) -> bool {
        let scalars = [
            p.dt.to_bits(),
            p.tau_t.to_bits(),
            p.temp0.to_bits(),
            p.ekinmax.to_bits(),
            p.restraints.rwat.to_bits(),
            p.restraints.fk_wsphere.to_bits(),
        ];
        let flags = [
            p.separate_scaling,
            p.detail_temps,
            p.split_excl,
            p.excluded_thermostat == ExcludedThermostat::Separate,
        ];
        let dofs = [
            p.shake.ndegf,
            p.shake.ndegfree,
            p.shake.ndegfree_solute,
            p.shake.ndegfree_solvent,
        ];
        if self.scalars != scalars
            || self.flags != flags
            || self.dofs != dofs
            || self.mass.len() != p.mass.len()
            || self.winv.len() != p.shake.winv.len()
            || self.excl != p.excl
        {
            return false;
        }
        if !self
            .mass
            .iter()
            .zip(p.mass)
            .all(|(&a, &b)| a == b.to_bits())
            || !self
                .winv
                .iter()
                .zip(&p.shake.winv)
                .all(|(&a, &b)| a == b.to_bits())
        {
            return false;
        }
        match (&self.lincs, p.lincs.filter(|l| !l.is_empty())) {
            (None, None) => {}
            (Some(k), Some(l)) => {
                if k.len != l.len()
                    || k.expansion_order != l.expansion_order
                    || k.rotations != l.rotations
                    || k.max_rotations != l.max_rotations
                    || k.tolerance != l.tolerance.to_bits()
                    || k.atom_i != l.atom_i
                    || k.atom_j != l.atom_j
                    || k.target.len() != l.target.len()
                    || k.inverse_mass.len() != l.inverse_mass.len()
                    || !k
                        .target
                        .iter()
                        .zip(&l.target)
                        .all(|(&a, &b)| a == b.to_bits())
                    || !k
                        .inverse_mass
                        .iter()
                        .zip(&l.inverse_mass)
                        .all(|(&a, &b)| a == b.to_bits())
                {
                    return false;
                }
            }
            _ => return false,
        }
        match (&self.settle, p.settle.filter(|s| !s.oxygens.is_empty())) {
            (None, None) => {}
            (Some(k), Some(s)) => {
                let sc = [
                    s.mass_o.to_bits(),
                    s.mass_h.to_bits(),
                    s.distance_oh.to_bits(),
                    s.distance_hh.to_bits(),
                    s.radius_a().to_bits(),
                    s.radius_b().to_bits(),
                ];
                if k.scalars != sc || k.oxygens != s.oxygens {
                    return false;
                }
            }
            _ => return false,
        }
        true
    }

    fn new(p: &IntegratorParams<'_>) -> Self {
        Self {
            scalars: [
                p.dt.to_bits(),
                p.tau_t.to_bits(),
                p.temp0.to_bits(),
                p.ekinmax.to_bits(),
                p.restraints.rwat.to_bits(),
                p.restraints.fk_wsphere.to_bits(),
            ],
            flags: [
                p.separate_scaling,
                p.detail_temps,
                p.split_excl,
                p.excluded_thermostat == ExcludedThermostat::Separate,
            ],
            dofs: [
                p.shake.ndegf,
                p.shake.ndegfree,
                p.shake.ndegfree_solute,
                p.shake.ndegfree_solvent,
            ],
            mass: p.mass.iter().map(|v| v.to_bits()).collect(),
            winv: p.shake.winv.iter().map(|v| v.to_bits()).collect(),
            excl: p.excl.to_vec(),
            lincs: p.lincs.filter(|l| !l.is_empty()).map(|l| LincsKey {
                len: l.len(),
                expansion_order: l.expansion_order,
                rotations: l.rotations,
                max_rotations: l.max_rotations,
                tolerance: l.tolerance.to_bits(),
                atom_i: l.atom_i.clone(),
                atom_j: l.atom_j.clone(),
                target: l.target.iter().map(|v| v.to_bits()).collect(),
                inverse_mass: l.inverse_mass.iter().map(|v| v.to_bits()).collect(),
            }),
            settle: p
                .settle
                .filter(|s| !s.oxygens.is_empty())
                .map(|s| SettleKey {
                    scalars: [
                        s.mass_o.to_bits(),
                        s.mass_h.to_bits(),
                        s.distance_oh.to_bits(),
                        s.distance_hh.to_bits(),
                        s.radius_a().to_bits(),
                        s.radius_b().to_bits(),
                    ],
                    oxygens: s.oxygens.clone(),
                }),
        }
    }
}

struct PendingBatch {
    command: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    committed: Instant,
    steps: Vec<(i32, i32, bool)>, // (obs_slot, trj_slot, want_grms)
    with_bonded: bool,
    with_q: bool,
    with_wpol: bool,
    nsh: usize,
    rwat_bits: u64,
    fk_wsphere_bits: u64,
    gpu_rebuilds: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct ListTopoKey {
    tables_id: u64,
    natom: usize,
    nat_solute: usize,
    nwat: usize,
    ncgp_solute: usize,
    ng_total: usize,
    ntypes: usize,
    switch_atoms: bool,
    has_lrf: bool,
    rcpp: u64,
    rcpw: u64,
    rcww: u64,
    rc_lrf: Option<u64>,
    excl: Vec<bool>,
    is_q: Vec<bool>,
    ljcod: Vec<Vec<u8>>,
}

/// Static GPU topology tables and dynamic scratch buffers for on-GPU pair-list,
/// neighbour-table, and 20-component LRF multipole rebuilds (Increment 8).
struct GpuListState {
    bounds_pipe: Pipeline,
    ww_pipe: Pipeline,
    pp_pipe: Pipeline,
    pw_pipe: Pipeline,
    transpose_pipe: Pipeline,
    count_pipe: Pipeline,
    prefix_pipe: Pipeline,
    lrf_pipe: Pipeline,
    fill_pipe: Pipeline,
    bounds_width: usize,
    ww_width: usize,
    transpose_width: usize,
    count_width: usize,
    sol_groups: Shared<GpuSolGroup>,
    sol_group_atoms: Shared<u32>,
    sol_group_nonq: Shared<u32>,
    atom_sol_group: Shared<u32>,
    water_excl: Shared<u32>,
    atom_iac: Shared<u32>,
    ljcod_table: Shared<u32>,
    excl_near: Shared<[u32; 2]>,
    excl_long_offsets: Shared<u32>,
    excl_long_partners: Shared<u32>,
    p14_near: Shared<[u32; 2]>,
    p14_long_offsets: Shared<u32>,
    p14_long_partners: Shared<u32>,
    sol_bounds: Shared<GpuGroupBound>,
    pp_near: Shared<u32>,
    pp_field: Shared<u32>,
    pw_near: Shared<u32>,
    pw_field: Shared<u32>,
    wp_near: Shared<u32>,
    wp_field: Shared<u32>,
    ww_near: Shared<u32>,
    ww_field: Shared<u32>,
    atom_counts: Shared<[u32; 2]>,
    total_neigh: Shared<u32>,
    uniforms: Shared<ListUniforms>,
    uni: ListUniforms,
    key: Option<ListTopoKey>,
    active: bool,
    neigh_cap_pinned: bool,
}

/// GPU-resident integrator, constraint, thermostat, and batch snapshot state (Increment 7).
struct GpuResident {
    reduce_obs_pipe: Pipeline,
    leap_frog_pipe: Pipeline,
    lincs_pipe: Pipeline,
    lincs_single_pipe: Pipeline,
    lincs_star2_pipe: Pipeline,
    lincs_star3_pipe: Pipeline,
    lincs_small_pipe: Pipeline,
    settle_pipe: Pipeline,
    vel_ekin_pipe: Pipeline,
    temp_update_pipe: Pipeline,
    lincs_width: usize,
    lincs_single_width: usize,
    lincs_star2_width: usize,
    lincs_star3_width: usize,
    lincs_small_width: usize,
    settle_width: usize,
    atom_meta: Shared<AtomMeta>,
    x_old_hi: Shared<[f32; 4]>,
    x_old_lo: Shared<[f32; 4]>,
    v_hi: Shared<[f32; 4]>,
    v_lo: Shared<[f32; 4]>,
    thermo_state: Shared<GpuThermoState>,
    batch_error_flag: Shared<u32>,
    int_uniforms: Shared<IntegratorUniforms>,
    int_uni: IntegratorUniforms,
    step_wpol_unis: Shared<WpolUniformSlot>,
    step_int_unis: Shared<StepIntUniform>,
    ke_tg: Shared<[f32; 8]>,
    grms_tg: Shared<[f32; 2]>,
    step_temps: Shared<GpuStepTemp>,
    snap_x_hi: Option<Shared<[f32; 4]>>,
    snap_x_lo: Option<Shared<[f32; 4]>>,
    dummy_f32_4: Shared<[f32; 4]>,
    dummy_f32_8: Shared<[f32; 8]>,
    snap_energies: Shared<GpuObsEnergies>,
    lincs_comps: Shared<GpuLincsComp>,
    lincs_atoms: Shared<GpuLincsAtom>,
    lincs_constrs: Shared<GpuLincsConstr>,
    lincs_coups: Shared<GpuLincsCoup>,
    lincs_uniforms: Shared<LincsUniforms>,
    n_lincs_comps: usize,
    n_lincs_single: usize,
    n_lincs_star2: usize,
    n_lincs_star3: usize,
    lincs_all_small: bool,
    settle_oxygens: Shared<u32>,
    settle_uniforms: Shared<SettleUniforms>,
    n_settle_waters: usize,
    key: Option<IntegratorKey>,
    active: bool,
    state_resident: bool,
    last_downloaded_x: Vec<f64>,
    last_downloaded_v: Vec<f64>,
    last_downloaded_thermo: Option<[u64; 6]>,
    pending_batch: Option<PendingBatch>,
}

/// GPU pair kernels (plus Gapsys Q-pair, solute bonded, full-force, and
/// GPU-resident integrator kernels) for one system. See the module documentation.
pub struct MetalPairs {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Pipeline,
    pipeline_grad: Pipeline,
    pipeline_fast_sol_en: Pipeline,
    pipeline_fast_wat_en: Pipeline,
    pipeline_fast_sol_grad: Pipeline,
    pipeline_fast_wat_grad: Pipeline,
    fast_kernels: bool,
    bonded_pipeline: Pipeline,
    bonded_pipeline_en: Pipeline,
    bonded_reduce: Pipeline,
    atoms: Shared<AtomRecord>,
    atoms_f4: Shared<[f32; 4]>,
    atom_typ: Shared<u16>,
    offsets: Shared<[u32; 4]>,
    neigh: Shared<u32>,
    lj: Shared<[f32; 2]>,
    out: Shared<[f32; 16]>,
    out_grad: Shared<[f32; 8]>,
    uniforms: Shared<Uniforms>,
    q: QState,
    bonded: Option<MetalBonded>,
    full: FullState,
    resident: GpuResident,
    lists: GpuListState,
    pending: Option<Pending>,
    natom: usize,
    nat_solute: usize,
    origin: [f64; 3],
    /// Per atom: charge and type for the main table, and for the
    /// water–water table.
    params: Vec<[(f32, u32); 2]>,
    /// What the parameters were derived from ([`Self::sync`]).
    key: Key,
    /// f64 values of the LJ table (for [`Self::reference`]).
    lj64: Vec<[f64; 2]>,
    uni: Uniforms,
    el14: f64,
    three_atom: bool,
    width: usize,
    width_grad: usize,
    width_fast_sol_en: usize,
    width_fast_wat_en: usize,
    width_fast_sol_grad: usize,
    width_fast_wat_grad: usize,
    bonded_width: usize,
    bonded_reduce_width: usize,
    pub stats: Stats,
}

// SAFETY: `MetalPairs` may move to another thread. Apple documents
// `MTLDevice`, `MTLCommandQueue`, `MTLBuffer` and `MTLComputePipelineState`
// as thread-safe objects; a `MTLCommandBuffer` is not safe for concurrent
// use, but moving it is: the pending command buffer is only touched
// through `&mut self` (`submit`, `finish`), so one thread at a time uses
// it. The shared buffer memory is accessed only through `Shared`, under
// the rules stated there. `Sync` is not implemented.
#[allow(unsafe_code)]
unsafe impl Send for MetalPairs {}

impl std::fmt::Debug for MetalPairs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalPairs")
            .field("device", &self.device_name())
            .field("natom", &self.natom)
            .finish()
    }
}

/// The f64 evaluation of the neighbour table (the same terms the GPU sums,
/// with f64 positions and coefficients), with the absolute sums the error
/// bounds of `docs/metal.md` need.
#[derive(Debug, Clone, Default)]
pub struct Reference {
    /// Gradient of the GPU terms.
    pub gradient: Vec<f64>,
    /// Per gradient component: `S_k = Σ (|V_el| + 12|V_a| + 6|V_b|)·r⁻²·|dx_c|`.
    pub abs: Vec<f64>,
    /// `Σ_pairs Σ_c 2·t²` (each pair acts on two atoms).
    pub squares: f64,
    /// `E_pp`, `E_pw`, `E_ww` as `(el, vdw)`.
    pub energies: [f64; 6],
    /// Per energy: `Σ|V_el|`, or `Σ(|V_a| + |V_b|)`.
    pub energy_abs: [f64; 6],
}

/// The f64 reference bounds for the GPU's Gapsys Q-pair terms (`docs/metal-12x.md`,
/// Increments 1 & 5).
#[derive(Debug, Clone, Default)]
pub struct QReference {
    /// Per gradient component: `S_k = Σ λ_s · (F_el + F_rep + F_att) · |dx_c|`.
    pub abs: Vec<f64>,
    /// `Σ_pairs Σ_s Σ_c 2·t²` (each pair acts on two atoms).
    pub squares: f64,
    /// Number of active `(pair, state)` evaluations inside a soft radius (`r_lj` or `r_q`).
    pub soft_count: usize,
}

/// The data [`MetalPairs`] copies from the system: per atom charge and
/// type (main and water–water table), the f64 LJ tables and the uniforms.
/// Rebuilt from `sp` and `sv` when their [`Key`] changes
/// ([`MetalPairs::sync`], before every force call), so the GPU never uses
/// stale parameters.
#[derive(Debug, Clone, PartialEq)]
struct Tables {
    params: Vec<[(f32, u32); 2]>,
    lj64: Vec<[f64; 2]>,
    uni: Uniforms,
    el14: f64,
}

/// Everything [`Tables::new`] reads, in a form that is compared before
/// every force call without allocating: the identity of `sp`'s derived
/// tables (per-atom charge and type, mixed LJ factors) and the public
/// fields read beside them (as bits, so that a NaN compares equal to
/// itself).
#[derive(Debug, Clone, PartialEq)]
struct Key {
    scalars: KeyScalars,
    ljcod: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct KeyScalars {
    tables_id: u64,
    el14: u64,
    geometric: bool,
    three_atom: bool,
    spc_zero_h_lj: bool,
    /// Lengths of `iac` and `crg`, types, solute atoms, waters.
    counts: [usize; 5],
    /// Geometric rule: the first water's types and charges, `crg_ow`, `crg_hw`.
    water_types: [usize; 3],
    water_charges: [u32; 5],
}

impl Key {
    fn scalars(sp: &SolutePairs, sv: &Solvent, three_atom: bool) -> KeyScalars {
        let ns = sv.nat_solute;
        let (mut water_types, mut water_charges) = ([0; 3], [0; 5]);
        if sp.geometric && sv.nwat > 0 {
            for a in 0..3 {
                water_types[a] = sp.iac[ns + a];
                water_charges[a] = sp.crg[ns + a].to_bits();
            }
            water_charges[3] = sv.crg_ow.to_bits();
            water_charges[4] = sv.crg_hw.to_bits();
        }
        KeyScalars {
            tables_id: sp.tables_id(),
            el14: sp.el14_scale.to_bits(),
            geometric: sp.geometric,
            three_atom,
            spc_zero_h_lj: !three_atom && sv.pw_spc_zero_h_lj(sp),
            counts: [sp.iac.len(), sp.crg.len(), sp.avdw.len(), ns, sv.nwat],
            water_types,
            water_charges,
        }
    }

    fn new(sp: &SolutePairs, sv: &Solvent, three_atom: bool) -> Key {
        Key {
            scalars: Self::scalars(sp, sv, three_atom),
            ljcod: sp.ljcod.clone(),
        }
    }

    fn matches(&self, sp: &SolutePairs, sv: &Solvent, three_atom: bool) -> bool {
        self.scalars == Self::scalars(sp, sv, three_atom) && self.ljcod == sp.ljcod
    }
}

impl Tables {
    fn new(sp: &SolutePairs, sv: &Solvent, three_atom: bool) -> Result<Tables, String> {
        let natom = sp.iac.len();
        let ns = sv.nat_solute;
        // The kernel's 32-bit index arithmetic (16 output words per lane).
        assert!(natom * LANES < 1 << 27, "Metal: too many atoms");
        if sp.crg.len() != natom || sp.atoms.len() != natom || ns > natom {
            return Err("Metal: inconsistent per-atom tables".into());
        }
        let nt = sp.avdw.len();
        // Main table: per (type, type, LJ code) the coefficients of
        // `V_a = c12·r⁻¹²`, `V_b = c6·r⁻⁶` as the CPU kernels form them.
        let entry = |ti: usize, tj: usize, code: u8| sp.mixed(ti as u32, tj as u32, code);
        let mut lj64 = Vec::with_capacity(3 * nt * nt + nt * nt);
        for ti in 0..nt {
            for tj in 0..nt {
                for code in 1..=3 {
                    lj64.push(entry(ti, tj, code));
                }
            }
        }
        // Water–water table and parameters. Arithmetic rule (`nonbon2_ww`):
        // every atom's own charge and type, LJ code from the types.
        // Geometric rule: the first water's types by position in the
        // molecule; SPC (`nonbond_ww_spc`) has `crg_ow`/`crg_hw` and LJ on
        // O–O only, the three-atom kernel all nine LJ pairs.
        let ww_base = lj64.len();
        let mut params: Vec<[(f32, u32); 2]> = (0..natom)
            .map(|i| [(sp.atoms[i].crg, sp.atoms[i].typ); 2])
            .collect();
        let ww_nt = if sp.geometric { 3 } else { nt };
        if sp.geometric {
            if sv.nwat > 0 {
                let t = [sp.iac[ns], sp.iac[ns + 1], sp.iac[ns + 2]];
                let q = if three_atom {
                    [sp.crg[ns], sp.crg[ns + 1], sp.crg[ns + 2]]
                } else {
                    [sv.crg_ow, sv.crg_hw, sv.crg_hw]
                };
                for a in 0..3 {
                    for b in 0..3 {
                        let (lo, hi) = (t[a.min(b)], t[a.max(b)]);
                        lj64.push(if three_atom || (a == 0 && b == 0) {
                            entry(lo, hi, sp.ljcod[lo][hi])
                        } else {
                            [0.0; 2]
                        });
                    }
                }
                for i in ns..natom {
                    let a = (i - ns) % 3;
                    params[i][1] = (q[a], a as u32);
                }
            } else {
                lj64.resize(ww_base + 9, [0.0; 2]);
            }
        } else {
            for ti in 0..nt {
                for tj in 0..nt {
                    lj64.push(entry(ti, tj, sp.ljcod[ti][tj]));
                }
            }
        }
        let spc_water_zero_h_lj = if !three_atom && sv.pw_spc_zero_h_lj(sp) && sv.nwat > 0 {
            let o_typ = params[ns][1].1;
            let o_main_typ = params[ns][0].1;
            let h1_typ = params[ns + 1][1].1;
            let h2_typ = params[ns + 2][1].1;
            let o_main_q = params[ns][0].0;
            let h1_main_q = params[ns + 1][0].0;
            let h2_main_q = params[ns + 2][0].0;
            let o_ww_q = params[ns][1].0;
            let h1_ww_q = params[ns + 1][1].0;
            let h2_ww_q = params[ns + 2][1].0;
            let th1 = sp.iac[ns + 1];
            let th2 = sp.iac[ns + 2];
            let all_waters_match = (0..sv.nwat).all(|w| {
                let o = ns + 3 * w;
                params[o][0].1 == o_main_typ
                    && params[o][1].1 == o_typ
                    && params[o + 1][1].1 == h1_typ
                    && params[o + 2][1].1 == h2_typ
                    && params[o][0].0 == o_main_q
                    && params[o + 1][0].0 == h1_main_q
                    && params[o + 2][0].0 == h2_main_q
                    && params[o][1].0 == o_ww_q
                    && params[o + 1][1].0 == h1_ww_q
                    && params[o + 2][1].0 == h2_ww_q
            });
            let ww_h_zero = [o_typ, h1_typ, h2_typ].iter().all(|&a| {
                [o_typ, h1_typ, h2_typ].iter().all(|&b| {
                    (a == o_typ && b == o_typ)
                        || lj64[ww_base + a as usize * ww_nt + b as usize] == [0.0, 0.0]
                })
            });
            let sol_h_no14 = (0..nt).all(|ti| sp.ljcod[ti][th1] != 3 && sp.ljcod[ti][th2] != 3);
            u32::from(all_waters_match && ww_h_zero && sol_h_no14)
        } else {
            0
        };
        let uni = Uniforms {
            natom: natom as u32,
            nat_solute: ns as u32,
            nt: nt as u32,
            ww_base: ww_base as u32,
            ww_nt: ww_nt as u32,
            el14: sp.el14_scale as f32,
            spc_water_zero_h_lj,
            pad: 0,
        };
        // The kernel indexes the LJ table by these types without checks.
        if let Some(i) = (0..natom).find(|&i| params[i][0].1 as usize >= nt) {
            return Err(format!(
                "Metal: atom {i} has type {} beyond the {nt} types",
                params[i][0].1
            ));
        }
        if let Some(i) = (ns..natom).find(|&i| params[i][1].1 as usize >= ww_nt) {
            return Err(format!(
                "Metal: water atom {i} has a water type beyond {ww_nt}"
            ));
        }
        Ok(Tables {
            params,
            lj64,
            uni,
            el14: sp.el14_scale,
        })
    }
}

impl MetalPairs {
    /// Compiles the kernel and stores the static data: charges, types and
    /// LJ tables of `sp` and the water parameters Q's kernels use
    /// (`three_atom`: `solvent_type 1` with the geometric rule). `origin`
    /// is the local origin of the f32 positions (the sphere centre).
    pub fn new(
        sp: &SolutePairs,
        sv: &Solvent,
        three_atom: bool,
        origin: [f64; 3],
    ) -> Result<MetalPairs, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("Metal: no GPU device available")?;
        let queue = device
            .newCommandQueue()
            .ok_or("Metal: cannot create a command queue")?;
        let options = MTLCompileOptions::new();
        // `mathMode` and `mathFloatingPointFunctions` exist from macOS 15 on;
        // without them IEEE semantics cannot be requested, so refuse.
        if !options.respondsToSelector(objc2::sel!(setMathMode:))
            || !options.respondsToSelector(objc2::sel!(setMathFloatingPointFunctions:))
        {
            return Err(
                "Metal: this macOS has no MTLCompileOptions.mathMode (needs macOS 15 \
                        or later); the Metal path cannot disable fast math here"
                    .into(),
            );
        }
        // IEEE semantics: the compensated sums and the exact antisymmetry
        // of the two evaluations of a pair depend on them.
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let compile_variant = |want_energies: bool| -> Result<Pipeline, String> {
            let source = format!(
                "#define LANES {LANES}u\n#define WANT_ENERGIES {}\n{SHADER}",
                usize::from(want_energies)
            );
            let library = device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
                .map_err(|e| {
                    format!(
                        "Metal: shader compilation failed: {}",
                        e.localizedDescription()
                    )
                })?;
            let function = library
                .newFunctionWithName(&NSString::from_str("pair_forces"))
                .ok_or("Metal: kernel function not found")?;
            device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| {
                    format!(
                        "Metal: pipeline creation failed: {}",
                        e.localizedDescription()
                    )
                })
        };
        let pipeline = compile_variant(true)?;
        let pipeline_grad = compile_variant(false)?;
        let compile_fast_pair = |want_energies: bool| -> Result<(Pipeline, Pipeline), String> {
            let source = format!(
                "#define WANT_ENERGIES {}\n#define SOL_LANES {SOL_FAST_LANES}u\n#define WAT_LANES {WAT_FAST_LANES}u\n{PAIR_FAST_SHADER}",
                usize::from(want_energies)
            );
            let library = device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
                .map_err(|e| {
                    format!(
                        "Metal: fast pair shader compilation failed: {}",
                        e.localizedDescription()
                    )
                })?;
            let sol_fn = library
                .newFunctionWithName(&NSString::from_str("pair_solute_fast"))
                .ok_or("Metal: `pair_solute_fast` kernel function not found")?;
            let wat_fn = library
                .newFunctionWithName(&NSString::from_str("pair_water_fast"))
                .ok_or("Metal: `pair_water_fast` kernel function not found")?;
            let sol_pipe = device
                .newComputePipelineStateWithFunction_error(&sol_fn)
                .map_err(|e| {
                    format!(
                        "Metal: `pair_solute_fast` pipeline creation failed: {}",
                        e.localizedDescription()
                    )
                })?;
            let wat_pipe = device
                .newComputePipelineStateWithFunction_error(&wat_fn)
                .map_err(|e| {
                    format!(
                        "Metal: `pair_water_fast` pipeline creation failed: {}",
                        e.localizedDescription()
                    )
                })?;
            Ok((sol_pipe, wat_pipe))
        };
        let (pipeline_fast_sol_en, pipeline_fast_wat_en) = compile_fast_pair(true)?;
        let (pipeline_fast_sol_grad, pipeline_fast_wat_grad) = compile_fast_pair(false)?;
        let compile_pipe = |library: &ProtocolObject<dyn MTLLibrary>,
                            kind: &str,
                            name: &str|
         -> Result<Pipeline, String> {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| format!("Metal: {kind} kernel function `{name}` not found"))?;
            device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| {
                    format!(
                        "Metal: {kind} pipeline `{name}` creation failed: {}",
                        e.localizedDescription()
                    )
                })
        };
        let q_lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(Q_SHADER), Some(&options))
            .map_err(|e| {
                format!(
                    "Metal: Q-pair shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let qp_pipe = compile_pipe(&q_lib, "Q-pair", "qp_forces_gapsys")?;
        let qp_q_pipe = compile_pipe(&q_lib, "Q-pair", "qp_q_forces_gapsys")?;
        let qw_pipe = compile_pipe(&q_lib, "Q-pair", "qw_forces_gapsys")?;
        let qw_q_pipe = compile_pipe(&q_lib, "Q-pair", "qw_q_forces_gapsys")?;
        let q_reduce_pipe = compile_pipe(&q_lib, "Q-pair", "q_reduce_gapsys")?;

        let bonded_src_grad = format!("#define WANT_ENERGIES 0\n{BONDED_SHADER}");
        let bonded_lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(&bonded_src_grad),
                Some(&options),
            )
            .map_err(|e| {
                format!(
                    "Metal: bonded shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let bonded_pipeline = compile_pipe(&bonded_lib, "bonded", "bonded_terms")?;
        let bonded_reduce = compile_pipe(&bonded_lib, "bonded", "bonded_reduce")?;

        let bonded_src_en = format!("#define WANT_ENERGIES 1\n{BONDED_SHADER}");
        let bonded_lib_en = device
            .newLibraryWithSource_options_error(&NSString::from_str(&bonded_src_en), Some(&options))
            .map_err(|e| {
                format!(
                    "Metal: bonded energy shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let bonded_pipeline_en = compile_pipe(&bonded_lib_en, "bonded", "bonded_terms")?;

        let full_src_grad =
            format!("#define LANES {LANES}u\n#define WANT_ENERGIES 0\n{FULL_SHADER}");
        let full_lib_grad = device
            .newLibraryWithSource_options_error(&NSString::from_str(&full_src_grad), Some(&options))
            .map_err(|e| {
                format!(
                    "Metal: full-force shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let aux_pipe = compile_pipe(&full_lib_grad, "full", "aux_terms")?;
        let wpol_shells_pipe = compile_pipe(&full_lib_grad, "full", "watpol_shells")?;
        let combine_pipe_grad = compile_pipe(&full_lib_grad, "full", "combine_forces")?;
        let combine_leap_pipe = compile_pipe(&full_lib_grad, "full", "combine_and_leap_grad")?;

        let full_src_en = format!("#define LANES {LANES}u\n#define WANT_ENERGIES 1\n{FULL_SHADER}");
        let full_lib_en = device
            .newLibraryWithSource_options_error(&NSString::from_str(&full_src_en), Some(&options))
            .map_err(|e| {
                format!(
                    "Metal: full-force energy shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let combine_pipe_en = compile_pipe(&full_lib_en, "full", "combine_forces")?;

        let resident_lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(RESIDENT_SHADER),
                Some(&options),
            )
            .map_err(|e| {
                format!(
                    "Metal: resident integrator shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let reduce_obs_pipe = compile_pipe(&resident_lib, "resident", "reduce_obs_energies")?;
        let leap_frog_pipe = compile_pipe(&resident_lib, "resident", "leap_frog_save")?;
        let lincs_pipe = compile_pipe(&resident_lib, "resident", "lincs_components")?;
        let lincs_single_pipe = compile_pipe(&resident_lib, "resident", "lincs_single_components")?;
        let lincs_star2_pipe = compile_pipe(&resident_lib, "resident", "lincs_star2_components")?;
        let lincs_star3_pipe = compile_pipe(&resident_lib, "resident", "lincs_star3_components")?;
        let lincs_small_pipe = compile_pipe(&resident_lib, "resident", "lincs_small_components")?;
        let settle_pipe = compile_pipe(&resident_lib, "resident", "settle_waters")?;
        let vel_ekin_pipe = compile_pipe(&resident_lib, "resident", "vel_and_ekin")?;
        let temp_update_pipe = compile_pipe(&resident_lib, "resident", "temp_update")?;

        let rebuild_lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(REBUILD_SHADER), Some(&options))
            .map_err(|e| {
                format!(
                    "Metal: GPU list/LRF rebuild shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let bounds_pipe = compile_pipe(&rebuild_lib, "rebuild", "rebuild_group_bounds")?;
        let ww_pipe = compile_pipe(&rebuild_lib, "rebuild", "rebuild_ww_shells")?;
        let pp_pipe = compile_pipe(&rebuild_lib, "rebuild", "rebuild_pp_shells")?;
        let pw_pipe = compile_pipe(&rebuild_lib, "rebuild", "rebuild_pw_shells")?;
        let transpose_pipe = compile_pipe(&rebuild_lib, "rebuild", "transpose_pw_to_wp")?;
        let count_pipe = compile_pipe(&rebuild_lib, "rebuild", "count_neigh")?;
        let prefix_pipe = compile_pipe(&rebuild_lib, "rebuild", "prefix_sum_offsets")?;
        let lrf_fast_lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(LRF_FAST_SHADER),
                Some(&options),
            )
            .map_err(|e| {
                format!(
                    "Metal: fast LRF rebuild shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let lrf_pipe = compile_pipe(&lrf_fast_lib, "rebuild", "build_lrf_fields_fast")?;
        let fill_pipe = compile_pipe(&rebuild_lib, "rebuild", "fill_neigh")?;

        assert!(
            bonded_pipeline_en.maxTotalThreadsPerThreadgroup() >= 256
                && wpol_shells_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && combine_pipe_en.maxTotalThreadsPerThreadgroup() >= 256
                && leap_frog_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && vel_ekin_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && pp_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && pw_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && prefix_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && lrf_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qp_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qp_q_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qw_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qw_q_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && qp_q_pipe.threadExecutionWidth() == 32
                && qw_q_pipe.threadExecutionWidth() == 32
                && pp_pipe.threadExecutionWidth() == 32
                && pw_pipe.threadExecutionWidth() == 32
                && lrf_pipe.threadExecutionWidth() == 32
                && fill_pipe.threadExecutionWidth() == 32
                && pipeline_fast_sol_en.threadExecutionWidth() == 32
                && pipeline_fast_wat_en.threadExecutionWidth() == 32
                && pipeline_fast_sol_grad.threadExecutionWidth() == 32
                && pipeline_fast_wat_grad.threadExecutionWidth() == 32,
            "Metal: GPU threadgroup or SIMD-width limit incompatible with rebuild kernels"
        );

        let width = pipeline.threadExecutionWidth().max(1);
        let width_grad = pipeline_grad.threadExecutionWidth().max(1);
        let width_fast_sol_en = pipeline_fast_sol_en.threadExecutionWidth().max(1);
        let width_fast_wat_en = pipeline_fast_wat_en.threadExecutionWidth().max(1);
        let width_fast_sol_grad = pipeline_fast_sol_grad.threadExecutionWidth().max(1);
        let width_fast_wat_grad = pipeline_fast_wat_grad.threadExecutionWidth().max(1);
        let bonded_width = bonded_pipeline.threadExecutionWidth().max(1);
        let bonded_reduce_width = bonded_reduce.threadExecutionWidth().max(1);
        let aux_width = aux_pipe.threadExecutionWidth().max(1);
        let combine_grad_width = combine_pipe_grad.threadExecutionWidth().max(1);
        let combine_leap_width = combine_leap_pipe.threadExecutionWidth().max(1);
        let lincs_width = lincs_pipe.threadExecutionWidth().max(1);
        let lincs_single_width = lincs_single_pipe.threadExecutionWidth().max(1);
        let lincs_star2_width = lincs_star2_pipe.threadExecutionWidth().max(1);
        let lincs_star3_width = lincs_star3_pipe.threadExecutionWidth().max(1);
        let lincs_small_width = lincs_small_pipe.threadExecutionWidth().max(1);
        let settle_width = settle_pipe.threadExecutionWidth().max(1);
        let bounds_width = bounds_pipe.threadExecutionWidth().max(1);
        let ww_width = ww_pipe.threadExecutionWidth().max(1);
        let transpose_width = transpose_pipe.threadExecutionWidth().max(1);
        let count_width = count_pipe.threadExecutionWidth().max(1);

        let Tables {
            params,
            lj64,
            uni,
            el14,
        } = Tables::new(sp, sv, three_atom)?;
        let (natom, ns) = (uni.natom as usize, uni.nat_solute as usize);
        let key = Key::new(sp, sv, three_atom);
        let mut lj = Shared::<[f32; 2]>::new(&device, lj64.len())?;
        for (o, e) in lj.as_mut_slice().iter_mut().zip(&lj64) {
            *o = [e[0] as f32, e[1] as f32];
        }
        let mut uniforms = Shared::<Uniforms>::new(&device, 1)?;
        uniforms.as_mut_slice()[0] = uni;
        let q_uni = QUniforms {
            natom: natom as u32,
            ..QUniforms::default()
        };
        let mut q_uniforms = Shared::<QUniforms>::new(&device, 1)?;
        q_uniforms.as_mut_slice()[0] = q_uni;
        let q = QState {
            qp_pipe,
            qp_q_pipe,
            qw_pipe,
            qw_q_pipe,
            q_reduce_pipe,
            q_out: Shared::new(&device, natom)?,
            qp_qstates: Shared::new(&device, 1)?,
            qp_lj: Shared::new(&device, 1)?,
            qp_soft: Shared::new(&device, 1)?,
            qp_partners: Shared::new(&device, 1)?,
            qp_part: Shared::new(&device, 1)?,
            qw_qstates: Shared::new(&device, 1)?,
            qw_h_lj: Shared::new(&device, 1)?,
            qw_h_soft: Shared::new(&device, 1)?,
            qw_atoms: Shared::new(&device, 1)?,
            qw_part: Shared::new(&device, 1)?,
            q_reduce_atoms: Shared::new(&device, 1)?,
            q_reduce_slots: Shared::new(&device, 1)?,
            uniforms: q_uniforms,
            uni: q_uni,
            host_qp_partners: Vec::new(),
            host_qw_waters: Vec::new(),
            cpu_qp_fallback_len: 0,
            list_gen: 0,
            key: None,
            active: false,
        };
        let nwat = (natom - ns) / 3;
        let combine_num_tg = natom.div_ceil(256);
        let full = FullState {
            aux_pipe,
            wpol_shells_pipe,
            combine_pipe_grad,
            combine_leap_pipe,
            combine_pipe_en,
            f_tot: Shared::new(&device, natom)?,
            nonfinite_flag: Shared::new(&device, 1)?,
            tg_energies: Shared::new(&device, combine_num_tg.max(1))?,
            combine_uniforms: Shared::new(&device, 1)?,
            dummy_u32: Shared::new(&device, 1)?,
            dummy_f32_3: Shared::new(&device, 1)?,
            lrf: LrfState {
                atom_group: Shared::new(&device, natom)?,
                centre: Shared::new(&device, 1)?,
                phi: Shared::new(&device, 20)?,
                has_lrf: false,
                key: None,
                topo_key: None,
            },
            fix: FixState {
                fix_atoms: Shared::new(&device, natom)?,
                xwcent_hi: [0.0; 3],
                xwcent_lo: [0.0; 3],
                fk_wsphere: 0.0,
                dwmz: 0.0,
                awmz: 0.0,
                key: None,
            },
            aux: AuxState {
                qqs: Shared::new(&device, 1)?,
                poses: Shared::new(&device, 1)?,
                dists: Shared::new(&device, 1)?,
                angles: Shared::new(&device, 1)?,
                walls: Shared::new(&device, 1)?,
                slots: Shared::new(&device, 1)?,
                atom_offsets: Shared::new(&device, natom + 1)?,
                atom_slots: Shared::new(&device, 1)?,
                uniforms: Shared::new(&device, 1)?,
                uni: AuxUniforms::default(),
                key: None,
            },
            wpol: WpolState {
                shells: Shared::new(&device, 16)?,
                out: Shared::new(&device, (3 * nwat).max(1))?,
                uniforms: Shared::new(&device, 1)?,
                last_shells: Vec::new(),
            },
            combine_num_tg,
            aux_width,
            combine_grad_width,
            combine_leap_width,
        };
        let resident = GpuResident {
            reduce_obs_pipe,
            leap_frog_pipe,
            lincs_pipe,
            lincs_single_pipe,
            lincs_star2_pipe,
            lincs_star3_pipe,
            lincs_small_pipe,
            settle_pipe,
            vel_ekin_pipe,
            temp_update_pipe,
            lincs_width,
            lincs_single_width,
            lincs_star2_width,
            lincs_star3_width,
            lincs_small_width,
            settle_width,
            atom_meta: Shared::new(&device, natom)?,
            x_old_hi: Shared::new(&device, natom)?,
            x_old_lo: Shared::new(&device, natom)?,
            v_hi: Shared::new(&device, natom)?,
            v_lo: Shared::new(&device, natom)?,
            thermo_state: Shared::new(&device, 1)?,
            batch_error_flag: Shared::new(&device, 1)?,
            int_uniforms: Shared::new(&device, 1)?,
            int_uni: IntegratorUniforms::default(),
            step_wpol_unis: Shared::new(&device, MAX_BATCH_STEPS)?,
            step_int_unis: Shared::new(&device, MAX_BATCH_STEPS)?,
            ke_tg: Shared::new(&device, combine_num_tg.max(1))?,
            grms_tg: Shared::new(&device, combine_num_tg.max(1))?,
            step_temps: Shared::new(&device, MAX_BATCH_STEPS)?,
            snap_x_hi: None,
            snap_x_lo: None,
            dummy_f32_4: Shared::new(&device, 1)?,
            dummy_f32_8: Shared::new(&device, 1)?,
            snap_energies: Shared::new(&device, MAX_BATCH_SNAPS)?,
            lincs_comps: Shared::new(&device, 1)?,
            lincs_atoms: Shared::new(&device, 1)?,
            lincs_constrs: Shared::new(&device, 1)?,
            lincs_coups: Shared::new(&device, 1)?,
            lincs_uniforms: Shared::new(&device, 1)?,
            n_lincs_comps: 0,
            n_lincs_single: 0,
            n_lincs_star2: 0,
            n_lincs_star3: 0,
            lincs_all_small: false,
            settle_oxygens: Shared::new(&device, 1)?,
            settle_uniforms: Shared::new(&device, 1)?,
            n_settle_waters: 0,
            key: None,
            active: false,
            state_resident: false,
            last_downloaded_x: Vec::new(),
            last_downloaded_v: Vec::new(),
            last_downloaded_thermo: None,
            pending_batch: None,
        };
        let lists = GpuListState {
            bounds_pipe,
            ww_pipe,
            pp_pipe,
            pw_pipe,
            transpose_pipe,
            count_pipe,
            prefix_pipe,
            lrf_pipe,
            fill_pipe,
            bounds_width,
            ww_width,
            transpose_width,
            count_width,
            sol_groups: Shared::new(&device, 1)?,
            sol_group_atoms: Shared::new(&device, 1)?,
            sol_group_nonq: Shared::new(&device, 1)?,
            atom_sol_group: Shared::new(&device, 1)?,
            water_excl: Shared::new(&device, 1)?,
            atom_iac: Shared::new(&device, 1)?,
            ljcod_table: Shared::new(&device, 1)?,
            excl_near: Shared::new(&device, 1)?,
            excl_long_offsets: Shared::new(&device, 1)?,
            excl_long_partners: Shared::new(&device, 1)?,
            p14_near: Shared::new(&device, 1)?,
            p14_long_offsets: Shared::new(&device, 1)?,
            p14_long_partners: Shared::new(&device, 1)?,
            sol_bounds: Shared::new(&device, 1)?,
            pp_near: Shared::new(&device, 1)?,
            pp_field: Shared::new(&device, 1)?,
            pw_near: Shared::new(&device, 1)?,
            pw_field: Shared::new(&device, 1)?,
            wp_near: Shared::new(&device, 1)?,
            wp_field: Shared::new(&device, 1)?,
            ww_near: Shared::new(&device, 1)?,
            ww_field: Shared::new(&device, 1)?,
            atom_counts: Shared::new(&device, natom)?,
            total_neigh: Shared::new(&device, 1)?,
            uniforms: Shared::new(&device, 1)?,
            uni: ListUniforms::default(),
            key: None,
            active: false,
            neigh_cap_pinned: false,
        };
        let mut pairs = MetalPairs {
            atoms: Shared::new(&device, 2 * natom)?,
            atoms_f4: Shared::new(&device, 2 * natom)?,
            atom_typ: Shared::new(&device, 2 * natom)?,
            offsets: Shared::new(&device, natom)?,
            neigh: Shared::new(&device, 1 << 16)?,
            out: Shared::new(&device, natom)?,
            out_grad: Shared::new(&device, natom)?,
            pipeline_grad,
            pipeline_fast_sol_en,
            pipeline_fast_wat_en,
            pipeline_fast_sol_grad,
            pipeline_fast_wat_grad,
            fast_kernels: true,
            bonded_pipeline,
            bonded_pipeline_en,
            bonded_reduce,
            lj,
            uniforms,
            q,
            bonded: None,
            full,
            resident,
            lists,
            device,
            queue,
            pipeline,
            pending: None,
            natom,
            nat_solute: ns,
            origin,
            params,
            key,
            lj64,
            uni,
            el14,
            three_atom,
            width,
            width_grad,
            width_fast_sol_en,
            width_fast_wat_en,
            width_fast_sol_grad,
            width_fast_wat_grad,
            bonded_width,
            bonded_reduce_width,
            stats: Stats::default(),
        };
        pairs.write_params();
        Ok(pairs)
    }

    /// Charges and types into the atom records (the positions follow at
    /// every [`Self::submit`]). The water–water copy of a solute atom is
    /// never read by the kernel and stays zero.
    fn write_params(&mut self) {
        let (n, ns) = (self.natom, self.nat_solute);
        let (main, water) = self.atoms.as_mut_slice().split_at_mut(n);
        let (f4_main, f4_water) = self.atoms_f4.as_mut_slice().split_at_mut(n);
        let (typ_main, typ_water) = self.atom_typ.as_mut_slice().split_at_mut(n);
        for (i, &[(q, typ), (qw, typw)]) in self.params.iter().enumerate() {
            (main[i].q, main[i].typ) = (q, typ);
            f4_main[i][3] = q;
            typ_main[i] = typ as u16;
            if i >= ns {
                (water[i].q, water[i].typ) = (qw, typw);
                f4_water[i][3] = qw;
                typ_water[i] = typw as u16;
            }
        }
    }

    /// Refreshes the charges, types, LJ tables and 1-4 scale from `sp` and
    /// `sv` (called before every force call, so that a parameter changed
    /// through the library's public fields reaches the GPU as it reaches
    /// the CPU kernels). Compares what the tables are derived from
    /// ([`Key`]); rebuilds them and writes the GPU buffers only if that
    /// changed.
    pub fn sync(&mut self, sp: &SolutePairs, sv: &Solvent) -> Result<(), String> {
        assert!(
            self.pending.is_none(),
            "Metal: parameters changed during a force call"
        );
        let started = Instant::now();
        if self.key.matches(sp, sv, self.three_atom) {
            self.stats.sync += started.elapsed().as_secs_f64();
            return Ok(());
        }
        let t = Tables::new(sp, sv, self.three_atom)?;
        if t.uni.natom != self.uni.natom || t.uni.nat_solute != self.uni.nat_solute {
            return Err("Metal: the system's atom counts changed".into());
        }
        if t.lj64 != self.lj64 || t.uni != self.uni {
            if self.lj.len != t.lj64.len() {
                self.lj = Shared::new(&self.device, t.lj64.len())?;
            }
            for (o, e) in self.lj.as_mut_slice().iter_mut().zip(&t.lj64) {
                *o = [e[0] as f32, e[1] as f32];
            }
            self.uniforms.as_mut_slice()[0] = t.uni;
            (self.lj64, self.uni) = (t.lj64, t.uni);
        }
        (self.params, self.el14) = (t.params, t.el14);
        self.key = Key::new(sp, sv, self.three_atom);
        self.write_params();
        self.stats.sync += started.elapsed().as_secs_f64();
        Ok(())
    }

    /// Whether fast Gapsys force kernels (`pair_forces_fast`) are enabled.
    pub fn fast_kernels(&self) -> bool {
        self.fast_kernels
    }

    /// Enables or disables fast Gapsys force kernels (default `true`).
    pub fn set_fast_kernels(&mut self, on: bool) {
        self.fast_kernels = on;
    }

    #[allow(unsafe_code)]
    fn encode_pair_forces(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        energies: bool,
        allow_fast: bool,
    ) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let use_fast = allow_fast && self.fast_kernels && self.uni.spc_water_zero_h_lj != 0;
        let pair_out_buf = if energies {
            &self.out.buf
        } else {
            &self.out_grad.buf
        };
        if use_fast {
            let (sol_pipe, sol_w, wat_pipe, wat_w) = if energies {
                (
                    &self.pipeline_fast_sol_en,
                    self.width_fast_sol_en,
                    &self.pipeline_fast_wat_en,
                    self.width_fast_wat_en,
                )
            } else {
                (
                    &self.pipeline_fast_sol_grad,
                    self.width_fast_sol_grad,
                    &self.pipeline_fast_wat_grad,
                    self.width_fast_wat_grad,
                )
            };
            let nwat = (self.natom - self.nat_solute) / 3;
            if self.nat_solute > 0 {
                let sol_threads = (self.nat_solute * SOL_FAST_LANES).div_ceil(sol_w) * sol_w;
                encoder.setComputePipelineState(sol_pipe);
                for (index, buffer) in [
                    &self.atoms_f4.buf,
                    &self.offsets.buf,
                    &self.neigh.buf,
                    &self.lj.buf,
                    pair_out_buf,
                    &self.uniforms.buf,
                    &self.atom_typ.buf,
                ]
                .into_iter()
                .enumerate()
                {
                    // SAFETY: the seven bindings of `pair_solute_fast`, offset 0, buffers owned by `self`.
                    unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                }
                encoder.dispatchThreads_threadsPerThreadgroup(size(sol_threads), size(sol_w));
            }
            if nwat > 0 {
                let wat_threads = (nwat * WAT_FAST_LANES).div_ceil(wat_w) * wat_w;
                encoder.setComputePipelineState(wat_pipe);
                for (index, buffer) in [
                    &self.atoms_f4.buf,
                    &self.offsets.buf,
                    &self.neigh.buf,
                    &self.lj.buf,
                    pair_out_buf,
                    &self.uniforms.buf,
                    &self.atom_typ.buf,
                ]
                .into_iter()
                .enumerate()
                {
                    // SAFETY: the seven bindings of `pair_water_fast`, offset 0, buffers owned by `self`.
                    unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                }
                encoder.dispatchThreads_threadsPerThreadgroup(size(wat_threads), size(wat_w));
            }
            return;
        }
        let (pair_pipe, width) = if energies {
            (&self.pipeline, self.width)
        } else {
            (&self.pipeline_grad, self.width_grad)
        };
        let pair_threads = (self.natom * LANES).div_ceil(width) * width;
        encoder.setComputePipelineState(pair_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.offsets.buf,
            &self.neigh.buf,
            &self.lj.buf,
            pair_out_buf,
            &self.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: the six bindings of `pair_forces`, offset 0, buffers owned
            // by `self`; indices validated by `NeighbourTable::build_into` or GPU `fill_neigh`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size(pair_threads), size(width));
    }

    /// Whether the GPU Gapsys Q-atom pair kernels are active for the next call.
    pub fn q_active(&self) -> bool {
        self.q.active
    }

    /// Solute partner atoms currently evaluated on the GPU by `qp_forces_gapsys`.
    pub fn gpu_qp_partners(&self) -> &[u32] {
        &self.q.host_qp_partners
    }

    /// Water oxygen atoms currently evaluated on the GPU by `qw_forces_gapsys`.
    pub fn gpu_qw_waters(&self) -> &[u32] {
        &self.q.host_qw_waters
    }

    /// Partitions `qp_list` and `qw_list` into the dense GPU partner lists and
    /// the remaining pairs that stay on the f64 CPU kernels (1-4 partners,
    /// non-code-1 pairs, partial runs). Explicitly excludes Q atoms from
    /// partner and water lists so `qp_forces_gapsys`, `qw_forces_gapsys`, and
    /// `q_reduce_gapsys` write strictly disjoint slots of `q_out`. Every pair
    /// enters exactly one side.
    pub fn build_q_lists(
        &mut self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &Solvent,
        qp_list: &[QPPair],
        qw_list: &[usize],
        lambdas: &[f64],
    ) -> (Vec<QPPair>, Vec<usize>) {
        assert!(
            self.pending.is_none(),
            "Metal: Q lists changed during a force call"
        );
        let nqat = qp.iqseq.len();
        let mut partners = Vec::new();
        let mut cpu_qp = Vec::new();
        let mut seen_p = vec![false; self.nat_solute];
        let mut idx = 0;
        while idx < qp_list.len() {
            let j = qp_list[idx].j;
            let full = nqat > 0
                && idx + nqat <= qp_list.len()
                && j < self.nat_solute
                && !sp.is_q[j]
                && !seen_p[j]
                && (0..nqat).all(|k| {
                    let p = qp_list[idx + k];
                    p.j == j && p.iq == k && p.ljcod == 1
                });
            if full {
                seen_p[j] = true;
                partners.push(j as u32);
                idx += nqat;
            } else {
                cpu_qp.push(qp_list[idx]);
                idx += 1;
            }
        }
        let nwat = (self.natom - self.nat_solute) / 3;
        let mut waters = Vec::with_capacity(qw_list.len());
        let mut cpu_qw = Vec::new();
        let mut seen_w = vec![false; nwat];
        for &o in qw_list {
            if o >= self.nat_solute
                && (o - self.nat_solute).is_multiple_of(3)
                && o + 3 <= self.natom
                && !sp.is_q[o]
                && !sp.is_q[o + 1]
                && !sp.is_q[o + 2]
            {
                let w = (o - self.nat_solute) / 3;
                if !seen_w[w] {
                    seen_w[w] = true;
                    waters.push(o as u32);
                    continue;
                }
            }
            cpu_qw.push(o);
        }
        self.q.host_qp_partners = partners;
        self.q.host_qw_waters = waters;
        self.q.cpu_qp_fallback_len = cpu_qp.len();
        self.q.list_gen += 1;
        self.q.key = None;
        self.stats.q_entries = (
            self.q.host_qp_partners.len(),
            self.q.cpu_qp_fallback_len,
            self.q.host_qw_waters.len(),
        );
        self.sync_q(sp, sv, Some(qp), lambdas)
            .unwrap_or_else(|e| panic!("{e}"));
        (cpu_qp, cpu_qw)
    }

    /// Refreshes the GPU Gapsys Q-pair parameter tables from `sp`, `sv`, `qp`
    /// and `lambdas` when they change, and arms or disarms the Q kernels.
    /// Non-Gapsys methods, the general radius path (`nl.general`), or any
    /// nonfinite f32 coefficient leave Q pairs on the CPU (P7).
    pub fn sync_q(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        qp: Option<&QPairs>,
        lambdas: &[f64],
    ) -> Result<(), String> {
        assert!(
            self.pending.is_none(),
            "Metal: Q parameters changed during a force call"
        );
        let disable = |q: &mut QState| {
            q.active = false;
        };
        let Some(qp) = qp else {
            disable(&mut self.q);
            return Ok(());
        };
        let Some(nl) = qp.nonlinear.as_deref() else {
            disable(&mut self.q);
            return Ok(());
        };
        let SoftcoreMethod::Gapsys { sigma_q, .. } = nl.method else {
            disable(&mut self.q);
            return Ok(());
        };
        if nl.general || nl.nstates != 2 || lambdas.len() != 2 || qp.iqseq.is_empty() {
            disable(&mut self.q);
            return Ok(());
        }
        let key = QKey {
            tables_id: sp.tables_id(),
            nat_solute: sp.nat_solute,
            natom: sp.iac.len(),
            crg_ow: sv.crg_ow.to_bits(),
            crg_hw: sv.crg_hw.to_bits(),
            lambdas: [lambdas[0].to_bits(), lambdas[1].to_bits()],
            table_lambdas: nl.table_lambdas.clone(),
            list_gen: self.q.list_gen,
        };
        if self.q.key.as_ref() == Some(&key) {
            if !self.q.active {
                self.q.q_out.as_mut_slice().fill([0.0; 8]);
                self.q.active = true;
            }
            return Ok(());
        }

        let nqat = qp.iqseq.len();
        let mut seen_q_atom = vec![false; self.natom];
        for &atom in &qp.iqseq {
            if atom >= self.natom || !sp.is_q[atom] || seen_q_atom[atom] {
                disable(&mut self.q);
                return Ok(());
            }
            seen_q_atom[atom] = true;
        }
        let natyps = nl.natyps;
        // Compact topology types actually used by GPU solute partners.
        let mut type_map = vec![u32::MAX; natyps];
        let mut used_types = Vec::new();
        for &j in &self.q.host_qp_partners {
            let jt = sp.iac[j as usize];
            if jt >= natyps {
                return Err(format!(
                    "Metal: Q partner atom {j} has type {jt} beyond {natyps}"
                ));
            }
            if type_map[jt] == u32::MAX {
                type_map[jt] = used_types.len() as u32;
                used_types.push(jt);
            }
        }
        let n_qp_types = used_types.len();

        let mut all_finite = true;
        let mut f32_chk = |v: f64| -> f32 {
            let f = v as f32;
            if !f.is_finite() {
                all_finite = false;
            }
            f
        };

        let mut qp_partners = Vec::with_capacity(self.q.host_qp_partners.len());
        for &j in &self.q.host_qp_partners {
            let ju = j as usize;
            let qj_abs = f32_chk((f64::from(sp.atoms[ju].crg) / nl.sqrt_cc).abs());
            qp_partners.push(QpPartner {
                atom: j,
                ctyp: type_map[sp.iac[ju]],
                qj_abs,
                pad: 0,
            });
        }

        // Build flattened active `(Q atom, state)` records and LJ/soft-interior tables for qp.
        let mut qp_qstates = Vec::new();
        let mut qp_lj = Vec::new();
        let mut qp_soft = Vec::new();
        let mut q_slots = vec![[u32::MAX; 4]; nqat];
        for iq in 0..nqat {
            let atom = qp.iqseq[iq];
            for s in 0..2 {
                if lambdas[s] == 0.0 {
                    continue;
                }
                let qcrg = qp.qcrg[iq][s];
                let any_lj = used_types.iter().any(|&jt| {
                    let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                    c12 != 0.0 || c6 != 0.0
                });
                if qcrg == 0.0 && !any_lj {
                    continue;
                }
                let lj_row = qp_qstates.len() as u32;
                let on = nl.enabled[iq][s];
                let qf = if on { f32_chk(nl.q_factor(iq, s)) } else { 0.0 };
                let sigma_qi = if on {
                    f32_chk(sigma_q * (f64::from(qcrg) / nl.sqrt_cc).abs())
                } else {
                    0.0
                };
                for &jt in &used_types {
                    let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                    let rlj = if on { nl.rsc_table(iq, jt, s) } else { 0.0 };
                    let (rlj2, inv_rlj, k_rep, k_att) = if rlj > 0.0 {
                        let inv = 1.0 / rlj;
                        (
                            f32_chk(rlj * rlj),
                            f32_chk(inv),
                            f32_chk(c12 * inv.powi(13)),
                            f32_chk(c6 * inv.powi(7)),
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    qp_lj.push(QpLj {
                        c12: f32_chk(c12),
                        c6: f32_chk(c6),
                        rlj2,
                        inv_rlj,
                    });
                    qp_soft.push(QpSoft { k_rep, k_att });
                }
                q_slots[iq][s] = lj_row;
                qp_qstates.push(QpQState {
                    atom: atom as u32,
                    lj_row,
                    q: qcrg,
                    lam: f32_chk(lambdas[s]),
                    qf,
                    sigma_qi,
                    pad0: 0,
                    pad1: 0,
                });
            }
        }

        // Build flattened active `(Q atom, state)` water-site tables for qw.
        let mut qw_qstates = Vec::new();
        let mut qw_h_lj = Vec::new();
        let mut qw_h_soft = Vec::new();
        if sv.nwat > 0 && !self.q.host_qw_waters.is_empty() {
            let wp = nl.water_params(qp, sp, sv, lambdas);
            let pack_lj = |w: &crate::softcore::WaterSite, ok: &mut bool| -> (QpLj, QpSoft) {
                let mut chk = |v: f64| -> f32 {
                    let f = v as f32;
                    if !f.is_finite() {
                        *ok = false;
                    }
                    f
                };
                let (rlj2, inv_rlj, k_rep, k_att) = if w.rlj > 0.0 {
                    let inv = 1.0 / w.rlj;
                    (
                        chk(w.rlj * w.rlj),
                        chk(inv),
                        chk(w.c12 * inv.powi(13)),
                        chk(w.c6 * inv.powi(7)),
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };
                (
                    QpLj {
                        c12: chk(w.c12),
                        c6: chk(w.c6),
                        rlj2,
                        inv_rlj,
                    },
                    QpSoft { k_rep, k_att },
                )
            };
            let pack_el = |w: &crate::softcore::WaterSite, ok: &mut bool| -> [f32; 4] {
                let mut chk = |v: f64| -> f32 {
                    let f = v as f32;
                    if !f.is_finite() {
                        *ok = false;
                    }
                    f
                };
                let (rq2, inv_rq, k_el) = if w.rq > 0.0 {
                    let inv = 1.0 / w.rq;
                    (chk(w.rq * w.rq), chk(inv), chk(w.qq * inv * inv))
                } else {
                    (0.0, 0.0, 0.0)
                };
                [chk(w.qq), rq2, inv_rq, k_el]
            };
            for iq in 0..nqat {
                let atom = qp.iqseq[iq];
                for s in 0..2 {
                    if lambdas[s] == 0.0 {
                        continue;
                    }
                    let w = &wp[iq * 2 + s];
                    let zero = |ws: &crate::softcore::WaterSite| {
                        ws.c12 == 0.0 && ws.c6 == 0.0 && ws.qq == 0.0
                    };
                    if zero(&w[0]) && zero(&w[1]) {
                        continue;
                    }
                    let lf = lambdas[s] as f32;
                    if !lf.is_finite() {
                        all_finite = false;
                    }
                    let (o_lj, o_sf) = pack_lj(&w[0], &mut all_finite);
                    let o_el = pack_el(&w[0], &mut all_finite);
                    let (h_lj, h_sf) = pack_lj(&w[1], &mut all_finite);
                    let h_el = pack_el(&w[1], &mut all_finite);
                    let h_has_lj = u32::from(w[1].c12 != 0.0 || w[1].c6 != 0.0);
                    let slot = qw_qstates.len() as u32;
                    q_slots[iq][2 + s] = slot;
                    qw_h_lj.push(h_lj);
                    qw_h_soft.push(h_sf);
                    qw_qstates.push(QwQState {
                        atom: atom as u32,
                        h_has_lj,
                        lam: lf,
                        pad0: 0,
                        o_c12: o_lj.c12,
                        o_c6: o_lj.c6,
                        o_rlj2: o_lj.rlj2,
                        o_inv_rlj: o_lj.inv_rlj,
                        o_k_rep: o_sf.k_rep,
                        o_k_att: o_sf.k_att,
                        o_qq: o_el[0],
                        o_rq2: o_el[1],
                        o_inv_rq: o_el[2],
                        o_k_el: o_el[3],
                        h_qq: h_el[0],
                        h_rq2: h_el[1],
                        h_inv_rq: h_el[2],
                        h_k_el: h_el[3],
                        pad1: 0,
                        pad2: 0,
                    });
                }
            }
        }

        if !all_finite {
            // An f32 soft-core coefficient overflowed: leave Q pairs on the CPU (P7).
            disable(&mut self.q);
            return Ok(());
        }

        let mut q_reduce_atoms = Vec::with_capacity(nqat);
        let mut q_reduce_slots = Vec::with_capacity(nqat);
        for iq in 0..nqat {
            if q_slots[iq] != [u32::MAX; 4] {
                q_reduce_atoms.push(qp.iqseq[iq] as u32);
                q_reduce_slots.push(q_slots[iq]);
            }
        }

        const QW_TG: usize = 128;
        let (n_qw_o_sg, n_qw_sg, qw_atoms) =
            if !qw_qstates.is_empty() && !self.q.host_qw_waters.is_empty() {
                let nw = self.q.host_qw_waters.len();
                let o_sg = nw.div_ceil(QW_TG);
                let h_sg = (2 * nw).div_ceil(QW_TG);
                let mut atoms = vec![u32::MAX; (o_sg + h_sg) * QW_TG];
                for (i, &o) in self.q.host_qw_waters.iter().enumerate() {
                    atoms[i] = o;
                }
                let h_base = o_sg * QW_TG;
                for (i, &o) in self.q.host_qw_waters.iter().enumerate() {
                    atoms[h_base + 2 * i] = o + 1;
                    atoms[h_base + 2 * i + 1] = o + 2;
                }
                (o_sg, o_sg + h_sg, atoms)
            } else {
                (0, 0, Vec::new())
            };

        // Zero `q_out` on parameter/list change; active partners, waters and Q atoms
        // overwrite their disjoint slots on every subsequent step without a per-step zero kernel.
        self.q.q_out.as_mut_slice().fill([0.0; 8]);

        if self.q.qp_qstates.len < qp_qstates.len() {
            self.q.qp_qstates = Shared::new(&self.device, qp_qstates.len().max(1))?;
        }
        self.q.qp_qstates.as_mut_slice()[..qp_qstates.len()].copy_from_slice(&qp_qstates);
        if self.q.qp_lj.len < qp_lj.len() {
            self.q.qp_lj = Shared::new(&self.device, qp_lj.len().max(1))?;
            self.q.qp_soft = Shared::new(&self.device, qp_soft.len().max(1))?;
        }
        self.q.qp_lj.as_mut_slice()[..qp_lj.len()].copy_from_slice(&qp_lj);
        self.q.qp_soft.as_mut_slice()[..qp_soft.len()].copy_from_slice(&qp_soft);
        if self.q.qp_partners.len < qp_partners.len() {
            self.q.qp_partners = Shared::new(&self.device, qp_partners.len().max(1))?;
        }
        self.q.qp_partners.as_mut_slice()[..qp_partners.len()].copy_from_slice(&qp_partners);
        let qp_part_len = qp_qstates.len().max(1);
        if self.q.qp_part.len < qp_part_len {
            self.q.qp_part = Shared::new(&self.device, qp_part_len)?;
        }
        if self.q.qw_qstates.len < qw_qstates.len() {
            self.q.qw_qstates = Shared::new(&self.device, qw_qstates.len().max(1))?;
            self.q.qw_h_lj = Shared::new(&self.device, qw_h_lj.len().max(1))?;
            self.q.qw_h_soft = Shared::new(&self.device, qw_h_soft.len().max(1))?;
        }
        self.q.qw_qstates.as_mut_slice()[..qw_qstates.len()].copy_from_slice(&qw_qstates);
        self.q.qw_h_lj.as_mut_slice()[..qw_h_lj.len()].copy_from_slice(&qw_h_lj);
        self.q.qw_h_soft.as_mut_slice()[..qw_h_soft.len()].copy_from_slice(&qw_h_soft);
        if self.q.qw_atoms.len < qw_atoms.len() {
            self.q.qw_atoms = Shared::new(&self.device, qw_atoms.len().max(1))?;
        }
        self.q.qw_atoms.as_mut_slice()[..qw_atoms.len()].copy_from_slice(&qw_atoms);
        let qw_part_len = qw_qstates.len().max(1);
        if self.q.qw_part.len < qw_part_len {
            self.q.qw_part = Shared::new(&self.device, qw_part_len)?;
        }
        if self.q.q_reduce_atoms.len < q_reduce_atoms.len() {
            self.q.q_reduce_atoms = Shared::new(&self.device, q_reduce_atoms.len().max(1))?;
            self.q.q_reduce_slots = Shared::new(&self.device, q_reduce_slots.len().max(1))?;
        }
        self.q.q_reduce_atoms.as_mut_slice()[..q_reduce_atoms.len()]
            .copy_from_slice(&q_reduce_atoms);
        self.q.q_reduce_slots.as_mut_slice()[..q_reduce_slots.len()]
            .copy_from_slice(&q_reduce_slots);

        let any_h_has_lj = u32::from(qw_qstates.iter().any(|s| s.h_has_lj != 0));
        let qu = QUniforms {
            natom: self.natom as u32,
            n_qp_q: qp_qstates.len() as u32,
            n_qp_partners: qp_partners.len() as u32,
            n_qp_types: n_qp_types as u32,
            n_qw_q: qw_qstates.len() as u32,
            n_qw_waters: self.q.host_qw_waters.len() as u32,
            n_qw_o_sg: n_qw_o_sg as u32,
            n_qw_sg: n_qw_sg as u32,
            n_q_reduce: q_reduce_atoms.len() as u32,
            n_qw_h_base: (n_qw_o_sg * QW_TG) as u32,
            any_h_has_lj,
            pad2: 0,
        };
        self.q.uni = qu;
        self.q.uniforms.as_mut_slice()[0] = qu;
        self.q.key = Some(key);
        self.q.active = true;
        Ok(())
    }

    /// Refreshes the GPU solute bonded tables and deterministic atom CSR from
    /// `bonded` when its [`BondedKey`] changes. Returns `Ok(true)` if GPU
    /// solute bonded evaluation covers `bonded`, or `Ok(false)` when P7 leaves
    /// bonded terms on the CPU.
    pub fn sync_bonded(&mut self, bonded: &BondedTerms) -> Result<bool, String> {
        assert!(
            self.pending.is_none(),
            "Metal: bonded parameters changed during a force call"
        );
        let started = Instant::now();
        if let Some(mb) = &self.bonded
            && mb.key.matches(bonded)
        {
            self.stats.sync += started.elapsed().as_secs_f64();
            return Ok(mb.gpu.is_some());
        }
        let gpu = GpuBonded::build(&self.device, self.natom, bonded)?;
        let active = gpu.is_some();
        self.stats.bonded_terms = match &gpu {
            Some(g) => [
                g.uni.nbonds as usize,
                g.uni.nangles as usize,
                g.uni.ntors as usize,
                g.uni.nimps as usize,
            ],
            None => [0; 4],
        };
        self.stats.bonded_rebuilds += 1;
        self.bonded = Some(MetalBonded {
            key: BondedKey::new(bonded),
            gpu,
        });
        self.stats.sync += started.elapsed().as_secs_f64();
        Ok(active)
    }

    /// Writes positions `x` relative to `self.origin` as `hi + lo` f32 pairs
    /// into `self.atoms` (shared by ordinary pair, Q-pair, and solute bonded
    /// kernels).
    fn upload_positions(&mut self, x: &[f64]) {
        let (n, ns, origin) = (self.natom, self.nat_solute, self.origin);
        assert_eq!(x.len(), 3 * n);
        let (main, water) = self.atoms.as_mut_slice().split_at_mut(n);
        let (f4_main, f4_water) = self.atoms_f4.as_mut_slice().split_at_mut(n);
        for (i, xi) in x.as_chunks::<3>().0.iter().enumerate() {
            let mut hi = [0.0f32; 3];
            let mut lo = [0.0f32; 3];
            for c in 0..3 {
                let v = xi[c] - origin[c];
                hi[c] = v as f32;
                lo[c] = (v - f64::from(hi[c])) as f32;
            }
            (main[i].hi, main[i].lo) = (hi, lo);
            f4_main[i][0] = hi[0];
            f4_main[i][1] = hi[1];
            f4_main[i][2] = hi[2];
            if i >= ns {
                (water[i].hi, water[i].lo) = (hi, lo);
                f4_water[i][0] = hi[0];
                f4_water[i][1] = hi[1];
                f4_water[i][2] = hi[2];
            }
        }
    }

    /// Phase 1 Gapsys Q-pair term dispatches (`qp_forces_gapsys`,
    /// `qp_q_forces_gapsys`, `qw_forces_gapsys`, `qw_q_forces_gapsys`).
    #[allow(unsafe_code)]
    fn encode_q_phase1(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        if !self.q.active {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let qu = self.q.uni;
        if qu.n_qp_q > 0 && qu.n_qp_partners > 0 {
            encoder.setComputePipelineState(&self.q.qp_pipe);
            for (index, buffer) in [
                &self.atoms_f4.buf,
                &self.q.qp_qstates.buf,
                &self.q.qp_lj.buf,
                &self.q.qp_soft.buf,
                &self.q.qp_partners.buf,
                &self.q.q_out.buf,
                &self.q.uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: the seven bindings of `qp_forces_gapsys`, offset 0,
                // buffers owned by `self`. Indices and lengths are validated
                // in `build_q_lists` and `sync_q` before `q.active` is set.
                // Writes only to non-Q solute partner slots of `q_out`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                size((qu.n_qp_partners as usize).div_ceil(128)),
                size(128),
            );

            encoder.setComputePipelineState(&self.q.qp_q_pipe);
            for (index, buffer) in [
                &self.atoms_f4.buf,
                &self.q.qp_qstates.buf,
                &self.q.qp_lj.buf,
                &self.q.qp_soft.buf,
                &self.q.qp_partners.buf,
                &self.q.qp_part.buf,
                &self.q.uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: the seven bindings of `qp_q_forces_gapsys`, offset 0,
                // buffers owned by `self`. Writes only to `qp_part[..n_qp_q]`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(qu.n_qp_q as usize), size(128));
        }

        if qu.n_qw_q > 0 && qu.n_qw_sg > 0 {
            encoder.setComputePipelineState(&self.q.qw_pipe);
            for (index, buffer) in [
                &self.atoms_f4.buf,
                &self.q.qw_qstates.buf,
                &self.q.qw_h_lj.buf,
                &self.q.qw_h_soft.buf,
                &self.q.qw_atoms.buf,
                &self.q.q_out.buf,
                &self.q.uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: the seven bindings of `qw_forces_gapsys`, offset 0,
                // buffers owned by `self`. Every water atom in `qw_atoms` is
                // validated `< natom` and non-Q (or `u32::MAX` sentinel) in
                // `build_q_lists`/`sync_q`. Writes only to non-Q water slots of `q_out`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder
                .dispatchThreadgroups_threadsPerThreadgroup(size(qu.n_qw_sg as usize), size(128));

            encoder.setComputePipelineState(&self.q.qw_q_pipe);
            for (index, buffer) in [
                &self.atoms_f4.buf,
                &self.q.qw_qstates.buf,
                &self.q.qw_h_lj.buf,
                &self.q.qw_h_soft.buf,
                &self.q.qw_atoms.buf,
                &self.q.qw_part.buf,
                &self.q.uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: the seven bindings of `qw_q_forces_gapsys`, offset 0,
                // buffers owned by `self`. Writes only to `qw_part[..n_qw_q]`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(qu.n_qw_q as usize), size(256));
        }
    }

    /// Phase 2 Gapsys Q-atom reduction (`q_reduce_gapsys`), run after the
    /// buffer barrier to reduce `qp_part` and `qw_part` into Q-atom slots of
    /// `q_out`.
    #[allow(unsafe_code)]
    fn encode_q_phase2(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        if !self.q.active || self.q.uni.n_q_reduce == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let q_red_w = self.q.q_reduce_pipe.threadExecutionWidth().max(1);
        encoder.setComputePipelineState(&self.q.q_reduce_pipe);
        for (index, buffer) in [
            &self.q.q_reduce_slots.buf,
            &self.q.q_reduce_atoms.buf,
            &self.q.qp_part.buf,
            &self.q.qw_part.buf,
            &self.q.q_out.buf,
            &self.q.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: the six bindings of `q_reduce_gapsys`, offset 0, buffers
            // owned by `self`. Reads `qp_part`/`qw_part` written in Phase 1
            // (after the buffer barrier) and writes only validated unique Q-atom
            // slots of `q_out`, strictly disjoint from partner/water slots.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(self.q.uni.n_q_reduce as usize),
            size(q_red_w),
        );
    }

    /// Phase 1 solute bonded term dispatch (`bonded_terms` → `gb.slots`).
    #[allow(unsafe_code)]
    fn encode_bonded_phase1(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let Some(gb) = self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) else {
            return;
        };
        if gb.uni.total_tids == 0 || gb.uni.n_bonded_atoms == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.bonded_pipeline);
        let term_buffers = [
            &self.atoms.buf,
            &gb.bonds.buf,
            &gb.angles.buf,
            &gb.torsions.buf,
            &gb.impropers.buf,
            &gb.slots.buf,
            &gb.uniforms.buf,
        ];
        for (index, buffer) in term_buffers.into_iter().enumerate() {
            // SAFETY: `index` is one of `bonded_terms`'s seven bindings,
            // offset 0, buffers owned by `self` and retained by the command
            // buffer until completion. `GpuBonded::build` checked every atom
            // index `< natom`, every parameter finite, and sized `slots` to
            // `2*nbonds + 4*nangles + 6*ntors + 6*nimps`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(gb.uni.total_tids as usize),
            size(self.bonded_width),
        );
    }

    /// Phase 2 solute bonded CSR reduction (`bonded_reduce` → `gb.out`), run
    /// after the buffer barrier.
    #[allow(unsafe_code)]
    fn encode_bonded_phase2(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let Some(gb) = self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) else {
            return;
        };
        if gb.uni.total_tids == 0 || gb.uni.n_bonded_atoms == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.bonded_reduce);
        let red_buffers = [
            &gb.atom_offsets.buf,
            &gb.atom_slots.buf,
            &gb.slots.buf,
            &gb.out.buf,
            &gb.uniforms.buf,
        ];
        for (index, buffer) in red_buffers.into_iter().enumerate() {
            // SAFETY: the five bindings of `bonded_reduce`, offset 0, buffers
            // owned by `self`. `atom_offsets` has length `n_bonded_atoms + 1`,
            // every entry of `atom_slots` is `< total_slots`, and `out` has
            // `n_bonded_atoms` 8-float records.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(gb.uni.n_bonded_atoms as usize),
            size(self.bonded_reduce_width),
        );
    }

    /// Reads `bonded_out` into `d_bonded` (zeroing atoms outside
    /// `0..n_bonded_atoms`) and returns `true` iff every component is finite.
    fn read_bonded_out(&self, d_bonded: &mut [f64]) -> bool {
        assert_eq!(
            d_bonded.len(),
            3 * self.natom,
            "Metal: bonded gradient of the wrong length"
        );
        d_bonded.fill(0.0);
        let Some(gb) = self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) else {
            return true;
        };
        let n_atoms = gb.uni.n_bonded_atoms as usize;
        if n_atoms == 0 {
            return true;
        }
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
        for (r, g) in gb
            .out
            .as_slice()
            .iter()
            .zip(d_bonded[..3 * n_atoms].as_chunks_mut::<3>().0)
        {
            *g = [two(r[0], r[3]), two(r[1], r[4]), two(r[2], r[5])];
        }
        d_bonded[..3 * n_atoms].iter().all(|v| v.is_finite())
    }

    /// Reads `q_out` into `d_q` and returns `true` iff every component is
    /// finite. If any element is nonfinite, zeroes `self.q.q_out` before
    /// returning `false` so a nonfinite value can never persist into a
    /// subsequent step without a list rebuild.
    fn read_q_out(&mut self, d_q: &mut [f64]) -> bool {
        assert_eq!(
            d_q.len(),
            3 * self.natom,
            "Metal: Q-pair gradient of the wrong length"
        );
        if !self.q.active {
            d_q.fill(0.0);
            return true;
        }
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
        for (r, g) in self
            .q
            .q_out
            .as_slice()
            .iter()
            .zip(d_q.as_chunks_mut::<3>().0)
        {
            *g = [two(r[0], r[3]), two(r[1], r[4]), two(r[2], r[5])];
        }
        let finite = d_q.iter().all(|v| v.is_finite());
        if !finite {
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
        }
        finite
    }

    /// The contract's f64 bound quantities (`S_k`, `Σ 2t²`, and interior
    /// pair-state count) over the GPU's Gapsys Q-pair terms at `x`
    /// (`docs/metal-12x.md`, Increments 1 & 5; validation only).
    pub fn q_reference(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &Solvent,
        lambdas: &[f64],
        x: &[f64],
    ) -> QReference {
        let mut qr = QReference {
            abs: vec![0.0; 3 * self.natom],
            squares: 0.0,
            soft_count: 0,
        };
        let Some(nl) = qp.nonlinear.as_deref() else {
            return qr;
        };
        let SoftcoreMethod::Gapsys { .. } = nl.method else {
            return qr;
        };
        let x3 = x.as_chunks::<3>().0;
        let nqat = qp.iqseq.len();
        let ns = nl.nstates;

        let mut accum_term =
            |i: usize, j: usize, lam: f64, c12: f64, c6: f64, rlj: f64, qq: f64, rq: f64| {
                if lam == 0.0 || (c12 == 0.0 && c6 == 0.0 && qq == 0.0) {
                    return;
                }
                let dx = [
                    x3[j][0] - x3[i][0],
                    x3[j][1] - x3[i][1],
                    x3[j][2] - x3[i][2],
                ];
                let r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                let r = r2.sqrt();
                let mut in_soft = false;
                let f_el = if qq == 0.0 {
                    0.0
                } else if rq > 0.0 && r < rq {
                    in_soft = true;
                    let s = 1.0 - r / rq;
                    qq.abs() * (1.0 + 2.0 * s) / (r * rq * rq)
                } else {
                    qq.abs() / (r * r2)
                };
                let (f_rep, f_att) = if c12 == 0.0 && c6 == 0.0 {
                    (0.0, 0.0)
                } else if rlj > 0.0 && r < rlj {
                    in_soft = true;
                    let s = 1.0 - r / rlj;
                    let inv = 1.0 / rlj;
                    (
                        c12.abs() * inv.powi(13) * (12.0 + 156.0 * s) / r,
                        c6.abs() * inv.powi(7) * (6.0 + 42.0 * s) / r,
                    )
                } else {
                    let ir2 = 1.0 / r2;
                    let ir6 = ir2 * ir2 * ir2;
                    (
                        12.0 * c12.abs() * ir6 * ir6 * ir2,
                        6.0 * c6.abs() * ir6 * ir2,
                    )
                };
                if in_soft {
                    qr.soft_count += 1;
                }
                let mag = lam * (f_el + f_rep + f_att);
                for c in 0..3 {
                    let t = mag * dx[c].abs();
                    qr.abs[3 * i + c] += t;
                    qr.abs[3 * j + c] += t;
                    qr.squares += 2.0 * t * t;
                }
            };

        // GPU Q-solute partners (code 1, full runs).
        for &j_u32 in &self.q.host_qp_partners {
            let j = j_u32 as usize;
            let jt = sp.iac[j];
            let crg_j = sp.atoms[j].crg;
            let qj_e = f64::from(crg_j) / nl.sqrt_cc;
            for iq in 0..nqat {
                let i = qp.iqseq[iq];
                for s in 0..ns {
                    let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                    let qcrg = qp.qcrg[iq][s];
                    let qq = f64::from(qcrg * crg_j);
                    let (rlj, rq) = if nl.enabled[iq][s] {
                        let qi_e = f64::from(qcrg) / nl.sqrt_cc;
                        (
                            nl.rsc_table(iq, jt, s),
                            nl.q_factor(iq, s) * nl.method.charge_factor(qi_e, qj_e),
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    accum_term(i, j, lambdas[s], c12, c6, rlj, qq, rq);
                }
            }
        }

        // GPU Q-water molecules.
        if sv.nwat > 0 && !self.q.host_qw_waters.is_empty() {
            let wp = nl.water_params(qp, sp, sv, lambdas);
            for &o_u32 in &self.q.host_qw_waters {
                let o = o_u32 as usize;
                for iq in 0..nqat {
                    let i = qp.iqseq[iq];
                    for s in 0..ns {
                        let w = &wp[iq * ns + s];
                        accum_term(
                            i, o, lambdas[s], w[0].c12, w[0].c6, w[0].rlj, w[0].qq, w[0].rq,
                        );
                        for h in [o + 1, o + 2] {
                            accum_term(
                                i, h, lambdas[s], w[1].c12, w[1].c6, w[1].rlj, w[1].qq, w[1].rq,
                            );
                        }
                    }
                }
            }
        }
        qr
    }

    /// Name of the GPU.
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Builds the neighbour table of Q's current lists
    /// ([`NeighbourTable::build_into`], which checks them) with its
    /// entries written straight into the buffer shared with the GPU.
    pub fn build_lists(
        &mut self,
        table: &mut NeighbourTable,
        pairs: &[Pair],
        pw: &[Pair],
        ww: &[Option<usize>],
    ) {
        assert!(
            self.pending.is_none(),
            "Metal: lists changed during a force call"
        );
        let t = Instant::now();
        let (device, neigh, gpu_offsets) = (&self.device, &mut self.neigh, &mut self.offsets);
        // The kernel trusts the table: it is built for this system's atom
        // counts, and `build_into` checks every index before it asks for
        // the storage. From then until the new offsets are copied below
        // the GPU's offsets are zero (no entry is read), so a build that
        // fails half-way cannot leave old offsets over new entries.
        table.build_into(self.natom, self.nat_solute, pairs, pw, ww, |n| {
            gpu_offsets.as_mut_slice().fill([0; 4]);
            if neigh.len < n {
                *neigh = Shared::new(device, n + n / 8).unwrap_or_else(|e| panic!("{e}"));
            }
            &mut neigh.as_mut_slice()[..n]
        });
        let offsets = table.offsets();
        assert_eq!(offsets.len(), self.natom);
        self.offsets.as_mut_slice().copy_from_slice(offsets);
        self.stats.entries = table.sizes();
        self.stats.rebuilds += 1;
        self.stats.lists += t.elapsed().as_secs_f64();
    }

    /// Uploads the positions and starts the ordinary pair kernels; returns at
    /// once. When `energies` is `false`, runs the gradient-only pair kernel and
    /// reduction (bit-identical gradient, no pair-energy sums).
    /// [`Self::finish`] collects the result.
    pub fn submit(&mut self, x: &[f64], energies: bool) {
        self.submit_step(x, energies, false, false);
    }

    /// Evaluates ordinary pairs for [`System::metal_check`], optionally using
    /// the fast Gapsys pair pipelines when `allow_fast` is set. Keeps
    /// [`Self::submit`] / [`Self::submit_step`] (`B`/`L`) untouched on `SHADER`.
    #[allow(unsafe_code)]
    pub fn submit_check(&mut self, x: &[f64], energies: bool, allow_fast: bool) {
        if !allow_fast || !self.fast_kernels || self.uni.spc_water_zero_h_lj == 0 {
            self.submit(x, energies);
            return;
        }
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: force call already pending"
        );
        self.resident.state_resident = false;
        let t = Instant::now();
        self.upload_positions(x);
        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        self.encode_pair_forces(&encoder, energies, true);
        encoder.endEncoding();
        command.commit();
        self.stats.submit += t.elapsed().as_secs_f64();
        self.pending = Some(Pending {
            command,
            committed: Instant::now(),
            energies,
            with_bonded: false,
            with_q: false,
            with_wpol: false,
            nsh: 0,
        });
    }

    /// Uploads `hi + lo` positions once and commits a single command buffer
    /// with one concurrent compute encoder split into two phases by one buffer
    /// barrier:
    /// - Phase 1 (disjoint scratch/partner writes): `pair_forces`, optional
    ///   Gapsys Q-pair term kernels, optional `bonded_terms`.
    /// - Barrier: `memoryBarrierWithScope(MTLBarrierScope::Buffers)`.
    /// - Phase 2 (disjoint output writes): `reduce_lanes`, optional
    ///   `q_reduce_gapsys`, optional `bonded_reduce`.
    #[allow(unsafe_code)]
    pub fn submit_step(&mut self, x: &[f64], energies: bool, with_bonded: bool, with_q: bool) {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: force call already pending"
        );
        self.resident.state_resident = false;
        let t = Instant::now();
        let n = self.natom;
        let run_q = with_q && self.q.active;
        self.upload_positions(x);
        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        let (pair_pipe, out_buf, width) = if energies {
            (&self.pipeline, &self.out.buf, self.width)
        } else {
            (&self.pipeline_grad, &self.out_grad.buf, self.width_grad)
        };
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };

        // Phase 1: concurrent term dispatches reading `self.atoms` and writing
        // strictly disjoint output/scratch buffers (`pair_forces` reduces its
        // `LANES` lanes in registers via `simd_shuffle` directly into `out_buf`).
        let pair_threads = (n * LANES).div_ceil(width) * width;
        encoder.setComputePipelineState(pair_pipe);
        let buffers = [
            &self.atoms.buf,
            &self.offsets.buf,
            &self.neigh.buf,
            &self.lj.buf,
            out_buf,
            &self.uniforms.buf,
        ];
        for (index, buffer) in buffers.into_iter().enumerate() {
            // SAFETY: `index` is one of the kernel's six buffer bindings
            // and the offset is 0; the buffers are owned by `self` and
            // retained by the command buffer until it completes. The
            // kernel (thread `t`: atom `t / LANES`) reads `atoms[..2·natom]`,
            // `offsets[..natom]`, `neigh[..]` below the offsets written by
            // `build_lists`, the LJ table at indices derived from stored types
            // (all below its length by construction in `new`), and lane 0 of
            // each atom `i < natom` writes `out_buf[i]`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size(pair_threads), size(width));
        if run_q {
            self.encode_q_phase1(&encoder);
        }
        if with_bonded {
            self.encode_bonded_phase1(&encoder);
        }

        if run_q || with_bonded {
            // Single buffer barrier between Phase 1 writes and Phase 2 reductions.
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            if run_q {
                self.encode_q_phase2(&encoder);
            }
            if with_bonded {
                self.encode_bonded_phase2(&encoder);
            }
        }
        encoder.endEncoding();
        command.commit();
        self.pending = Some(Pending {
            command,
            committed: Instant::now(),
            energies,
            with_bonded,
            with_q: run_q,
            with_wpol: false,
            nsh: 0,
        });
        self.stats.submit += t.elapsed().as_secs_f64();
    }

    /// Waits for the kernel started by [`Self::submit`], writes the GPU
    /// terms' gradient to `d` (f64 from the compensated f32 sums) and
    /// returns `Some(Some(energies))` (`E_pp`, `E_pw`, `E_ww` as `(el, vdw)`
    /// each, summed over the atoms in f64 in atom order) when energies were
    /// requested, or `Some(None)` when the gradient-only pass ran. Returns
    /// `None` if any gradient component (or energy, when computed) is not
    /// finite (an f32 overflow at a very close contact, where the f64 CPU
    /// kernels stay finite): the caller must then evaluate these terms on
    /// the CPU; `d` is unspecified.
    pub fn finish(&mut self, d: &mut [f64]) -> Option<Option<[f64; 6]>> {
        self.finish_step(d, None, None).pairs
    }

    /// Waits for [`Self::submit_step`], reads the ordinary pair gradient into
    /// `d_pairs`, optional solute bonded gradient into `d_bonded`, and
    /// optional Gapsys Q-pair gradient into `d_q`, checking finiteness of all
    /// three independently.
    pub fn finish_step(
        &mut self,
        d_pairs: &mut [f64],
        d_bonded: Option<&mut [f64]>,
        d_q: Option<&mut [f64]>,
    ) -> Finish {
        assert_eq!(
            d_pairs.len(),
            3 * self.natom,
            "Metal: gradient of the wrong length"
        );
        let Pending {
            command,
            committed,
            energies,
            with_bonded,
            with_q,
            ..
        } = self.pending.take().expect("Metal: submit first");
        let t = Instant::now();
        command.waitUntilCompleted();
        self.stats.wait += t.elapsed().as_secs_f64();
        self.stats.turnaround += committed.elapsed().as_secs_f64();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: the force command buffer failed: {why}");
        }
        self.stats.gpu += command.GPUEndTime() - command.GPUStartTime();
        let t = Instant::now();
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
        let pairs = if !energies {
            for (r, g) in self
                .out_grad
                .as_slice()
                .iter()
                .zip(d_pairs.as_chunks_mut::<3>().0)
            {
                *g = [two(r[0], r[3]), two(r[1], r[4]), two(r[2], r[5])];
            }
            self.stats.calls += 1;
            self.stats.calls_grad_only += 1;
            if d_pairs.iter().all(|v| v.is_finite()) {
                Some(None)
            } else {
                self.stats.nonfinite += 1;
                None
            }
        } else {
            let ns = self.nat_solute;
            // Sums over the atoms: each pair's energy is under both atoms.
            let (mut pp, mut pw, mut ww) = ([0.0f64; 2], [0.0f64; 2], [0.0f64; 2]);
            for (i, (r, g)) in (self.out.as_slice().iter())
                .zip(d_pairs.as_chunks_mut::<3>().0)
                .enumerate()
            {
                *g = [two(r[0], r[3]), two(r[1], r[4]), two(r[2], r[5])];
                let e0 = [two(r[6], r[8]), two(r[7], r[9])];
                let e1 = [two(r[10], r[12]), two(r[11], r[13])];
                let (first, second) = if i < ns {
                    (&mut pp, &mut pw)
                } else {
                    (&mut pw, &mut ww)
                };
                for c in 0..2 {
                    first[c] += e0[c];
                    second[c] += e1[c];
                }
            }
            self.stats.calls += 1;
            let e = [
                0.5 * pp[0],
                0.5 * pp[1],
                0.5 * pw[0],
                0.5 * pw[1],
                0.5 * ww[0],
                0.5 * ww[1],
            ];
            if e.iter().chain(d_pairs.iter()).all(|v| v.is_finite()) {
                Some(Some(e))
            } else {
                self.stats.nonfinite += 1;
                None
            }
        };
        let mut bonded_nonfinite = false;
        if with_bonded {
            self.stats.bonded_calls += 1;
            if let Some(db) = d_bonded
                && !self.read_bonded_out(db)
            {
                self.stats.bonded_nonfinite += 1;
                bonded_nonfinite = true;
            }
        }
        let mut q_nonfinite = false;
        if with_q {
            self.stats.q_calls += 1;
            if let Some(dq) = d_q
                && !self.read_q_out(dq)
            {
                self.stats.q_nonfinite += 1;
                q_nonfinite = true;
            }
        }
        self.stats.read += t.elapsed().as_secs_f64();
        Finish {
            pairs,
            bonded_nonfinite,
            q_nonfinite,
        }
    }

    /// Uploads LRF Taylor group centres, expansion coefficients, and atom->group
    /// map when `lrf` or `sp` changed. Returns `Ok(false)` if any parameter is
    /// nonfinite in f32 or an index is out of range (P7).
    pub fn sync_lrf(
        &mut self,
        lrf: Option<&Lrf>,
        sp: &SolutePairs,
        lrf_gen: u64,
    ) -> Result<bool, String> {
        assert!(
            self.pending.is_none(),
            "Metal: LRF changed during a force call"
        );
        let Some(lrf) = lrf else {
            self.full.lrf.has_lrf = false;
            self.full.lrf.key = None;
            self.full.lrf.topo_key = None;
            return Ok(true);
        };
        let ng = lrf.phi.len();
        if let Some(k) = &self.full.lrf.key
            && k.lrf_gen == lrf_gen
            && k.phi_ptr == lrf.phi.as_ptr() as usize
            && k.ng == ng
            && k.group_ptr == lrf.group_of.as_ptr() as usize
            && k.tables_id == sp.tables_id()
            && k.excl == sp.excl
            && k.is_q == sp.is_q
        {
            self.full.lrf.has_lrf = true;
            return Ok(true);
        }
        if lrf.group_of.len() != self.natom
            || lrf.centre.len() != ng
            || sp.excl.len() != self.natom
            || sp.is_q.len() != self.natom
        {
            self.full.lrf.has_lrf = false;
            self.full.lrf.key = None;
            return Ok(false);
        }
        let mut atom_group = vec![u32::MAX; self.natom];
        for i in 0..self.natom {
            if !sp.excl[i] && !sp.is_q[i] {
                let g = lrf.group_of[i];
                if g >= ng {
                    self.full.lrf.has_lrf = false;
                    self.full.lrf.key = None;
                    return Ok(false);
                }
                atom_group[i] = g as u32;
            }
        }
        let mut centres = Vec::with_capacity(ng);
        for (&c, row) in lrf.centre.iter().zip(&lrf.phi) {
            let (hi, lo) = split_vec3(c, self.origin);
            let phi0_hi = row[0] as f32;
            let phi0_lo = (row[0] - f64::from(phi0_hi)) as f32;
            if !hi
                .iter()
                .chain(&lo)
                .chain(&[phi0_hi, phi0_lo])
                .all(|v| v.is_finite())
            {
                self.full.lrf.has_lrf = false;
                self.full.lrf.key = None;
                return Ok(false);
            }
            centres.push(LrfCentre {
                hi,
                phi0_hi,
                lo,
                phi0_lo,
            });
        }
        const SYM20_IDX: [usize; 20] = [
            0, 1, 2, 3, 4, 5, 6, 8, 9, 12, 13, 14, 15, 17, 18, 21, 26, 27, 30, 39,
        ];
        let mut phi = Vec::with_capacity(ng * 20);
        for row in &lrf.phi {
            for &idx in &SYM20_IDX {
                let f = row[idx] as f32;
                if !f.is_finite() {
                    self.full.lrf.has_lrf = false;
                    self.full.lrf.key = None;
                    return Ok(false);
                }
                phi.push(f);
            }
        }
        self.full
            .lrf
            .atom_group
            .as_mut_slice()
            .copy_from_slice(&atom_group);
        if self.full.lrf.centre.len < ng {
            self.full.lrf.centre = Shared::new(&self.device, ng.max(1))?;
        }
        self.full.lrf.centre.as_mut_slice()[..ng].copy_from_slice(&centres);
        if self.full.lrf.phi.len < phi.len() {
            self.full.lrf.phi = Shared::new(&self.device, phi.len().max(20))?;
        }
        self.full.lrf.phi.as_mut_slice()[..phi.len()].copy_from_slice(&phi);
        self.full.lrf.has_lrf = true;
        self.full.lrf.topo_key = None;
        self.full.lrf.key = Some(LrfKey {
            lrf_gen,
            phi_ptr: lrf.phi.as_ptr() as usize,
            ng,
            group_ptr: lrf.group_of.as_ptr() as usize,
            tables_id: sp.tables_id(),
            excl: sp.excl.clone(),
            is_q: sp.is_q.clone(),
        });
        Ok(true)
    }

    /// Uploads only the static LRF `atom_group` map and allocates `lrf.centre`
    /// (`ng`) and `lrf.phi` (`20 * ng`) without requiring a CPU `Lrf` object,
    /// so on-GPU rebuilds can populate `lrf.centre` and `lrf.phi` directly.
    pub fn sync_lrf_topology(&mut self, sp: &SolutePairs, has_lrf: bool) -> Result<bool, String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: LRF topology changed during a GPU pass"
        );
        let ng = sp.groups.len();
        if let Some(k) = &self.full.lrf.topo_key
            && k.tables_id == sp.tables_id()
            && k.ng == ng
            && k.has_lrf == has_lrf
            && k.excl == sp.excl
            && k.is_q == sp.is_q
        {
            self.full.lrf.has_lrf = has_lrf;
            return Ok(true);
        }
        if sp.excl.len() != self.natom || sp.is_q.len() != self.natom || ng > 65_536 {
            self.full.lrf.has_lrf = false;
            self.full.lrf.topo_key = None;
            return Ok(false);
        }
        let mut atom_group = vec![u32::MAX; self.natom];
        if has_lrf {
            for (g, (_, members)) in sp.groups.iter().enumerate() {
                for &a in members {
                    if a >= self.natom {
                        self.full.lrf.has_lrf = false;
                        self.full.lrf.topo_key = None;
                        return Ok(false);
                    }
                    if !sp.excl[a] && !sp.is_q[a] {
                        atom_group[a] = g as u32;
                    }
                }
            }
        }
        self.full
            .lrf
            .atom_group
            .as_mut_slice()
            .copy_from_slice(&atom_group);
        if self.full.lrf.centre.len < ng {
            self.full.lrf.centre = Shared::new(&self.device, ng.max(1))?;
        }
        let phi_len = ng * 20;
        if self.full.lrf.phi.len < phi_len {
            self.full.lrf.phi = Shared::new(&self.device, phi_len.max(20))?;
        }
        self.full.lrf.has_lrf = has_lrf;
        self.full.lrf.key = None;
        self.full.lrf.topo_key = Some(LrfTopoKey {
            tables_id: sp.tables_id(),
            ng,
            has_lrf,
            excl: sp.excl.clone(),
            is_q: sp.is_q.clone(),
        });
        Ok(true)
    }

    /// Uploads static charge-group, exclusion, 1-4, and `ljcod` tables and
    /// allocates scratch buffers for on-GPU pair-list + LRF rebuilds (cached
    /// by topology + cutoffs). Returns `Ok(false)` if any structural invariant
    /// is outside the GPU list-rebuild contract (P7 fallback to CPU lists).
    #[allow(clippy::too_many_arguments)]
    pub fn sync_list_topology(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        rcpp: f64,
        rcpw: f64,
        rcww: f64,
        rc_lrf: Option<f64>,
    ) -> Result<bool, String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: list topology changed during a GPU pass"
        );
        let n = self.natom;
        let ns = self.nat_solute;
        let nwat = sv.nwat;
        let ncgp_sol = sp.ncgp_solute;
        let ng_total = sp.groups.len();
        let ntypes = sp.avdw.len();
        let has_lrf = rc_lrf.is_some();
        if let Some(k) = &self.lists.key
            && k.tables_id == sp.tables_id()
            && k.natom == n
            && k.nat_solute == ns
            && k.nwat == nwat
            && k.ncgp_solute == ncgp_sol
            && k.ng_total == ng_total
            && k.ntypes == ntypes
            && k.switch_atoms == sp.switch_atoms
            && k.has_lrf == has_lrf
            && k.rcpp == rcpp.to_bits()
            && k.rcpw == rcpw.to_bits()
            && k.rcww == rcww.to_bits()
            && k.rc_lrf == rc_lrf.map(f64::to_bits)
            && k.excl == sp.excl
            && k.is_q == sp.is_q
            && k.ljcod == sp.ljcod
        {
            if self.lists.uni.neigh_capacity != self.neigh.len as u32 {
                self.lists.uni.neigh_capacity = self.neigh.len as u32;
                self.lists.uniforms.as_mut_slice()[0] = self.lists.uni;
            }
            return Ok(self.lists.active);
        }

        let fail = |this: &mut Self| -> Result<bool, String> {
            this.lists.active = false;
            this.lists.key = None;
            Ok(false)
        };
        if sp.iac.len() != n
            || sv.nat_solute != ns
            || n != ns + 3 * nwat
            || sp.excl.len() != n
            || sp.is_q.len() != n
            || ncgp_sol + nwat != ng_total
            || ng_total > 65_536
            || !rcpp.is_finite()
            || rcpp < 0.0
            || !rcpw.is_finite()
            || rcpw < 0.0
            || !rcww.is_finite()
            || rcww < 0.0
            || rc_lrf.is_some_and(|r| !r.is_finite() || r < 0.0)
        {
            return fail(self);
        }
        let rcpp_f = rcpp as f32;
        let rcpp2_f = (rcpp * rcpp) as f32;
        let rcpw2_f = (rcpw * rcpw) as f32;
        let rcww2_f = (rcww * rcww) as f32;
        let rclrf2_f = rc_lrf.map_or(0.0f32, |r| (r * r) as f32);
        if ![rcpp_f, rcpp2_f, rcpw2_f, rcww2_f, rclrf2_f]
            .iter()
            .all(|v| v.is_finite())
        {
            return fail(self);
        }

        // Validate water groups map 1-to-1 to `[ns + 3*w, ns + 3*w + 1, ns + 3*w + 2]`.
        for w in 0..nwat {
            let o = ns + 3 * w;
            let (_, ref members) = sp.groups[ncgp_sol + w];
            if members.len() != 3 || members[0] != o || members[1] != o + 1 || members[2] != o + 2 {
                return fail(self);
            }
        }

        // Build solute charge-group tables.
        let mut sol_groups = Vec::with_capacity(ncgp_sol);
        let mut sol_group_atoms = Vec::with_capacity(ns);
        let mut sol_group_nonq = Vec::with_capacity(ns);
        let mut atom_sol_group = vec![u32::MAX; ns];
        for (g, &(si, ref members)) in sp.groups[..ncgp_sol].iter().enumerate() {
            if members.is_empty() || si >= ns {
                return fail(self);
            }
            let atom_start = sol_group_atoms.len() as u32;
            let nonq_start = sol_group_nonq.len() as u32;
            let excluded = sp.excl[si];
            let mut nonq_tmp = Vec::with_capacity(members.len());
            for &a in members {
                if a >= ns {
                    return fail(self);
                }
                sol_group_atoms.push(a as u32);
                if !sp.is_q[a] {
                    nonq_tmp.push(a as u32);
                    if !excluded {
                        if atom_sol_group[a] != u32::MAX {
                            return fail(self);
                        }
                        atom_sol_group[a] = g as u32;
                    }
                }
            }
            nonq_tmp.sort_unstable();
            sol_group_nonq.extend_from_slice(&nonq_tmp);
            sol_groups.push(GpuSolGroup {
                switch_atom: si as u32,
                last_atom: *members.last().unwrap() as u32,
                atom_start,
                atom_end: sol_group_atoms.len() as u32,
                nonq_start,
                nonq_end: sol_group_nonq.len() as u32,
                excluded: u32::from(excluded),
                pad: 0,
            });
        }
        let water_excl: Vec<u32> = (0..nwat).map(|w| u32::from(sp.excl[ns + 3 * w])).collect();
        let atom_iac: Vec<u32> = sp.iac.iter().map(|&t| t as u32).collect();
        let mut ljcod_table = Vec::with_capacity(ntypes * ntypes);
        for ti in 0..ntypes {
            for tj in 0..ntypes {
                let code = sp.ljcod[ti][tj];
                if !(1..=3).contains(&code) {
                    return fail(self);
                }
                let c = usize::from(code - 1);
                let lj_zero = sp.avdw[ti][c] * sp.avdw[tj][c] == 0.0
                    && sp.bvdw[ti][c] * sp.bvdw[tj][c] == 0.0;
                ljcod_table.push(u32::from(code) | (u32::from(lj_zero) << 8));
            }
        }
        let masks = sp.gpu_excl_and_14();

        // Upload static buffers.
        let upload_u32 = |buf: &mut Shared<u32>, data: &[u32]| -> Result<(), String> {
            if buf.len < data.len() {
                *buf = Shared::new(&self.device, data.len().max(1))?;
            }
            buf.as_mut_slice()[..data.len()].copy_from_slice(data);
            Ok(())
        };
        if self.lists.sol_groups.len < sol_groups.len() {
            self.lists.sol_groups = Shared::new(&self.device, sol_groups.len().max(1))?;
        }
        self.lists.sol_groups.as_mut_slice()[..sol_groups.len()].copy_from_slice(&sol_groups);
        upload_u32(&mut self.lists.sol_group_atoms, &sol_group_atoms)?;
        upload_u32(&mut self.lists.sol_group_nonq, &sol_group_nonq)?;
        upload_u32(&mut self.lists.atom_sol_group, &atom_sol_group)?;
        upload_u32(&mut self.lists.water_excl, &water_excl)?;
        upload_u32(&mut self.lists.atom_iac, &atom_iac)?;
        upload_u32(&mut self.lists.ljcod_table, &ljcod_table)?;
        if self.lists.excl_near.len < masks.excl_near.len() {
            self.lists.excl_near = Shared::new(&self.device, masks.excl_near.len().max(1))?;
        }
        self.lists.excl_near.as_mut_slice()[..masks.excl_near.len()]
            .copy_from_slice(&masks.excl_near);
        upload_u32(&mut self.lists.excl_long_offsets, &masks.excl_long_offsets)?;
        upload_u32(
            &mut self.lists.excl_long_partners,
            &masks.excl_long_partners,
        )?;
        if self.lists.p14_near.len < masks.p14_near.len() {
            self.lists.p14_near = Shared::new(&self.device, masks.p14_near.len().max(1))?;
        }
        self.lists.p14_near.as_mut_slice()[..masks.p14_near.len()].copy_from_slice(&masks.p14_near);
        upload_u32(&mut self.lists.p14_long_offsets, &masks.p14_long_offsets)?;
        upload_u32(&mut self.lists.p14_long_partners, &masks.p14_long_partners)?;

        // Allocate dynamic scratch buffers.
        let pp_words = ncgp_sol.div_ceil(32);
        let pw_words = nwat.div_ceil(32);
        if self.lists.sol_bounds.len < ncgp_sol {
            self.lists.sol_bounds = Shared::new(&self.device, ncgp_sol.max(1))?;
        }
        let ensure_u32 = |buf: &mut Shared<u32>, len: usize| -> Result<(), String> {
            if buf.len < len {
                *buf = Shared::new(&self.device, len.max(1))?;
            }
            Ok(())
        };
        ensure_u32(&mut self.lists.pp_near, ncgp_sol * pp_words)?;
        ensure_u32(&mut self.lists.pp_field, ncgp_sol * pp_words)?;
        ensure_u32(&mut self.lists.pw_near, ncgp_sol * pw_words)?;
        ensure_u32(&mut self.lists.pw_field, ncgp_sol * pw_words)?;
        ensure_u32(&mut self.lists.wp_near, nwat * pp_words)?;
        ensure_u32(&mut self.lists.wp_field, nwat * pp_words)?;
        ensure_u32(&mut self.lists.ww_near, nwat * pw_words)?;
        ensure_u32(&mut self.lists.ww_field, nwat * pw_words)?;
        if self.lists.atom_counts.len < n {
            self.lists.atom_counts = Shared::new(&self.device, n.max(1))?;
        }
        if !self.lists.neigh_cap_pinned {
            let initial_est = (n * 512).max(1 << 16);
            if self.neigh.len < initial_est {
                let mut new_neigh = Shared::new(&self.device, initial_est)?;
                let old_len = self.neigh.len;
                new_neigh.as_mut_slice()[..old_len].copy_from_slice(self.neigh.as_slice());
                self.neigh = new_neigh;
            }
        }
        if self.full.lrf.centre.len < ng_total {
            self.full.lrf.centre = Shared::new(&self.device, ng_total.max(1))?;
        }
        if self.full.lrf.phi.len < ng_total * 20 {
            self.full.lrf.phi = Shared::new(&self.device, (ng_total * 20).max(20))?;
        }

        let uniform_water = nwat > 0 && {
            let (to, th1, th2) = (sp.iac[ns], sp.iac[ns + 1], sp.iac[ns + 2]);
            (1..nwat).all(|w| {
                let o = ns + 3 * w;
                sp.iac[o] == to && sp.iac[o + 1] == th1 && sp.iac[o + 2] == th2
            })
        };
        let uni = ListUniforms {
            natom: n as u32,
            nat_solute: ns as u32,
            nwat: nwat as u32,
            ncgp_solute: ncgp_sol as u32,
            ntypes: ntypes as u32,
            switch_atoms: u32::from(sp.switch_atoms),
            has_lrf: u32::from(has_lrf),
            pp_words: pp_words as u32,
            pw_words: pw_words as u32,
            neigh_capacity: self.neigh.len as u32,
            rcpp: rcpp_f,
            rcpp2: rcpp2_f,
            rcpw2: rcpw2_f,
            rcww2: rcww2_f,
            rclrf2: rclrf2_f,
            uniform_water: u32::from(uniform_water),
        };
        self.lists.uni = uni;
        self.lists.uniforms.as_mut_slice()[0] = uni;
        self.lists.active = true;
        self.lists.key = Some(ListTopoKey {
            tables_id: sp.tables_id(),
            natom: n,
            nat_solute: ns,
            nwat,
            ncgp_solute: ncgp_sol,
            ng_total,
            ntypes,
            switch_atoms: sp.switch_atoms,
            has_lrf,
            rcpp: rcpp.to_bits(),
            rcpw: rcpw.to_bits(),
            rcww: rcww.to_bits(),
            rc_lrf: rc_lrf.map(f64::to_bits),
            excl: sp.excl.clone(),
            is_q: sp.is_q.clone(),
            ljcod: sp.ljcod.clone(),
        });
        Ok(true)
    }

    /// Grows the shared GPU `neigh` buffer to at least `min_cap` entries and
    /// refreshes `ListUniforms::neigh_capacity`.
    pub fn grow_neigh(&mut self, needed: usize) -> Result<(), String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: cannot grow neigh buffer during a GPU pass"
        );
        let new_cap = ((needed.saturating_mul(3) / 2).max(needed + 1024)).max(1 << 16);
        self.neigh = Shared::new(&self.device, new_cap)?;
        self.lists.neigh_cap_pinned = false;
        self.lists.uni.neigh_capacity = new_cap as u32;
        self.lists.uniforms.as_mut_slice()[0] = self.lists.uni;
        Ok(())
    }

    /// Test helper: sets `neigh` buffer capacity to `cap` (pinned until a
    /// bit-16 overflow triggers [`Self::grow_neigh`]).
    pub fn set_neigh_capacity_for_test(&mut self, cap: usize) -> Result<(), String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: cannot resize neigh buffer during a GPU pass"
        );
        let cap = cap.max(1);
        self.neigh = Shared::new(&self.device, cap)?;
        self.lists.neigh_cap_pinned = true;
        self.lists.uni.neigh_capacity = cap as u32;
        self.lists.uniforms.as_mut_slice()[0] = self.lists.uni;
        Ok(())
    }

    #[allow(unsafe_code)]
    fn encode_rebuild_bounds(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let u = self.lists.uni;
        let ng_total = (u.ncgp_solute + u.nwat) as usize;
        if ng_total == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.lists.bounds_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.lists.sol_groups.buf,
            &self.lists.sol_group_atoms.buf,
            &self.lists.sol_bounds.buf,
            &self.full.lrf.centre.buf,
            &self.resident.batch_error_flag.buf,
            &self.lists.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..7 of `rebuild_group_bounds`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder
            .dispatchThreads_threadsPerThreadgroup(size(ng_total), size(self.lists.bounds_width));
    }

    #[allow(unsafe_code)]
    fn encode_rebuild_ww(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let u = self.lists.uni;
        let nwat = u.nwat as usize;
        let pw_words = u.pw_words as usize;
        if nwat == 0 || pw_words == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.lists.ww_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.lists.water_excl.buf,
            &self.lists.ww_near.buf,
            &self.lists.ww_field.buf,
            &self.lists.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..5 of `rebuild_ww_shells`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(nwat * pw_words),
            size(self.lists.ww_width),
        );
    }

    #[allow(unsafe_code)]
    fn encode_rebuild_pp(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let ncgp_sol = self.lists.uni.ncgp_solute as usize;
        if ncgp_sol == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.lists.pp_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.lists.sol_groups.buf,
            &self.lists.sol_group_atoms.buf,
            &self.lists.sol_bounds.buf,
            &self.lists.pp_near.buf,
            &self.lists.pp_field.buf,
            &self.lists.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..7 of `rebuild_pp_shells`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(ncgp_sol), size(256));
    }

    #[allow(unsafe_code)]
    fn encode_rebuild_pw(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let u = self.lists.uni;
        let ncgp_sol = u.ncgp_solute as usize;
        let nwat = u.nwat as usize;
        if ncgp_sol == 0 || nwat == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.lists.pw_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.lists.sol_groups.buf,
            &self.lists.sol_group_atoms.buf,
            &self.lists.sol_bounds.buf,
            &self.lists.water_excl.buf,
            &self.lists.pw_near.buf,
            &self.lists.pw_field.buf,
            &self.lists.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..8 of `rebuild_pw_shells`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(ncgp_sol), size(256));
    }

    #[allow(unsafe_code)]
    fn encode_rebuild_transpose(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let u = self.lists.uni;
        let nwat = u.nwat as usize;
        let pp_words = u.pp_words as usize;
        if nwat == 0 || pp_words == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.lists.transpose_pipe);
        for (index, buffer) in [
            &self.lists.pw_near.buf,
            &self.lists.pw_field.buf,
            &self.lists.wp_near.buf,
            &self.lists.wp_field.buf,
            &self.lists.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..5 of `transpose_pw_to_wp`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(nwat * pp_words),
            size(self.lists.transpose_width),
        );
    }

    #[allow(unsafe_code)]
    fn encode_rebuild_count(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.lists.count_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.lists.sol_groups.buf,
            &self.lists.sol_group_nonq.buf,
            &self.lists.atom_sol_group.buf,
            &self.lists.water_excl.buf,
            &self.lists.atom_iac.buf,
            &self.lists.ljcod_table.buf,
            &self.lists.excl_near.buf,
            &self.lists.excl_long_offsets.buf,
            &self.lists.excl_long_partners.buf,
            &self.lists.pp_near.buf,
            &self.lists.pw_near.buf,
            &self.lists.wp_near.buf,
            &self.lists.ww_near.buf,
            &self.lists.atom_counts.buf,
            &self.lists.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..16 of `count_neigh`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder
            .dispatchThreads_threadsPerThreadgroup(size(self.natom), size(self.lists.count_width));
    }

    #[allow(unsafe_code)]
    fn encode_rebuild_prefix(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.lists.prefix_pipe);
        for (index, buffer) in [
            &self.lists.atom_counts.buf,
            &self.offsets.buf,
            &self.lists.total_neigh.buf,
            &self.resident.batch_error_flag.buf,
            &self.lists.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..5 of `prefix_sum_offsets`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(256));
    }

    #[allow(unsafe_code)]
    fn encode_rebuild_lrf(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let u = self.lists.uni;
        let ng_total = (u.ncgp_solute + u.nwat) as usize;
        if u.has_lrf == 0 || ng_total == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.lists.lrf_pipe);
        for (index, buffer) in [
            &self.atoms_f4.buf,
            &self.lists.sol_groups.buf,
            &self.lists.sol_group_nonq.buf,
            &self.lists.water_excl.buf,
            &self.lists.pp_field.buf,
            &self.lists.pw_field.buf,
            &self.lists.wp_field.buf,
            &self.lists.ww_field.buf,
            &self.full.lrf.centre.buf,
            &self.full.lrf.phi.buf,
            &self.lists.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..11 of `build_lrf_fields`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(ng_total), size(64));
    }

    #[allow(unsafe_code)]
    fn encode_rebuild_fill(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.lists.fill_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.lists.sol_groups.buf,
            &self.lists.sol_group_nonq.buf,
            &self.lists.atom_sol_group.buf,
            &self.lists.water_excl.buf,
            &self.lists.atom_iac.buf,
            &self.lists.ljcod_table.buf,
            &self.lists.excl_near.buf,
            &self.lists.excl_long_offsets.buf,
            &self.lists.excl_long_partners.buf,
            &self.lists.p14_near.buf,
            &self.lists.p14_long_offsets.buf,
            &self.lists.p14_long_partners.buf,
            &self.lists.pp_near.buf,
            &self.lists.pw_near.buf,
            &self.lists.wp_near.buf,
            &self.lists.ww_near.buf,
            &self.offsets.buf,
            &self.neigh.buf,
            &self.resident.batch_error_flag.buf,
            &self.lists.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..21 of `fill_neigh`, offset 0, buffers owned by `self`;
            // writes stay within `offsets[i]` bounded by `neigh_capacity` (checked before
            // writing via `batch_error_flag & 16u`).
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        let sol_t = ((self.lists.uni.nat_solute as usize) * 8).div_ceil(32) * 32;
        let wat_t = ((self.lists.uni.nwat as usize) * 8).div_ceil(32) * 32;
        let total_t = sol_t + wat_t;
        if total_t > 0 {
            let tg = 128usize.min(self.lists.fill_pipe.maxTotalThreadsPerThreadgroup());
            encoder.dispatchThreads_threadsPerThreadgroup(size(total_t), size(tg));
        }
    }

    /// Encodes all GPU pair-list, neighbour-table, and LRF rebuild kernels into
    /// an active concurrent compute encoder (ready for `pair_forces`).
    fn encode_gpu_rebuild(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let u = self.lists.uni;
        // Stage 1 (concurrent): `rebuild_group_bounds` + `rebuild_ww_shells`.
        self.encode_rebuild_bounds(encoder);
        self.encode_rebuild_ww(encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

        // Stage 2 (concurrent): `rebuild_pp_shells` + `rebuild_pw_shells`.
        self.encode_rebuild_pp(encoder);
        self.encode_rebuild_pw(encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

        // Stage 3: `transpose_pw_to_wp`.
        if u.nwat > 0 && u.pp_words > 0 {
            self.encode_rebuild_transpose(encoder);
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }

        // Stage 4: `count_neigh`.
        self.encode_rebuild_count(encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

        // Stage 5: `prefix_sum_offsets` (~0.002 ms).
        self.encode_rebuild_prefix(encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

        // Stage 6 (concurrent): `build_lrf_fields_fast` + `fill_neigh` (independent outputs).
        self.encode_rebuild_lrf(encoder);
        self.encode_rebuild_fill(encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    /// Runs one standalone GPU list + LRF rebuild at `x`, growing `neigh`
    /// transparently if needed (used both for mid-epoch overflow recovery and
    /// for [`Self::rebuild_lists_isolated`]).
    pub fn rebuild_lists_at(&mut self, x: &[f64]) -> Result<usize, String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: rebuild_lists_at during a GPU pass"
        );
        assert!(
            self.lists.active,
            "Metal: sync_list_topology must succeed first"
        );
        self.resident.state_resident = false;
        self.upload_positions(x);
        for _ in 0..2 {
            self.resident.batch_error_flag.as_mut_slice()[0] = 0;
            self.lists.total_neigh.as_mut_slice()[0] = 0;
            let command = self
                .queue
                .commandBuffer()
                .expect("Metal: no command buffer");
            let encoder = command
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .expect("Metal: no compute encoder");
            self.encode_gpu_rebuild(&encoder);
            encoder.endEncoding();
            command.commit();
            command.waitUntilCompleted();
            if command.status() != MTLCommandBufferStatus::Completed {
                let why = command
                    .error()
                    .map_or_else(String::new, |e| e.localizedDescription().to_string());
                panic!("Metal: GPU list rebuild command buffer failed: {why}");
            }
            let flag = self.resident.batch_error_flag.as_slice()[0];
            let total = self.lists.total_neigh.as_slice()[0] as usize;
            if (flag & 16) != 0 {
                self.grow_neigh(total)?;
                continue;
            }
            if flag != 0 {
                return Err(format!("GPU list rebuild flagged error {flag:#x}"));
            }
            return Ok(total);
        }
        Err("GPU list rebuild exceeded capacity retry limit".into())
    }

    /// Diagnostic hook for `I8.a(1)`: runs GPU pair-list + LRF rebuild at `x`
    /// and returns the resulting `offsets`, `neigh`, and LRF centre/phi buffers.
    pub fn rebuild_lists_isolated(&mut self, x: &[f64]) -> Result<GpuRebuildCheck, String> {
        let total_neigh = self.rebuild_lists_at(x)?;
        let ng_total = (self.lists.uni.ncgp_solute + self.lists.uni.nwat) as usize;
        let offsets = self.offsets.as_slice()[..self.natom].to_vec();
        let neigh = self.neigh.as_slice()[..total_neigh].to_vec();
        let origin = self.origin;
        let mut lrf_centres = Vec::with_capacity(ng_total);
        let mut lrf_phi0 = Vec::with_capacity(ng_total);
        for lc in &self.full.lrf.centre.as_slice()[..ng_total] {
            lrf_centres.push([
                f64::from(lc.hi[0]) + f64::from(lc.lo[0]) + origin[0],
                f64::from(lc.hi[1]) + f64::from(lc.lo[1]) + origin[1],
                f64::from(lc.hi[2]) + f64::from(lc.lo[2]) + origin[2],
            ]);
            lrf_phi0.push(f64::from(lc.phi0_hi) + f64::from(lc.phi0_lo));
        }
        let phi_slice = &self.full.lrf.phi.as_slice()[..ng_total * 20];
        let mut lrf_phi20 = Vec::with_capacity(ng_total);
        for g in 0..ng_total {
            let mut row = [0.0f32; 20];
            row.copy_from_slice(&phi_slice[20 * g..20 * (g + 1)]);
            lrf_phi20.push(row);
        }
        Ok(GpuRebuildCheck {
            offsets,
            neigh,
            total_neigh,
            lrf_centres,
            lrf_phi0,
            lrf_phi20,
        })
    }

    /// Syncs `fix_shell`/`radial` and `aux_terms` (Gapsys `Q–Q` + input
    /// restraints) tables onto the GPU when parameters or `lambdas` change.
    /// Returns `Ok(false)` if any parameter is uncovered or nonfinite in f32.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_full_terms(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        restraints: &SphereRestraints,
        input: &InputRestraints,
        qp: Option<&QPairs>,
        lambdas: &[f64],
    ) -> Result<bool, String> {
        assert!(
            self.pending.is_none(),
            "Metal: full-force parameters changed during a force call"
        );
        if !self.sync_fix_and_radial(sv, restraints)? {
            return Ok(false);
        }
        self.sync_aux(sp, input, qp, lambdas)
    }

    fn sync_fix_and_radial(
        &mut self,
        sv: &Solvent,
        restraints: &SphereRestraints,
    ) -> Result<bool, String> {
        let key = FixKey {
            excl: restraints.excl.clone(),
            shell: restraints.shell.clone(),
            solvent_switch: restraints.solvent_switch.clone(),
            nwat: sv.nwat,
            xtop_ptr: restraints.xtop.as_ptr() as usize,
            xtop_len: restraints.xtop.len(),
            fk_pshell: restraints.fk_pshell.to_bits(),
            xwcent: restraints.xwcent.map(f64::to_bits),
            rwat: restraints.rwat.to_bits(),
            fk_wsphere: restraints.fk_wsphere.to_bits(),
            dwmz: restraints.dwmz.to_bits(),
            awmz: restraints.awmz.to_bits(),
        };
        if self.full.fix.key.as_ref() == Some(&key) {
            return Ok(true);
        }
        let n = self.natom;
        if restraints.excl.len() != n
            || restraints.shell.len() != n
            || restraints.xtop.len() != 3 * n
        {
            self.full.fix.key = None;
            return Ok(false);
        }
        let (xwcent_hi, xwcent_lo) = split_vec3(restraints.xwcent, self.origin);
        let fk_pshell = restraints.fk_pshell as f32;
        let fk_wsphere = restraints.fk_wsphere as f32;
        let dwmz = restraints.dwmz as f32;
        let awmz = restraints.awmz as f32;
        if !xwcent_hi
            .iter()
            .chain(&xwcent_lo)
            .chain(&[fk_pshell, fk_wsphere, dwmz, awmz])
            .all(|v| v.is_finite())
        {
            self.full.fix.key = None;
            return Ok(false);
        }
        let mut is_radial = vec![false; n];
        if sv.nwat > 0 {
            for &i in &restraints.solvent_switch {
                if i >= n {
                    self.full.fix.key = None;
                    return Ok(false);
                }
                if !restraints.excl[i] {
                    if is_radial[i] {
                        // Duplicate switching atom would need two terms.
                        self.full.fix.key = None;
                        return Ok(false);
                    }
                    is_radial[i] = true;
                }
            }
        }
        let mut fix_atoms = Vec::with_capacity(n);
        for i in 0..n {
            let excl = restraints.excl[i];
            let sh = restraints.shell[i];
            let fk = if excl {
                200.0f32
            } else if sh {
                fk_pshell
            } else {
                0.0f32
            };
            let flags = u32::from(excl) | (u32::from(sh) << 1) | (u32::from(is_radial[i]) << 2);
            let (xtop_hi, xtop_lo) = split_vec3(
                [
                    restraints.xtop[3 * i],
                    restraints.xtop[3 * i + 1],
                    restraints.xtop[3 * i + 2],
                ],
                self.origin,
            );
            if !xtop_hi.iter().chain(&xtop_lo).all(|v| v.is_finite()) {
                self.full.fix.key = None;
                return Ok(false);
            }
            fix_atoms.push(FixAtom {
                xtop_hi,
                fk,
                xtop_lo,
                flags,
            });
        }
        self.full
            .fix
            .fix_atoms
            .as_mut_slice()
            .copy_from_slice(&fix_atoms);
        self.full.fix.xwcent_hi = xwcent_hi;
        self.full.fix.xwcent_lo = xwcent_lo;
        self.full.fix.fk_wsphere = fk_wsphere;
        self.full.fix.dwmz = dwmz;
        self.full.fix.awmz = awmz;
        self.full.fix.key = Some(key);
        Ok(true)
    }

    fn sync_aux(
        &mut self,
        sp: &SolutePairs,
        input: &InputRestraints,
        qp: Option<&QPairs>,
        lambdas: &[f64],
    ) -> Result<bool, String> {
        if !input.gpu_covered() {
            self.full.aux.key = None;
            return Ok(false);
        }
        let nl_table_lambdas = qp
            .and_then(|q| q.nonlinear.as_deref())
            .map(|nl| nl.table_lambdas.clone())
            .unwrap_or_default();
        let qq_ptrs = qp
            .map(|q| {
                q.qq.iter()
                    .map(|v| (v.as_ptr() as usize, v.len()))
                    .collect()
            })
            .unwrap_or_default();
        let key = AuxKey {
            tables_id: sp.tables_id(),
            el14: sp.el14_scale.to_bits(),
            lambdas: lambdas.iter().map(|v| v.to_bits()).collect(),
            nl_table_lambdas,
            qq_ptrs,
            seq: input
                .seq()
                .iter()
                .map(|&(a, b, fk, ih, m)| (a, b, fk.to_bits(), ih, m))
                .collect(),
            pos: input
                .pos()
                .iter()
                .map(|&(i, x0, fk, s)| (i, x0.map(f64::to_bits), fk.map(f64::to_bits), s))
                .collect(),
            dist: input
                .dist()
                .iter()
                .map(|&(i, j, d1, d2, fk, s)| (i, j, d1.to_bits(), d2.to_bits(), fk.to_bits(), s))
                .collect(),
            angle: input
                .angle()
                .iter()
                .map(|&(i, j, k, ang, fk, s)| (i, j, k, ang.to_bits(), fk.to_bits(), s))
                .collect(),
            wall: input
                .wall()
                .iter()
                .map(|&(a, b, dw, fk, am, dm, ih)| {
                    (
                        a,
                        b,
                        dw.to_bits(),
                        fk.to_bits(),
                        am.to_bits(),
                        dm.to_bits(),
                        ih,
                    )
                })
                .collect(),
            xwcent: input.xwcent().map(f64::to_bits),
        };
        if self.full.aux.key.as_ref() == Some(&key) {
            return Ok(true);
        }

        let n = self.natom;
        let mut all_finite = true;
        let mut f32_chk = |v: f64| -> f32 {
            let f = v as f32;
            if !f.is_finite() {
                all_finite = false;
            }
            f
        };

        // 1. Gapsys Q-Q / Q-solute-in-qq terms.
        let mut qqs: Vec<AuxQq> = Vec::new();
        if let Some(qp) = qp {
            let Some(nl) = qp.nonlinear.as_deref() else {
                self.full.aux.key = None;
                return Ok(false);
            };
            let SoftcoreMethod::Gapsys { .. } = nl.method else {
                self.full.aux.key = None;
                return Ok(false);
            };
            if nl.general || nl.nstates != lambdas.len() {
                self.full.aux.key = None;
                return Ok(false);
            }
            for s in 0..nl.nstates {
                let lam = lambdas[s];
                for p in &qp.qq[s] {
                    if p.ljcod == 2 || p.ljcod < 1 || p.ljcod > 3 {
                        self.full.aux.key = None;
                        return Ok(false);
                    }
                    let i = qp.iqseq[p.iq];
                    let j = p.j;
                    if i >= n || j >= n {
                        self.full.aux.key = None;
                        return Ok(false);
                    }
                    let code = p.ljcod;
                    let c = usize::from(code - 1);
                    let ti = qp.qiac[p.iq][s];
                    let qi = f64::from(qp.qcrg[p.iq][s]);
                    let (c12, c6, sigma, qj, col) = match p.jq {
                        Some(jq) => {
                            let tj = qp.qiac[jq][s];
                            let (a, b, sg) = lj_pair(
                                sp.geometric,
                                qp.qavdw[ti][c],
                                qp.qbvdw[ti][c],
                                qp.qavdw[tj][c],
                                qp.qbvdw[tj][c],
                            );
                            (a, b, sg, f64::from(qp.qcrg[jq][s]), nl.natyps + jq)
                        }
                        None => {
                            let tj = sp.iac[j];
                            let (a, b, sg) = lj_pair(
                                sp.geometric,
                                qp.qavdw[ti][c],
                                qp.qbvdw[ti][c],
                                sp.avdw[tj][c],
                                sp.bvdw[tj][c],
                            );
                            (a, b, sg, f64::from(sp.atoms[j].crg), tj)
                        }
                    };
                    let mut qq = qi * qj * p.el_scale;
                    if code == 3 {
                        qq *= sp.el14_scale;
                    }
                    if lam == 0.0 || (c12 == 0.0 && c6 == 0.0 && qq == 0.0) {
                        continue;
                    }
                    let pair_on = nl.enabled[p.iq][s] || p.jq.is_some_and(|jq| nl.enabled[jq][s]);
                    let (rsc_lj, rsc_q) = if pair_on {
                        let (qi_e, qj_e) = (qi / nl.sqrt_cc, qj / nl.sqrt_cc);
                        if nl.general || code != 1 {
                            let dec = (1.0 - lam).max(0.0);
                            (
                                nl.method.lj_radius(sigma, dec),
                                nl.method.coulomb_radius(qi_e, qj_e, dec),
                            )
                        } else {
                            (
                                nl.rsc_table(p.iq, col, s),
                                nl.q_factor(p.iq, s) * nl.method.charge_factor(qi_e, qj_e),
                            )
                        }
                    } else {
                        (0.0, 0.0)
                    };
                    let (rlj2, inv_rlj, k_rep, k_att) = if rsc_lj > 0.0 {
                        let inv = 1.0 / rsc_lj;
                        (
                            f32_chk(rsc_lj * rsc_lj),
                            f32_chk(inv),
                            f32_chk(c12 * inv.powi(13)),
                            f32_chk(c6 * inv.powi(7)),
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    let (rq2, inv_rq, k_el) = if rsc_q > 0.0 {
                        let inv = 1.0 / rsc_q;
                        (
                            f32_chk(rsc_q * rsc_q),
                            f32_chk(inv),
                            f32_chk(qq * inv * inv),
                        )
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let overlap_active = u32::from(lam > 1.0e-12);
                    qqs.push(AuxQq {
                        i: i as u32,
                        j: j as u32,
                        slot_i: 0,
                        slot_j: 0,
                        c12: f32_chk(c12),
                        c6: f32_chk(c6),
                        rlj2,
                        inv_rlj,
                        k_rep,
                        k_att,
                        qq: f32_chk(qq),
                        rq2,
                        inv_rq,
                        k_el,
                        lam: f32_chk(lam),
                        overlap_active,
                    });
                }
            }
        }

        // 2. Input restraints: seq0 + pos -> AuxPos, dist -> AuxDist, angle -> AuxAngle, wall -> AuxWall.
        let wgt = |s: usize| -> Option<f64> {
            if s == 0 {
                Some(1.0)
            } else {
                lambdas.get(s - 1).copied()
            }
        };
        let heavy = input.heavy();
        let xtop = input.xtop();
        let mut poses: Vec<AuxPos> = Vec::new();
        for &(a, b, fk, ih, mode) in input.seq() {
            if mode == 1 || mode == 2 || a > b || b >= n || xtop.len() < 3 * (b + 1) {
                self.full.aux.key = None;
                return Ok(false);
            }
            let fk_f = f32_chk(fk);
            for i in a..=b {
                if heavy[i] || ih {
                    let (x0_hi, x0_lo) =
                        split_vec3([xtop[3 * i], xtop[3 * i + 1], xtop[3 * i + 2]], self.origin);
                    if !x0_hi.iter().chain(&x0_lo).all(|v| v.is_finite()) {
                        self.full.aux.key = None;
                        return Ok(false);
                    }
                    poses.push(AuxPos {
                        atom: i as u32,
                        slot: 0,
                        x0_hi,
                        fk_x: fk_f,
                        x0_lo,
                        fk_y: fk_f,
                        fk_z: fk_f,
                        pad: 0,
                    });
                }
            }
        }
        for &(i, x0, fk, s) in input.pos() {
            let Some(w) = wgt(s) else {
                self.full.aux.key = None;
                return Ok(false);
            };
            if i >= n {
                self.full.aux.key = None;
                return Ok(false);
            }
            let (x0_hi, x0_lo) = split_vec3(x0, self.origin);
            if !x0_hi.iter().chain(&x0_lo).all(|v| v.is_finite()) {
                self.full.aux.key = None;
                return Ok(false);
            }
            poses.push(AuxPos {
                atom: i as u32,
                slot: 0,
                x0_hi,
                fk_x: f32_chk(fk[0] * w),
                x0_lo,
                fk_y: f32_chk(fk[1] * w),
                fk_z: f32_chk(fk[2] * w),
                pad: 0,
            });
        }

        let mut dists: Vec<AuxDist> = Vec::new();
        for &(i, j, d1, d2, fk, s) in input.dist() {
            let Some(w) = wgt(s) else {
                self.full.aux.key = None;
                return Ok(false);
            };
            if i >= n || j >= n {
                self.full.aux.key = None;
                return Ok(false);
            }
            dists.push(AuxDist {
                i: i as u32,
                j: j as u32,
                slot_i: 0,
                slot_j: 0,
                d1: f32_chk(d1),
                d2: f32_chk(d2),
                fk_w: f32_chk(w * fk),
                pad: 0,
            });
        }

        let deg2rad = f64::from(PI_F32) / 180.0;
        let mut angles: Vec<AuxAngle> = Vec::new();
        for &(i, j, k, ang, fk, s) in input.angle() {
            let Some(w) = wgt(s) else {
                self.full.aux.key = None;
                return Ok(false);
            };
            if i >= n || j >= n || k >= n {
                self.full.aux.key = None;
                return Ok(false);
            }
            angles.push(AuxAngle {
                i: i as u32,
                j: j as u32,
                k: k as u32,
                slot_i: 0,
                slot_j0: 0,
                slot_j1: 0,
                slot_k: 0,
                ang_rad: f32_chk(ang * deg2rad),
                fk_w: f32_chk(w * fk),
                pad: 0,
            });
        }

        let mut walls: Vec<AuxWall> = Vec::new();
        for &(a, b, dw, fk, am, dm, ih) in input.wall() {
            if a > b || b >= n {
                self.full.aux.key = None;
                return Ok(false);
            }
            let (dw_f, fk_f, am_f, dm_f) = (f32_chk(dw), f32_chk(fk), f32_chk(am), f32_chk(dm));
            for i in a..=b {
                if heavy[i] || ih {
                    walls.push(AuxWall {
                        atom: i as u32,
                        slot: 0,
                        dw: dw_f,
                        fk: fk_f,
                        am: am_f,
                        dm: dm_f,
                    });
                }
            }
        }

        let (xwcent_hi, xwcent_lo) = split_vec3(input.xwcent(), self.origin);
        if !all_finite || !xwcent_hi.iter().chain(&xwcent_lo).all(|v| v.is_finite()) {
            self.full.aux.key = None;
            return Ok(false);
        }

        // Assign contiguous slot indices and build deterministic per-atom CSR.
        let mut slot_next = 0usize;
        let mut counts = vec![0u32; n];
        for t in &mut qqs {
            t.slot_i = slot_next as u32;
            t.slot_j = (slot_next + 1) as u32;
            slot_next += 2;
            counts[t.i as usize] += 1;
            counts[t.j as usize] += 1;
        }
        for t in &mut poses {
            t.slot = slot_next as u32;
            slot_next += 1;
            counts[t.atom as usize] += 1;
        }
        for t in &mut dists {
            t.slot_i = slot_next as u32;
            t.slot_j = (slot_next + 1) as u32;
            slot_next += 2;
            counts[t.i as usize] += 1;
            counts[t.j as usize] += 1;
        }
        for t in &mut angles {
            t.slot_i = slot_next as u32;
            t.slot_j0 = (slot_next + 1) as u32;
            t.slot_j1 = (slot_next + 2) as u32;
            t.slot_k = (slot_next + 3) as u32;
            slot_next += 4;
            counts[t.i as usize] += 1;
            counts[t.j as usize] += 2;
            counts[t.k as usize] += 1;
        }
        for t in &mut walls {
            t.slot = slot_next as u32;
            slot_next += 1;
            counts[t.atom as usize] += 1;
        }
        let total_slots = slot_next;
        let round32 = |v: usize| v.div_ceil(32) * 32;
        let pos_tid0 = round32(qqs.len());
        let dist_tid0 = pos_tid0 + round32(poses.len());
        let angle_tid0 = dist_tid0 + round32(dists.len());
        let wall_tid0 = angle_tid0 + round32(angles.len());
        let total_tids = if !walls.is_empty() {
            wall_tid0 + walls.len()
        } else if !angles.is_empty() {
            angle_tid0 + angles.len()
        } else if !dists.is_empty() {
            dist_tid0 + dists.len()
        } else if !poses.is_empty() {
            pos_tid0 + poses.len()
        } else {
            qqs.len()
        };
        if total_slots > (u32::MAX as usize / 2) || total_tids > (u32::MAX as usize / 2) {
            self.full.aux.key = None;
            return Ok(false);
        }

        let mut atom_offsets = vec![0u32; n + 1];
        for a in 0..n {
            atom_offsets[a + 1] = atom_offsets[a] + counts[a];
        }
        let mut cursor = atom_offsets[..n].to_vec();
        let mut atom_slots = vec![0u32; total_slots];
        let mut push_slot = |atom: u32, slot: u32| {
            let p = cursor[atom as usize] as usize;
            atom_slots[p] = slot;
            cursor[atom as usize] += 1;
        };
        for t in &qqs {
            push_slot(t.i, t.slot_i);
            push_slot(t.j, t.slot_j);
        }
        for t in &poses {
            push_slot(t.atom, t.slot);
        }
        for t in &dists {
            push_slot(t.i, t.slot_i);
            push_slot(t.j, t.slot_j);
        }
        for t in &angles {
            push_slot(t.i, t.slot_i);
            push_slot(t.j, t.slot_j0);
            push_slot(t.j, t.slot_j1);
            push_slot(t.k, t.slot_k);
        }
        for t in &walls {
            push_slot(t.atom, t.slot);
        }

        if self.full.aux.qqs.len < qqs.len() {
            self.full.aux.qqs = Shared::new(&self.device, qqs.len().max(1))?;
        }
        self.full.aux.qqs.as_mut_slice()[..qqs.len()].copy_from_slice(&qqs);
        if self.full.aux.poses.len < poses.len() {
            self.full.aux.poses = Shared::new(&self.device, poses.len().max(1))?;
        }
        self.full.aux.poses.as_mut_slice()[..poses.len()].copy_from_slice(&poses);
        if self.full.aux.dists.len < dists.len() {
            self.full.aux.dists = Shared::new(&self.device, dists.len().max(1))?;
        }
        self.full.aux.dists.as_mut_slice()[..dists.len()].copy_from_slice(&dists);
        if self.full.aux.angles.len < angles.len() {
            self.full.aux.angles = Shared::new(&self.device, angles.len().max(1))?;
        }
        self.full.aux.angles.as_mut_slice()[..angles.len()].copy_from_slice(&angles);
        if self.full.aux.walls.len < walls.len() {
            self.full.aux.walls = Shared::new(&self.device, walls.len().max(1))?;
        }
        self.full.aux.walls.as_mut_slice()[..walls.len()].copy_from_slice(&walls);
        if self.full.aux.slots.len < total_slots {
            self.full.aux.slots = Shared::new(&self.device, total_slots.max(1))?;
        }
        self.full
            .aux
            .atom_offsets
            .as_mut_slice()
            .copy_from_slice(&atom_offsets);
        if self.full.aux.atom_slots.len < total_slots {
            self.full.aux.atom_slots = Shared::new(&self.device, total_slots.max(1))?;
        }
        self.full.aux.atom_slots.as_mut_slice()[..total_slots].copy_from_slice(&atom_slots);

        let au = AuxUniforms {
            n_qq: qqs.len() as u32,
            n_pos: poses.len() as u32,
            n_dist: dists.len() as u32,
            n_angle: angles.len() as u32,
            n_wall: walls.len() as u32,
            pos_tid0: pos_tid0 as u32,
            dist_tid0: dist_tid0 as u32,
            angle_tid0: angle_tid0 as u32,
            wall_tid0: wall_tid0 as u32,
            total_tids: total_tids as u32,
            term_mask: 3,
            pad0: 0,
            xwcent_hi,
            pad1: 0.0,
            xwcent_lo,
            pad2: 0.0,
        };
        self.full.aux.uni = au;
        self.full.aux.uniforms.as_mut_slice()[0] = au;
        self.full.aux.key = Some(key);
        Ok(true)
    }

    #[allow(unsafe_code)]
    fn encode_bonded_phase1_full(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        energies: bool,
    ) {
        let Some(gb) = self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) else {
            return;
        };
        if gb.uni.total_tids == 0 || gb.uni.n_bonded_atoms == 0 {
            return;
        }
        if !energies {
            self.encode_bonded_phase1(encoder);
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.bonded_pipeline_en);
        let term_buffers = [
            &self.atoms.buf,
            &gb.bonds.buf,
            &gb.angles.buf,
            &gb.torsions.buf,
            &gb.impropers.buf,
            &gb.slots.buf,
            &gb.uniforms.buf,
            &gb.tg_energies.buf,
        ];
        for (index, buffer) in term_buffers.into_iter().enumerate() {
            // SAFETY: the eight bindings of `bonded_terms` (`WANT_ENERGIES = 1`),
            // offset 0, buffers owned by `self`. `tg_energies` has `gb.num_tg`
            // 8-float records, matching `dispatchThreadgroups(gb.num_tg, 256)`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(gb.num_tg), size(256));
    }

    #[allow(unsafe_code)]
    fn encode_aux_phase1(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        if self.full.aux.uni.total_tids == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.full.aux_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.full.aux.qqs.buf,
            &self.full.aux.poses.buf,
            &self.full.aux.dists.buf,
            &self.full.aux.angles.buf,
            &self.full.aux.walls.buf,
            &self.full.aux.slots.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.aux.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: the nine bindings of `aux_terms`, offset 0, buffers owned
            // by `self`. Every atom index `< natom` and every slot index
            // `< total_slots` was validated in `sync_aux`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(self.full.aux.uni.total_tids as usize),
            size(self.full.aux_width),
        );
    }

    fn make_wpol_uniforms(
        &self,
        nwat: usize,
        shells: &[Shell],
        istep: usize,
        restraints: &SphereRestraints,
    ) -> WpolUniforms {
        let nsh = shells.len();
        let mut rout = [0.0f32; 16];
        for (dst, s) in rout.iter_mut().zip(shells) {
            *dst = s.rout;
        }
        let inner = shells.last().map_or(0.0, |s| s.rout - s.dr);
        WpolUniforms {
            nwat: nwat as u32,
            nat_solute: self.nat_solute as u32,
            nsh: nsh as u32,
            istep: istep as u32,
            wpol_frozen: u32::from(restraints.wpol_frozen),
            fkwpol: restraints.fkwpol as f32,
            pi_f32: PI_F32,
            inner,
            xwcent_hi: self.full.fix.xwcent_hi,
            pad1: 0.0,
            xwcent_lo: self.full.fix.xwcent_lo,
            pad2: 0.0,
            rout,
        }
    }

    #[allow(unsafe_code)]
    fn encode_wpol_shells_at(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        nsh: usize,
        wpol_uni_buf: &ProtocolObject<dyn MTLBuffer>,
        wpol_uni_offset: usize,
    ) {
        if nsh == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.full.wpol_shells_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.full.fix.fix_atoms.buf,
            &self.full.wpol.shells.buf,
            &self.full.wpol.out.buf,
            &self.full.nonfinite_flag.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..5 of `watpol_shells`, offset 0, buffers
            // owned by `self`. Dispatches `nsh` (<= 16) 256-thread threadgroups;
            // each water belongs to at most one shell (and `is == 0` zeroes
            // fixed/inner waters), so writes to `wpol_out` and `shells[is]`
            // are strictly disjoint.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        // SAFETY: binding 5 of `watpol_shells`, 256-byte aligned offset into a
        // buffer owned by `self` with at least `wpol_uni_offset + size_of::<WpolUniforms>()` bytes.
        unsafe { encoder.setBuffer_offset_atIndex(Some(wpol_uni_buf), wpol_uni_offset, 5) };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(nsh), size(256));
    }

    fn encode_wpol_shells(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        nsh: usize,
    ) {
        self.encode_wpol_shells_at(encoder, nsh, &self.full.wpol.uniforms.buf, 0);
    }

    #[allow(unsafe_code)]
    fn encode_combine(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        energies: bool,
    ) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let (b_off, b_as, b_sl) = match self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) {
            Some(gb) => (&gb.atom_offsets.buf, &gb.atom_slots.buf, &gb.slots.buf),
            None => (
                &self.full.dummy_u32.buf,
                &self.full.dummy_u32.buf,
                &self.full.dummy_f32_3.buf,
            ),
        };
        let pipe = if energies {
            &self.full.combine_pipe_en
        } else {
            &self.full.combine_pipe_grad
        };
        encoder.setComputePipelineState(pipe);
        let pair_out_buf = if energies {
            &self.out.buf
        } else {
            &self.out_grad.buf
        };
        let base_buffers = [
            &self.atoms.buf,
            pair_out_buf,
            b_off,
            b_as,
            b_sl,
            &self.q.q_out.buf,
            &self.full.aux.atom_offsets.buf,
            &self.full.aux.atom_slots.buf,
            &self.full.aux.slots.buf,
            &self.full.lrf.atom_group.buf,
            &self.full.lrf.centre.buf,
            &self.full.lrf.phi.buf,
            &self.full.fix.fix_atoms.buf,
            &self.full.wpol.out.buf,
            &self.full.f_tot.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.combine_uniforms.buf,
            &self.resident.thermo_state.buf,
        ];
        for (index, buffer) in base_buffers.into_iter().enumerate() {
            // SAFETY: bindings 0..18 of `combine_forces`, offset 0, buffers owned
            // by `self`. Every optional read is gated by its uniform flag and
            // validated bounds; writes go only to `f_tot[0..natom]` and relaxed
            // atomic `nonfinite_flag`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        if energies {
            // SAFETY: binding 18 of `combine_forces` (`WANT_ENERGIES = 1`),
            // `tg_energies` sized to `combine_num_tg` 20-float records matching
            // `dispatchThreadgroups(combine_num_tg, 256)`.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&self.full.tg_energies.buf), 0, 18);
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                size(self.full.combine_num_tg),
                size(256),
            );
        } else {
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(self.natom),
                size(self.full.combine_grad_width),
            );
        }
    }

    #[allow(unsafe_code)]
    fn encode_combine_and_leap_grad(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let (b_off, b_as, b_sl) = match self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) {
            Some(gb) => (&gb.atom_offsets.buf, &gb.atom_slots.buf, &gb.slots.buf),
            None => (
                &self.full.dummy_u32.buf,
                &self.full.dummy_u32.buf,
                &self.full.dummy_f32_3.buf,
            ),
        };
        encoder.setComputePipelineState(&self.full.combine_leap_pipe);
        let buffers = [
            &self.atoms.buf,
            &self.out_grad.buf,
            b_off,
            b_as,
            b_sl,
            &self.q.q_out.buf,
            &self.full.aux.atom_offsets.buf,
            &self.full.aux.atom_slots.buf,
            &self.full.aux.slots.buf,
            &self.full.lrf.atom_group.buf,
            &self.full.lrf.centre.buf,
            &self.full.lrf.phi.buf,
            &self.full.fix.fix_atoms.buf,
            &self.full.wpol.out.buf,
            &self.resident.batch_error_flag.buf,
            &self.full.combine_uniforms.buf,
            &self.resident.thermo_state.buf,
            &self.resident.x_old_hi.buf,
            &self.resident.x_old_lo.buf,
            &self.resident.v_hi.buf,
            &self.resident.v_lo.buf,
            &self.resident.atom_meta.buf,
            &self.resident.int_uniforms.buf,
        ];
        for (index, buffer) in buffers.into_iter().enumerate() {
            // SAFETY: bindings 0..23 of `combine_and_leap_grad`, offset 0, buffers owned by `self`.
            // Each thread `i < natom` exclusively reads/writes slot `i` of `atoms`, `x_old`, `v`
            // and relaxed-ORs `batch_error_flag` on nonfinite gradient.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        let tg_w = self.full.combine_leap_width.max(128).min(
            self.full
                .combine_leap_pipe
                .maxTotalThreadsPerThreadgroup()
                .max(1),
        );
        encoder.dispatchThreads_threadsPerThreadgroup(size(self.natom), size(tg_w));
    }

    fn upload_wpol_shells_if_needed(&mut self, shells: &[Shell]) {
        if shells_match(&self.full.wpol.last_shells, shells) {
            return;
        }
        let dst = self.full.wpol.shells.as_mut_slice();
        for (o, s) in dst.iter_mut().zip(shells) {
            *o = GpuShell {
                rout: s.rout,
                dr: s.dr,
                cstb: s.cstb,
                avtheta: s.avtheta,
                avn_insh: s.avn_insh,
                theta_corr: s.theta_corr,
                n_insh: s.n_insh as u32,
                energy: 0.0,
            };
        }
        self.full.wpol.last_shells.clear();
        self.full.wpol.last_shells.extend_from_slice(shells);
    }

    /// Uploads positions once and submits the Increment 6 full-GPU force pass
    /// in one Metal command buffer (Phase 1 -> Barrier 1 -> Phase 2 ->
    /// Barrier 2 -> Phase 3 `combine_forces` into `f_tot`).
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn submit_full_step(
        &mut self,
        x: &[f64],
        istep: usize,
        last_tfree: f64,
        restraints: &SphereRestraints,
        energies: bool,
        with_bonded: bool,
        with_q: bool,
    ) {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: force call already pending"
        );
        self.resident.state_resident = false;
        let t = Instant::now();
        let n = self.natom;
        let nwat = (self.natom - self.nat_solute) / 3;
        let run_q = with_q && self.q.active;
        let n_bonded_atoms = if with_bonded {
            self.bonded
                .as_ref()
                .and_then(|mb| mb.gpu.as_ref())
                .map_or(0, |gb| gb.uni.n_bonded_atoms)
        } else {
            0
        };
        let run_bonded = with_bonded
            && self
                .bonded
                .as_ref()
                .and_then(|mb| mb.gpu.as_ref())
                .is_some_and(|gb| gb.uni.total_tids > 0 && gb.uni.n_bonded_atoms > 0);
        let run_aux = self.full.aux.uni.total_tids > 0;
        let nsh = restraints.shells.len();
        let run_wpol = restraints.wpol_restr && nwat > 0 && nsh > 0 && nsh <= 16;

        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        self.upload_positions(x);
        if run_aux && self.full.aux.uni.term_mask != 3 {
            self.full.aux.uni.term_mask = 3;
            self.full.aux.uniforms.as_mut_slice()[0] = self.full.aux.uni;
        }
        if run_wpol {
            self.upload_wpol_shells_if_needed(&restraints.shells);
            self.full.wpol.uniforms.as_mut_slice()[0] =
                self.make_wpol_uniforms(nwat, &restraints.shells, istep, restraints);
        }
        let shift = if restraints.fk_wsphere != 0.0 {
            (f64::from(BOLTZ) * last_tfree / restraints.fk_wsphere).sqrt()
        } else {
            0.0
        };
        let (r_eff_hi, r_eff_lo) = split_hi_lo(restraints.rwat - shift);
        self.full.combine_uniforms.as_mut_slice()[0] = CombineUniforms {
            natom: n as u32,
            nat_solute: self.nat_solute as u32,
            n_bonded_atoms,
            pairs_active: 1,
            bonded_active: u32::from(run_bonded),
            q_active: u32::from(run_q),
            aux_active: u32::from(run_aux),
            has_lrf: u32::from(self.full.lrf.has_lrf),
            fix_active: 1,
            wpol_active: u32::from(run_wpol),
            r_eff_hi,
            r_eff_lo,
            fk_wsphere: self.full.fix.fk_wsphere,
            dwmz: self.full.fix.dwmz,
            awmz: self.full.fix.awmz,
            use_thermo_reff: 0,
            xwcent_hi: self.full.fix.xwcent_hi,
            pad1: 0.0,
            xwcent_lo: self.full.fix.xwcent_lo,
            pad2: 0.0,
        };

        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        // Phase 1: concurrent term dispatches. Dispatch wide `pair_forces` before
        // `watpol_shells` so `watpol_shells`'s 20 KB TG allocation does not throttle
        // `pair_forces` occupancy at t=0, while still overlapping `watpol_shells` in
        // Phase 1 instead of paying a dedicated Phase 2 pass.
        self.encode_pair_forces(&encoder, energies, true);
        if run_q {
            self.encode_q_phase1(&encoder);
        }
        if run_bonded {
            self.encode_bonded_phase1_full(&encoder, energies);
        }
        if run_aux {
            self.encode_aux_phase1(&encoder);
        }
        if run_wpol {
            self.encode_wpol_shells(&encoder, nsh);
        }
        // Barrier 1: Phase 1 writes visible to Phase 2 (and Phase 3).
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

        // Phase 2: Q-atom reduction (`q_phase2`).
        if run_q {
            self.encode_q_phase2(&encoder);
            // Barrier 2: Phase 2 writes (`q_out` Q slots) visible to Phase 3 `combine_forces`.
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }

        // Phase 3: fused reduction + inline LRF/fix/shell/radial -> `f_tot`.
        self.encode_combine(&encoder, energies);

        encoder.endEncoding();
        command.commit();
        self.pending = Some(Pending {
            command,
            committed: Instant::now(),
            energies,
            with_bonded,
            with_q: run_q,
            with_wpol: run_wpol,
            nsh,
        });
        self.stats.submit += t.elapsed().as_secs_f64();
    }

    /// Waits for [`Self::submit_full_step`], checks `nonfinite_flag`, copies
    /// `f_tot` into `d`, updates `shells` on finite completion, and returns
    /// GPU non-Q energies on observed steps. Returns `None` on nonfinite
    /// (leaving `shells` untouched and resetting GPU buffers for clean f64 fallback).
    pub fn finish_full_step(
        &mut self,
        d: &mut [f64],
        shells: &mut [Shell],
    ) -> Option<Option<FullGpuEnergies>> {
        assert_eq!(
            d.len(),
            3 * self.natom,
            "Metal: gradient of the wrong length"
        );
        let Pending {
            command,
            committed,
            energies,
            with_bonded,
            with_q,
            with_wpol,
            nsh,
        } = self.pending.take().expect("Metal: submit_full_step first");
        let t = Instant::now();
        command.waitUntilCompleted();
        self.stats.wait += t.elapsed().as_secs_f64();
        self.stats.turnaround += committed.elapsed().as_secs_f64();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: the full-force command buffer failed: {why}");
        }
        self.stats.gpu += command.GPUEndTime() - command.GPUStartTime();

        let t_read = Instant::now();
        self.stats.calls += 1;
        self.stats.full_calls += 1;
        if energies {
            self.stats.full_calls_energies += 1;
        } else {
            self.stats.calls_grad_only += 1;
        }
        if with_bonded {
            self.stats.bonded_calls += 1;
        }
        if with_q {
            self.stats.q_calls += 1;
        }

        let flag = self.full.nonfinite_flag.as_slice()[0];
        let mut ok = flag == 0;
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
        if ok {
            for (r, g) in self
                .full
                .f_tot
                .as_slice()
                .iter()
                .zip(d.as_chunks_mut::<3>().0)
            {
                let v = [two(r[0], r[3]), two(r[1], r[4]), two(r[2], r[5])];
                if !(v[0].is_finite() && v[1].is_finite() && v[2].is_finite()) {
                    ok = false;
                }
                *g = v;
            }
        }
        let fe = if ok && energies {
            let mut acc = [0.0f64; 10];
            for r in &self.full.tg_energies.as_slice()[..self.full.combine_num_tg] {
                for c in 0..10 {
                    acc[c] += two(r[c], r[10 + c]);
                }
            }
            let mut b_acc = [0.0f64; 4];
            if with_bonded
                && let Some(gb) = self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref())
                && gb.num_tg > 0
            {
                for r in &gb.tg_energies.as_slice()[..gb.num_tg] {
                    for c in 0..4 {
                        b_acc[c] += two(r[c], r[4 + c]);
                    }
                }
            }
            let mut e_wpol = 0.0f64;
            if with_wpol {
                for s in &self.full.wpol.shells.as_slice()[..nsh] {
                    e_wpol += f64::from(s.energy);
                }
            }
            let fe = FullGpuEnergies {
                pairs: [
                    0.5 * acc[0],
                    0.5 * acc[1],
                    0.5 * acc[2],
                    0.5 * acc[3],
                    0.5 * acc[4],
                    0.5 * acc[5],
                ],
                bonded: b_acc,
                lrf: acc[6],
                fix: acc[7],
                shell: acc[8],
                radial: acc[9],
                water_pol: e_wpol,
            };
            let all_fin = fe.pairs.iter().all(|v| v.is_finite())
                && fe.bonded.iter().all(|v| v.is_finite())
                && fe.lrf.is_finite()
                && fe.fix.is_finite()
                && fe.shell.is_finite()
                && fe.radial.is_finite()
                && fe.water_pol.is_finite();
            if !all_fin {
                ok = false;
            }
            Some(fe)
        } else {
            None
        };

        if !ok {
            self.full.nonfinite_flag.as_mut_slice()[0] = 0;
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
            self.full.wpol.last_shells.clear();
            self.stats.nonfinite += 1;
            self.stats.full_nonfinite += 1;
            self.stats.read += t_read.elapsed().as_secs_f64();
            return None;
        }

        if with_wpol {
            let src = &self.full.wpol.shells.as_slice()[..nsh];
            for (dst, gs) in shells[..nsh].iter_mut().zip(src) {
                dst.avtheta = gs.avtheta;
                dst.avn_insh = gs.avn_insh;
                dst.theta_corr = gs.theta_corr;
                dst.n_insh = gs.n_insh as usize;
            }
            self.full.wpol.last_shells.clear();
            self.full.wpol.last_shells.extend_from_slice(&shells[..nsh]);
        }
        self.stats.read += t_read.elapsed().as_secs_f64();
        Some(fe)
    }

    /// Invalidates GPU-resident dynamics state (positions, velocities,
    /// thermostat), forcing the next [`Self::submit_gpu_batch`] to upload
    /// fresh host state.
    pub fn invalidate_resident_state(&mut self) {
        self.resident.state_resident = false;
        self.resident.last_downloaded_thermo = None;
    }

    /// Validates and uploads static integrator, LINCS connected-component, and
    /// SETTLE tables onto the GPU when parameters change. Returns `Ok(false)` if
    /// any parameter or component size is outside the GPU-resident contract.
    pub fn sync_integrator(&mut self, p: &IntegratorParams<'_>) -> Result<bool, String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: integrator parameters changed during a GPU pass"
        );
        if let Some(k) = &self.resident.key
            && k.matches(p)
        {
            return Ok(self.resident.active);
        }
        let n = self.natom;
        let ns = self.nat_solute;
        let fail = |this: &mut Self| -> Result<bool, String> {
            this.resident.active = false;
            this.resident.key = Some(IntegratorKey::new(p));
            Ok(false)
        };
        if p.mass.len() != n
            || p.shake.winv.len() != n
            || p.excl.len() != n
            || p.shake.constraints() != 0
            || !p.dt.is_finite()
            || p.dt <= 0.0
            || !p.tau_t.is_finite()
            || p.tau_t <= 0.0
            || !(p.dt / p.tau_t).is_finite()
            || !p.temp0.is_finite()
            || p.temp0 < 0.0
            || !p.ekinmax.is_finite()
            || p.ekinmax < 0.0
            || p.shake.ndegf <= 0
            || p.shake.ndegfree <= 0
            || (p.detail_temps && (p.shake.ndegfree_solute <= 0 || p.shake.ndegfree_solvent <= 0))
            || !p.restraints.rwat.is_finite()
            || !p.restraints.fk_wsphere.is_finite()
        {
            return fail(self);
        }

        // Atom metadata (`winv`, `mass` hi+lo, group flags).
        let mut atom_meta = Vec::with_capacity(n);
        for i in 0..n {
            let winv = p.shake.winv[i];
            let m = p.mass[i];
            if !winv.is_finite() || winv < 0.0 || !m.is_finite() || m < 0.0 {
                return fail(self);
            }
            let (mass_hi, mass_lo) = split_hi_lo(m);
            if !mass_hi.is_finite() || !mass_lo.is_finite() {
                return fail(self);
            }
            let group_flags = u32::from(i >= ns) | (u32::from(p.excl[i]) << 1);
            atom_meta.push(AtomMeta {
                winv,
                mass_hi,
                mass_lo,
                group_flags,
            });
        }

        // Validate disjointness of SETTLE triplets and LINCS atoms.
        let mut settle_used = vec![false; n];
        let mut settle_ox_u32: Vec<u32> = Vec::new();
        let mut settle_uni = SettleUniforms::default();
        if let Some(s) = p.settle.filter(|s| !s.oxygens.is_empty()) {
            for &o in &s.oxygens {
                if o + 2 >= n {
                    return fail(self);
                }
                for a in [o, o + 1, o + 2] {
                    if settle_used[a] {
                        return fail(self);
                    }
                    settle_used[a] = true;
                }
                settle_ox_u32.push(o as u32);
            }
            let (mass_o_hi, mass_o_lo) = split_hi_lo(s.mass_o);
            let (mass_h_hi, mass_h_lo) = split_hi_lo(s.mass_h);
            let (inv_total_mass_hi, inv_total_mass_lo) = split_hi_lo(s.inverse_total_mass());
            let (ra_hi, ra_lo) = split_hi_lo(s.radius_a());
            let (rb_hi, rb_lo) = split_hi_lo(s.radius_b());
            let (rc_hi, rc_lo) = split_hi_lo(s.radius_c());
            let (d_hh_hi, d_hh_lo) = split_hi_lo(s.distance_hh);
            let vals = [
                mass_o_hi,
                mass_o_lo,
                mass_h_hi,
                mass_h_lo,
                inv_total_mass_hi,
                inv_total_mass_lo,
                ra_hi,
                ra_lo,
                rb_hi,
                rb_lo,
                rc_hi,
                rc_lo,
                d_hh_hi,
                d_hh_lo,
            ];
            if !vals.iter().all(|v| v.is_finite())
                || s.mass_o <= 0.0
                || s.mass_h <= 0.0
                || s.radius_a() <= 0.0
                || s.radius_c() <= 0.0
                || s.distance_hh <= 0.0
            {
                return fail(self);
            }
            settle_uni = SettleUniforms {
                n_waters: settle_ox_u32.len() as u32,
                pad0: 0,
                mass_o_hi,
                mass_o_lo,
                mass_h_hi,
                mass_h_lo,
                inv_total_mass_hi,
                inv_total_mass_lo,
                ra_hi,
                ra_lo,
                rb_hi,
                rb_lo,
                rc_hi,
                rc_lo,
                d_hh_hi,
                d_hh_lo,
            };
        }

        // Validate and pack LINCS connected components.
        let mut lincs_comps: Vec<GpuLincsComp> = Vec::new();
        let mut lincs_atoms: Vec<GpuLincsAtom> = Vec::new();
        let mut lincs_constrs: Vec<GpuLincsConstr> = Vec::new();
        let mut lincs_coups: Vec<GpuLincsCoup> = Vec::new();
        let mut lincs_uni = LincsUniforms::default();
        if let Some(l) = p.lincs.filter(|l| !l.is_empty()) {
            if l.expansion_order > 16
                || l.max_rotations > 16
                || l.rotations > l.max_rotations
                || !l.tolerance.is_finite()
                || l.tolerance <= 0.0
                || l.inverse_mass.len() < n
            {
                return fail(self);
            }
            for &a in l.atom_i.iter().chain(&l.atom_j) {
                if a >= n || settle_used[a] {
                    return fail(self);
                }
            }
            let (tol_hi, tol_lo) = split_hi_lo(l.tolerance);
            let (fatal_hi, fatal_lo) = split_hi_lo(LINCS_FATAL_ERROR);
            if ![tol_hi, tol_lo, fatal_hi, fatal_lo]
                .iter()
                .all(|v| v.is_finite())
            {
                return fail(self);
            }
            let scale = l.scale();
            let cstart = l.coupled_start();
            let cidx = l.coupled_index();
            let cpre = l.coupled_prefactor();
            for ks in l.connected() {
                if ks.is_empty() || ks.len() > MAX_COMP_CONSTR {
                    return fail(self);
                }
                let mut atoms: Vec<usize> = ks
                    .iter()
                    .flat_map(|&k| [l.atom_i[k], l.atom_j[k]])
                    .collect();
                atoms.sort_unstable();
                atoms.dedup();
                if atoms.len() > MAX_COMP_ATOMS {
                    return fail(self);
                }
                let n_couplings: usize = ks.iter().map(|&k| cstart[k + 1] - cstart[k]).sum();
                if n_couplings > MAX_COMP_COUPLINGS {
                    return fail(self);
                }
                // Canonicalize 2-bond and 3-bond star components (`hub` at local 0,
                // leaves at `1..=ks.len()`, bond `r` oriented `(0, 1 + r)`) so every
                // CH2/NH2/CH3/NH3+ cluster hits the register-only star kernels
                // regardless of atom numbering order; flipping bond `r` negates `pre`
                // whenever exactly one of `(row, col)` is flipped (bit-exact).
                let mut flipped = vec![false; ks.len()];
                let is_star_size = (ks.len() == 2 && atoms.len() == 3 && n_couplings == 2)
                    || (ks.len() == 3 && atoms.len() == 4 && n_couplings == 6);
                if is_star_size
                    && let Some(&hub) = atoms
                        .iter()
                        .find(|&&a| ks.iter().all(|&k| l.atom_i[k] == a || l.atom_j[k] == a))
                {
                    let mut ordered = Vec::with_capacity(atoms.len());
                    ordered.push(hub);
                    for (r, &k) in ks.iter().enumerate() {
                        if l.atom_i[k] == hub {
                            ordered.push(l.atom_j[k]);
                        } else {
                            ordered.push(l.atom_i[k]);
                            flipped[r] = true;
                        }
                    }
                    atoms = ordered;
                }
                let atom_offset = lincs_atoms.len() as u32;
                let constr_offset = lincs_constrs.len() as u32;
                let coup_offset = lincs_coups.len() as u32;
                for &a in &atoms {
                    let (inv_m_hi, inv_m_lo) = split_hi_lo(l.inverse_mass[a]);
                    if !inv_m_hi.is_finite() || !inv_m_lo.is_finite() || l.inverse_mass[a] < 0.0 {
                        return fail(self);
                    }
                    lincs_atoms.push(GpuLincsAtom {
                        global_atom: a as u32,
                        inv_m_hi,
                        inv_m_lo,
                        pad: 0,
                    });
                }
                for (row, &k) in ks.iter().enumerate() {
                    let (ai_glob, aj_glob) = if flipped[row] {
                        (l.atom_j[k], l.atom_i[k])
                    } else {
                        (l.atom_i[k], l.atom_j[k])
                    };
                    let local_i = atoms.iter().position(|&a| a == ai_glob).unwrap() as u32;
                    let local_j = atoms.iter().position(|&a| a == aj_glob).unwrap() as u32;
                    let coup_start = lincs_coups.len() as u32;
                    for cp in cstart[k]..cstart[k + 1] {
                        let Ok(col_local) = ks.binary_search(&cidx[cp]) else {
                            return fail(self);
                        };
                        let pre = if flipped[row] != flipped[col_local] {
                            -cpre[cp]
                        } else {
                            cpre[cp]
                        };
                        let (pre_hi, pre_lo) = split_hi_lo(pre);
                        if !pre_hi.is_finite() || !pre_lo.is_finite() {
                            return fail(self);
                        }
                        lincs_coups.push(GpuLincsCoup {
                            col_local: col_local as u32,
                            pad: 0,
                            pre_hi,
                            pre_lo,
                        });
                    }
                    let coup_end = lincs_coups.len() as u32;
                    let (target_hi, target_lo) = split_hi_lo(l.target[k]);
                    let (scale_hi, scale_lo) = split_hi_lo(scale[k]);
                    if ![target_hi, target_lo, scale_hi, scale_lo]
                        .iter()
                        .all(|v| v.is_finite())
                        || l.target[k] <= 0.0
                    {
                        return fail(self);
                    }
                    lincs_constrs.push(GpuLincsConstr {
                        local_i,
                        local_j,
                        coup_start,
                        coup_end,
                        target_hi,
                        target_lo,
                        scale_hi,
                        scale_lo,
                    });
                }
                lincs_comps.push(GpuLincsComp {
                    atom_offset,
                    n_atoms: atoms.len() as u32,
                    constr_offset,
                    n_constr: ks.len() as u32,
                    coup_offset,
                    n_couplings: n_couplings as u32,
                });
            }
            // Partition components into disjoint register-only star buckets:
            //   0: single bond (`n_constr==1, n_atoms==2, n_couplings==0`)
            //   1: canonical 2-bond star (`(0,1), (0,2)`, e.g. CH2/NH2)
            //   2: canonical 3-bond star (`(0,1), (0,2), (0,3)`, e.g. CH3/NH3+)
            //   3: general fallback (`lincs_small_components` / `lincs_components`).
            let classify = |c: &GpuLincsComp| -> u8 {
                if c.n_constr == 1 && c.n_atoms == 2 && c.n_couplings == 0 {
                    return 0;
                }
                let co = c.constr_offset as usize;
                if c.n_constr == 2 && c.n_atoms == 3 && c.n_couplings == 2 {
                    let c0 = lincs_constrs[co];
                    let c1 = lincs_constrs[co + 1];
                    if c0.local_i == 0
                        && c0.local_j == 1
                        && c1.local_i == 0
                        && c1.local_j == 2
                        && c0.coup_end - c0.coup_start == 1
                        && c1.coup_end - c1.coup_start == 1
                        && lincs_coups[c0.coup_start as usize].col_local == 1
                        && lincs_coups[c1.coup_start as usize].col_local == 0
                    {
                        return 1;
                    }
                }
                if c.n_constr == 3 && c.n_atoms == 4 && c.n_couplings == 6 {
                    let c0 = lincs_constrs[co];
                    let c1 = lincs_constrs[co + 1];
                    let c2 = lincs_constrs[co + 2];
                    if c0.local_i == 0
                        && c0.local_j == 1
                        && c1.local_i == 0
                        && c1.local_j == 2
                        && c2.local_i == 0
                        && c2.local_j == 3
                        && c0.coup_end - c0.coup_start == 2
                        && c1.coup_end - c1.coup_start == 2
                        && c2.coup_end - c2.coup_start == 2
                        && lincs_coups[c0.coup_start as usize].col_local == 1
                        && lincs_coups[c0.coup_start as usize + 1].col_local == 2
                        && lincs_coups[c1.coup_start as usize].col_local == 0
                        && lincs_coups[c1.coup_start as usize + 1].col_local == 2
                        && lincs_coups[c2.coup_start as usize].col_local == 0
                        && lincs_coups[c2.coup_start as usize + 1].col_local == 1
                        && lincs_coups[c0.coup_start as usize].pre_hi.to_bits()
                            == lincs_coups[c1.coup_start as usize].pre_hi.to_bits()
                        && lincs_coups[c0.coup_start as usize].pre_lo.to_bits()
                            == lincs_coups[c1.coup_start as usize].pre_lo.to_bits()
                        && lincs_coups[c0.coup_start as usize + 1].pre_hi.to_bits()
                            == lincs_coups[c2.coup_start as usize].pre_hi.to_bits()
                        && lincs_coups[c0.coup_start as usize + 1].pre_lo.to_bits()
                            == lincs_coups[c2.coup_start as usize].pre_lo.to_bits()
                        && lincs_coups[c1.coup_start as usize + 1].pre_hi.to_bits()
                            == lincs_coups[c2.coup_start as usize + 1].pre_hi.to_bits()
                        && lincs_coups[c1.coup_start as usize + 1].pre_lo.to_bits()
                            == lincs_coups[c2.coup_start as usize + 1].pre_lo.to_bits()
                    {
                        return 2;
                    }
                }
                3
            };
            lincs_comps.sort_by_key(|c| (classify(c), c.n_constr, c.n_atoms, c.n_couplings));
            let n_single = lincs_comps.iter().filter(|c| classify(c) == 0).count();
            let n_star2 = lincs_comps.iter().filter(|c| classify(c) == 1).count();
            let n_star3 = lincs_comps.iter().filter(|c| classify(c) == 2).count();
            lincs_uni = LincsUniforms {
                n_comps: lincs_comps.len() as u32,
                n_single: n_single as u32,
                n_star2: n_star2 as u32,
                n_star3: n_star3 as u32,
                expansion_order: l.expansion_order as u32,
                rotations: l.rotations as u32,
                max_rotations: l.max_rotations as u32,
                pad0: 0,
                tol_hi,
                tol_lo,
                fatal_hi,
                fatal_lo,
            };
        }

        let (dt_hi, dt_lo) = split_hi_lo(p.dt);
        let (ratio_hi, ratio_lo) = split_hi_lo(p.dt / p.tau_t);
        let (temp0_hi, temp0_lo) = split_hi_lo(p.temp0);
        let (ekinmax_hi, ekinmax_lo) = split_hi_lo(p.ekinmax);
        let (rwat_hi, rwat_lo) = split_hi_lo(p.restraints.rwat);
        let (fk_wsphere_hi, fk_wsphere_lo) = split_hi_lo(p.restraints.fk_wsphere);
        let has_excl_dof = p.shake.ndegf > p.shake.ndegfree;
        let ndeg_excl = if has_excl_dof {
            (p.shake.ndegf - p.shake.ndegfree) as f32
        } else {
            1.0f32
        };
        if ![
            dt_hi,
            dt_lo,
            ratio_hi,
            ratio_lo,
            temp0_hi,
            temp0_lo,
            ekinmax_hi,
            ekinmax_lo,
            rwat_hi,
            rwat_lo,
            fk_wsphere_hi,
            fk_wsphere_lo,
            p.shake.ndegf as f32,
            p.shake.ndegfree as f32,
            p.shake.ndegfree_solute as f32,
            p.shake.ndegfree_solvent as f32,
            ndeg_excl,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return fail(self);
        }

        // Upload static buffers to GPU.
        self.resident
            .atom_meta
            .as_mut_slice()
            .copy_from_slice(&atom_meta);
        if self.resident.lincs_comps.len < lincs_comps.len() {
            self.resident.lincs_comps = Shared::new(&self.device, lincs_comps.len().max(1))?;
        }
        self.resident.lincs_comps.as_mut_slice()[..lincs_comps.len()].copy_from_slice(&lincs_comps);
        if self.resident.lincs_atoms.len < lincs_atoms.len() {
            self.resident.lincs_atoms = Shared::new(&self.device, lincs_atoms.len().max(1))?;
        }
        self.resident.lincs_atoms.as_mut_slice()[..lincs_atoms.len()].copy_from_slice(&lincs_atoms);
        if self.resident.lincs_constrs.len < lincs_constrs.len() {
            self.resident.lincs_constrs = Shared::new(&self.device, lincs_constrs.len().max(1))?;
        }
        self.resident.lincs_constrs.as_mut_slice()[..lincs_constrs.len()]
            .copy_from_slice(&lincs_constrs);
        if self.resident.lincs_coups.len < lincs_coups.len() {
            self.resident.lincs_coups = Shared::new(&self.device, lincs_coups.len().max(1))?;
        }
        self.resident.lincs_coups.as_mut_slice()[..lincs_coups.len()].copy_from_slice(&lincs_coups);
        self.resident.lincs_uniforms.as_mut_slice()[0] = lincs_uni;
        self.resident.n_lincs_comps = lincs_comps.len();
        self.resident.n_lincs_single = lincs_uni.n_single as usize;
        self.resident.n_lincs_star2 = lincs_uni.n_star2 as usize;
        self.resident.n_lincs_star3 = lincs_uni.n_star3 as usize;
        let n_fast = self.resident.n_lincs_single
            + self.resident.n_lincs_star2
            + self.resident.n_lincs_star3;
        self.resident.lincs_all_small = lincs_comps[n_fast..]
            .iter()
            .all(|c| c.n_atoms <= 4 && c.n_constr <= 3 && c.n_couplings <= 6);

        if self.resident.settle_oxygens.len < settle_ox_u32.len() {
            self.resident.settle_oxygens = Shared::new(&self.device, settle_ox_u32.len().max(1))?;
        }
        self.resident.settle_oxygens.as_mut_slice()[..settle_ox_u32.len()]
            .copy_from_slice(&settle_ox_u32);
        self.resident.settle_uniforms.as_mut_slice()[0] = settle_uni;
        self.resident.n_settle_waters = settle_ox_u32.len();

        let has_constraints = !lincs_comps.is_empty() || !settle_ox_u32.is_empty();
        let (inv_dt_hi, inv_dt_lo) = split_hi_lo(1.0 / p.dt);
        self.resident.int_uni = IntegratorUniforms {
            natom: n as u32,
            nat_solute: ns as u32,
            n_tg: self.full.combine_num_tg as u32,
            has_constraints: u32::from(has_constraints),
            split_excl: u32::from(p.split_excl),
            separate_scaling: u32::from(p.separate_scaling),
            detail_temps: u32::from(p.detail_temps),
            excl_thermo_separate: u32::from(p.excluded_thermostat == ExcludedThermostat::Separate),
            has_excl_dof: u32::from(has_excl_dof),
            has_fk_wsphere: u32::from(p.restraints.fk_wsphere != 0.0),
            bonded_active: 0,
            bonded_num_tg: 0,
            combine_num_tg: self.full.combine_num_tg as u32,
            wpol_active: 0,
            nsh: 0,
            pad0: 0,
            dt_hi,
            dt_lo,
            ratio_hi,
            ratio_lo,
            temp0_hi,
            temp0_lo,
            ekinmax_hi,
            ekinmax_lo,
            rwat_hi,
            rwat_lo,
            fk_wsphere_hi,
            fk_wsphere_lo,
            boltz: BOLTZ,
            ndegf: p.shake.ndegf as f32,
            ndegfree: p.shake.ndegfree as f32,
            ndegfree_solute: p.shake.ndegfree_solute as f32,
            ndegfree_solvent: p.shake.ndegfree_solvent as f32,
            ndeg_excl,
            inv_dt_hi,
            inv_dt_lo,
        };
        self.resident.int_uniforms.as_mut_slice()[0] = self.resident.int_uni;
        self.resident.active = true;
        self.resident.key = Some(IntegratorKey::new(p));
        Ok(true)
    }

    fn ensure_snap_buffers(&mut self) -> Result<(), String> {
        if self.resident.snap_x_hi.is_none() {
            let cap = MAX_BATCH_SNAPS * self.natom;
            self.resident.snap_x_hi = Some(Shared::new(&self.device, cap)?);
            self.resident.snap_x_lo = Some(Shared::new(&self.device, cap)?);
        }
        Ok(())
    }

    fn upload_velocities(&mut self, v: &[f64]) {
        assert_eq!(v.len(), 3 * self.natom);
        let vh = self.resident.v_hi.as_mut_slice();
        let vl = self.resident.v_lo.as_mut_slice();
        for (i, vi) in v.as_chunks::<3>().0.iter().enumerate() {
            let (hx, lx) = split_hi_lo(vi[0]);
            let (hy, ly) = split_hi_lo(vi[1]);
            let (hz, lz) = split_hi_lo(vi[2]);
            vh[i] = [hx, hy, hz, 0.0];
            vl[i] = [lx, ly, lz, 0.0];
        }
    }

    fn upload_thermo_state(
        &mut self,
        tscale: (f64, f64),
        tscale_excl: f64,
        last_tfree: f64,
        rwat: f64,
        fk_wsphere: f64,
    ) {
        let shift = if fk_wsphere != 0.0 {
            (f64::from(BOLTZ) * last_tfree / fk_wsphere).sqrt()
        } else {
            0.0
        };
        let (tscale_solute_hi, tscale_solute_lo) = split_hi_lo(tscale.0);
        let (tscale_solvent_hi, tscale_solvent_lo) = split_hi_lo(tscale.1);
        let (tscale_excl_hi, tscale_excl_lo) = split_hi_lo(tscale_excl);
        let (last_tfree_hi, last_tfree_lo) = split_hi_lo(last_tfree);
        let (r_eff_hi, r_eff_lo) = split_hi_lo(rwat - shift);
        self.resident.thermo_state.as_mut_slice()[0] = GpuThermoState {
            tscale_solute_hi,
            tscale_solute_lo,
            tscale_solvent_hi,
            tscale_solvent_lo,
            tscale_excl_hi,
            tscale_excl_lo,
            last_tfree_hi,
            last_tfree_lo,
            r_eff_hi,
            r_eff_lo,
            pad0: 0,
            pad1: 0,
        };
    }

    fn download_positions_from_atoms(&self, x: &mut [f64]) {
        assert_eq!(x.len(), 3 * self.natom);
        let origin = self.origin;
        for (a, out) in self.atoms.as_slice()[..self.natom]
            .iter()
            .zip(x.as_chunks_mut::<3>().0)
        {
            for c in 0..3 {
                out[c] = f64::from(a.hi[c]) + f64::from(a.lo[c]) + origin[c];
            }
        }
    }

    fn download_velocities(&self, v: &mut [f64]) {
        assert_eq!(v.len(), 3 * self.natom);
        let vh = self.resident.v_hi.as_slice();
        let vl = self.resident.v_lo.as_slice();
        for ((h, l), out) in vh.iter().zip(vl).zip(v.as_chunks_mut::<3>().0) {
            for c in 0..3 {
                out[c] = f64::from(h[c]) + f64::from(l[c]);
            }
        }
    }

    fn download_snap_x(&self, slot: usize) -> Vec<f64> {
        let n = self.natom;
        let origin = self.origin;
        let sh = self
            .resident
            .snap_x_hi
            .as_ref()
            .expect("snap_x_hi")
            .as_slice();
        let sl = self
            .resident
            .snap_x_lo
            .as_ref()
            .expect("snap_x_lo")
            .as_slice();
        let base = slot * n;
        let mut out = vec![0.0; 3 * n];
        for ((h, l), dst) in sh[base..base + n]
            .iter()
            .zip(&sl[base..base + n])
            .zip(out.as_chunks_mut::<3>().0)
        {
            for c in 0..3 {
                dst[c] = f64::from(h[c]) + f64::from(l[c]) + origin[c];
            }
        }
        out
    }

    #[allow(unsafe_code)]
    fn encode_reduce_obs_energies(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        step_offset: usize,
    ) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let bonded_tg = match self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) {
            Some(gb) => &gb.tg_energies.buf,
            None => &self.resident.dummy_f32_8.buf,
        };
        encoder.setComputePipelineState(&self.resident.reduce_obs_pipe);
        for (index, buffer) in [
            &self.full.tg_energies.buf,
            bonded_tg,
            &self.full.wpol.shells.buf,
            &self.resident.snap_energies.buf,
            &self.resident.batch_error_flag.buf,
            &self.resident.int_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..6 of `reduce_obs_energies`, offset 0, buffers owned
            // by `self`. Writes only to `snap_energies[obs_slot]` (`obs_slot < MAX_BATCH_SNAPS`).
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        // SAFETY: binding 6 (`StepIntUniform`), 256-byte aligned offset into `step_int_unis`.
        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(&self.resident.step_int_unis.buf),
                step_offset,
                6,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(16));
    }

    #[allow(unsafe_code)]
    fn encode_leap_frog_save(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        step_offset: usize,
    ) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let (snap_hi, snap_lo) = match (&self.resident.snap_x_hi, &self.resident.snap_x_lo) {
            (Some(h), Some(l)) => (&h.buf, &l.buf),
            _ => (
                &self.resident.dummy_f32_4.buf,
                &self.resident.dummy_f32_4.buf,
            ),
        };
        encoder.setComputePipelineState(&self.resident.leap_frog_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.resident.x_old_hi.buf,
            &self.resident.x_old_lo.buf,
            &self.resident.v_hi.buf,
            &self.resident.v_lo.buf,
            &self.full.f_tot.buf,
            &self.resident.atom_meta.buf,
            &self.resident.thermo_state.buf,
            snap_hi,
            snap_lo,
            &self.resident.grms_tg.buf,
            &self.resident.int_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..12 of `leap_frog_save`, offset 0, buffers owned by
            // `self`. Per-atom access guarded by `i < natom`; snapshot writes guarded
            // by `obs_slot >= 0` (only set when `snap_x_hi/lo` are allocated with
            // `MAX_BATCH_SNAPS * natom` entries).
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        // SAFETY: binding 12 (`StepIntUniform`), 256-byte aligned offset into `step_int_unis`.
        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(&self.resident.step_int_unis.buf),
                step_offset,
                12,
            );
        }
        encoder
            .dispatchThreadgroups_threadsPerThreadgroup(size(self.full.combine_num_tg), size(256));
    }

    #[allow(unsafe_code)]
    fn encode_lincs(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        if self.resident.n_lincs_comps == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let bufs = [
            &self.atoms.buf,
            &self.resident.x_old_hi.buf,
            &self.resident.x_old_lo.buf,
            &self.resident.lincs_comps.buf,
            &self.resident.lincs_atoms.buf,
            &self.resident.lincs_constrs.buf,
            &self.resident.lincs_coups.buf,
            &self.resident.batch_error_flag.buf,
            &self.resident.lincs_uniforms.buf,
        ];
        let dispatch_bucket = |pipe: &Pipeline, tg_w: usize, count: usize| {
            if count == 0 {
                return;
            }
            encoder.setComputePipelineState(pipe);
            for (index, buffer) in bufs.into_iter().enumerate() {
                // SAFETY: bindings 0..9 of LINCS component kernels, offset 0, buffers owned by
                // `self`. Connected components are mutually disjoint in atom indices and disjoint
                // from SETTLE water atoms.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreads_threadsPerThreadgroup(size(count), size(tg_w));
        };
        dispatch_bucket(
            &self.resident.lincs_single_pipe,
            self.resident.lincs_single_width,
            self.resident.n_lincs_single,
        );
        dispatch_bucket(
            &self.resident.lincs_star2_pipe,
            self.resident.lincs_star2_width,
            self.resident.n_lincs_star2,
        );
        dispatch_bucket(
            &self.resident.lincs_star3_pipe,
            self.resident.lincs_star3_width,
            self.resident.n_lincs_star3,
        );
        let n_other = self.resident.n_lincs_comps
            - self.resident.n_lincs_single
            - self.resident.n_lincs_star2
            - self.resident.n_lincs_star3;
        if n_other > 0 {
            let (pipe, tg_w) = if self.resident.lincs_all_small {
                (
                    &self.resident.lincs_small_pipe,
                    self.resident.lincs_small_width,
                )
            } else {
                (&self.resident.lincs_pipe, self.resident.lincs_width)
            };
            dispatch_bucket(pipe, tg_w, n_other);
        }
    }

    #[allow(unsafe_code)]
    fn encode_settle(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        if self.resident.n_settle_waters == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.resident.settle_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.resident.x_old_hi.buf,
            &self.resident.x_old_lo.buf,
            &self.resident.settle_oxygens.buf,
            &self.resident.batch_error_flag.buf,
            &self.resident.settle_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..6 of `settle_waters`, offset 0, buffers owned by
            // `self`. Every oxygen `o` satisfies `o + 2 < natom` and all triplets
            // `{o, o+1, o+2}` are mutually disjoint and disjoint from LINCS atoms.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(self.resident.n_settle_waters),
            size(self.resident.settle_width),
        );
    }

    #[allow(unsafe_code)]
    fn encode_vel_and_ekin(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        step_offset: usize,
    ) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let (snap_hi, snap_lo) = match (&self.resident.snap_x_hi, &self.resident.snap_x_lo) {
            (Some(h), Some(l)) => (&h.buf, &l.buf),
            _ => (
                &self.resident.dummy_f32_4.buf,
                &self.resident.dummy_f32_4.buf,
            ),
        };
        encoder.setComputePipelineState(&self.resident.vel_ekin_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.resident.x_old_hi.buf,
            &self.resident.x_old_lo.buf,
            &self.resident.v_hi.buf,
            &self.resident.v_lo.buf,
            &self.resident.atom_meta.buf,
            snap_hi,
            snap_lo,
            &self.resident.ke_tg.buf,
            &self.resident.batch_error_flag.buf,
            &self.resident.int_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..11 of `vel_and_ekin`, offset 0, buffers owned by
            // `self`. Mirrors water coordinates to `atoms[natom + i]` (`< 2 * natom`),
            // writes `ke_tg[0..combine_num_tg]`, and only writes `snap_x` when
            // `trj_slot >= 0` (`< MAX_BATCH_SNAPS`).
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        // SAFETY: binding 11 (`StepIntUniform`), 256-byte aligned offset into `step_int_unis`;
        // binding 12 (`atoms_f4`), compact 16-byte `(hi, q)` mirror for fast pair/LRF kernels.
        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(&self.resident.step_int_unis.buf),
                step_offset,
                11,
            );
            encoder.setBuffer_offset_atIndex(Some(&self.atoms_f4.buf), 0, 12);
        }
        encoder
            .dispatchThreadgroups_threadsPerThreadgroup(size(self.full.combine_num_tg), size(256));
    }

    #[allow(unsafe_code)]
    fn encode_temp_update(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        step_offset: usize,
    ) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.resident.temp_update_pipe);
        for (index, buffer) in [
            &self.resident.ke_tg.buf,
            &self.resident.grms_tg.buf,
            &self.resident.thermo_state.buf,
            &self.resident.step_temps.buf,
            &self.resident.batch_error_flag.buf,
            &self.resident.int_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..6 of `temp_update`, offset 0, buffers owned by
            // `self`. Dispatches 1 32-lane SIMD group; reads `ke_tg[0..n_tg]`,
            // updates `thermo_state[0]`, and writes `step_temps[step_idx]`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        // SAFETY: binding 6 (`StepIntUniform`), 256-byte aligned offset into `step_int_unis`.
        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(&self.resident.step_int_unis.buf),
                step_offset,
                6,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(32));
    }

    /// Encodes `requests.len()` (`1 <= K <= MAX_BATCH_STEPS`) full MD steps
    /// (forces + `leap_frog` + `LINCS`/`SETTLE` + `vel_and_ekin` + `temp_update`)
    /// into ONE Metal command buffer and commits it.
    #[allow(unsafe_code, clippy::too_many_arguments)]
    pub fn submit_gpu_batch(
        &mut self,
        x: &[f64],
        v: &[f64],
        tscale: (f64, f64),
        tscale_excl: f64,
        last_tfree: f64,
        restraints: &SphereRestraints,
        with_q: bool,
        requests: &[BatchStepRequest],
    ) -> Result<(), String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: GPU pass already pending"
        );
        assert!(
            !requests.is_empty() && requests.len() <= MAX_BATCH_STEPS,
            "Metal: batch size {} outside 1..={MAX_BATCH_STEPS}",
            requests.len()
        );
        assert!(
            self.resident.active,
            "Metal: sync_integrator must succeed first"
        );
        let t = Instant::now();
        let n = self.natom;
        let nwat = (self.natom - self.nat_solute) / 3;
        let run_q = with_q && self.q.active;
        let (n_bonded_atoms, run_bonded, bonded_num_tg) =
            match self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) {
                Some(gb) if gb.uni.total_tids > 0 && gb.uni.n_bonded_atoms > 0 => {
                    (gb.uni.n_bonded_atoms, true, gb.num_tg)
                }
                _ => (0, false, 0),
            };
        let run_aux = self.full.aux.uni.total_tids > 0;
        let nsh = restraints.shells.len();
        let run_wpol = restraints.wpol_restr && nwat > 0 && nsh > 0 && nsh <= 16;

        // Allocate snapshot ring buffers lazily if any step needs a snapshot.
        let mut next_snap = 0usize;
        let mut step_slots: Vec<(i32, i32, bool)> = Vec::with_capacity(requests.len());
        for req in requests {
            let obs_slot = if req.observed {
                let s = next_snap;
                next_snap += 1;
                s as i32
            } else {
                -1
            };
            let trj_slot = if req.want_trj {
                let s = next_snap;
                next_snap += 1;
                s as i32
            } else {
                -1
            };
            step_slots.push((obs_slot, trj_slot, req.want_grms));
        }
        assert!(
            next_snap <= MAX_BATCH_SNAPS,
            "Metal: batch requested {next_snap} snapshots > MAX_BATCH_SNAPS ({MAX_BATCH_SNAPS})"
        );
        if next_snap > 0 {
            self.ensure_snap_buffers()?;
        }

        // Resident state continuity check: skip re-uploading `atoms`/`v`/`thermo`
        // when the host has not modified them since the last GPU batch download,
        // preserving exact 48-bit `Ds` continuity across batch boundaries.
        let thermo_key = [
            tscale.0.to_bits(),
            tscale.1.to_bits(),
            tscale_excl.to_bits(),
            last_tfree.to_bits(),
            restraints.rwat.to_bits(),
            restraints.fk_wsphere.to_bits(),
        ];
        let xv_resident = self.resident.state_resident
            && self.resident.last_downloaded_x.len() == x.len()
            && self.resident.last_downloaded_v.len() == v.len()
            && self.resident.last_downloaded_x == x
            && self.resident.last_downloaded_v == v;
        if !xv_resident {
            self.upload_positions(x);
            self.upload_velocities(v);
        }
        if !(self.resident.state_resident
            && self.resident.last_downloaded_thermo == Some(thermo_key))
        {
            self.upload_thermo_state(
                tscale,
                tscale_excl,
                last_tfree,
                restraints.rwat,
                restraints.fk_wsphere,
            );
        }
        if run_aux && self.full.aux.uni.term_mask != 3 {
            self.full.aux.uni.term_mask = 3;
            self.full.aux.uniforms.as_mut_slice()[0] = self.full.aux.uni;
        }
        if run_wpol {
            self.upload_wpol_shells_if_needed(&restraints.shells);
            let base = self.make_wpol_uniforms(nwat, &restraints.shells, 0, restraints);
            let dst = self.resident.step_wpol_unis.as_mut_slice();
            for (s, req) in requests.iter().enumerate() {
                let mut inner = base;
                inner.istep = req.istep as u32;
                dst[s] = WpolUniformSlot {
                    inner,
                    pad: [0; 32],
                };
            }
        }
        {
            let dst = self.resident.step_int_unis.as_mut_slice();
            for (s, &(obs_slot, trj_slot, want_grms)) in step_slots.iter().enumerate() {
                dst[s] = StepIntUniform {
                    step_idx: s as u32,
                    obs_slot,
                    trj_slot,
                    want_grms: u32::from(want_grms),
                    pad: [0; 60],
                };
            }
        }
        self.resident.int_uni.bonded_active = u32::from(run_bonded);
        self.resident.int_uni.bonded_num_tg = bonded_num_tg as u32;
        self.resident.int_uni.combine_num_tg = self.full.combine_num_tg as u32;
        self.resident.int_uni.wpol_active = u32::from(run_wpol);
        self.resident.int_uni.nsh = nsh as u32;
        self.resident.int_uniforms.as_mut_slice()[0] = self.resident.int_uni;

        self.full.combine_uniforms.as_mut_slice()[0] = CombineUniforms {
            natom: n as u32,
            nat_solute: self.nat_solute as u32,
            n_bonded_atoms,
            pairs_active: 1,
            bonded_active: u32::from(run_bonded),
            q_active: u32::from(run_q),
            aux_active: u32::from(run_aux),
            has_lrf: u32::from(self.full.lrf.has_lrf),
            fix_active: 1,
            wpol_active: u32::from(run_wpol),
            r_eff_hi: 0.0,
            r_eff_lo: 0.0,
            fk_wsphere: self.full.fix.fk_wsphere,
            dwmz: self.full.fix.dwmz,
            awmz: self.full.fix.awmz,
            use_thermo_reff: 1,
            xwcent_hi: self.full.fix.xwcent_hi,
            pad1: 0.0,
            xwcent_lo: self.full.fix.xwcent_lo,
            pad2: 0.0,
        };

        let gpu_rebuilds = requests.iter().filter(|r| r.rebuild_lists).count();
        if gpu_rebuilds > 0 {
            assert!(
                self.lists.active,
                "Metal: sync_list_topology must succeed before GPU list rebuilds"
            );
            self.lists.total_neigh.as_mut_slice()[0] = 0;
        }
        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        self.resident.batch_error_flag.as_mut_slice()[0] = 0;

        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        let has_constraints = self.resident.n_lincs_comps > 0 || self.resident.n_settle_waters > 0;
        let n_steps = requests.len();

        for (s, req) in requests.iter().enumerate() {
            let obs = req.observed;
            let step_off = s * size_of::<StepIntUniform>();
            let wpol_off = s * size_of::<WpolUniformSlot>();

            if req.rebuild_lists {
                self.encode_gpu_rebuild(&encoder);
            }

            // Phase 1: concurrent force terms. Dispatch wide `pair_forces` before
            // `watpol_shells` so `watpol_shells`'s 20 KB TG allocation does not throttle
            // `pair_forces` occupancy at t=0, while still overlapping `watpol_shells` in
            // Phase 1 instead of paying a dedicated Phase 2 pass.
            self.encode_pair_forces(&encoder, obs, true);
            if run_q {
                self.encode_q_phase1(&encoder);
            }
            if run_bonded {
                self.encode_bonded_phase1_full(&encoder, obs);
            }
            if run_aux {
                self.encode_aux_phase1(&encoder);
            }
            if run_wpol {
                self.encode_wpol_shells_at(
                    &encoder,
                    nsh,
                    &self.resident.step_wpol_unis.buf,
                    wpol_off,
                );
            }
            // Barrier 1: Phase 1 -> Phase 2 (or Phase 3).
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

            // Phase 2: Q-atom reduction (`q_phase2`).
            if run_q {
                self.encode_q_phase2(&encoder);
                // Barrier 2: Phase 2 -> Phase 3.
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }

            if !obs && !req.want_grms {
                // Fused Phase 3 + Phase 4: total force reduction + `Ds` leap-frog in registers
                // (eliminates `f_tot` write/read, redundant `atoms` load, and Barrier 3).
                self.encode_combine_and_leap_grad(&encoder);
            } else {
                // Phase 3: fused total force reduction -> `f_tot` (+ `tg_energies` if `obs`).
                self.encode_combine(&encoder, obs);

                // Barrier 3: Phase 3 -> Phase 4.
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

                // Phase 4: `leap_frog_save` + concurrent `reduce_obs_energies` if `obs`.
                self.encode_leap_frog_save(&encoder, step_off);
                if obs {
                    self.encode_reduce_obs_energies(&encoder, step_off);
                }
            }

            // Barrier 4: Phase 4 -> Phase 5 (or Phase 6).
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

            // Phase 5: concurrent `lincs_components` and `settle_waters`.
            if has_constraints {
                self.encode_lincs(&encoder);
                self.encode_settle(&encoder);
                // Barrier 5: Phase 5 -> Phase 6.
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }

            // Phase 6: water coordinate mirror, optional trajectory snapshot,
            // `v = (x - x_old)/dt`, hot-atom check, kinetic-energy TG reduction.
            self.encode_vel_and_ekin(&encoder, step_off);

            // Barrier 6: Phase 6 -> Phase 7.
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

            // Phase 7: deterministic kinetic-energy sum, Berendsen thermostat,
            // `r_eff` update in `thermo_state`, and `step_temps[s]` write.
            self.encode_temp_update(&encoder, step_off);

            // Barrier 7: Phase 7 -> next step's Phase 1.
            if s + 1 < n_steps {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
        }

        encoder.endEncoding();
        command.commit();
        self.resident.pending_batch = Some(PendingBatch {
            command,
            committed: Instant::now(),
            steps: step_slots,
            with_bonded: run_bonded,
            with_q: run_q,
            with_wpol: run_wpol,
            nsh,
            rwat_bits: restraints.rwat.to_bits(),
            fk_wsphere_bits: restraints.fk_wsphere.to_bits(),
            gpu_rebuilds,
        });
        self.stats.submit += t.elapsed().as_secs_f64();
        Ok(())
    }

    /// Waits for [`Self::submit_gpu_batch`], checks GPU error/nonfinite/overflow
    /// flags, downloads final `(x, v, thermo_state, shells)` and per-step
    /// temperatures / snapshots. Returns [`BatchFinish::CapacityOverflow`] when
    /// `neigh` capacity was exceeded during a GPU list rebuild (caller grows
    /// `neigh` and retries), or [`BatchFinish::Error`] on any physics error
    /// (leaving caller's `(x, v, shells)` untouched for single-step rollback).
    pub fn finish_gpu_batch(
        &mut self,
        x: &mut [f64],
        v: &mut [f64],
        shells: &mut [Shell],
    ) -> BatchFinish {
        let PendingBatch {
            command,
            committed,
            steps,
            with_bonded,
            with_q,
            with_wpol,
            nsh,
            rwat_bits,
            fk_wsphere_bits,
            gpu_rebuilds,
        } = self
            .resident
            .pending_batch
            .take()
            .expect("Metal: submit_gpu_batch first");
        let t_wait = Instant::now();
        command.waitUntilCompleted();
        let wait_s = t_wait.elapsed().as_secs_f64();
        let turnaround_s = committed.elapsed().as_secs_f64();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: the GPU-resident batch command buffer failed: {why}");
        }
        let gpu_s = command.GPUEndTime() - command.GPUStartTime();
        let t_read = Instant::now();

        let nf_flag = self.full.nonfinite_flag.as_slice()[0];
        let b_flag = self.resident.batch_error_flag.as_slice()[0];
        if (b_flag & 16u32) != 0 {
            let needed = self.lists.total_neigh.as_slice()[0] as usize;
            self.full.nonfinite_flag.as_mut_slice()[0] = 0;
            self.resident.batch_error_flag.as_mut_slice()[0] = 0;
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
            self.full.wpol.last_shells.clear();
            self.resident.state_resident = false;
            self.resident.last_downloaded_thermo = None;
            self.stats.wait += wait_s;
            self.stats.turnaround += turnaround_s;
            self.stats.gpu += gpu_s;
            self.stats.read += t_read.elapsed().as_secs_f64();
            return BatchFinish::CapacityOverflow(needed);
        }
        let err_flags = nf_flag | b_flag;
        let mut ok = err_flags == 0;
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
        let n_steps = steps.len();
        let mut step_outs = Vec::with_capacity(n_steps);
        let denom_grms = (3 * self.natom) as f64;
        if ok {
            let temps_slice = &self.resident.step_temps.as_slice()[..n_steps];
            let snap_en_slice = self.resident.snap_energies.as_slice();
            for (s, &(obs_slot, trj_slot, want_grms)) in steps.iter().enumerate() {
                let gt = temps_slice[s];
                let temperatures = Temperatures {
                    temp: two(gt.temp_hi, gt.temp_lo),
                    tfree: two(gt.tfree_hi, gt.tfree_lo),
                    tfree_solute: two(gt.tfree_solute_hi, gt.tfree_solute_lo),
                    tfree_solvent: two(gt.tfree_solvent_hi, gt.tfree_solvent_lo),
                    kinetic: two(gt.kinetic_hi, gt.kinetic_lo),
                    kinetic_free: two(gt.kinetic_free_hi, gt.kinetic_free_lo),
                    texcl: two(gt.texcl_hi, gt.texcl_lo),
                    tscale_solute: two(gt.tscale_solute_hi, gt.tscale_solute_lo),
                    tscale_solvent: two(gt.tscale_solvent_hi, gt.tscale_solvent_lo),
                };
                if ![
                    temperatures.temp,
                    temperatures.tfree,
                    temperatures.tfree_solute,
                    temperatures.tfree_solvent,
                    temperatures.kinetic,
                    temperatures.kinetic_free,
                    temperatures.texcl,
                    temperatures.tscale_solute,
                    temperatures.tscale_solvent,
                ]
                .iter()
                .all(|u| u.is_finite())
                {
                    ok = false;
                    break;
                }
                let grms = if want_grms {
                    let sq = two(gt.grms_sq_hi, gt.grms_sq_lo);
                    let g = (sq / denom_grms).sqrt();
                    if !g.is_finite() {
                        ok = false;
                        break;
                    }
                    g
                } else {
                    0.0
                };
                let (energies, obs_x) = if obs_slot >= 0 {
                    let slot = obs_slot as usize;
                    let ge = snap_en_slice[slot];
                    let fe = FullGpuEnergies {
                        pairs: [
                            two(ge.hi[0], ge.lo[0]),
                            two(ge.hi[1], ge.lo[1]),
                            two(ge.hi[2], ge.lo[2]),
                            two(ge.hi[3], ge.lo[3]),
                            two(ge.hi[4], ge.lo[4]),
                            two(ge.hi[5], ge.lo[5]),
                        ],
                        lrf: two(ge.hi[6], ge.lo[6]),
                        fix: two(ge.hi[7], ge.lo[7]),
                        shell: two(ge.hi[8], ge.lo[8]),
                        radial: two(ge.hi[9], ge.lo[9]),
                        bonded: [
                            two(ge.hi[10], ge.lo[10]),
                            two(ge.hi[11], ge.lo[11]),
                            two(ge.hi[12], ge.lo[12]),
                            two(ge.hi[13], ge.lo[13]),
                        ],
                        water_pol: two(ge.hi[14], ge.lo[14]),
                    };
                    let sx = self.download_snap_x(slot);
                    let all_fin = fe.pairs.iter().all(|u| u.is_finite())
                        && fe.bonded.iter().all(|u| u.is_finite())
                        && fe.lrf.is_finite()
                        && fe.fix.is_finite()
                        && fe.shell.is_finite()
                        && fe.radial.is_finite()
                        && fe.water_pol.is_finite()
                        && sx.iter().all(|u| u.is_finite());
                    if !all_fin {
                        ok = false;
                        break;
                    }
                    (Some(fe), Some(sx))
                } else {
                    (None, None)
                };
                let trj_x = if trj_slot >= 0 {
                    let tx = self.download_snap_x(trj_slot as usize);
                    if !tx.iter().all(|u| u.is_finite()) {
                        ok = false;
                        break;
                    }
                    Some(tx)
                } else {
                    None
                };
                step_outs.push(BatchStepResult {
                    temperatures,
                    energies,
                    obs_x,
                    trj_x,
                    grms,
                });
            }
        }

        let th = self.resident.thermo_state.as_slice()[0];
        let tscale = (
            two(th.tscale_solute_hi, th.tscale_solute_lo),
            two(th.tscale_solvent_hi, th.tscale_solvent_lo),
        );
        let tscale_excl = two(th.tscale_excl_hi, th.tscale_excl_lo);
        let last_tfree = two(th.last_tfree_hi, th.last_tfree_lo);
        if ok
            && ![tscale.0, tscale.1, tscale_excl, last_tfree]
                .iter()
                .all(|u| u.is_finite())
        {
            ok = false;
        }
        if ok && with_wpol {
            let src = &self.full.wpol.shells.as_slice()[..nsh];
            if !src.iter().all(|gs| {
                gs.avtheta.is_finite() && gs.avn_insh.is_finite() && gs.theta_corr.is_finite()
            }) {
                ok = false;
            }
        }

        if ok {
            let mut x_tmp = vec![0.0; 3 * self.natom];
            let mut v_tmp = vec![0.0; 3 * self.natom];
            self.download_positions_from_atoms(&mut x_tmp);
            self.download_velocities(&mut v_tmp);
            if x_tmp.iter().all(|u| u.is_finite()) && v_tmp.iter().all(|u| u.is_finite()) {
                x.copy_from_slice(&x_tmp);
                v.copy_from_slice(&v_tmp);
                self.resident.last_downloaded_x = x_tmp;
                self.resident.last_downloaded_v = v_tmp;
                self.resident.last_downloaded_thermo = Some([
                    tscale.0.to_bits(),
                    tscale.1.to_bits(),
                    tscale_excl.to_bits(),
                    last_tfree.to_bits(),
                    rwat_bits,
                    fk_wsphere_bits,
                ]);
                self.resident.state_resident = true;
            } else {
                ok = false;
            }
        }

        if !ok {
            self.full.nonfinite_flag.as_mut_slice()[0] = 0;
            self.resident.batch_error_flag.as_mut_slice()[0] = 0;
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
            self.full.wpol.last_shells.clear();
            self.resident.state_resident = false;
            self.resident.last_downloaded_thermo = None;
            self.stats.resident_rollbacks += 1;
            self.stats.wait += wait_s;
            self.stats.turnaround += turnaround_s;
            self.stats.gpu += gpu_s;
            self.stats.read += t_read.elapsed().as_secs_f64();
            return BatchFinish::Error;
        }

        if with_wpol {
            let src = &self.full.wpol.shells.as_slice()[..nsh];
            for (dst, gs) in shells[..nsh].iter_mut().zip(src) {
                dst.avtheta = gs.avtheta;
                dst.avn_insh = gs.avn_insh;
                dst.theta_corr = gs.theta_corr;
                dst.n_insh = gs.n_insh as usize;
            }
            self.full.wpol.last_shells.clear();
            self.full.wpol.last_shells.extend_from_slice(&shells[..nsh]);
        }

        let n_obs = steps.iter().filter(|&&(o, _, _)| o >= 0).count();
        self.stats.resident_batches += 1;
        self.stats.resident_steps += n_steps;
        self.stats.resident_gpu += gpu_s;
        self.stats.resident_turnaround += turnaround_s;
        self.stats.gpu_list_rebuilds += gpu_rebuilds;
        self.stats.calls += n_steps;
        self.stats.calls_grad_only += n_steps - n_obs;
        self.stats.full_calls += n_steps;
        self.stats.full_calls_energies += n_obs;
        if with_bonded {
            self.stats.bonded_calls += n_steps;
        }
        if with_q {
            self.stats.q_calls += n_steps;
        }
        self.stats.wait += wait_s;
        self.stats.turnaround += turnaround_s;
        self.stats.gpu += gpu_s;
        self.stats.read += t_read.elapsed().as_secs_f64();

        BatchFinish::Ok(BatchOutcome {
            steps: step_outs,
            tscale,
            tscale_excl,
            last_tfree,
        })
    }

    /// Diagnostic hook for `I7.a(1)`: runs ONE GPU-resident integrator step
    /// (`leap_frog_save` + `LINCS` + `SETTLE` + `vel_and_ekin` + `temp_update`)
    /// from `(x, v, f_tot, thermo)` without touching `self.stats`.
    #[allow(clippy::too_many_arguments)]
    pub fn check_integrate_step(
        &mut self,
        x: &[f64],
        v: &[f64],
        f_tot: &[f64],
        tscale: (f64, f64),
        tscale_excl: f64,
        last_tfree: f64,
        rwat: f64,
        fk_wsphere: f64,
    ) -> Result<(Vec<f64>, Vec<f64>, Temperatures), String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a GPU pass"
        );
        assert_eq!(x.len(), 3 * self.natom);
        assert_eq!(v.len(), 3 * self.natom);
        assert_eq!(f_tot.len(), 3 * self.natom);
        assert!(
            self.resident.active,
            "Metal: sync_integrator must succeed first"
        );
        self.resident.state_resident = false;
        self.resident.last_downloaded_thermo = None;

        self.upload_positions(x);
        self.upload_velocities(v);
        self.upload_thermo_state(tscale, tscale_excl, last_tfree, rwat, fk_wsphere);
        {
            let dst = self.full.f_tot.as_mut_slice();
            for (i, fi) in f_tot.as_chunks::<3>().0.iter().enumerate() {
                let (hx, lx) = split_hi_lo(fi[0]);
                let (hy, ly) = split_hi_lo(fi[1]);
                let (hz, lz) = split_hi_lo(fi[2]);
                dst[i] = [hx, hy, hz, lx, ly, lz, 0.0, 0.0];
            }
        }
        self.resident.step_int_unis.as_mut_slice()[0] = StepIntUniform {
            step_idx: 0,
            obs_slot: -1,
            trj_slot: -1,
            want_grms: 0,
            pad: [0; 60],
        };
        self.resident.batch_error_flag.as_mut_slice()[0] = 0;

        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        let has_constraints = self.resident.n_lincs_comps > 0 || self.resident.n_settle_waters > 0;
        self.encode_leap_frog_save(&encoder, 0);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        if has_constraints {
            self.encode_lincs(&encoder);
            self.encode_settle(&encoder);
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        self.encode_vel_and_ekin(&encoder, 0);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        self.encode_temp_update(&encoder, 0);
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: integrate check command buffer failed: {why}");
        }
        let err_flag = self.resident.batch_error_flag.as_slice()[0];
        if err_flag != 0 {
            return Err(format!(
                "GPU integrate check flagged error bitmask {err_flag:#x}"
            ));
        }
        let mut x_out = vec![0.0; 3 * self.natom];
        let mut v_out = vec![0.0; 3 * self.natom];
        self.download_positions_from_atoms(&mut x_out);
        self.download_velocities(&mut v_out);
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
        let gt = self.resident.step_temps.as_slice()[0];
        let temps = Temperatures {
            temp: two(gt.temp_hi, gt.temp_lo),
            tfree: two(gt.tfree_hi, gt.tfree_lo),
            tfree_solute: two(gt.tfree_solute_hi, gt.tfree_solute_lo),
            tfree_solvent: two(gt.tfree_solvent_hi, gt.tfree_solvent_lo),
            kinetic: two(gt.kinetic_hi, gt.kinetic_lo),
            kinetic_free: two(gt.kinetic_free_hi, gt.kinetic_free_lo),
            texcl: two(gt.texcl_hi, gt.texcl_lo),
            tscale_solute: two(gt.tscale_solute_hi, gt.tscale_solute_lo),
            tscale_solvent: two(gt.tscale_solvent_hi, gt.tscale_solvent_lo),
        };
        Ok((x_out, v_out, temps))
    }

    /// Diagnostic hook: runs a single Increment 6 term (`Lrf`, `Restraints`,
    /// `Watpol`, or `Qq`) through the production `aux_terms` / `watpol_*` /
    /// `combine_forces` kernels without touching `self.stats`.
    #[allow(clippy::too_many_arguments)]
    pub fn check_full_isolated(
        &mut self,
        term: FullTerm,
        x: &[f64],
        istep: usize,
        last_tfree: f64,
        restraints: &SphereRestraints,
        d_out: &mut [f64],
        shells_out: &mut [Shell],
    ) -> FullGpuEnergies {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a force call"
        );
        self.resident.state_resident = false;
        assert_eq!(d_out.len(), 3 * self.natom);
        let n = self.natom;
        let nwat = (self.natom - self.nat_solute) / 3;
        let nsh = shells_out.len();
        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        self.upload_positions(x);

        let run_aux =
            matches!(term, FullTerm::Restraints | FullTerm::Qq) && self.full.aux.uni.total_tids > 0;
        let run_wpol =
            term == FullTerm::Watpol && restraints.wpol_restr && nwat > 0 && nsh > 0 && nsh <= 16;
        if run_aux {
            let mask = if term == FullTerm::Qq { 1 } else { 2 };
            self.full.aux.uni.term_mask = mask;
            self.full.aux.uniforms.as_mut_slice()[0] = self.full.aux.uni;
        }
        if run_wpol {
            self.full.wpol.last_shells.clear();
            self.upload_wpol_shells_if_needed(shells_out);
            self.full.wpol.uniforms.as_mut_slice()[0] =
                self.make_wpol_uniforms(nwat, shells_out, istep, restraints);
        }
        let shift = if restraints.fk_wsphere != 0.0 {
            (f64::from(BOLTZ) * last_tfree / restraints.fk_wsphere).sqrt()
        } else {
            0.0
        };
        let (r_eff_hi, r_eff_lo) = split_hi_lo(restraints.rwat - shift);
        self.full.combine_uniforms.as_mut_slice()[0] = CombineUniforms {
            natom: n as u32,
            nat_solute: self.nat_solute as u32,
            n_bonded_atoms: 0,
            pairs_active: 0,
            bonded_active: 0,
            q_active: 0,
            aux_active: u32::from(run_aux),
            has_lrf: u32::from(term == FullTerm::Lrf && self.full.lrf.has_lrf),
            fix_active: u32::from(term == FullTerm::Restraints),
            wpol_active: u32::from(run_wpol),
            r_eff_hi,
            r_eff_lo,
            fk_wsphere: self.full.fix.fk_wsphere,
            dwmz: self.full.fix.dwmz,
            awmz: self.full.fix.awmz,
            use_thermo_reff: 0,
            xwcent_hi: self.full.fix.xwcent_hi,
            pad1: 0.0,
            xwcent_lo: self.full.fix.xwcent_lo,
            pad2: 0.0,
        };

        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        if run_aux {
            self.encode_aux_phase1(&encoder);
        }
        if run_wpol {
            self.encode_wpol_shells(&encoder, nsh);
        }
        if run_aux || run_wpol {
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        self.encode_combine(&encoder, true);
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: isolated full-force check failed: {why}");
        }
        if run_aux {
            self.full.aux.uni.term_mask = 3;
            self.full.aux.uniforms.as_mut_slice()[0] = self.full.aux.uni;
        }
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
        for (r, g) in self
            .full
            .f_tot
            .as_slice()
            .iter()
            .zip(d_out.as_chunks_mut::<3>().0)
        {
            *g = [two(r[0], r[3]), two(r[1], r[4]), two(r[2], r[5])];
        }
        let mut acc = [0.0f64; 10];
        for r in &self.full.tg_energies.as_slice()[..self.full.combine_num_tg] {
            for c in 0..10 {
                acc[c] += two(r[c], r[10 + c]);
            }
        }
        let mut e_wpol = 0.0f64;
        if run_wpol {
            let src = &self.full.wpol.shells.as_slice()[..nsh];
            for (dst, gs) in shells_out[..nsh].iter_mut().zip(src) {
                dst.avtheta = gs.avtheta;
                dst.avn_insh = gs.avn_insh;
                dst.theta_corr = gs.theta_corr;
                dst.n_insh = gs.n_insh as usize;
                e_wpol += f64::from(gs.energy);
            }
            self.full.wpol.last_shells.clear();
        }
        FullGpuEnergies {
            pairs: [0.0; 6],
            bonded: [0.0; 4],
            lrf: acc[6],
            fix: acc[7],
            shell: acc[8],
            radial: acc[9],
            water_pol: e_wpol,
        }
    }

    /// Evaluates only the GPU solute bonded kernels at `x` (validation hook
    /// for `System::metal_bonded_check`), using the exact same position upload,
    /// kernel dispatches and read-back as production unobserved steps. Returns
    /// `false` if P7 left bonded terms on the CPU.
    pub fn check_bonded(&mut self, x: &[f64], d_bonded: &mut [f64]) -> bool {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a force call"
        );
        self.resident.state_resident = false;
        assert_eq!(
            d_bonded.len(),
            3 * self.natom,
            "Metal: bonded gradient of the wrong length"
        );
        if self
            .bonded
            .as_ref()
            .and_then(|mb| mb.gpu.as_ref())
            .is_none()
        {
            d_bonded.fill(0.0);
            return false;
        }
        self.upload_positions(x);
        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        self.encode_bonded_phase1(&encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        self.encode_bonded_phase2(&encoder);
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: the bonded kernel failed: {why}");
        }
        let _ = self.read_bonded_out(d_bonded);
        true
    }

    /// Evaluates only the GPU Gapsys Q-pair kernels at `x` (validation hook
    /// for `System::metal_check`), using the exact same position upload,
    /// two-phase concurrent dispatches, barrier, and read-back as production
    /// unobserved steps. Returns `false` if GPU Q-pairs are not active.
    pub fn check_q(&mut self, x: &[f64], d_q: &mut [f64]) -> bool {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a force call"
        );
        self.resident.state_resident = false;
        assert_eq!(
            d_q.len(),
            3 * self.natom,
            "Metal: Q-pair gradient of the wrong length"
        );
        if !self.q.active {
            d_q.fill(0.0);
            return false;
        }
        self.upload_positions(x);
        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        self.encode_q_phase1(&encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        self.encode_q_phase2(&encoder);
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: the Q-pair kernel failed: {why}");
        }
        let _ = self.read_q_out(d_q);
        true
    }

    /// The table's terms in f64 at `x`, with the absolute sums of the
    /// error bounds (validation only).
    pub fn reference(&self, x: &[f64]) -> Reference {
        let (n, ns) = (self.natom, self.nat_solute);
        let mut r = Reference {
            gradient: vec![0.0; 3 * n],
            abs: vec![0.0; 3 * n],
            ..Reference::default()
        };
        let offsets = self.offsets.as_slice();
        let neigh = self.neigh.as_slice();
        let (nt, ww_base, ww_nt) = (
            self.uni.nt as usize,
            self.uni.ww_base as usize,
            self.uni.ww_nt as usize,
        );
        let x3 = x.as_chunks::<3>().0;
        for i in 0..n {
            let [a0, a1, b0, b1] = offsets[i].map(|v| v as usize);
            let mut term = |j: usize, which: usize, cc: [f64; 2], scale: f64, slot: usize| {
                let dx = [
                    x3[j][0] - x3[i][0],
                    x3[j][1] - x3[i][1],
                    x3[j][2] - x3[i][2],
                ];
                let ir2 = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                let ir = ir2.sqrt();
                let ir6 = ir2 * ir2 * ir2;
                let qq = self.params[i][which].0 * self.params[j][which].0;
                let vel = f64::from(qq) * ir * scale;
                let va = cc[0] * ir6 * ir6;
                let vb = cc[1] * ir6;
                let dv = ir2 * (-vel - 12.0 * va + 6.0 * vb);
                let mag = ir2 * (vel.abs() + 12.0 * va.abs() + 6.0 * vb.abs());
                for c in 0..3 {
                    r.gradient[3 * i + c] -= dv * dx[c];
                    let t = mag * dx[c].abs();
                    r.abs[3 * i + c] += t;
                    r.squares += t * t;
                }
                // Each pair is visited from both atoms.
                r.energies[slot] += 0.5 * vel;
                r.energies[slot + 1] += 0.5 * (va - vb);
                r.energy_abs[slot] += 0.5 * vel.abs();
                r.energy_abs[slot + 1] += 0.5 * (va.abs() + vb.abs());
            };
            let ti = self.params[i][0].1 as usize;
            let mut atom_entry = |k: usize, slot: usize| {
                let (j, c) = ((neigh[k] & ATOM_MASK) as usize, (neigh[k] >> 30) as usize);
                let tj = self.params[j][0].1 as usize;
                let scale = if c == 2 { self.el14 } else { 1.0 };
                term(j, 0, self.lj64[(ti * nt + tj) * 3 + c], scale, slot);
            };
            // pp is slot 0, pw slot 2, ww slot 4.
            for k in a0..a1 {
                atom_entry(k, if i < ns { 0 } else { 2 });
            }
            if i < ns {
                for k in b0..b1 {
                    atom_entry(k, 2);
                }
            } else {
                let tw = self.params[i][1].1 as usize;
                for k in b0..b1 {
                    for j in neigh[k] as usize..neigh[k] as usize + 3 {
                        let tj = self.params[j][1].1 as usize;
                        term(j, 1, self.lj64[ww_base + tw * ww_nt + tj], 1.0, 4);
                    }
                }
            }
        }
        r
    }

    /// Diagnostic: times each GPU phase back-to-back (`n_rep` reps per command
    /// buffer after warmup) using Metal's GPU hardware timestamps.
    #[allow(unsafe_code)]
    pub fn phase_breakdown(&mut self, n_rep: usize) -> String {
        let nsh = self.resident.int_uni.nsh as usize;
        type PassFn<'a> = Box<dyn FnMut(&ProtocolObject<dyn MTLComputeCommandEncoder>) + 'a>;
        let run_timed = |queue: &ProtocolObject<dyn MTLCommandQueue>, mut f: PassFn<'_>| -> f64 {
            // Warmup + timed command buffer
            for _ in 0..2 {
                let cmd = queue.commandBuffer().unwrap();
                let enc = cmd
                    .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                    .unwrap();
                for _ in 0..n_rep {
                    f(&enc);
                    enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                }
                enc.endEncoding();
                cmd.commit();
                cmd.waitUntilCompleted();
            }
            let cmd = queue.commandBuffer().unwrap();
            let enc = cmd
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .unwrap();
            for _ in 0..n_rep {
                f(&enc);
                enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            1000.0 * (cmd.GPUEndTime() - cmd.GPUStartTime()) / n_rep as f64
        };
        let t_pair = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_pair_forces(enc, false, true);
            }),
        );
        let t_pair_std = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_pair_forces(enc, false, false);
            }),
        );
        let t_pair_sol = run_timed(
            &self.queue,
            Box::new(|enc| {
                let size = |w| MTLSize {
                    width: w,
                    height: 1,
                    depth: 1,
                };
                let sol_threads = (self.nat_solute * SOL_FAST_LANES)
                    .div_ceil(self.width_fast_sol_grad)
                    * self.width_fast_sol_grad;
                enc.setComputePipelineState(&self.pipeline_fast_sol_grad);
                for (index, buf) in [
                    &self.atoms_f4.buf,
                    &self.offsets.buf,
                    &self.neigh.buf,
                    &self.lj.buf,
                    &self.out_grad.buf,
                    &self.uniforms.buf,
                    &self.atom_typ.buf,
                ]
                .into_iter()
                .enumerate()
                {
                    // SAFETY: diagnostic timing of `pair_solute_fast`.
                    unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    size(sol_threads),
                    size(self.width_fast_sol_grad),
                );
            }),
        );
        let t_pair_wat = run_timed(
            &self.queue,
            Box::new(|enc| {
                let size = |w| MTLSize {
                    width: w,
                    height: 1,
                    depth: 1,
                };
                let nwat = (self.natom - self.nat_solute) / 3;
                let wat_threads = (nwat * WAT_FAST_LANES).div_ceil(self.width_fast_wat_grad)
                    * self.width_fast_wat_grad;
                enc.setComputePipelineState(&self.pipeline_fast_wat_grad);
                for (index, buf) in [
                    &self.atoms_f4.buf,
                    &self.offsets.buf,
                    &self.neigh.buf,
                    &self.lj.buf,
                    &self.out_grad.buf,
                    &self.uniforms.buf,
                    &self.atom_typ.buf,
                ]
                .into_iter()
                .enumerate()
                {
                    // SAFETY: diagnostic timing of `pair_water_fast`.
                    unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    size(wat_threads),
                    size(self.width_fast_wat_grad),
                );
            }),
        );
        let t_q1 = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_q_phase1(enc);
            }),
        );
        let t_q2 = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_q_phase2(enc);
            }),
        );
        let t_bonded = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_bonded_phase1_full(enc, false);
            }),
        );
        let t_aux = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_aux_phase1(enc);
            }),
        );
        let t_wpol = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_wpol_shells_at(enc, nsh, &self.resident.step_wpol_unis.buf, 0);
            }),
        );
        let saved_atoms = self.atoms.as_slice().to_vec();
        let saved_x_old_hi = self.resident.x_old_hi.as_slice().to_vec();
        let saved_x_old_lo = self.resident.x_old_lo.as_slice().to_vec();
        let saved_vh = self.resident.v_hi.as_slice().to_vec();
        let saved_vl = self.resident.v_lo.as_slice().to_vec();
        let saved_thermo = self.resident.thermo_state.as_slice().to_vec();
        let saved_shells = self.full.wpol.shells.as_slice().to_vec();
        let restore = |this: &mut Self| {
            this.atoms.as_mut_slice().copy_from_slice(&saved_atoms);
            this.resident
                .x_old_hi
                .as_mut_slice()
                .copy_from_slice(&saved_x_old_hi);
            this.resident
                .x_old_lo
                .as_mut_slice()
                .copy_from_slice(&saved_x_old_lo);
            this.resident.v_hi.as_mut_slice().copy_from_slice(&saved_vh);
            this.resident.v_lo.as_mut_slice().copy_from_slice(&saved_vl);
            this.resident
                .thermo_state
                .as_mut_slice()
                .copy_from_slice(&saved_thermo);
            this.full
                .wpol
                .shells
                .as_mut_slice()
                .copy_from_slice(&saved_shells);
            this.resident.batch_error_flag.as_mut_slice()[0] = 0;
            this.full.nonfinite_flag.as_mut_slice()[0] = 0;
        };
        let t_combine = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_combine(enc, false);
            }),
        );
        let t_p1_with_wpol = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_pair_forces(enc, false, true);
                self.encode_q_phase1(enc);
                self.encode_bonded_phase1_full(enc, false);
                self.encode_aux_phase1(enc);
                self.encode_wpol_shells_at(enc, nsh, &self.resident.step_wpol_unis.buf, 0);
            }),
        );
        restore(self);
        let (
            t_rebuild,
            t_reb_s1,
            t_reb_s2,
            t_reb_pp,
            t_reb_pw,
            t_reb_s3,
            t_reb_s4,
            t_reb_s5,
            t_reb_lrf,
            t_reb_s6,
        ) = if self.lists.active {
            let t_all = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_gpu_rebuild(enc);
                }),
            );
            let t_s1 = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_bounds(enc);
                    self.encode_rebuild_ww(enc);
                }),
            );
            let t_s2 = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_pp(enc);
                    self.encode_rebuild_pw(enc);
                }),
            );
            let t_pp = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_pp(enc);
                }),
            );
            let t_pw = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_pw(enc);
                }),
            );
            let t_s3 = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_transpose(enc);
                }),
            );
            let t_s4 = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_count(enc);
                }),
            );
            let t_s5 = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_lrf(enc);
                    self.encode_rebuild_fill(enc);
                }),
            );
            let t_lrf = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_lrf(enc);
                }),
            );
            let t_s6 = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_fill(enc);
                }),
            );
            (t_all, t_s1, t_s2, t_pp, t_pw, t_s3, t_s4, t_s5, t_lrf, t_s6)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };
        // Advance one real unconstrained leap-frog step before timing `lincs` and `settle`.
        {
            let cmd = self.queue.commandBuffer().unwrap();
            let enc = cmd
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .unwrap();
            self.encode_combine_and_leap_grad(&enc);
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
        }
        let t_lincs = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_lincs(enc);
            }),
        );
        let lincs_err_flag = self.resident.batch_error_flag.as_slice()[0];
        restore(self);
        {
            let cmd = self.queue.commandBuffer().unwrap();
            let enc = cmd
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .unwrap();
            self.encode_combine_and_leap_grad(&enc);
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
        }
        let t_settle = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_settle(enc);
            }),
        );
        restore(self);
        let t_lincs_settle = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_lincs(enc);
                self.encode_settle(enc);
            }),
        );
        restore(self);
        let t_vel = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_vel_and_ekin(enc, 0);
            }),
        );
        restore(self);
        let t_temp = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_temp_update(enc, 0);
            }),
        );
        restore(self);
        let t_combine_leap = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_combine_and_leap_grad(enc);
            }),
        );
        restore(self);
        let t_leap = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_leap_frog_save(enc, 0);
            }),
        );
        restore(self);
        format!(
            "GPU kernel breakdown ({n_rep} reps, ms/call):\n  \
             pair_forces(grad): {t_pair:.4} (std={t_pair_std:.4}, sol={t_pair_sol:.4}, wat={t_pair_wat:.4}, fast={}, spc_zero_h={})\n  \
             q_phase1:          {t_q1:.4}\n  \
             q_phase2:          {t_q2:.4}\n  \
             bonded_terms:      {t_bonded:.4}\n  \
             aux_terms:         {t_aux:.4}\n  \
             watpol_shells:     {t_wpol:.4} (nsh={nsh})\n  \
             phase1_conc(+wpol):{t_p1_with_wpol:.4}\n  \
             combine_leap(fusd):{t_combine_leap:.4} (unfused={:.4}: comb={t_combine:.4} + leap={t_leap:.4})\n  \
             lincs:             {t_lincs:.4} (s1={}, s2={}, s3={}, oth={}, err={lincs_err_flag}, conc+settle={t_lincs_settle:.4})\n  \
             settle:            {t_settle:.4}\n  \
             vel_and_ekin:      {t_vel:.4}\n  \
             temp_update:       {t_temp:.4}\n  \
             gpu_list_lrf_reb:  {t_rebuild:.4} ({:.4} ms/step @ 25)\n    \
               s1(bounds+ww):   {t_reb_s1:.4}\n    \
               s2(pp+pw):       {t_reb_s2:.4} (pp={t_reb_pp:.4}, pw={t_reb_pw:.4})\n    \
               s3(transpose):   {t_reb_s3:.4}\n    \
               s4(count):       {t_reb_s4:.4}\n    \
               s5(lrf+fill):    {t_reb_s5:.4} (lrf={t_reb_lrf:.4}, fill={t_reb_s6:.4})\n  \
             sum_phases:        {:.4}\n",
            self.fast_kernels,
            self.uni.spc_water_zero_h_lj,
            t_combine + t_leap,
            self.resident.n_lincs_single,
            self.resident.n_lincs_star2,
            self.resident.n_lincs_star3,
            self.resident.n_lincs_comps
                - self.resident.n_lincs_single
                - self.resident.n_lincs_star2
                - self.resident.n_lincs_star3,
            t_rebuild / 25.0,
            t_p1_with_wpol
                + t_q2
                + t_combine_leap
                + t_lincs_settle
                + t_vel
                + t_temp
                + t_rebuild / 25.0
        )
    }

    /// Per-call timings (ms) and table sizes, for `RUSTFEP_PROFILE`.
    pub fn report(&self) -> String {
        let s = &self.stats;
        let per = |v: f64, n: usize| 1000.0 * v / n.max(1) as f64;
        format!(
            "Metal ({}): {} force calls ({} gradient-only), {} list rebuilds\n  \
             per call (ms): parameter check {:.3}, upload and commit {:.3}, GPU kernel {:.3}, commit to completion {:.3}, \
             of which blocked in wait {:.3}, read-back {:.3}\n  \
             per neighbour-table build and upload (ms): {:.3}; entries: {} atom, {} water\n  \
             force calls with a nonfinite GPU result, recomputed in f64 on the CPU: {}\n  \
             GPU solute bonded: {} calls ({} bonds, {} angles, {} torsions, {} impropers), {} nonfinite fallbacks\n  \
             GPU Gapsys Q pairs: {} calls ({} solute partners, {} CPU fallback pairs, {} waters), {} nonfinite fallbacks\n  \
             GPU full-force steps: {} calls ({} with energies), {} nonfinite fallbacks\n  \
             GPU resident batches: {} batches ({} steps, {:.3} ms/step GPU, {:.3} ms/batch turnaround), {} rollbacks\n  \
             GPU list+LRF rebuilds: {} rebuilds\n",
            self.device_name(),
            s.calls,
            s.calls_grad_only,
            s.rebuilds,
            per(s.sync, s.calls),
            per(s.submit, s.calls),
            per(s.gpu, s.calls),
            per(s.turnaround, s.calls),
            per(s.wait, s.calls),
            per(s.read, s.calls),
            per(s.lists, s.rebuilds),
            s.entries.0,
            s.entries.1,
            s.nonfinite,
            s.bonded_calls,
            s.bonded_terms[0],
            s.bonded_terms[1],
            s.bonded_terms[2],
            s.bonded_terms[3],
            s.bonded_nonfinite,
            s.q_calls,
            s.q_entries.0,
            s.q_entries.1,
            s.q_entries.2,
            s.q_nonfinite,
            s.full_calls,
            s.full_calls_energies,
            s.full_nonfinite,
            s.resident_batches,
            s.resident_steps,
            per(s.resident_gpu, s.resident_steps),
            per(s.resident_turnaround, s.resident_batches),
            s.resident_rollbacks,
            s.gpu_list_rebuilds,
        )
    }
}
