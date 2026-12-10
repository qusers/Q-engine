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
use crate::lrf::Lrf;
use crate::md::BOLTZ;
use crate::neighbours::{ATOM_MASK, NeighbourTable};
use crate::nonbonded::{Pair, SolutePairs};
use crate::prestrain::InputRestraints;
use crate::qnonbonded::{QPPair, QPairs};
use crate::restraints::{Shell, SphereRestraints};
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
// w + LANES, w + 2 LANES, ... of each of the atom's segments into its own
// record of `part`; `reduce_lanes` combines the records in lane order.
kernel void pair_forces(const device Atom *atoms [[buffer(0)]],
                        const device uint *offsets [[buffer(1)]],
                        const device uint *neigh [[buffer(2)]],
                        const device float2 *lj [[buffer(3)]],
                        device float *part [[buffer(4)]],
                        constant Uniforms &u [[buffer(5)]],
                        uint t [[thread_position_in_grid]]) {
    uint i = t / LANES;
    uint lane = t % LANES;
    if (i >= u.natom) {
        return;
    }
    Atom ai = atoms[i];
    float3 hi = float3(ai.hi);
    float3 lo = float3(ai.lo);
    uint a0 = offsets[4 * i], a1 = offsets[4 * i + 1];
    uint b0 = offsets[4 * i + 2], b1 = offsets[4 * i + 3];
    float3 gh = float3(0.0f), gl = float3(0.0f);
#if WANT_ENERGIES
    float2 e0h = float2(0.0f), e0l = float2(0.0f);
    float2 e1h = float2(0.0f), e1l = float2(0.0f);
#endif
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
#if WANT_ENERGIES
    device float *r = part + 16 * t;
    r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
    r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    r[6] = e0h.x; r[7] = e0h.y; r[8] = e0l.x; r[9] = e0l.y;
    r[10] = e1h.x; r[11] = e1h.y; r[12] = e1l.x; r[13] = e1l.y;
    r[14] = 0.0f; r[15] = 0.0f;
#else
    device float *r = part + 8 * t;
    r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
    r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    r[6] = 0.0f; r[7] = 0.0f;
#endif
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

#pragma clang fp contract(off)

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
    uint pad1;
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
static inline float3 qp_pair_force(float3 hj, float3 lj_pos, float qj, float qj_abs, uint ctyp,
                                   float3 hi, float3 li, float qq_q, float lam, float qf,
                                   float sigma_qi, const device QpLj *lj_row,
                                   const device QpSoft *soft_row) {
    float3 dx = (hj - hi) + (lj_pos - li);
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    if (!(r2 > 0.0f)) {
        return float3(NAN);
    }
    float ir2 = 1.0f / r2;
    float ir = sqrt(ir2);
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

// Gapsys Q-solute partner forces: one thread per non-Q solute partner atom,
// no inner-loop reductions; overwrites `q_out[partner]`.
kernel void qp_forces_gapsys(const device Atom *atoms [[buffer(0)]],
                             const device QpQState *qstates [[buffer(1)]],
                             const device QpLj *qp_lj [[buffer(2)]],
                             const device QpSoft *qp_soft [[buffer(3)]],
                             const device QpPartner *partners [[buffer(4)]],
                             device float *q_out [[buffer(5)]],
                             constant QUniforms &qu [[buffer(6)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid >= qu.n_qp_partners) {
        return;
    }
    QpPartner pt = partners[tid];
    Atom aj = atoms[pt.atom];
    float3 hj = float3(aj.hi);
    float3 lj_pos = float3(aj.lo);
    float qj = aj.q;
    float3 gjh = float3(0.0f), gjl = float3(0.0f);

    for (uint k = 0; k < qu.n_qp_q; k++) {
        const device QpQState &qa = qstates[k];
        const device Atom &ai = atoms[qa.atom];
        uint base = qa.lj_row * qu.n_qp_types;
        float3 f = qp_pair_force(hj, lj_pos, qj, pt.qj_abs, pt.ctyp,
                                 float3(ai.hi), float3(ai.lo), qa.q, qa.lam,
                                 qa.qf, qa.sigma_qi, qp_lj + base, qp_soft + base);
        sum3(gjh, gjl, f);
    }
    device float *r = q_out + 8u * pt.atom;
    r[0] = gjh.x; r[1] = gjh.y; r[2] = gjh.z;
    r[3] = gjl.x; r[4] = gjl.y; r[5] = gjl.z;
    r[6] = 0.0f;  r[7] = 0.0f;
}

// Gapsys Q-solute Q-atom forces: one SIMD group per active Q-state `k`,
// lanes stride over `partners` and perform a single compensated reduction
// at the end into `qp_part[k]`.
kernel void qp_q_forces_gapsys(const device Atom *atoms [[buffer(0)]],
                               const device QpQState *qstates [[buffer(1)]],
                               const device QpLj *qp_lj [[buffer(2)]],
                               const device QpSoft *qp_soft [[buffer(3)]],
                               const device QpPartner *partners [[buffer(4)]],
                               device float *qp_part [[buffer(5)]],
                               constant QUniforms &qu [[buffer(6)]],
                               uint k [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort simd_w [[threads_per_simdgroup]]) {
    if (k >= qu.n_qp_q) {
        return;
    }
    QpQState qa = qstates[k];
    Atom ai = atoms[qa.atom];
    float3 hi = float3(ai.hi);
    float3 li = float3(ai.lo);
    const device QpLj *lj_row = qp_lj + qa.lj_row * qu.n_qp_types;
    const device QpSoft *soft_row = qp_soft + qa.lj_row * qu.n_qp_types;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint j = uint(lane); j < qu.n_qp_partners; j += uint(simd_w)) {
        QpPartner pt = partners[j];
        Atom aj = atoms[pt.atom];
        float3 f = qp_pair_force(float3(aj.hi), float3(aj.lo), aj.q, pt.qj_abs, pt.ctyp,
                                 hi, li, qa.q, qa.lam, qa.qf, qa.sigma_qi, lj_row, soft_row);
        sum3(gh, gl, -f);
    }
    simd_reduce3_hl(gh, gl, simd_w);
    if (lane == 0) {
        device float *dst = qp_part + 8u * k;
        dst[0] = gh.x; dst[1] = gh.y; dst[2] = gh.z;
        dst[3] = gl.x; dst[4] = gl.y; dst[5] = gl.z;
        dst[6] = 0.0f; dst[7] = 0.0f;
    }
}

// Gapsys Q-water partner forces: one thread per water atom, with O atoms
// packed into the first `n_qw_o_sg` SIMD groups and H1/H2 atoms into the
// remaining SIMD groups; no inner-loop reductions, overwrites `q_out[watom]`.
kernel void qw_forces_gapsys(const device Atom *atoms [[buffer(0)]],
                             const device QwQState *qstates [[buffer(1)]],
                             const device QpLj *qw_h_lj [[buffer(2)]],
                             const device QpSoft *qw_h_soft [[buffer(3)]],
                             const device uint *qw_atoms [[buffer(4)]],
                             device float *q_out [[buffer(5)]],
                             constant QUniforms &qu [[buffer(6)]],
                             uint sg_id [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort simd_w [[threads_per_simdgroup]]) {
    uint tid = sg_id * uint(simd_w) + uint(lane);
    uint watom = qw_atoms[tid];
    if (watom == 0xffffffffu) {
        return;
    }
    bool is_o = sg_id < qu.n_qw_o_sg;
    float3 hj = float3(atoms[watom].hi);
    float3 lj_pos = float3(atoms[watom].lo);
    float3 gjh = float3(0.0f), gjl = float3(0.0f);

    if (is_o) {
        for (uint k = 0; k < qu.n_qw_q; k++) {
            const device QwQState &qa = qstates[k];
            const device Atom &ai = atoms[qa.atom];
            float3 dx = (hj - float3(ai.hi)) + (lj_pos - float3(ai.lo));
            float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
            if (!(r2 > 0.0f)) {
                gjh = float3(NAN);
            } else {
                float ir2 = 1.0f / r2;
                float ir = sqrt(ir2);
                float dv_lj = gapsys_lj_dv(r2, ir2, ir,
                                           qa.o_c12, qa.o_c6, qa.o_rlj2, qa.o_inv_rlj,
                                           qa.o_k_rep, qa.o_k_att);
                float dv_el = gapsys_el_dv_pre(r2, ir2, ir,
                                               qa.o_qq, qa.o_rq2, qa.o_inv_rq, qa.o_k_el);
                sum3(gjh, gjl, ((dv_lj + dv_el) * qa.lam) * dx);
            }
        }
    } else {
        for (uint k = 0; k < qu.n_qw_q; k++) {
            const device QwQState &qa = qstates[k];
            const device Atom &ai = atoms[qa.atom];
            float3 dx = (hj - float3(ai.hi)) + (lj_pos - float3(ai.lo));
            float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
            if (!(r2 > 0.0f)) {
                gjh = float3(NAN);
            } else {
                float ir2 = 1.0f / r2;
                float ir = sqrt(ir2);
                float dv_el = gapsys_el_dv_pre(r2, ir2, ir,
                                               qa.h_qq, qa.h_rq2, qa.h_inv_rq, qa.h_k_el);
                float dv_lj = 0.0f;
                if (qa.h_has_lj != 0u) {
                    QpLj l = qw_h_lj[k];
                    QpSoft sf = qw_h_soft[k];
                    dv_lj = gapsys_lj_dv(r2, ir2, ir,
                                         l.c12, l.c6, l.rlj2, l.inv_rlj,
                                         sf.k_rep, sf.k_att);
                }
                sum3(gjh, gjl, ((dv_lj + dv_el) * qa.lam) * dx);
            }
        }
    }
    device float *r = q_out + 8u * watom;
    r[0] = gjh.x; r[1] = gjh.y; r[2] = gjh.z;
    r[3] = gjl.x; r[4] = gjl.y; r[5] = gjl.z;
    r[6] = 0.0f;  r[7] = 0.0f;
}

// Gapsys Q-water Q-atom forces: one SIMD group per active Q-state `k`,
// lanes stride over O atoms then H1/H2 atoms and perform a single compensated
// reduction at the end into `qw_part[k]`.
kernel void qw_q_forces_gapsys(const device Atom *atoms [[buffer(0)]],
                               const device QwQState *qstates [[buffer(1)]],
                               const device QpLj *qw_h_lj [[buffer(2)]],
                               const device QpSoft *qw_h_soft [[buffer(3)]],
                               const device uint *qw_atoms [[buffer(4)]],
                               device float *qw_part [[buffer(5)]],
                               constant QUniforms &qu [[buffer(6)]],
                               uint k [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort simd_w [[threads_per_simdgroup]]) {
    if (k >= qu.n_qw_q) {
        return;
    }
    const device QwQState &qa = qstates[k];
    Atom ai = atoms[qa.atom];
    float3 hi = float3(ai.hi);
    float3 li = float3(ai.lo);
    float lam = qa.lam;
    float o_c12 = qa.o_c12, o_c6 = qa.o_c6, o_rlj2 = qa.o_rlj2, o_inv_rlj = qa.o_inv_rlj;
    float o_k_rep = qa.o_k_rep, o_k_att = qa.o_k_att;
    float o_qq = qa.o_qq, o_rq2 = qa.o_rq2, o_inv_rq = qa.o_inv_rq, o_k_el = qa.o_k_el;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint i = uint(lane); i < qu.n_qw_waters; i += uint(simd_w)) {
        uint watom = qw_atoms[i];
        Atom aj = atoms[watom];
        float3 dx = (float3(aj.hi) - hi) + (float3(aj.lo) - li);
        float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
        if (!(r2 > 0.0f)) {
            gh = float3(NAN);
        } else {
            float ir2 = 1.0f / r2;
            float ir = sqrt(ir2);
            float dv_lj = gapsys_lj_dv(r2, ir2, ir, o_c12, o_c6, o_rlj2, o_inv_rlj,
                                       o_k_rep, o_k_att);
            float dv_el = gapsys_el_dv_pre(r2, ir2, ir, o_qq, o_rq2, o_inv_rq, o_k_el);
            sum3(gh, gl, -(((dv_lj + dv_el) * lam) * dx));
        }
    }

    float h_qq = qa.h_qq, h_rq2 = qa.h_rq2, h_inv_rq = qa.h_inv_rq, h_k_el = qa.h_k_el;
    uint h_has_lj = qa.h_has_lj;
    QpLj hl = h_has_lj != 0u ? qw_h_lj[k] : QpLj{0.0f, 0.0f, 0.0f, 0.0f};
    QpSoft hs = h_has_lj != 0u ? qw_h_soft[k] : QpSoft{0.0f, 0.0f};
    uint h_base = qu.n_qw_h_base;
    uint n_h = 2u * qu.n_qw_waters;
    for (uint i = uint(lane); i < n_h; i += uint(simd_w)) {
        uint watom = qw_atoms[h_base + i];
        Atom aj = atoms[watom];
        float3 dx = (float3(aj.hi) - hi) + (float3(aj.lo) - li);
        float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
        if (!(r2 > 0.0f)) {
            gh = float3(NAN);
        } else {
            float ir2 = 1.0f / r2;
            float ir = sqrt(ir2);
            float dv_el = gapsys_el_dv_pre(r2, ir2, ir, h_qq, h_rq2, h_inv_rq, h_k_el);
            float dv_lj = h_has_lj != 0u
                ? gapsys_lj_dv(r2, ir2, ir, hl.c12, hl.c6, hl.rlj2, hl.inv_rlj,
                               hs.k_rep, hs.k_att)
                : 0.0f;
            sum3(gh, gl, -(((dv_lj + dv_el) * lam) * dx));
        }
    }

    simd_reduce3_hl(gh, gl, simd_w);
    if (lane == 0) {
        device float *dst = qw_part + 8u * k;
        dst[0] = gh.x; dst[1] = gh.y; dst[2] = gh.z;
        dst[3] = gl.x; dst[4] = gl.y; dst[5] = gl.z;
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
///   `watpol_orient` (per-water dipole orientation and shell assignment).
/// - Phase 2: `watpol_shells` (deterministic rank-counting polarisation shells + step-100 update).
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
    uint pad0;
    packed_float3 xwcent_hi;
    float pad1;
    packed_float3 xwcent_lo;
    float pad2;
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
    uint pad0;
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

static inline void sum2(thread float2 &h, thread float2 &l, float2 t) {
    float2 s = h + t;
    float2 b = s - h;
    l += (h - (s - b)) + (t - b);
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

// Phase 1 water polarisation pass A: orientation and shell assignment.
kernel void watpol_orient(const device Atom *atoms [[buffer(0)]],
                          const device FixAtom *fix_atoms [[buffer(1)]],
                          const device GpuShell *shells [[buffer(2)]],
                          device float *wpol_theta [[buffer(3)]],
                          device int *wpol_shell [[buffer(4)]],
                          device float4 *wpol_out [[buffer(5)]],
                          device atomic_uint *nonfinite_flag [[buffer(6)]],
                          constant WpolUniforms &wu [[buffer(7)]],
                          uint iw [[thread_position_in_grid]]) {
    if (iw >= wu.nwat) {
        return;
    }
    wpol_out[3u * iw + 0u] = float4(0.0f);
    wpol_out[3u * iw + 1u] = float4(0.0f);
    wpol_out[3u * iw + 2u] = float4(0.0f);
    uint o = wu.nat_solute + 3u * iw;
    if ((fix_atoms[o].flags & 1u) != 0u) {
        wpol_shell[iw] = -1;
        return;
    }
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
    float th = acos(scp);
    if (!(isfinite(th) && isfinite(rc) && isfinite(rm))) {
        atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        wpol_theta[iw] = th;
        wpol_shell[iw] = -1;
        return;
    }
    wpol_theta[iw] = th;
    float inner = shells[wu.nsh - 1u].rout - shells[wu.nsh - 1u].dr;
    if (rc > inner) {
        uint is = wu.nsh;
        while (is >= 2u && rc > shells[is - 1u].rout) {
            is -= 1u;
        }
        wpol_shell[iw] = int(is - 1u);
    } else {
        wpol_shell[iw] = -1;
    }
}

// Phase 2 water polarisation pass B: deterministic rank-counting, step-100
// `theta_corr` adaptation, and per-water forces (one 256-thread TG per shell).
kernel void watpol_shells(const device Atom *atoms [[buffer(0)]],
                          const device float *wpol_theta [[buffer(1)]],
                          const device int *wpol_shell [[buffer(2)]],
                          device GpuShell *shells [[buffer(3)]],
                          device float4 *wpol_out [[buffer(4)]],
                          device atomic_uint *nonfinite_flag [[buffer(5)]],
                          constant WpolUniforms &wu [[buffer(6)]],
                          uint is [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sh_iw[2048u];
    threadgroup float sh_theta[2048u];
    threadgroup uint sh_counts[256u];
    threadgroup float sh_sum_h[256u];
    threadgroup float sh_sum_l[256u];
    threadgroup float sh_esum_h[256u];
    threadgroup float sh_esum_l[256u];
    threadgroup uint tg_n_insh;
    threadgroup float tg_tcorr;
    if (is >= wu.nsh) {
        return;
    }

    // Step 1: deterministic ascending-iw collection into threadgroup memory.
    uint nwat = wu.nwat;
    uint chunk = (nwat + 255u) / 256u;
    uint c0 = min(tid * chunk, nwat);
    uint c1 = min(c0 + chunk, nwat);
    uint cnt = 0u;
    for (uint iw = c0; iw < c1; iw++) {
        if (wpol_shell[iw] == int(is)) {
            cnt += 1u;
        }
    }
    sh_counts[tid] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint k = 0u; k < 256u; k++) {
            uint v = sh_counts[k];
            sh_counts[k] = acc;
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
    uint pos = sh_counts[tid];
    for (uint iw = c0; iw < c1; iw++) {
        if (wpol_shell[iw] == int(is)) {
            sh_iw[pos] = iw;
            sh_theta[pos] = wpol_theta[iw];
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
        for (uint j = 0u; j < n_insh; j++) {
            float tj = sh_theta[j];
            if (tj < th || (tj == th && sh_iw[j] < iw)) {
                k += 1u;
            }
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
            float s0 = sin(acos(scp));
            if (fabs(s0) < 1.0e-12f) {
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
    sh_sum_h[tid] = my_sum_h;
    sh_sum_l[tid] = my_sum_l;
    sh_esum_h[tid] = my_esum_h;
    sh_esum_l[tid] = my_esum_l;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: deterministic compensated reduction & shell state update.
    if (tid == 0u) {
        float sh = 0.0f, sl = 0.0f;
        float eh = 0.0f, el = 0.0f;
        for (uint k = 0u; k < 256u; k++) {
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
#if WANT_ENERGIES
                           device float *tg_energies [[buffer(17)]],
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

        // 1. Ordinary pair lanes (same arithmetic & order as `reduce_lanes`).
        if (cu.pairs_active != 0u) {
#if WANT_ENERGIES
            float2 e0h = float2(0.0f), e0l = float2(0.0f);
            float2 e1h = float2(0.0f), e1l = float2(0.0f);
            for (uint w = 0u; w < LANES; w++) {
                const device float *p = part + 16u * (i * LANES + w);
                sum3(gh, gl, float3(p[0], p[1], p[2]));
                gl += float3(p[3], p[4], p[5]);
                sum2(e0h, e0l, float2(p[6], p[7]));
                e0l += float2(p[8], p[9]);
                sum2(e1h, e1l, float2(p[10], p[11]));
                e1l += float2(p[12], p[13]);
            }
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
            for (uint w = 0u; w < LANES; w++) {
                const device float *p = part + 8u * (i * LANES + w);
                sum3(gh, gl, float3(p[0], p[1], p[2]));
                gl += float3(p[3], p[4], p[5]);
            }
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

        // 5. LRF Taylor expansion.
        if (cu.has_lrf != 0u) {
            uint g = lrf_atom_group[i];
            if (g != 0xffffffffu) {
                LrfCentre lc = lrf_centre[g];
                float3 dr = (float3(lc.hi) - x_hi) + (float3(lc.lo) - x_lo);
                const device float *p = lrf_phi + 40u * g;
                float r2_0 = p[4] * dr.x + p[5] * dr.y + p[6] * dr.z;
                float r2_1 = p[7] * dr.x + p[8] * dr.y + p[9] * dr.z;
                float r2_2 = p[10] * dr.x + p[11] * dr.y + p[12] * dr.z;
                float df_arr[3];
                for (uint a = 0u; a < 3u; a++) {
                    uint b3 = 13u + 9u * a;
                    float r3_0 = p[b3] * dr.x + p[b3 + 1u] * dr.y + p[b3 + 2u] * dr.z;
                    float r3_1 = p[b3 + 3u] * dr.x + p[b3 + 4u] * dr.y + p[b3 + 5u] * dr.z;
                    float r3_2 = p[b3 + 6u] * dr.x + p[b3 + 7u] * dr.y + p[b3 + 8u] * dr.z;
                    float r2_a = (a == 0u) ? r2_0 : ((a == 1u) ? r2_1 : r2_2);
                    df_arr[a] = p[1u + a] + r2_a
                              + 0.5f * r3_0 * dr.x + 0.5f * r3_1 * dr.y + 0.5f * r3_2 * dr.z;
                }
                sum3(gh, gl, -ai.q * float3(df_arr[0], df_arr[1], df_arr[2]));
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
                Ds db_ds = ds_sub(b, Ds{cu.r_eff_hi, cu.r_eff_lo});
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
"#;

/// Element types of [`Shared`] buffers: plain `f32`/`u32` data without
/// padding, valid for every bit pattern (implemented below only for such
/// types; the trait is private to this module).
trait Plain: Copy {}
impl Plain for u32 {}
impl Plain for i32 {}
impl Plain for f32 {}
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
impl Plain for CombineUniforms {}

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
    pad: [u32; 2],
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
    pad1: u32,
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
    pad0: u32,
    xwcent_hi: [f32; 3],
    pad1: f32,
    xwcent_lo: [f32; 3],
    pad2: f32,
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
    pad0: u32,
    xwcent_hi: [f32; 3],
    pad1: f32,
    xwcent_lo: [f32; 3],
    pad2: f32,
}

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

struct LrfState {
    atom_group: Shared<u32>,
    centre: Shared<LrfCentre>,
    phi: Shared<f32>,
    has_lrf: bool,
    key: Option<LrfKey>,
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
    theta: Shared<f32>,
    shell_id: Shared<i32>,
    out: Shared<[f32; 4]>,
    uniforms: Shared<WpolUniforms>,
    last_shells: Vec<Shell>,
}

struct FullState {
    aux_pipe: Pipeline,
    wpol_orient_pipe: Pipeline,
    wpol_shells_pipe: Pipeline,
    combine_pipe_grad: Pipeline,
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
    wpol_orient_width: usize,
    combine_grad_width: usize,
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

/// GPU pair kernels (plus Gapsys Q-pair, solute bonded, and full-force kernels)
/// for one system. See the module documentation.
pub struct MetalPairs {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Pipeline,
    reduce: Pipeline,
    pipeline_grad: Pipeline,
    reduce_grad: Pipeline,
    bonded_pipeline: Pipeline,
    bonded_pipeline_en: Pipeline,
    bonded_reduce: Pipeline,
    /// One record of compensated sums per lane (`[f32; 16]` for energy passes,
    /// first half reused as `[f32; 8]` on the GPU for gradient-only passes).
    part: Shared<[f32; 16]>,
    atoms: Shared<AtomRecord>,
    offsets: Shared<[u32; 4]>,
    neigh: Shared<u32>,
    lj: Shared<[f32; 2]>,
    out: Shared<[f32; 16]>,
    out_grad: Shared<[f32; 8]>,
    uniforms: Shared<Uniforms>,
    q: QState,
    bonded: Option<MetalBonded>,
    full: FullState,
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
        let uni = Uniforms {
            natom: natom as u32,
            nat_solute: ns as u32,
            nt: nt as u32,
            ww_base: ww_base as u32,
            ww_nt: ww_nt as u32,
            el14: sp.el14_scale as f32,
            pad: [0; 2],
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
        let compile_variant = |want_energies: bool| -> Result<(Pipeline, Pipeline), String> {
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
            let pipeline_of = |name: &str| {
                let function = library
                    .newFunctionWithName(&NSString::from_str(name))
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
            Ok((pipeline_of("pair_forces")?, pipeline_of("reduce_lanes")?))
        };
        let (pipeline, reduce) = compile_variant(true)?;
        let (pipeline_grad, reduce_grad) = compile_variant(false)?;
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
        let wpol_orient_pipe = compile_pipe(&full_lib_grad, "full", "watpol_orient")?;
        let wpol_shells_pipe = compile_pipe(&full_lib_grad, "full", "watpol_shells")?;
        let combine_pipe_grad = compile_pipe(&full_lib_grad, "full", "combine_forces")?;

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

        assert!(
            bonded_pipeline_en.maxTotalThreadsPerThreadgroup() >= 256
                && wpol_shells_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && combine_pipe_en.maxTotalThreadsPerThreadgroup() >= 256,
            "Metal: GPU threadgroup limit below 256"
        );

        let width = pipeline.threadExecutionWidth().max(1);
        let width_grad = pipeline_grad.threadExecutionWidth().max(1);
        let bonded_width = bonded_pipeline.threadExecutionWidth().max(1);
        let bonded_reduce_width = bonded_reduce.threadExecutionWidth().max(1);
        let aux_width = aux_pipe.threadExecutionWidth().max(1);
        let wpol_orient_width = wpol_orient_pipe.threadExecutionWidth().max(1);
        let combine_grad_width = combine_pipe_grad.threadExecutionWidth().max(1);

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
            wpol_orient_pipe,
            wpol_shells_pipe,
            combine_pipe_grad,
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
                phi: Shared::new(&device, 40)?,
                has_lrf: false,
                key: None,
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
                theta: Shared::new(&device, nwat.max(1))?,
                shell_id: Shared::new(&device, nwat.max(1))?,
                out: Shared::new(&device, (3 * nwat).max(1))?,
                uniforms: Shared::new(&device, 1)?,
                last_shells: Vec::new(),
            },
            combine_num_tg,
            aux_width,
            wpol_orient_width,
            combine_grad_width,
        };
        let mut pairs = MetalPairs {
            atoms: Shared::new(&device, 2 * natom)?,
            offsets: Shared::new(&device, natom)?,
            neigh: Shared::new(&device, 1 << 16)?,
            out: Shared::new(&device, natom)?,
            out_grad: Shared::new(&device, natom)?,
            part: Shared::new(&device, natom * LANES)?,
            reduce,
            pipeline_grad,
            reduce_grad,
            bonded_pipeline,
            bonded_pipeline_en,
            bonded_reduce,
            lj,
            uniforms,
            q,
            bonded: None,
            full,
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
        for (i, &[(q, typ), (qw, typw)]) in self.params.iter().enumerate() {
            (main[i].q, main[i].typ) = (q, typ);
            if i >= ns {
                (water[i].q, water[i].typ) = (qw, typw);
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

        let qw_w = self.q.qw_pipe.threadExecutionWidth().max(1);
        let (n_qw_o_sg, n_qw_sg, qw_atoms) =
            if !qw_qstates.is_empty() && !self.q.host_qw_waters.is_empty() {
                let nw = self.q.host_qw_waters.len();
                let o_sg = nw.div_ceil(qw_w);
                let h_sg = (2 * nw).div_ceil(qw_w);
                let mut atoms = vec![u32::MAX; (o_sg + h_sg) * qw_w];
                for (i, &o) in self.q.host_qw_waters.iter().enumerate() {
                    atoms[i] = o;
                }
                let h_base = o_sg * qw_w;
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
            n_qw_h_base: (n_qw_o_sg * qw_w) as u32,
            pad1: 0,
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
        for (i, xi) in x.as_chunks::<3>().0.iter().enumerate() {
            let mut hi = [0.0f32; 3];
            let mut lo = [0.0f32; 3];
            for c in 0..3 {
                let v = xi[c] - origin[c];
                hi[c] = v as f32;
                lo[c] = (v - f64::from(hi[c])) as f32;
            }
            (main[i].hi, main[i].lo) = (hi, lo);
            if i >= ns {
                (water[i].hi, water[i].lo) = (hi, lo);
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
            let qp_w = self.q.qp_pipe.threadExecutionWidth().max(1);
            encoder.setComputePipelineState(&self.q.qp_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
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
            encoder
                .dispatchThreads_threadsPerThreadgroup(size(qu.n_qp_partners as usize), size(qp_w));

            let qp_qw = self.q.qp_q_pipe.threadExecutionWidth().max(1);
            encoder.setComputePipelineState(&self.q.qp_q_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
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
            encoder
                .dispatchThreadgroups_threadsPerThreadgroup(size(qu.n_qp_q as usize), size(qp_qw));
        }

        if qu.n_qw_q > 0 && qu.n_qw_sg > 0 {
            let qw_w = self.q.qw_pipe.threadExecutionWidth().max(1);
            encoder.setComputePipelineState(&self.q.qw_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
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
                .dispatchThreadgroups_threadsPerThreadgroup(size(qu.n_qw_sg as usize), size(qw_w));

            let qw_qw = self.q.qw_q_pipe.threadExecutionWidth().max(1);
            encoder.setComputePipelineState(&self.q.qw_q_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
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
            encoder
                .dispatchThreadgroups_threadsPerThreadgroup(size(qu.n_qw_q as usize), size(qw_qw));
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
        assert!(self.pending.is_none(), "Metal: force call already pending");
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
        let (pair_pipe, red_pipe, out_buf, width) = if energies {
            (&self.pipeline, &self.reduce, &self.out.buf, self.width)
        } else {
            (
                &self.pipeline_grad,
                &self.reduce_grad,
                &self.out_grad.buf,
                self.width_grad,
            )
        };
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };

        // Phase 1: concurrent term dispatches reading `self.atoms` and writing
        // strictly disjoint scratch/partner buffers.
        encoder.setComputePipelineState(pair_pipe);
        let buffers = [
            &self.atoms.buf,
            &self.offsets.buf,
            &self.neigh.buf,
            &self.lj.buf,
            &self.part.buf,
            &self.uniforms.buf,
        ];
        for (index, buffer) in buffers.into_iter().enumerate() {
            // SAFETY: `index` is one of the kernel's six buffer bindings
            // and the offset is 0; the buffers are owned by `self` and
            // retained by the command buffer until it completes. The
            // kernel (thread `t`: atom `t / LANES`, returning at once for
            // an atom beyond `natom`) reads `atoms[..2·natom]`, `offsets[..natom]`,
            // `neigh[..]` below the offsets written by `build_lists`, the LJ
            // table at indices derived from stored types (all below its
            // length by construction in `new`), and writes `part[..natom·LANES]`
            // (16 floats per lane with energies, or 8 floats per lane without,
            // fitting in the first half of `part`; the CPU never reads `part`).
            // The offsets and entries are written only by
            // `NeighbourTable::build_into` through `build_lists`, for
            // this system's atom counts and after its checks: every atom
            // entry is below `natom` and every water entry is the first
            // of three atoms below `natom`. Before the first
            // `build_lists`, and after one that failed, the offsets are
            // zero (no entries are read).
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size(n * LANES), size(width));
        if run_q {
            self.encode_q_phase1(&encoder);
        }
        if with_bonded {
            self.encode_bonded_phase1(&encoder);
        }

        // Single buffer barrier between Phase 1 writes and Phase 2 reductions.
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

        // Phase 2: concurrent reduction dispatches writing strictly disjoint
        // output buffers (`out`/`out_grad`, Q-atom slots of `q_out`, `gb.out`).
        encoder.setComputePipelineState(red_pipe);
        for (index, buffer) in [&self.part.buf, out_buf, &self.uniforms.buf]
            .into_iter()
            .enumerate()
        {
            // SAFETY: the three bindings of `reduce_lanes`, offset 0,
            // buffers owned by `self`: it reads `part[..natom·LANES]`
            // (the records `pair_forces` wrote in this command buffer)
            // and writes `out[..natom]` (or `out_grad[..natom]`).
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size(n), size(width));
        if run_q {
            self.encode_q_phase2(&encoder);
        }
        if with_bonded {
            self.encode_bonded_phase2(&encoder);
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
        let mut phi = Vec::with_capacity(ng * 40);
        for row in &lrf.phi {
            for &v in row {
                let f = v as f32;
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
            self.full.lrf.phi = Shared::new(&self.device, phi.len().max(40))?;
        }
        self.full.lrf.phi.as_mut_slice()[..phi.len()].copy_from_slice(&phi);
        self.full.lrf.has_lrf = true;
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

    #[allow(unsafe_code)]
    fn encode_wpol_orient(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        nwat: usize,
    ) {
        if nwat == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.full.wpol_orient_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.full.fix.fix_atoms.buf,
            &self.full.wpol.shells.buf,
            &self.full.wpol.theta.buf,
            &self.full.wpol.shell_id.buf,
            &self.full.wpol.out.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.wpol.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: the eight bindings of `watpol_orient`, offset 0, buffers
            // owned by `self`. `nwat = (natom - nat_solute) / 3`, so `o + 2 < natom`,
            // `wpol_out` has `3 * nwat` elements, and `shells` has length 16 >= nsh.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder
            .dispatchThreads_threadsPerThreadgroup(size(nwat), size(self.full.wpol_orient_width));
    }

    #[allow(unsafe_code)]
    fn encode_wpol_shells(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        nsh: usize,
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
            &self.full.wpol.theta.buf,
            &self.full.wpol.shell_id.buf,
            &self.full.wpol.shells.buf,
            &self.full.wpol.out.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.wpol.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: the seven bindings of `watpol_shells`, offset 0, buffers
            // owned by `self`. Dispatches `nsh` (<= 16) 256-thread threadgroups;
            // each water belongs to at most one shell so writes to `wpol_out`
            // and `shells[is]` are disjoint.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(nsh), size(256));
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
        let base_buffers = [
            &self.atoms.buf,
            &self.part.buf,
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
        ];
        for (index, buffer) in base_buffers.into_iter().enumerate() {
            // SAFETY: bindings 0..17 of `combine_forces`, offset 0, buffers owned
            // by `self`. Every optional read is gated by its uniform flag and
            // validated bounds; writes go only to `f_tot[0..natom]` and relaxed
            // atomic `nonfinite_flag`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        if energies {
            // SAFETY: binding 17 of `combine_forces` (`WANT_ENERGIES = 1`),
            // `tg_energies` sized to `combine_num_tg` 20-float records matching
            // `dispatchThreadgroups(combine_num_tg, 256)`.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&self.full.tg_energies.buf), 0, 17);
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
        assert!(self.pending.is_none(), "Metal: force call already pending");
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
            self.full.wpol.uniforms.as_mut_slice()[0] = WpolUniforms {
                nwat: nwat as u32,
                nat_solute: self.nat_solute as u32,
                nsh: nsh as u32,
                istep: istep as u32,
                wpol_frozen: u32::from(restraints.wpol_frozen),
                fkwpol: restraints.fkwpol as f32,
                pi_f32: PI_F32,
                pad0: 0,
                xwcent_hi: self.full.fix.xwcent_hi,
                pad1: 0.0,
                xwcent_lo: self.full.fix.xwcent_lo,
                pad2: 0.0,
            };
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
            pad0: 0,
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
        let (pair_pipe, width) = if energies {
            (&self.pipeline, self.width)
        } else {
            (&self.pipeline_grad, self.width_grad)
        };
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };

        // Phase 1: concurrent term dispatches.
        encoder.setComputePipelineState(pair_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.offsets.buf,
            &self.neigh.buf,
            &self.lj.buf,
            &self.part.buf,
            &self.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: the six bindings of `pair_forces`, offset 0, buffers owned
            // by `self`; indices validated by `NeighbourTable::build_into`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size(n * LANES), size(width));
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
            self.encode_wpol_orient(&encoder, nwat);
        }

        // Barrier 1: Phase 1 writes visible to Phase 2 (and Phase 3).
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

        // Phase 2: concurrent Q-atom reduction and water polarisation shells.
        if run_q || run_wpol {
            if run_q {
                self.encode_q_phase2(&encoder);
            }
            if run_wpol {
                self.encode_wpol_shells(&encoder, nsh);
            }
            // Barrier 2: Phase 2 writes (`q_out` Q slots, `wpol_out`, `wpol_shells`)
            // visible to Phase 3 `combine_forces`.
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
        assert!(self.pending.is_none(), "Metal: check during a force call");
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
            self.full.wpol.uniforms.as_mut_slice()[0] = WpolUniforms {
                nwat: nwat as u32,
                nat_solute: self.nat_solute as u32,
                nsh: nsh as u32,
                istep: istep as u32,
                wpol_frozen: u32::from(restraints.wpol_frozen),
                fkwpol: restraints.fkwpol as f32,
                pi_f32: PI_F32,
                pad0: 0,
                xwcent_hi: self.full.fix.xwcent_hi,
                pad1: 0.0,
                xwcent_lo: self.full.fix.xwcent_lo,
                pad2: 0.0,
            };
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
            pad0: 0,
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
            self.encode_wpol_orient(&encoder, nwat);
        }
        if run_aux || run_wpol {
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        if run_wpol {
            self.encode_wpol_shells(&encoder, nsh);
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
        assert!(self.pending.is_none(), "Metal: check during a force call");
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
        assert!(self.pending.is_none(), "Metal: check during a force call");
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
             GPU full-force steps: {} calls ({} with energies), {} nonfinite fallbacks\n",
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
        )
    }
}
