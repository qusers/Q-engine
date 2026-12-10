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

use crate::neighbours::{ATOM_MASK, NeighbourTable};
use crate::nonbonded::{Pair, SolutePairs};
use crate::solvent::Solvent;
use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLMathFloatingPointFunctions,
    MTLMathMode, MTLResourceOptions, MTLSize,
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

/// Element types of [`Shared`] buffers: plain `f32`/`u32` data without
/// padding, valid for every bit pattern (implemented below only for such
/// types; the trait is private to this module).
trait Plain: Copy {}
impl Plain for u32 {}
impl Plain for [u32; 4] {}
impl Plain for [f32; 2] {}
impl Plain for [f32; 8] {}
impl Plain for [f32; 16] {}
impl Plain for AtomRecord {}
impl Plain for Uniforms {}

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
}

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

struct Pending {
    command: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    committed: Instant,
    energies: bool,
}

/// GPU pair kernels for one system. See the module documentation.
pub struct MetalPairs {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Pipeline,
    reduce: Pipeline,
    pipeline_grad: Pipeline,
    reduce_grad: Pipeline,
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
        let width = pipeline.threadExecutionWidth().max(1);
        let width_grad = pipeline_grad.threadExecutionWidth().max(1);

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
            lj,
            uniforms,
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

    /// Uploads the positions and starts the kernel; returns at once.
    /// When `energies` is `false`, runs the gradient-only pair kernel and
    /// reduction (bit-identical gradient, no pair-energy sums).
    /// [`Self::finish`] collects the result.
    #[allow(unsafe_code)]
    pub fn submit(&mut self, x: &[f64], energies: bool) {
        assert!(self.pending.is_none(), "Metal: force call already pending");
        let t = Instant::now();
        let (n, ns, origin) = (self.natom, self.nat_solute, self.origin);
        assert_eq!(x.len(), 3 * n);
        // Charges and types are in the records already (`write_params`).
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
        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoder()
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
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(size(n * LANES), size(width));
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
        encoder.endEncoding();
        command.commit();
        self.pending = Some(Pending {
            command,
            committed: Instant::now(),
            energies,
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
        assert_eq!(
            d.len(),
            3 * self.natom,
            "Metal: gradient of the wrong length"
        );
        let Pending {
            command,
            committed,
            energies,
        } = self.pending.take().expect("Metal: submit first");
        let t = Instant::now();
        command.waitUntilCompleted();
        self.stats.wait += t.elapsed().as_secs_f64();
        self.stats.turnaround += committed.elapsed().as_secs_f64();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: the pair kernel failed: {why}");
        }
        self.stats.gpu += command.GPUEndTime() - command.GPUStartTime();
        let t = Instant::now();
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
        if !energies {
            for (r, g) in self
                .out_grad
                .as_slice()
                .iter()
                .zip(d.as_chunks_mut::<3>().0)
            {
                *g = [two(r[0], r[3]), two(r[1], r[4]), two(r[2], r[5])];
            }
            self.stats.calls += 1;
            self.stats.calls_grad_only += 1;
            let finite = d.iter().all(|v| v.is_finite());
            self.stats.read += t.elapsed().as_secs_f64();
            if !finite {
                self.stats.nonfinite += 1;
                return None;
            }
            return Some(None);
        }
        let ns = self.nat_solute;
        // Sums over the atoms: each pair's energy is under both atoms.
        let (mut pp, mut pw, mut ww) = ([0.0f64; 2], [0.0f64; 2], [0.0f64; 2]);
        for (i, (r, g)) in (self.out.as_slice().iter())
            .zip(d.as_chunks_mut::<3>().0)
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
        let finite = e.iter().chain(d.iter()).all(|v| v.is_finite());
        self.stats.read += t.elapsed().as_secs_f64();
        if !finite {
            self.stats.nonfinite += 1;
            return None;
        }
        Some(Some(e))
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
             force calls with a nonfinite GPU result, recomputed in f64 on the CPU: {}\n",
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
        )
    }
}
