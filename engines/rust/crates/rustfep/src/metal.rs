//! Opt-in Metal GPU path for the solute–solute, solute–water and
//! water–water pair kernels of sphere runs (`RUSTFEP_METAL=1`, cargo feature
//! `metal`, macOS). Design, precision scheme, error bound and acceptance
//! policy: `docs/metal.md` (T10). Q reference `ebb00769`.
//!
//! The CPU builds Q's pair lists as always; [`MetalPairs::set_lists`] turns
//! them into a per-atom neighbour table (each pair under both of its
//! atoms). One GPU thread sums the listed terms of one atom, so no sum
//! depends on scheduling and each pair is evaluated from both sides, the
//! two evaluations being exact negatives of each other.
//!
//! Precision (Apple GPUs have no f64):
//! - positions: relative to a local origin in f64, then split into two f32
//!   words `hi + lo` (about 48 bits); the pair vector
//!   `(hi_j − hi_i) + (lo_j − lo_i)` has full f32 relative precision;
//! - charges: Q's own f32 values; LJ coefficients: Q's f64 per-type-pair
//!   values rounded to f32;
//! - pair arithmetic: f32, with fast math disabled (IEEE semantics);
//! - per-atom sums of gradient and energies: compensated f32 pairs
//!   (two-sum), converted to f64 on the CPU, where everything else happens.
//!
//! `unsafe` is confined to [`Shared`] (views of buffer memory shared with
//! the GPU) and to the buffer binding in [`MetalPairs::submit`]; each block
//! states why it is sound. The crate denies `unsafe_code` elsewhere.

// Index loops over parallel per-atom and per-type arrays, as in `md.rs`.
#![allow(clippy::needless_range_loop)]

use crate::nonbonded::{Pair, SolutePairs};
use crate::solvent::Solvent;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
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

/// The compute kernel (Metal Shading Language). The arithmetic follows
/// Q's pair kernels term by term in f32; see the module documentation.
const SHADER: &str = r#"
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
static inline void pair_term(float3 hi, float3 lo, float qi, Atom aj, float2 cc, float scale,
                             thread float3 &gh, thread float3 &gl,
                             thread float2 &eh, thread float2 &el) {
    float3 dx = (float3(aj.hi) - hi) + (float3(aj.lo) - lo);
    float ir2 = 1.0f / (dx.x * dx.x + dx.y * dx.y + dx.z * dx.z);
    float ir = sqrt(ir2);
    float ir6 = ir2 * ir2 * ir2;
    float vel = (qi * aj.q) * ir * scale;
    float va = cc.x * (ir6 * ir6);
    float vb = cc.y * ir6;
    float dv = ir2 * (-vel - 12.0f * va + 6.0f * vb);
    sum3(gh, gl, -dv * dx);
    sum2(eh, el, float2(vel, va - vb));
}

kernel void pair_forces(const device Atom *atoms [[buffer(0)]],
                        const device uint *offsets [[buffer(1)]],
                        const device uint *neigh [[buffer(2)]],
                        const device float2 *lj [[buffer(3)]],
                        device float *out [[buffer(4)]],
                        constant Uniforms &u [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= u.natom) {
        return;
    }
    Atom ai = atoms[i];
    float3 hi = float3(ai.hi);
    float3 lo = float3(ai.lo);
    uint a0 = offsets[4 * i], a1 = offsets[4 * i + 1];
    uint b0 = offsets[4 * i + 2], b1 = offsets[4 * i + 3];
    float3 gh = float3(0.0f), gl = float3(0.0f);
    float2 e0h = float2(0.0f), e0l = float2(0.0f);
    float2 e1h = float2(0.0f), e1l = float2(0.0f);
    // Segment A: solute partners (atom, LJ code).
    uint row = ai.typ * u.nt;
    for (uint k = a0; k < a1; k++) {
        uint n = neigh[k];
        uint c = n >> 30;
        Atom aj = atoms[n & 0x3fffffffu];
        float2 cc = lj[(row + aj.typ) * 3 + c];
        pair_term(hi, lo, ai.q, aj, cc, c == 2 ? u.el14 : 1.0f, gh, gl, e0h, e0l);
    }
    if (i < u.nat_solute) {
        // Segment B of a solute atom: water atoms (atom, LJ code).
        for (uint k = b0; k < b1; k++) {
            uint n = neigh[k];
            uint c = n >> 30;
            Atom aj = atoms[n & 0x3fffffffu];
            float2 cc = lj[(row + aj.typ) * 3 + c];
            pair_term(hi, lo, ai.q, aj, cc, c == 2 ? u.el14 : 1.0f, gh, gl, e1h, e1l);
        }
    } else {
        // Segment B of a water atom: partner waters (first atom); the
        // water-water parameters are the second half of `atoms`.
        Atom bi = atoms[u.natom + i];
        uint base = u.ww_base + bi.typ * u.ww_nt;
        for (uint k = b0; k < b1; k++) {
            uint o = u.natom + neigh[k];
            for (uint b = 0; b < 3; b++) {
                Atom aj = atoms[o + b];
                pair_term(hi, lo, bi.q, aj, lj[base + aj.typ], 1.0f, gh, gl, e1h, e1l);
            }
        }
    }
    device float *r = out + 16 * i;
    r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
    r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    r[6] = e0h.x; r[7] = e0h.y; r[8] = e0l.x; r[9] = e0l.y;
    r[10] = e1h.x; r[11] = e1h.y; r[12] = e1l.x; r[13] = e1l.y;
    r[14] = 0.0f; r[15] = 0.0f;
}
"#;

/// Element types of [`Shared`] buffers: plain `f32`/`u32` data without
/// padding, valid for every bit pattern (implemented below only for such
/// types; the trait is private to this module).
trait Plain: Copy {}
impl Plain for u32 {}
impl Plain for [u32; 4] {}
impl Plain for [f32; 2] {}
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
#[derive(Debug, Clone, Copy)]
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
        // buffer is pending (`submit` and `set_lists` assert it), so the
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
    pub rebuilds: usize,
    /// Neighbour-table conversion and upload.
    pub lists: f64,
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
}

/// GPU pair kernels for one system. See the module documentation.
pub struct MetalPairs {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    atoms: Shared<AtomRecord>,
    offsets: Shared<[u32; 4]>,
    neigh: Shared<u32>,
    lj: Shared<[f32; 2]>,
    out: Shared<[f32; 16]>,
    uniforms: Shared<Uniforms>,
    pending: Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, Instant)>,
    natom: usize,
    nat_solute: usize,
    origin: [f64; 3],
    /// Per atom: charge and type for the main table, and for the
    /// water–water table.
    params: Vec<[(f32, u32); 2]>,
    /// f64 values of the LJ table (for [`Self::reference`]).
    lj64: Vec<[f64; 2]>,
    uni: Uniforms,
    el14: f64,
    width: usize,
    pub stats: Stats,
}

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
        // IEEE semantics: the compensated sums and the exact antisymmetry
        // of the two evaluations of a pair depend on them.
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(SHADER), Some(&options))
            .map_err(|e| {
                format!(
                    "Metal: shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let function = library
            .newFunctionWithName(&NSString::from_str("pair_forces"))
            .ok_or("Metal: kernel function not found")?;
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| {
                format!(
                    "Metal: pipeline creation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let width = pipeline.threadExecutionWidth().max(1);

        let natom = sp.iac.len();
        let ns = sv.nat_solute;
        assert!(natom < 1 << 30, "Metal: too many atoms for the list format");
        let nt = sp.avdw.len();
        // Main table: per (type, type, LJ code) the coefficients of
        // `V_a = c12·r⁻¹²`, `V_b = c6·r⁻⁶` as the CPU kernels form them.
        let entry = |ti: usize, tj: usize, code: u8| {
            let e = sp.lj_entry(ti as u32, tj as u32, code);
            if sp.geometric {
                [e[0] * e[1], e[2] * e[3]]
            } else {
                [e[0], e[1]]
            }
        };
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
        let mut lj = Shared::<[f32; 2]>::new(&device, lj64.len())?;
        for (o, e) in lj.as_mut_slice().iter_mut().zip(&lj64) {
            *o = [e[0] as f32, e[1] as f32];
        }
        let mut uniforms = Shared::<Uniforms>::new(&device, 1)?;
        uniforms.as_mut_slice()[0] = uni;
        Ok(MetalPairs {
            atoms: Shared::new(&device, 2 * natom)?,
            offsets: Shared::new(&device, natom)?,
            neigh: Shared::new(&device, 1 << 16)?,
            out: Shared::new(&device, natom)?,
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
            lj64,
            uni,
            el14: sp.el14_scale,
            width,
            stats: Stats::default(),
        })
    }

    /// Name of the GPU.
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Converts Q's current lists (`nbpp`, `nbpw`, `nbww`) into the
    /// neighbour table: per atom a segment of solute partners and a
    /// segment of water partners (for a water: partner molecules, shared
    /// by its three atoms), in list order.
    pub fn set_lists(&mut self, pairs: &[Pair], pw: &[Pair], ww: &[Option<usize>]) {
        assert!(
            self.pending.is_none(),
            "Metal: lists changed during a force call"
        );
        let t = Instant::now();
        let (n, ns) = (self.natom, self.nat_solute);
        // Entries per segment (water segment B: counted at the first atom).
        let mut count = vec![[0u32; 2]; n];
        for p in pairs {
            count[p.i()][0] += 1;
            count[p.j()][0] += 1;
        }
        for p in pw {
            count[p.i()][1] += 1;
            count[p.j()][0] += 1;
        }
        let mut iw = 0;
        let mut water_pairs = 0;
        for e in ww {
            match e {
                Some(o) => {
                    count[ns + 3 * iw][1] += 1;
                    count[*o][1] += 1;
                    water_pairs += 1;
                }
                None => iw += 1,
            }
        }
        let total = 2 * (pairs.len() + pw.len() + water_pairs);
        assert!(
            total < u32::MAX as usize,
            "Metal: neighbour table too large"
        );
        if self.neigh.len < total {
            self.neigh =
                Shared::new(&self.device, total + total / 8).unwrap_or_else(|e| panic!("{e}"));
        }
        // Segment starts; `cursor` is the next free slot of each segment.
        let mut cursor = vec![[0u32; 2]; n];
        let offsets = self.offsets.as_mut_slice();
        let mut next = 0u32;
        for i in 0..n {
            let a0 = next;
            next += count[i][0];
            // A solute atom, or the first atom of a water, starts a segment;
            // a water's other atoms share it.
            let (b0, b1) = if i < ns || (i - ns) % 3 == 0 {
                let b0 = next;
                next += count[i][1];
                (b0, next)
            } else {
                let first = i - (i - ns) % 3;
                (offsets[first][2], offsets[first][3])
            };
            offsets[i] = [a0, a0 + count[i][0], b0, b1];
            cursor[i] = [a0, b0];
        }
        debug_assert_eq!(next as usize, total);
        let neigh = self.neigh.as_mut_slice();
        let mut put = |atom: usize, seg: usize, value: u32| {
            neigh[cursor[atom][seg] as usize] = value;
            cursor[atom][seg] += 1;
        };
        let tag = |atom: usize, code: u8| atom as u32 | (u32::from(code - 1) << 30);
        for p in pairs {
            put(p.i(), 0, tag(p.j(), p.ljcod));
            put(p.j(), 0, tag(p.i(), p.ljcod));
        }
        for p in pw {
            put(p.i(), 1, tag(p.j(), p.ljcod));
            put(p.j(), 0, tag(p.i(), p.ljcod));
        }
        let mut iw = 0;
        for e in ww {
            match e {
                Some(o) => {
                    put(ns + 3 * iw, 1, *o as u32);
                    put(*o, 1, (ns + 3 * iw) as u32);
                }
                None => iw += 1,
            }
        }
        self.stats.entries = (2 * (pairs.len() + pw.len()), 2 * water_pairs);
        self.stats.rebuilds += 1;
        self.stats.lists += t.elapsed().as_secs_f64();
    }

    /// Uploads the positions and starts the kernel; returns at once.
    /// [`Self::finish`] collects the result.
    #[allow(unsafe_code)]
    pub fn submit(&mut self, x: &[f64]) {
        assert!(self.pending.is_none(), "Metal: force call already pending");
        let t = Instant::now();
        let (n, origin) = (self.natom, self.origin);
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
            let [(q, typ), (qw, typw)] = self.params[i];
            main[i] = AtomRecord { hi, q, lo, typ };
            water[i] = AtomRecord {
                hi,
                q: qw,
                lo,
                typ: typw,
            };
        }
        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoder()
            .expect("Metal: no compute encoder");
        encoder.setComputePipelineState(&self.pipeline);
        let buffers = [
            &self.atoms.buf,
            &self.offsets.buf,
            &self.neigh.buf,
            &self.lj.buf,
            &self.out.buf,
            &self.uniforms.buf,
        ];
        for (index, buffer) in buffers.into_iter().enumerate() {
            // SAFETY: `index` is one of the kernel's six buffer bindings
            // and the offset is 0; the buffers are owned by `self` and
            // retained by the command buffer until it completes. The
            // kernel reads `atoms[..2·natom]`, `offsets[..natom]`,
            // `neigh[..]` below the offsets written by `set_lists`, the LJ
            // table at indices derived from stored types (all below its
            // length by construction in `new`), and writes `out[..natom]`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(size(n), size(self.width));
        encoder.endEncoding();
        command.commit();
        self.pending = Some((command, Instant::now()));
        self.stats.submit += t.elapsed().as_secs_f64();
    }

    /// Waits for the kernel started by [`Self::submit`], writes the GPU
    /// terms' gradient to `d` (f64 from the compensated f32 sums) and
    /// returns `E_pp`, `E_pw`, `E_ww` as `(el, vdw)` each, summed over the
    /// atoms in f64 in atom order.
    pub fn finish(&mut self, d: &mut [f64]) -> [f64; 6] {
        let (command, committed) = self.pending.take().expect("Metal: submit first");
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
        let ns = self.nat_solute;
        // Sums over the atoms: each pair's energy is under both atoms.
        let (mut pp, mut pw, mut ww) = ([0.0f64; 2], [0.0f64; 2], [0.0f64; 2]);
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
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
        self.stats.read += t.elapsed().as_secs_f64();
        [
            0.5 * pp[0],
            0.5 * pp[1],
            0.5 * pw[0],
            0.5 * pw[1],
            0.5 * ww[0],
            0.5 * ww[1],
        ]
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
                let (j, c) = ((neigh[k] & 0x3fff_ffff) as usize, (neigh[k] >> 30) as usize);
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
            "Metal ({}): {} force calls, {} list conversions\n  \
             per call (ms): upload and commit {:.3}, GPU kernel {:.3}, commit to completion {:.3}, \
             of which blocked in wait {:.3}, read-back {:.3}\n  \
             per list conversion (ms): {:.3}; directed entries: {} atom, {} water\n",
            self.device_name(),
            s.calls,
            s.rebuilds,
            per(s.submit, s.calls),
            per(s.gpu, s.calls),
            per(s.turnaround, s.calls),
            per(s.wait, s.calls),
            per(s.read, s.calls),
            per(s.lists, s.rebuilds),
            s.entries.0,
            s.entries.1,
        )
    }
}
