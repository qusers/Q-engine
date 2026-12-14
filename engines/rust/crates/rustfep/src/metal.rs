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
use crate::fep::{MAX_STATES, PI_F32, SoftcoreMethod};
use crate::lincs::{FATAL_ERROR as LINCS_FATAL_ERROR, Lincs};
use crate::lrf::Lrf;
use crate::md::{BOLTZ, ExcludedThermostat, Temperatures};
use crate::neighbours::{ATOM_MASK, NeighbourTable};
use crate::nonbonded::{Pair, SolutePairs};
use crate::prestrain::InputRestraints;
use crate::qbonded::{MorseState, QBonded};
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
const PACKED_SOL_LANES: usize = 8;
const PACKED_WAT_LANES: usize = 16;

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
const SHADER: &str = include_str!("metal_shaders/pair.metal");

/// Fast Gapsys ordinary pair compute kernel (Metal Shading Language, Increment 9).
/// Used ONLY by the Gapsys full-force / GPU-resident paths when `fast_kernels` is
/// enabled; `submit_step` (Beutler and linear) stays on `SHADER` (`pipeline` /
/// `pipeline_grad`). Enables FMA contraction, hardware `rsqrt(r2)`, plain `float3`
/// per-lane sums (compensated across `LANES` via `simd_shuffle`), SIMD-aligned
/// solute / water-O / water-H dispatch groups, and the SPC zero-H-LJ fast path.
const PAIR_FAST_SHADER: &str = include_str!("metal_shaders/pair_fast.metal");

/// Zero-atomic packed group-contiguous ordinary pair compute + compact GPU
/// list builder kernels (Metal Shading Language, Stage 2). Evaluates `pp+pw`
/// (`8` lanes/atom) and `wp+ww` (`16` lanes/water) directly into `out`/`out_grad`
/// from compact group-ordered `p_a4`/`p_lj`/`p_pwo` buffers and `u16` partner lists.
const PAIR_TILE_SHADER: &str = include_str!("metal_shaders/pair_tile.metal");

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
const Q_SHADER: &str = include_str!("metal_shaders/q_gapsys.metal");

/// Solute bonded compute kernels (Metal Shading Language, Increments 4 & 5).
/// Runs in the same two-phase concurrent compute encoder as the pair pass on
/// unobserved steps (`System::needs_energies` false): `bonded_terms` evaluates
/// solute bonds, angles (plus Urey–Bradley for CHARMM), torsions and impropers
/// in f32 into per-term output slots; `bonded_reduce` sums each atom's fixed
/// CSR slice with compensated f32 two-sum. No float atomics; order is
/// independent of scheduling.
const BONDED_SHADER: &str = include_str!("metal_shaders/bonded.metal");

/// Full-force GPU kernels (Metal Shading Language, Increment 6):
/// - Phase 1: `aux_terms` (Gapsys Q-Q + input restraints `seq0`/`pos`/`dist`/`angle`/`wall`),
///   `watpol_shells` (fused per-water dipole orientation + deterministic rank-counting
///   polarisation shells + step-100 update, overlapped with `pair_forces`).
/// - Phase 3: `combine_forces` (fuses pair lanes, bonded CSR, Q-pair `q_out`, aux CSR,
///   inline LRF Taylor, `fix_shell`, double-single `radial`, and `wpol_out` into one
///   compensated `f_tot` buffer + GPU `nonfinite_flag` + optional observed non-Q energies).
const FULL_SHADER: &str = include_str!("metal_shaders/full.metal");

/// GPU-resident integrator, constraints (`LINCS`, `SETTLE`), Berendsen
/// thermostat, and observed-energy reduction kernels (Metal Shading Language,
/// Increment 7). All integration and constraint arithmetic executes in
/// double-single (`Ds`, ~48-bit) IEEE-754 precision (`MTLMathMode::Safe`,
/// `MTLMathFloatingPointFunctions::Precise`, `#pragma clang fp contract(off)`).
const RESIDENT_SHADER: &str = include_str!("metal_shaders/resident.metal");

/// GPU sphere pair-list, per-atom neighbour-table, and 20-component symmetric
/// LRF multipole-field rebuild kernels (Metal Shading Language, Increment 8).
/// All kernels are strictly deterministic, symmetric across `(i, j)`, and
/// encoded directly inside multi-epoch GPU-resident command buffers before
/// any `istep % nb_cycle == 0` step.
const REBUILD_SHADER: &str = include_str!("metal_shaders/rebuild.metal");

/// Fast FMA + `rsqrt` + SIMD-compacted 20-component LRF field builder (Increment 9).
/// Compiled separately from `REBUILD_SHADER` without `#pragma clang fp contract(off)`
/// so FMA contraction applies across the 20-component multipole expansion while `sum1`
/// preserves compensated `phi0` accuracy (`phi0_rel <= 1e-6`, `LRF force rel <= 1e-5`).
const LRF_FAST_SHADER: &str = include_str!("metal_shaders/lrf_fast.metal");

/// Beutler soft-core Q-atom pair and Q-Q compute kernels (Increment 10 / C1).
const Q_BEUTLER_SHADER: &str = include_str!("metal_shaders/q_beutler.metal");

/// Linear (plain + per-pair softcore table) Q-atom pair and Q-Q compute kernels (Increment 10 / C1).
const Q_LINEAR_SHADER: &str = include_str!("metal_shaders/q_linear.metal");

/// Double-single (`Ds`) SHAKE constraint kernels for Q main and Q dev strict rules (Increment 10 / C1).
const SHAKE_SHADER: &str = include_str!("metal_shaders/shake.metal");

/// Q-atom bonded terms, LJ code-2 exponential Q-Q pairs, multi-state Q-atom
/// reduction, `seq` mode 1/2 centre restraints, and solvent/flexible-water
/// bonded terms (Increment 11 / C2).
const C2_SHADER: &str = include_str!("metal_shaders/c2_terms.metal");
/// Brief C3 (Increment 12): NEQ per-step lambda switching kernels (Q-Q,
/// Q-bonded, and state-weighted input restraints).
const C3_NEQ_SHADER: &str = include_str!("metal_shaders/c3_neq.metal");
/// Single-pass wide fixed-point NEQ Q-pair kernels (Gapsys and linear).
const Q_NEQ_1PASS_SHADER: &str = include_str!("metal_shaders/q_neq_1pass.metal");

/// Element types of [`Shared`] buffers: plain `f32`/`u32` data without
/// padding, valid for every bit pattern (implemented below only for such
/// types; the trait is private to this module).
trait Plain: Copy {}
impl Plain for u8 {}
impl Plain for u16 {}
impl Plain for u32 {}
impl Plain for i32 {}
impl Plain for f32 {}
impl Plain for [u32; 2] {}
impl Plain for [u32; 4] {}
impl Plain for [u32; 6] {}
impl Plain for [i32; 3] {}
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
impl Plain for GpuTorsionGroup {}
impl Plain for GpuTorsionTerm {}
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
impl Plain for TileUniforms {}
impl Plain for QpQStateBeutler {}
impl Plain for QpLjBeutler {}
impl Plain for QwQStateBeutler {}
impl Plain for AuxQqBeutler {}
impl Plain for QpQStateLinear {}
impl Plain for QpLjLinear {}
impl Plain for QwQStateLinear {}
impl Plain for AuxQqLinear {}
impl Plain for AuxQqC1Uniforms {}
impl Plain for GpuShakeComp {}
impl Plain for GpuShakeMol {}
impl Plain for GpuShakeAtom {}
impl Plain for GpuShakeConstr {}
impl Plain for ShakeUniforms {}
impl Plain for AuxQqExp {}
impl Plain for AuxQqExpUniforms {}
impl Plain for AuxSeqGroup {}
impl Plain for AuxSeqMember {}
impl Plain for WaterBondedUniforms {}
impl Plain for GpuQBond {}
impl Plain for GpuQBondState {}
impl Plain for GpuQAngle {}
impl Plain for GpuQUrey {}
impl Plain for GpuQTorsion {}
impl Plain for GpuQImproper {}
impl Plain for QBondedUniforms {}
impl Plain for NeqStepSlot {}
impl Plain for QpQStateGapsysNeq {}
impl Plain for QpLjGapsysNeq {}
impl Plain for QwQStateGapsysNeq {}
impl Plain for AuxQqGapsysNeq {}
impl Plain for QpQStateLinearNeq {}
impl Plain for QwQStateLinearNeq {}
impl Plain for AuxPosNeq {}
impl Plain for AuxDistNeq {}
impl Plain for AuxAngleNeq {}
impl Plain for AuxRestNeqUniforms {}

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
    qf: f32,
    sigma_qi: f32,
    pad0: u32,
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
/// (64 bytes, `lam` pre-multiplied; H LJ coefficients live in `qw_h_lj`/`qw_h_soft`
/// and are read only when `h_has_lj != 0`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QwQState {
    atom: u32,
    h_has_lj: u32,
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
    pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GpuBond {
    i: u32,
    j: u32,
    fk_hi: f32,
    fk_lo: f32,
    bnd0_hi: f32,
    bnd0_lo: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GpuAngle {
    i: u32,
    j: u32,
    k: u32,
    fk_hi: f32,
    fk_lo: f32,
    ang0_hi: f32,
    ang0_lo: f32,
    _pad: u32,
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
struct GpuTorsionGroup {
    i: u32,
    j: u32,
    k: u32,
    l: u32,
    term_start: u32,
    term_end: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GpuTorsionTerm {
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
    ntors_groups: u32,
    acc_tors_tid0: u32,
    acc_imp_tid0: u32,
    acc_total_tids: u32,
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
    pack_solute: u32,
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
    origin_bits_lo: [u32; 3],
    origin_bits_hi: [u32; 3],
    pad_origin: [u32; 2],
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

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct TileUniforms {
    natom: u32,
    nat_solute: u32,
    nwat: u32,
    ncgp_solute: u32,
    n_act: u32,
    nt: u32,
    pp_words: u32,
    pw_words: u32,
    is_geometric: u32,
    has_lj2: u32,
    el14: f32,
    q_ow: f32,
    q_h1w: f32,
    q_h2w: f32,
    cc_oo_x: f32,
    cc_oo_y: f32,
    qq_oo: f32,
    qq_oh1: f32,
    qq_oh2: f32,
    qq_h1h1: f32,
    qq_h1h2: f32,
    qq_h2h2: f32,
    max_pw_waters: u32,
    max_ww_partners: u32,
    neigh_capacity: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

// Metal constant-buffer offset alignment (256 bytes on macOS) and struct size checks.
const _: () = assert!(size_of::<TileUniforms>() == 112);
const _: () = assert!(size_of::<CombineUniforms>() == 96);
const _: () = assert!(size_of::<WpolUniforms>() == 128);
const _: () = assert!(size_of::<WpolUniformSlot>() == 256);
const _: () = assert!(size_of::<StepIntUniform>() == 256);
const _: () = assert!(size_of::<AtomMeta>() == 16);
const _: () = assert!(size_of::<GpuThermoState>() == 48);
const _: () = assert!(size_of::<IntegratorUniforms>() == 176);
const _: () = assert!(size_of::<GpuStepTemp>() == 80);
const _: () = assert!(size_of::<GpuObsEnergies>() == 128);
const _: () = assert!(size_of::<SettleUniforms>() == 64);
const _: () = assert!(size_of::<GpuSolGroup>() == 32);
const _: () = assert!(size_of::<GpuGroupBound>() == 64);
const _: () = assert!(size_of::<ListUniforms>() == 64);

/// Beutler active `(Q atom, state)` record (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QpQStateBeutler {
    atom: u32,
    lj_row: u32,
    q: f32,
    lam: f32,
    rq2: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Beutler per-(Q-state, compacted solute type) LJ entry (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QpLjBeutler {
    c12: f32,
    c6: f32,
    rlj6: f32,
    pad: f32,
}

/// Beutler active `(Q atom, state)` water record (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QwQStateBeutler {
    atom: u32,
    h_has_lj: u32,
    lam: f32,
    pad0: u32,
    o_c12: f32,
    o_c6: f32,
    o_rlj6: f32,
    o_qq: f32,
    o_rq2: f32,
    h_qq: f32,
    h_rq2: f32,
    pad1: u32,
}

/// Beutler Q-Q / Q-solute fallback term (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxQqBeutler {
    i: u32,
    j: u32,
    slot_i: u32,
    slot_j: u32,
    c12: f32,
    c6: f32,
    rlj6: f32,
    qq: f32,
    rq2: f32,
    lam: f32,
    overlap_active: u32,
    pad: u32,
}

/// Linear active `(Q atom, state)` record (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QpQStateLinear {
    atom: u32,
    lj_row: u32,
    q: f32,
    lam: f32,
}

/// Linear per-(Q-state, compacted solute type) LJ + softcore entry (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QpLjLinear {
    c12: f32,
    c6: f32,
    sc: f32,
    pad: f32,
}

/// Linear active `(Q atom, state)` water record (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QwQStateLinear {
    atom: u32,
    h_has_lj: u32,
    lam: f32,
    pad0: u32,
    o_c12: f32,
    o_c6: f32,
    o_sc: f32,
    o_qq: f32,
    h_qq: f32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

/// Linear Q-Q / Q-solute fallback term (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxQqLinear {
    i: u32,
    j: u32,
    slot_i: u32,
    slot_j: u32,
    c12: f32,
    c6: f32,
    sc: f32,
    qq: f32,
    lam: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Uniforms for `aux_qq_beutler` / `aux_qq_linear` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxQqC1Uniforms {
    n_qq: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Connected-component descriptor for GPU SHAKE (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuShakeComp {
    atom_offset: u32,
    n_atoms: u32,
    constr_offset: u32,
    n_constr: u32,
}

/// Molecule slice inside a general SHAKE cluster (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuShakeMol {
    constr_offset: u32,
    n_constr: u32,
    pad0: u32,
    pad1: u32,
}

/// Local atom entry for `shake_small_components` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuShakeAtom {
    global_atom: u32,
    winv: f32,
    pad0: u32,
    pad1: u32,
}

/// Precomputed SHAKE constraint entry in `Ds` precision (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuShakeConstr {
    local_i: u32,
    local_j: u32,
    global_i: u32,
    global_j: u32,
    winv_i: f32,
    winv_j: f32,
    dist2_hi: f32,
    dist2_lo: f32,
    tol_dist2_hi: f32,
    tol_dist2_lo: f32,
    two_inv_msum_hi: f32,
    two_inv_msum_lo: f32,
    min_proj_hi: f32,
    min_proj_lo: f32,
    pad0: u32,
    pad1: u32,
}

/// Uniforms for GPU SHAKE kernels (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct ShakeUniforms {
    n_small: u32,
    n_general: u32,
    strict: u32,
    max_iter: u32,
    record_iters: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Linear Q-Q LJ code-2 (exponential repulsion) entry for `aux_qq_exp` (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxQqExp {
    i: u32,
    j: u32,
    slot_i: u32,
    slot_j: u32,
    a: f32,
    b: f32,
    b_lib: f32,
    sc: f32,
    qq: f32,
    lam: f32,
    has_lib_disp: u32,
    pad: u32,
}

/// Uniforms for `aux_qq_exp` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxQqExpUniforms {
    n_qq: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Group descriptor for `aux_seq_center` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxSeqGroup {
    start: u32,
    count: u32,
    pad0: u32,
    pad1: u32,
}

/// Member record for `aux_seq_center` (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxSeqMember {
    atom: u32,
    slot: u32,
    w_pos: f32,
    w_force: f32,
    x0_hi: [f32; 3],
    pad0: f32,
    x0_lo: [f32; 3],
    pad1: f32,
}

/// Uniforms for `water_bonded_terms` (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct WaterBondedUniforms {
    nbonds: u32,
    nangles: u32,
    ntors: u32,
    nimps: u32,
    angle_tid0: u32,
    tors_tid0: u32,
    imp_tid0: u32,
    total_tids: u32,
    bond_slot0: u32,
    angle_slot0: u32,
    tors_slot0: u32,
    imp_slot0: u32,
    ff_type: u32,
    qgpu_singularity: u32,
    two_pi: f32,
    pad0: u32,
}

/// Q-atom bond descriptor for `q_bonded_bonds` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuQBond {
    i: u32,
    j: u32,
    pad0: u32,
    pad1: u32,
}

/// Per-(bond, state) record for `q_bonded_bonds` (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuQBondState {
    active: u32,
    slot_i: u32,
    slot_j: u32,
    pad: u32,
    dmz_hi: f32,
    dmz_lo: f32,
    amz_hi: f32,
    amz_lo: f32,
    r0_hi: f32,
    r0_lo: f32,
    fk_hi: f32,
    fk_lo: f32,
}

/// Active (angle, state) record for `q_bonded_rest` (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuQAngle {
    i: u32,
    j: u32,
    k: u32,
    state: u32,
    slot_i: u32,
    slot_j0: u32,
    slot_j1: u32,
    slot_k: u32,
    couple_bond: i32,
    bi: u32,
    bj: u32,
    pad: u32,
    fk_hi: f32,
    fk_lo: f32,
    ang0_hi: f32,
    ang0_lo: f32,
    lam_hi: f32,
    lam_lo: f32,
    pad2: f32,
    pad3: f32,
}

/// CHARMM Urey-Bradley record for `q_bonded_rest` (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuQUrey {
    i: u32,
    k: u32,
    state: u32,
    couple_bond: i32,
    bi: u32,
    bj: u32,
    pad0: u32,
    pad1: u32,
    ureyfk_hi: f32,
    ureyfk_lo: f32,
    ureyr0_hi: f32,
    ureyr0_lo: f32,
}

/// Active (torsion, state) record for `q_bonded_rest` (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuQTorsion {
    i: u32,
    j: u32,
    k: u32,
    l: u32,
    state: u32,
    slot0: u32,
    couple_bond: i32,
    bi: u32,
    bj: u32,
    rmult_abs_int: u32,
    rmult_sign: i32,
    pad: u32,
    fk: f32,
    rmult: f32,
    deltor: f32,
    lam: f32,
    phase_sin: f32,
    phase_cos: f32,
    pad1: f32,
    pad2: f32,
}

/// Active (improper, state) record for `q_bonded_rest` (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct GpuQImproper {
    i: u32,
    j: u32,
    k: u32,
    l: u32,
    state: u32,
    slot0: u32,
    couple_bond: i32,
    couple_flag: u32,
    bi: u32,
    bj: u32,
    fk: f32,
    phase_sin: f32,
    lam: f32,
    phase_cos: f32,
    pad1: f32,
    pad2: f32,
}

/// Uniforms for `q_bonded_bonds` and `q_bonded_rest` (176 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QBondedUniforms {
    nstates: u32,
    n_qbonds: u32,
    n_qangles: u32,
    n_qurey: u32,
    n_qtors: u32,
    n_qimps: u32,
    urey_tid0: u32,
    tors_tid0: u32,
    imp_tid0: u32,
    rest_total_tids: u32,
    qgpu_singularity: u32,
    two_pi: f32,
    lambdas: [f32; 16],
    lambdas_lo: [f32; 16],
}

const _: () = assert!(size_of::<GpuQBondState>() == 48);
const _: () = assert!(size_of::<GpuQAngle>() == 80);
const _: () = assert!(size_of::<GpuQUrey>() == 48);
const _: () = assert!(size_of::<QBondedUniforms>() == 176);

const _: () = assert!(size_of::<QpQStateBeutler>() == 32);
const _: () = assert!(size_of::<QpLjBeutler>() == 16);
const _: () = assert!(size_of::<QwQStateBeutler>() == 48);
const _: () = assert!(size_of::<AuxQqBeutler>() == 48);
const _: () = assert!(size_of::<QpQStateLinear>() == 16);
const _: () = assert!(size_of::<QpLjLinear>() == 16);
const _: () = assert!(size_of::<QwQStateLinear>() == 48);
const _: () = assert!(size_of::<AuxQqLinear>() == 48);
const _: () = assert!(size_of::<AuxQqC1Uniforms>() == 16);
const _: () = assert!(size_of::<GpuShakeComp>() == 16);
const _: () = assert!(size_of::<GpuShakeMol>() == 16);
const _: () = assert!(size_of::<GpuShakeAtom>() == 16);
const _: () = assert!(size_of::<GpuShakeConstr>() == 64);
const _: () = assert!(size_of::<ShakeUniforms>() == 32);

/// Per-step NEQ switching parameters passed to `c3_neq.metal` (256-byte aligned slot).
#[derive(Debug, Clone, Copy, Default)]
pub struct NeqStepParams {
    pub lam: [f32; 2],
    pub lam_lo: [f32; 2],
    pub lj_scale: [f32; 2],
    pub q_factor: [f32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct NeqStepSlot {
    lam: [f32; 2],
    lj_scale: [f32; 2],
    q_factor: [f32; 2],
    lam_lo: [f32; 2],
    pad: [u32; 56],
}

impl Default for NeqStepSlot {
    fn default() -> Self {
        Self {
            lam: [0.0; 2],
            lj_scale: [0.0; 2],
            q_factor: [0.0; 2],
            lam_lo: [0.0; 2],
            pad: [0; 56],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QpQStateGapsysNeq {
    atom: u32,
    lj_row: u32,
    state: u32,
    enabled: u32,
    q: f32,
    sigma_qi: f32,
    max_rlj_unit: f32,
    max_rq_unit: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QpLjGapsysNeq {
    c12: f32,
    c6: f32,
    rlj_unit: f32,
    pad: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QwQStateGapsysNeq {
    atom: u32,
    h_has_lj: u32,
    state: u32,
    enabled: u32,
    o_c12: f32,
    o_c6: f32,
    o_rlj_unit: f32,
    o_qq: f32,
    o_rq_unit: f32,
    h_qq: f32,
    h_rq_unit: f32,
    pad: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxQqGapsysNeq {
    i: u32,
    j: u32,
    slot_i: u32,
    slot_j: u32,
    state: u32,
    enabled: u32,
    pad0: u32,
    pad1: u32,
    c12: f32,
    c6: f32,
    rlj_unit: f32,
    qq: f32,
    rq_unit: f32,
    pad2: f32,
    pad3: f32,
    pad4: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QpQStateLinearNeq {
    atom: u32,
    lj_row: u32,
    q: f32,
    state: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct QwQStateLinearNeq {
    atom: u32,
    h_has_lj: u32,
    state: u32,
    pad0: u32,
    o_c12: f32,
    o_c6: f32,
    o_sc: f32,
    o_qq: f32,
    h_qq: f32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxPosNeq {
    atom: u32,
    slot: u32,
    x0_hi: [f32; 3],
    fk_x: f32,
    x0_lo: [f32; 3],
    fk_y: f32,
    fk_z: f32,
    state: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxDistNeq {
    i: u32,
    j: u32,
    slot_i: u32,
    slot_j: u32,
    d1: f32,
    d2: f32,
    fk: f32,
    state: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxAngleNeq {
    i: u32,
    j: u32,
    k: u32,
    slot_i: u32,
    slot_j0: u32,
    slot_j1: u32,
    slot_k: u32,
    ang_rad: f32,
    fk: f32,
    state: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct AuxRestNeqUniforms {
    n_pos: u32,
    n_dist: u32,
    n_angle: u32,
    dist_tid0: u32,
    angle_tid0: u32,
    total_tids: u32,
    pad0: u32,
    pad1: u32,
}

const _: () = assert!(size_of::<NeqStepSlot>() == 256);
const _: () = assert!(size_of::<QpQStateGapsysNeq>() == 32);
const _: () = assert!(size_of::<QpLjGapsysNeq>() == 16);
const _: () = assert!(size_of::<QwQStateGapsysNeq>() == 48);
const _: () = assert!(size_of::<AuxQqGapsysNeq>() == 64);
const _: () = assert!(size_of::<QpQStateLinearNeq>() == 16);
const _: () = assert!(size_of::<QwQStateLinearNeq>() == 48);
const _: () = assert!(size_of::<AuxPosNeq>() == 48);
const _: () = assert!(size_of::<AuxDistNeq>() == 32);
const _: () = assert!(size_of::<AuxAngleNeq>() == 40);
const _: () = assert!(size_of::<AuxRestNeqUniforms>() == 32);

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

/// Which Q-atom nonbonded kernel family is active on the GPU-resident batch path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QKind {
    None,
    Gapsys,
    Beutler,
    Linear,
}

/// Cache key for Beutler and linear GPU Q-pair parameter tables (`sync_q_batch`).
#[derive(Debug, Clone, PartialEq)]
struct QKeyC1 {
    kind: QKind,
    tables_id: u64,
    nat_solute: usize,
    natom: usize,
    geometric: bool,
    three_atom: bool,
    qvdw_flag: bool,
    crg_ow: u32,
    crg_hw: u32,
    lambdas: Vec<u64>,
    table_lambdas: Vec<u64>,
    list_gen: u64,
}

/// GPU-side Q-atom pair pipelines, buffers and host mirrors.
struct QState {
    qp_pipe: Pipeline,
    qp_q_pipe: Pipeline,
    qw_pipe: Pipeline,
    qw_q_pipe: Pipeline,
    q_reduce_pipe: Pipeline,
    qp_1pass_pipe: Pipeline,
    qw_1pass_pipe: Pipeline,
    qp_beutler_1pass_pipe: Pipeline,
    qw_beutler_1pass_pipe: Pipeline,
    qp_linear_1pass_pipe: Pipeline,
    qw_linear_1pass_pipe: Pipeline,
    qp_gapsys_neq_1pass_pipe: Pipeline,
    qw_gapsys_neq_1pass_pipe: Pipeline,
    qp_linear_neq_1pass_pipe: Pipeline,
    qw_linear_neq_1pass_pipe: Pipeline,
    q_out: Shared<[f32; 8]>,
    qp_qstates: Shared<QpQState>,
    qp_lj: Shared<QpLj>,
    qp_lj2: Shared<[f32; 2]>,
    qp_rsoft2: Shared<f32>,
    qp_soft: Shared<QpSoft>,
    qp_partners: Shared<QpPartner>,
    qp_part: Shared<[f32; 8]>,
    qw_qstates: Shared<QwQState>,
    qw_h_lj: Shared<QpLj>,
    qw_h_soft: Shared<QpSoft>,
    qp_qstates_beutler: Shared<QpQStateBeutler>,
    qp_lj_beutler: Shared<QpLjBeutler>,
    qw_qstates_beutler: Shared<QwQStateBeutler>,
    qw_h_lj_beutler: Shared<QpLjBeutler>,
    qp_qstates_linear: Shared<QpQStateLinear>,
    qp_lj_linear: Shared<QpLjLinear>,
    qw_qstates_linear: Shared<QwQStateLinear>,
    qw_h_lj_linear: Shared<QpLjLinear>,
    qp_qstates_gapsys_neq: Shared<QpQStateGapsysNeq>,
    qp_lj_gapsys_neq: Shared<QpLjGapsysNeq>,
    qp_lj2_gapsys_neq: Shared<[f32; 2]>,
    qw_qstates_gapsys_neq: Shared<QwQStateGapsysNeq>,
    qw_h_lj_gapsys_neq: Shared<QpLjGapsysNeq>,
    qp_qstates_linear_neq: Shared<QpQStateLinearNeq>,
    qw_qstates_linear_neq: Shared<QwQStateLinearNeq>,
    qw_atoms: Shared<u32>,
    qw_part: Shared<[f32; 8]>,
    /// Compacted Q-atom indices (`n_q_reduce`) and their `[qp0, qp1, qw0, qw1]`
    /// partial slots (`u32::MAX` if absent), read by legacy `q_reduce_gapsys`.
    q_reduce_atoms: Shared<u32>,
    q_reduce_slots: Shared<[u32; 4]>,
    /// Per-atom Q-atom dense index: `u16::MAX` for non-Q atoms; `iq as u16`
    /// (`0..nqat`) indexing `q_f_acc` for every Q-atom.
    q_atom_reduce_idx: Shared<u16>,
    /// Compact per-Q-atom 64-bit split fixed-point (`2^35`) accumulator (`nqat` entries)
    /// written by 1-pass Q kernels and consumed/cleared by `combine_*`.
    q_f_acc: Shared<[u32; 6]>,
    uniforms: Shared<QUniforms>,
    uni: QUniforms,
    /// Host mirror of GPU-covered solute partners and waters.
    host_qp_partners: Vec<u32>,
    host_qw_waters: Vec<u32>,
    host_cpu_qp: Vec<QPPair>,
    cpu_qp_fallback_len: usize,
    list_gen: u64,
    key: Option<QKey>,
    key_c1: Option<QKeyC1>,
    key_neq: Option<QKeyC1>,
    active: bool,
    batch_kind: QKind,
    neq_active: bool,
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
    tors_groups: Shared<GpuTorsionGroup>,
    tors_terms: Shared<GpuTorsionTerm>,
    impropers: Shared<GpuImproper>,
    slots: Shared<[f32; 3]>,
    atom_offsets: Shared<u32>,
    atom_slots: Shared<u32>,
    out: Shared<[f32; 8]>,
    tg_energies: Shared<[f32; 8]>,
    acc_num_tg: usize,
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

        let split_ds = |v: f64| -> Option<(f32, f32)> {
            let hi = v as f32;
            let lo = (v - f64::from(hi)) as f32;
            (hi.is_finite() && lo.is_finite()).then_some((hi, lo))
        };

        let mut bonds = Vec::with_capacity(b.nbonds_solute);
        for t in &b.bonds[..b.nbonds_solute] {
            if !touch(t.i) || !touch(t.j) || t.cod < 1 {
                return Ok(None);
            }
            let Some(&(fk64, bnd064)) = b.bond_params.get(t.cod as usize - 1) else {
                return Ok(None);
            };
            let (Some((fk_hi, fk_lo)), Some((bnd0_hi, bnd0_lo))) =
                (split_ds(fk64), split_ds(bnd064))
            else {
                return Ok(None);
            };
            bonds.push(GpuBond {
                i: t.i as u32,
                j: t.j as u32,
                fk_hi,
                fk_lo,
                bnd0_hi,
                bnd0_lo,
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
            let (Some((fk_hi, fk_lo)), Some((ang0_hi, ang0_lo))) =
                (split_ds(p.fk), split_ds(p.ang0))
            else {
                return Ok(None);
            };
            if b.ff_type == FF_CHARMM {
                if !p.ureyfk.is_finite() {
                    return Ok(None);
                }
                if p.ureyfk > 0.0 {
                    let (Some((fk2_hi, fk2_lo)), Some((ur0_hi, ur0_lo))) =
                        (split_ds(2.0 * p.ureyfk), split_ds(p.ureyr0))
                    else {
                        return Ok(None);
                    };
                    // CHARMM Urey-Bradley `du = 2 * ureyfk * (dik - ureyr0) / dik`
                    // is identical to a harmonic bond between `i` and `k` with `fk = 2*ureyfk`.
                    bonds.push(GpuBond {
                        i: t.i as u32,
                        j: t.k as u32,
                        fk_hi: fk2_hi,
                        fk_lo: fk2_lo,
                        bnd0_hi: ur0_hi,
                        bnd0_lo: ur0_lo,
                    });
                }
            }
            angles.push(GpuAngle {
                i: t.i as u32,
                j: t.j as u32,
                k: t.k as u32,
                fk_hi,
                fk_lo,
                ang0_hi,
                ang0_lo,
                _pad: 0,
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

        // Group multi-Fourier torsions sharing identical `(i, j, k, l)` in deterministic
        // first-seen order so `bonded_terms_acc` computes dihedral geometry and `f_acc32`
        // atomics once per unique quartet.
        let mut tors_group_idx: std::collections::HashMap<(u32, u32, u32, u32), usize> =
            std::collections::HashMap::with_capacity(torsions.len());
        let mut tors_group_keys: Vec<(u32, u32, u32, u32)> = Vec::new();
        let mut tors_group_buckets: Vec<Vec<GpuTorsionTerm>> = Vec::new();
        for t in &torsions {
            let key = (t.i, t.j, t.k, t.l);
            let term = GpuTorsionTerm {
                rmult: t.rmult,
                deltor: t.deltor,
                paths: t.paths,
                rmult_fk: t.rmult_fk,
                limit_k: t.limit_k,
                phase_sin: t.phase_sin,
                phase_cos: t.phase_cos,
                rmult_int: t.rmult_int,
                fk: t.fk,
            };
            if let Some(&gi) = tors_group_idx.get(&key) {
                tors_group_buckets[gi].push(term);
            } else {
                let gi = tors_group_keys.len();
                tors_group_idx.insert(key, gi);
                tors_group_keys.push(key);
                tors_group_buckets.push(vec![term]);
            }
        }
        let mut tors_groups: Vec<GpuTorsionGroup> = Vec::with_capacity(tors_group_keys.len());
        let mut tors_terms: Vec<GpuTorsionTerm> = Vec::with_capacity(torsions.len());
        for ((i, j, k, l), bucket) in tors_group_keys.into_iter().zip(tors_group_buckets) {
            let term_start = tors_terms.len() as u32;
            tors_terms.extend(bucket);
            let term_end = tors_terms.len() as u32;
            tors_groups.push(GpuTorsionGroup {
                i,
                j,
                k,
                l,
                term_start,
                term_end,
            });
        }
        let ntors_groups = tors_groups.len();
        let acc_tors_tid0 = angle_tid0 + nangles;
        let acc_imp_tid0 = acc_tors_tid0 + ntors_groups;
        let acc_total_tids = acc_imp_tid0 + nimps;
        let acc_num_tg = acc_total_tids.div_ceil(256);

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
            ntors_groups: ntors_groups as u32,
            acc_tors_tid0: acc_tors_tid0 as u32,
            acc_imp_tid0: acc_imp_tid0 as u32,
            acc_total_tids: acc_total_tids as u32,
        };

        let mut sh_bonds = Shared::new(device, bonds.len())?;
        sh_bonds.as_mut_slice().copy_from_slice(&bonds);
        let mut sh_angles = Shared::new(device, angles.len())?;
        sh_angles.as_mut_slice().copy_from_slice(&angles);
        let mut sh_torsions = Shared::new(device, torsions.len())?;
        sh_torsions.as_mut_slice().copy_from_slice(&torsions);
        let mut sh_tors_groups = Shared::new(device, tors_groups.len())?;
        sh_tors_groups.as_mut_slice().copy_from_slice(&tors_groups);
        let mut sh_tors_terms = Shared::new(device, tors_terms.len())?;
        sh_tors_terms.as_mut_slice().copy_from_slice(&tors_terms);
        let mut sh_impropers = Shared::new(device, impropers.len())?;
        sh_impropers.as_mut_slice().copy_from_slice(&impropers);
        let mut sh_offsets = Shared::new(device, atom_offsets.len())?;
        sh_offsets.as_mut_slice().copy_from_slice(&atom_offsets);
        let mut sh_atom_slots = Shared::new(device, atom_slots.len())?;
        sh_atom_slots.as_mut_slice().copy_from_slice(&atom_slots);
        let mut sh_uni = Shared::new(device, 1)?;
        sh_uni.as_mut_slice()[0] = uni;

        Ok(Some(GpuBonded {
            bonds: sh_bonds,
            angles: sh_angles,
            torsions: sh_torsions,
            tors_groups: sh_tors_groups,
            tors_terms: sh_tors_terms,
            impropers: sh_impropers,
            slots: Shared::new(device, total_slots)?,
            atom_offsets: sh_offsets,
            atom_slots: sh_atom_slots,
            out: Shared::new(device, n_bonded_atoms)?,
            tg_energies: Shared::new(device, acc_num_tg.max(1))?,
            acc_num_tg,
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
    allow_c1: bool,
    neq_mode: bool,
    q_kind: QKind,
    q_list_gen: u64,
    qvdw_flag: bool,
    lib_charges: bool,
    qsolute_atom_type: bool,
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
    water_bonded: Option<BondedKey>,
    q_bonded: Option<QBonded>,
}

struct AuxState {
    qqs: Shared<AuxQq>,
    qqs_beutler: Shared<AuxQqBeutler>,
    qqs_linear: Shared<AuxQqLinear>,
    c1_uniforms: Shared<AuxQqC1Uniforms>,
    c1_kind: QKind,
    c1_n_qq: usize,
    qqs_exp: Shared<AuxQqExp>,
    exp_uniforms: Shared<AuxQqExpUniforms>,
    n_qq_exp: usize,
    seq_groups: Shared<AuxSeqGroup>,
    seq_members: Shared<AuxSeqMember>,
    n_seq_groups: usize,
    wb_bonds: Shared<GpuBond>,
    wb_angles: Shared<GpuAngle>,
    wb_torsions: Shared<GpuTorsion>,
    wb_impropers: Shared<GpuImproper>,
    wb_uniforms: Shared<WaterBondedUniforms>,
    wb_uni: WaterBondedUniforms,
    qb_bonds: Shared<GpuQBond>,
    qb_bond_states: Shared<GpuQBondState>,
    qb_angles: Shared<GpuQAngle>,
    qb_ureys: Shared<GpuQUrey>,
    qb_torsions: Shared<GpuQTorsion>,
    qb_impropers: Shared<GpuQImproper>,
    qb_morse_persist: Shared<[f32; 8]>,
    qb_morse_by_state: Shared<[f32; 8]>,
    qb_uniforms: Shared<QBondedUniforms>,
    qb_uni: QBondedUniforms,
    poses: Shared<AuxPos>,
    dists: Shared<AuxDist>,
    angles: Shared<AuxAngle>,
    walls: Shared<AuxWall>,
    neq_mode: bool,
    qqs_gapsys_neq: Shared<AuxQqGapsysNeq>,
    qq_gapsys_neq_uniforms: Shared<AuxQqC1Uniforms>,
    n_qq_gapsys_neq: usize,
    rest_neq_poses: Shared<AuxPosNeq>,
    rest_neq_dists: Shared<AuxDistNeq>,
    rest_neq_angles: Shared<AuxAngleNeq>,
    rest_neq_uniforms: Shared<AuxRestNeqUniforms>,
    rest_neq_uni: AuxRestNeqUniforms,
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
    aux_qq_beutler_pipe: Pipeline,
    aux_qq_linear_pipe: Pipeline,
    aux_qq_exp_pipe: Pipeline,
    aux_seq_center_pipe: Pipeline,
    water_bonded_pipe: Pipeline,
    q_bonded_bonds_pipe: Pipeline,
    q_bonded_rest_pipe: Pipeline,
    aux_qq_gapsys_neq_pipe: Pipeline,
    aux_qq_linear_neq_pipe: Pipeline,
    aux_qq_exp_neq_pipe: Pipeline,
    q_bonded_bonds_neq_pipe: Pipeline,
    q_bonded_rest_neq_pipe: Pipeline,
    aux_rest_neq_pipe: Pipeline,
    wpol_shells_pipe: Pipeline,
    combine_pipe_grad: Pipeline,
    combine_leap_pipe: Pipeline,
    combine_leap_snap_pipe: Pipeline,
    combine_pipe_en: Pipeline,
    /// Unified 64-bit split fixed-point force accumulator (`[x_lo, x_hi, y_lo, y_hi, z_lo, z_hi]`
    /// per atom, scale 2^28), read and cleared per atom by `combine_forces`/`combine_and_leap_grad`.
    f_acc: Shared<[u32; 6]>,
    /// Fast 32-bit signed fixed-point accumulator (`[x, y, z]` per atom, scale 2^17) for
    /// normal-magnitude bonded forces (`|f| <= 256`); larger forces spill into `f_acc`.
    f_acc32: Shared<[i32; 3]>,
    f_tot: Shared<[f32; 8]>,
    nonfinite_flag: Shared<u32>,
    tg_energies: Shared<[f32; 20]>,
    combine_uniforms: Shared<CombineUniforms>,
    lrf: LrfState,
    fix: FixState,
    aux: AuxState,
    wpol: WpolState,
    combine_num_tg: usize,
    aux_width: usize,
    aux_qq_beutler_width: usize,
    aux_qq_linear_width: usize,
    aux_qq_exp_width: usize,
    water_bonded_width: usize,
    q_bonded_bonds_width: usize,
    q_bonded_rest_width: usize,
    aux_qq_gapsys_neq_width: usize,
    aux_qq_linear_neq_width: usize,
    aux_qq_exp_neq_width: usize,
    q_bonded_bonds_neq_width: usize,
    q_bonded_rest_neq_width: usize,
    aux_rest_neq_width: usize,
    combine_grad_width: usize,
    combine_leap_width: usize,
    combine_leap_snap_width: usize,
}

/// Which per-term isolation check to run in [`MetalPairs::check_full_isolated`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FullTerm {
    Lrf,
    Restraints,
    Watpol,
    Qq,
}

/// Which C2 term to evaluate in isolation in [`MetalPairs::check_c2_isolated`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum C2Term {
    QBonded,
    WaterBonded,
    QqExp,
    SeqCenter,
}

/// Which solute bonded term class to evaluate in isolation in
/// [`MetalPairs::check_bonded_class_isolated`] (P0 diagnostic).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BondedClass {
    Bonds,
    Angles,
    Torsions,
    Impropers,
}

/// Which 1-pass Q-pair sub-class to evaluate in isolation in
/// [`MetalPairs::check_q_batch_part`] (P0 diagnostic).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QPairPart {
    Qp,
    Qw,
    All,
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
    /// Save pre-integration snapshot coordinates `obs_x` even when `observed == false`
    /// (used by NEQ per-step exact f64 work increments without computing GPU energies).
    pub want_snap_x: bool,
    pub want_trj: bool,
    pub want_grms: bool,
    pub rebuild_lists: bool,
    /// Per-step NEQ switching parameters (`None` for equilibrium runs).
    pub neq_step: Option<NeqStepParams>,
    /// Test-only deterministic rollback injection (R3b); always `false` in production.
    pub inject_error: bool,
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
    pub obs_slot: i32,
    pub trj_x: Option<Vec<f64>>,
    pub grms: f64,
}

/// Result of [`MetalPairs::finish_gpu_batch`].
pub struct BatchOutcome {
    pub steps: Vec<BatchStepResult>,
    pub snap_buf: usize,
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
struct ShakeKey {
    strict: bool,
    molecules: Vec<Vec<(usize, usize, u64)>>,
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
    shake: Option<ShakeKey>,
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
        match (&self.shake, (p.shake.constraints() > 0).then_some(p.shake)) {
            (None, None) => {}
            (Some(k), Some(sh)) => {
                if k.strict != sh.strict || k.molecules.len() != sh.molecules.len() {
                    return false;
                }
                for (km, sm) in k.molecules.iter().zip(&sh.molecules) {
                    if km.len() != sm.len()
                        || !km.iter().zip(sm).all(|(&(ki, kj, kd), c)| {
                            ki == c.i && kj == c.j && kd == c.dist2.to_bits()
                        })
                    {
                        return false;
                    }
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
            shake: (p.shake.constraints() > 0).then(|| ShakeKey {
                strict: p.shake.strict,
                molecules: p
                    .shake
                    .molecules
                    .iter()
                    .map(|m| m.iter().map(|c| (c.i, c.j, c.dist2.to_bits())).collect())
                    .collect(),
            }),
        }
    }
}

struct PendingBatch {
    command: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    committed: Instant,
    steps: Vec<(i32, i32, bool, bool)>, // (obs_slot, trj_slot, want_grms, want_energies)
    snap_buf: usize,
    defer_obs_x: bool,
    with_bonded: bool,
    with_q: bool,
    with_wpol: bool,
    with_qbonds: bool,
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
    sol_group_f4: Shared<[f32; 4]>,
    sol_group_nonq: Shared<u32>,
    sol_nonq_group: Shared<u16>,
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

#[derive(Debug, Clone, PartialEq)]
struct TileTopoKey {
    tables_id: u64,
    natom: usize,
    nat_solute: usize,
    nwat: usize,
    ncgp_solute: usize,
    ng_total: usize,
    ntypes: usize,
    switch_atoms: bool,
    geometric: bool,
    spc_water_zero_h_lj: u32,
    el14: u64,
    excl: Vec<bool>,
    is_q: Vec<bool>,
    ljcod: Vec<Vec<u8>>,
}

/// Static group-contiguous packed solute topology and compact dynamic
/// partner buffers for Stage 2 zero-atomic pair evaluation (`pair_tile.metal`).
struct TilePairState {
    build_pw_pipe: Pipeline,
    count_ww_pipe: Pipeline,
    fill_ww_pipe: Pipeline,
    finalize_pipe: Pipeline,
    sol_grad_pipe: Pipeline,
    wat_grad_pipe: Pipeline,
    sol_en_pipe: Pipeline,
    wat_en_pipe: Pipeline,
    fill_ww_width: usize,
    sol_grad_width: usize,
    wat_grad_width: usize,
    sol_en_width: usize,
    wat_en_width: usize,
    // Packed active non-Q solute buffers (group-contiguous)
    p_a4: Shared<[f32; 4]>,
    p_lj: Shared<[f32; 2]>,
    p_pwo: Shared<[f32; 2]>,
    p_typ: Shared<u16>,
    packed_to_atom: Shared<u32>,
    atom_to_packed: Shared<u32>,
    packed_to_group: Shared<u16>,
    group_prange: Shared<[u32; 2]>,
    pp_special_bits: Shared<u32>,
    p_excl_near: Shared<[u32; 2]>,
    p_excl_long_off: Shared<u32>,
    p_excl_long_par: Shared<u32>,
    p_p14_near: Shared<[u32; 2]>,
    p_p14_long_off: Shared<u32>,
    p_p14_long_par: Shared<u32>,
    p_lj2_near: Shared<[u32; 2]>,
    p_lj2_long_off: Shared<u32>,
    p_lj2_long_par: Shared<u32>,
    // Compact dynamic partner buffers
    group_wrange: Shared<[u32; 2]>,
    pw_waters: Shared<u16>,
    ww_offsets: Shared<u32>,
    ww_partners: Shared<u16>,
    tile_counts: Shared<u32>,
    uniforms: Shared<TileUniforms>,
    uni: TileUniforms,
    // Host mirrors for `upload_positions`, `write_params`, and CPU `build_lists` parity
    host_packed_to_atom: Vec<u32>,
    host_atom_group: Vec<u16>,
    key: Option<TileTopoKey>,
    active: bool,
    lists_valid: bool,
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
    init_ekin_pipe: Pipeline,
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
    step_neq_unis: Shared<NeqStepSlot>,
    ke_tg: Shared<[f32; 8]>,
    grms_tg: Shared<[f32; 2]>,
    step_temps: Shared<GpuStepTemp>,
    snap_x_hi: [Option<Shared<[f32; 4]>>; 2],
    snap_x_lo: [Option<Shared<[f32; 4]>>; 2],
    snap_buf_idx: usize,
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
    shake_small_pipe: Pipeline,
    shake_general_pipe: Pipeline,
    inject_batch_error_pipe: Pipeline,
    shake_small_width: usize,
    shake_general_width: usize,
    shake_comps: Shared<GpuShakeComp>,
    shake_mols: Shared<GpuShakeMol>,
    shake_atoms: Shared<GpuShakeAtom>,
    shake_constrs: Shared<GpuShakeConstr>,
    shake_ready: Shared<u8>,
    shake_iters: Shared<u32>,
    shake_uniforms: Shared<ShakeUniforms>,
    shake_uni: ShakeUniforms,
    n_shake_small: usize,
    n_shake_general: usize,
    key: Option<IntegratorKey>,
    active: bool,
    state_resident: bool,
    morse_resident: bool,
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
    bonded_pipeline_acc: Pipeline,
    bonded_pipeline_acc_en: Pipeline,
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
    tile: TilePairState,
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
    bonded_acc_width: usize,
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
        let fast_fp_options = MTLCompileOptions::new();
        fast_fp_options.setMathMode(MTLMathMode::Safe);
        fast_fp_options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);

        let q_lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(Q_SHADER),
                Some(&fast_fp_options),
            )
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
        let qp_1pass_pipe = compile_pipe(&q_lib, "Q-pair", "qp_forces_gapsys_1pass")?;
        let qw_1pass_pipe = compile_pipe(&q_lib, "Q-pair", "qw_forces_gapsys_1pass")?;

        let q_beutler_lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(Q_BEUTLER_SHADER),
                Some(&options),
            )
            .map_err(|e| {
                format!(
                    "Metal: Beutler Q-pair shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let aux_qq_beutler_pipe = compile_pipe(&q_beutler_lib, "Q-beutler", "aux_qq_beutler")?;
        let q_beutler_fast_lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(Q_BEUTLER_SHADER),
                Some(&fast_fp_options),
            )
            .map_err(|e| {
                format!(
                    "Metal: Beutler 1-pass Q-pair shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let qp_beutler_1pass_pipe =
            compile_pipe(&q_beutler_fast_lib, "Q-beutler", "qp_forces_beutler_1pass")?;
        let qw_beutler_1pass_pipe =
            compile_pipe(&q_beutler_fast_lib, "Q-beutler", "qw_forces_beutler_1pass")?;

        let q_linear_lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(Q_LINEAR_SHADER),
                Some(&options),
            )
            .map_err(|e| {
                format!(
                    "Metal: linear Q-pair shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let aux_qq_linear_pipe = compile_pipe(&q_linear_lib, "Q-linear", "aux_qq_linear")?;
        let q_linear_fast_lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(Q_LINEAR_SHADER),
                Some(&fast_fp_options),
            )
            .map_err(|e| {
                format!(
                    "Metal: linear 1-pass Q-pair shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let qp_linear_1pass_pipe =
            compile_pipe(&q_linear_fast_lib, "Q-linear", "qp_forces_linear_1pass")?;
        let qw_linear_1pass_pipe =
            compile_pipe(&q_linear_fast_lib, "Q-linear", "qw_forces_linear_1pass")?;

        let shake_lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(SHAKE_SHADER), Some(&options))
            .map_err(|e| {
                format!(
                    "Metal: SHAKE shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let shake_small_pipe = compile_pipe(&shake_lib, "SHAKE", "shake_small_components")?;
        let shake_general_pipe = compile_pipe(&shake_lib, "SHAKE", "shake_general_components")?;
        let inject_batch_error_pipe = compile_pipe(&shake_lib, "SHAKE", "inject_batch_error")?;

        let c2_lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(C2_SHADER), Some(&options))
            .map_err(|e| {
                format!(
                    "Metal: C2 shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let aux_qq_exp_pipe = compile_pipe(&c2_lib, "C2", "aux_qq_exp")?;
        let aux_seq_center_pipe = compile_pipe(&c2_lib, "C2", "aux_seq_center")?;
        let water_bonded_pipe = compile_pipe(&c2_lib, "C2", "water_bonded_terms")?;
        let q_bonded_bonds_pipe = compile_pipe(&c2_lib, "C2", "q_bonded_bonds")?;
        let q_bonded_rest_pipe = compile_pipe(&c2_lib, "C2", "q_bonded_rest")?;

        let c3_neq_lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(C3_NEQ_SHADER), Some(&options))
            .map_err(|e| {
                format!(
                    "Metal: C3 NEQ shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let q_neq_1pass_lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(Q_NEQ_1PASS_SHADER),
                Some(&fast_fp_options),
            )
            .map_err(|e| {
                format!(
                    "Metal: NEQ 1-pass Q-pair shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let qp_gapsys_neq_1pass_pipe = compile_pipe(
            &q_neq_1pass_lib,
            "Q-NEQ-1pass",
            "qp_forces_gapsys_neq_1pass",
        )?;
        let qw_gapsys_neq_1pass_pipe = compile_pipe(
            &q_neq_1pass_lib,
            "Q-NEQ-1pass",
            "qw_forces_gapsys_neq_1pass",
        )?;
        let qp_linear_neq_1pass_pipe = compile_pipe(
            &q_neq_1pass_lib,
            "Q-NEQ-1pass",
            "qp_forces_linear_neq_1pass",
        )?;
        let qw_linear_neq_1pass_pipe = compile_pipe(
            &q_neq_1pass_lib,
            "Q-NEQ-1pass",
            "qw_forces_linear_neq_1pass",
        )?;
        let aux_qq_gapsys_neq_pipe = compile_pipe(&c3_neq_lib, "C3-NEQ", "aux_qq_gapsys_neq")?;
        let aux_qq_linear_neq_pipe = compile_pipe(&c3_neq_lib, "C3-NEQ", "aux_qq_linear_neq")?;
        let aux_qq_exp_neq_pipe = compile_pipe(&c3_neq_lib, "C3-NEQ", "aux_qq_exp_neq")?;
        let q_bonded_bonds_neq_pipe = compile_pipe(&c3_neq_lib, "C3-NEQ", "q_bonded_bonds_neq")?;
        let q_bonded_rest_neq_pipe = compile_pipe(&c3_neq_lib, "C3-NEQ", "q_bonded_rest_neq")?;
        let aux_rest_neq_pipe = compile_pipe(&c3_neq_lib, "C3-NEQ", "aux_rest_neq")?;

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

        let bonded_fast_lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(&bonded_src_grad),
                Some(&fast_fp_options),
            )
            .map_err(|e| {
                format!(
                    "Metal: fast bonded shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let bonded_pipeline_acc = compile_pipe(&bonded_fast_lib, "bonded", "bonded_terms_acc")?;

        let bonded_src_en = format!("#define WANT_ENERGIES 1\n{BONDED_SHADER}");
        let bonded_lib_en = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(&bonded_src_en),
                Some(&fast_fp_options),
            )
            .map_err(|e| {
                format!(
                    "Metal: bonded energy shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let bonded_pipeline_acc_en = compile_pipe(&bonded_lib_en, "bonded", "bonded_terms_acc")?;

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
        let combine_leap_snap_pipe =
            compile_pipe(&full_lib_grad, "full", "combine_and_leap_grad_snap")?;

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
        let init_ekin_pipe = compile_pipe(&resident_lib, "resident", "init_ekin")?;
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
                Some(&fast_fp_options),
            )
            .map_err(|e| {
                format!(
                    "Metal: fast LRF rebuild shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let lrf_pipe = compile_pipe(&lrf_fast_lib, "rebuild", "build_lrf_fields_fast")?;
        let fill_pipe = compile_pipe(&rebuild_lib, "rebuild", "fill_neigh")?;

        let tile_src_grad = format!("#define WANT_ENERGIES 0\n{PAIR_TILE_SHADER}");
        let tile_lib_grad = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(&tile_src_grad),
                Some(&fast_fp_options),
            )
            .map_err(|e| {
                format!(
                    "Metal: packed pair shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let tile_build_pw_pipe = compile_pipe(&tile_lib_grad, "packed", "build_pw_compact")?;
        let tile_count_ww_pipe = compile_pipe(&tile_lib_grad, "packed", "count_ww_full_compact")?;
        let tile_fill_ww_pipe = compile_pipe(&tile_lib_grad, "packed", "fill_ww_full_compact")?;
        let tile_finalize_pipe = compile_pipe(&tile_lib_grad, "packed", "finalize_packed_lists")?;
        let tile_sol_grad_pipe = compile_pipe(&tile_lib_grad, "packed", "pair_solute_packed")?;
        let tile_wat_grad_pipe = compile_pipe(&tile_lib_grad, "packed", "pair_water_packed")?;

        let tile_src_en = format!("#define WANT_ENERGIES 1\n{PAIR_TILE_SHADER}");
        let tile_lib_en = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(&tile_src_en),
                Some(&fast_fp_options),
            )
            .map_err(|e| {
                format!(
                    "Metal: packed pair energy shader compilation failed: {}",
                    e.localizedDescription()
                )
            })?;
        let tile_sol_en_pipe = compile_pipe(&tile_lib_en, "packed", "pair_solute_packed")?;
        let tile_wat_en_pipe = compile_pipe(&tile_lib_en, "packed", "pair_water_packed")?;

        assert!(
            bonded_pipeline_acc_en.maxTotalThreadsPerThreadgroup() >= 256
                && wpol_shells_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && combine_pipe_en.maxTotalThreadsPerThreadgroup() >= 256
                && leap_frog_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && vel_ekin_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && init_ekin_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && pp_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && pw_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && ww_pipe.maxTotalThreadsPerThreadgroup() >= 64
                && prefix_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && lrf_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qp_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qp_q_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qw_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qw_q_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && tile_build_pw_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && tile_count_ww_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && tile_sol_grad_pipe.threadExecutionWidth() == 32
                && tile_wat_grad_pipe.threadExecutionWidth() == 32
                && tile_sol_en_pipe.threadExecutionWidth() == 32
                && tile_wat_en_pipe.threadExecutionWidth() == 32
                && qp_pipe.threadExecutionWidth() == 32
                && qp_1pass_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qw_1pass_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qp_beutler_1pass_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qw_beutler_1pass_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qp_linear_1pass_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qw_linear_1pass_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qp_1pass_pipe.threadExecutionWidth() == 32
                && qw_1pass_pipe.threadExecutionWidth() == 32
                && qp_beutler_1pass_pipe.threadExecutionWidth() == 32
                && qw_beutler_1pass_pipe.threadExecutionWidth() == 32
                && qp_linear_1pass_pipe.threadExecutionWidth() == 32
                && qw_linear_1pass_pipe.threadExecutionWidth() == 32
                && qp_gapsys_neq_1pass_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qw_gapsys_neq_1pass_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qp_linear_neq_1pass_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qw_linear_neq_1pass_pipe.maxTotalThreadsPerThreadgroup() >= 128
                && qp_gapsys_neq_1pass_pipe.threadExecutionWidth() == 32
                && qw_gapsys_neq_1pass_pipe.threadExecutionWidth() == 32
                && qp_linear_neq_1pass_pipe.threadExecutionWidth() == 32
                && qw_linear_neq_1pass_pipe.threadExecutionWidth() == 32
                && aux_seq_center_pipe.maxTotalThreadsPerThreadgroup() >= 256
                && aux_seq_center_pipe.threadExecutionWidth() == 32
                && qp_q_pipe.threadExecutionWidth() == 32
                && qw_pipe.threadExecutionWidth() == 32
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
        let bonded_acc_width = bonded_pipeline_acc.threadExecutionWidth().max(1);
        let bonded_reduce_width = bonded_reduce.threadExecutionWidth().max(1);
        let aux_width = aux_pipe.threadExecutionWidth().max(1);
        let aux_qq_beutler_width = aux_qq_beutler_pipe.threadExecutionWidth().max(1);
        let aux_qq_linear_width = aux_qq_linear_pipe.threadExecutionWidth().max(1);
        let aux_qq_exp_width = aux_qq_exp_pipe.threadExecutionWidth().max(1);
        let water_bonded_width = water_bonded_pipe.threadExecutionWidth().max(1);
        let q_bonded_bonds_width = q_bonded_bonds_pipe.threadExecutionWidth().max(1);
        let q_bonded_rest_width = q_bonded_rest_pipe.threadExecutionWidth().max(1);
        let aux_qq_gapsys_neq_width = aux_qq_gapsys_neq_pipe.threadExecutionWidth().max(1);
        let aux_qq_linear_neq_width = aux_qq_linear_neq_pipe.threadExecutionWidth().max(1);
        let aux_qq_exp_neq_width = aux_qq_exp_neq_pipe.threadExecutionWidth().max(1);
        let q_bonded_bonds_neq_width = q_bonded_bonds_neq_pipe.threadExecutionWidth().max(1);
        let q_bonded_rest_neq_width = q_bonded_rest_neq_pipe.threadExecutionWidth().max(1);
        let aux_rest_neq_width = aux_rest_neq_pipe.threadExecutionWidth().max(1);
        let combine_grad_width = combine_pipe_grad.threadExecutionWidth().max(1);
        let combine_leap_width = combine_leap_pipe.threadExecutionWidth().max(1);
        let combine_leap_snap_width = combine_leap_snap_pipe.threadExecutionWidth().max(1);
        let lincs_width = lincs_pipe.threadExecutionWidth().max(1);
        let lincs_single_width = lincs_single_pipe.threadExecutionWidth().max(1);
        let lincs_star2_width = lincs_star2_pipe.threadExecutionWidth().max(1);
        let lincs_star3_width = lincs_star3_pipe.threadExecutionWidth().max(1);
        let lincs_small_width = lincs_small_pipe.threadExecutionWidth().max(1);
        let settle_width = settle_pipe.threadExecutionWidth().max(1);
        let shake_small_width = shake_small_pipe.threadExecutionWidth().max(1);
        let shake_general_width = shake_general_pipe.threadExecutionWidth().max(1);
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
        let mut q_atom_reduce_idx = Shared::new(&device, natom)?;
        q_atom_reduce_idx.as_mut_slice().fill(u16::MAX);
        let q = QState {
            qp_pipe,
            qp_q_pipe,
            qw_pipe,
            qw_q_pipe,
            q_reduce_pipe,
            qp_1pass_pipe,
            qw_1pass_pipe,
            qp_beutler_1pass_pipe,
            qw_beutler_1pass_pipe,
            qp_linear_1pass_pipe,
            qw_linear_1pass_pipe,
            qp_gapsys_neq_1pass_pipe,
            qw_gapsys_neq_1pass_pipe,
            qp_linear_neq_1pass_pipe,
            qw_linear_neq_1pass_pipe,
            q_out: Shared::new(&device, natom)?,
            qp_qstates: Shared::new(&device, 1)?,
            qp_lj: Shared::new(&device, 1)?,
            qp_lj2: Shared::new(&device, 1)?,
            qp_rsoft2: Shared::new(&device, 1)?,
            qp_soft: Shared::new(&device, 1)?,
            qp_partners: Shared::new(&device, 1)?,
            qp_part: Shared::new(&device, 1)?,
            qw_qstates: Shared::new(&device, 1)?,
            qw_h_lj: Shared::new(&device, 1)?,
            qw_h_soft: Shared::new(&device, 1)?,
            qp_qstates_beutler: Shared::new(&device, 1)?,
            qp_lj_beutler: Shared::new(&device, 1)?,
            qw_qstates_beutler: Shared::new(&device, 1)?,
            qw_h_lj_beutler: Shared::new(&device, 1)?,
            qp_qstates_linear: Shared::new(&device, 1)?,
            qp_lj_linear: Shared::new(&device, 1)?,
            qw_qstates_linear: Shared::new(&device, 1)?,
            qw_h_lj_linear: Shared::new(&device, 1)?,
            qp_qstates_gapsys_neq: Shared::new(&device, 1)?,
            qp_lj_gapsys_neq: Shared::new(&device, 1)?,
            qp_lj2_gapsys_neq: Shared::new(&device, 1)?,
            qw_qstates_gapsys_neq: Shared::new(&device, 1)?,
            qw_h_lj_gapsys_neq: Shared::new(&device, 1)?,
            qp_qstates_linear_neq: Shared::new(&device, 1)?,
            qw_qstates_linear_neq: Shared::new(&device, 1)?,
            qw_atoms: Shared::new(&device, 1)?,
            qw_part: Shared::new(&device, 1)?,
            q_reduce_atoms: Shared::new(&device, 1)?,
            q_reduce_slots: Shared::new(&device, 1)?,
            q_atom_reduce_idx,
            q_f_acc: Shared::new(&device, 1)?,
            uniforms: q_uniforms,
            uni: q_uni,
            host_qp_partners: Vec::new(),
            host_qw_waters: Vec::new(),
            host_cpu_qp: Vec::new(),
            cpu_qp_fallback_len: 0,
            list_gen: 0,
            key: None,
            key_c1: None,
            key_neq: None,
            active: false,
            batch_kind: QKind::None,
            neq_active: false,
        };
        let nwat = (natom - ns) / 3;
        let combine_num_tg = natom.div_ceil(256);
        let full = FullState {
            aux_pipe,
            aux_qq_beutler_pipe,
            aux_qq_linear_pipe,
            aux_qq_exp_pipe,
            aux_seq_center_pipe,
            water_bonded_pipe,
            q_bonded_bonds_pipe,
            q_bonded_rest_pipe,
            aux_qq_gapsys_neq_pipe,
            aux_qq_linear_neq_pipe,
            aux_qq_exp_neq_pipe,
            q_bonded_bonds_neq_pipe,
            q_bonded_rest_neq_pipe,
            aux_rest_neq_pipe,
            wpol_shells_pipe,
            combine_pipe_grad,
            combine_leap_pipe,
            combine_leap_snap_pipe,
            combine_pipe_en,
            f_acc: Shared::new(&device, natom)?,
            f_acc32: Shared::new(&device, natom)?,
            f_tot: Shared::new(&device, natom)?,
            nonfinite_flag: Shared::new(&device, 1)?,
            tg_energies: Shared::new(&device, combine_num_tg.max(1))?,
            combine_uniforms: Shared::new(&device, 1)?,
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
                qqs_beutler: Shared::new(&device, 1)?,
                qqs_linear: Shared::new(&device, 1)?,
                c1_uniforms: Shared::new(&device, 1)?,
                c1_kind: QKind::None,
                c1_n_qq: 0,
                qqs_exp: Shared::new(&device, 1)?,
                exp_uniforms: Shared::new(&device, 1)?,
                n_qq_exp: 0,
                seq_groups: Shared::new(&device, 1)?,
                seq_members: Shared::new(&device, 1)?,
                n_seq_groups: 0,
                wb_bonds: Shared::new(&device, 1)?,
                wb_angles: Shared::new(&device, 1)?,
                wb_torsions: Shared::new(&device, 1)?,
                wb_impropers: Shared::new(&device, 1)?,
                wb_uniforms: Shared::new(&device, 1)?,
                wb_uni: WaterBondedUniforms::default(),
                qb_bonds: Shared::new(&device, 1)?,
                qb_bond_states: Shared::new(&device, 1)?,
                qb_angles: Shared::new(&device, 1)?,
                qb_ureys: Shared::new(&device, 1)?,
                qb_torsions: Shared::new(&device, 1)?,
                qb_impropers: Shared::new(&device, 1)?,
                qb_morse_persist: Shared::new(&device, 1)?,
                qb_morse_by_state: Shared::new(&device, 1)?,
                qb_uniforms: Shared::new(&device, 1)?,
                qb_uni: QBondedUniforms::default(),
                poses: Shared::new(&device, 1)?,
                dists: Shared::new(&device, 1)?,
                angles: Shared::new(&device, 1)?,
                walls: Shared::new(&device, 1)?,
                neq_mode: false,
                qqs_gapsys_neq: Shared::new(&device, 1)?,
                qq_gapsys_neq_uniforms: Shared::new(&device, 1)?,
                n_qq_gapsys_neq: 0,
                rest_neq_poses: Shared::new(&device, 1)?,
                rest_neq_dists: Shared::new(&device, 1)?,
                rest_neq_angles: Shared::new(&device, 1)?,
                rest_neq_uniforms: Shared::new(&device, 1)?,
                rest_neq_uni: AuxRestNeqUniforms::default(),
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
            aux_qq_beutler_width,
            aux_qq_linear_width,
            aux_qq_exp_width,
            water_bonded_width,
            q_bonded_bonds_width,
            q_bonded_rest_width,
            aux_qq_gapsys_neq_width,
            aux_qq_linear_neq_width,
            aux_qq_exp_neq_width,
            q_bonded_bonds_neq_width,
            q_bonded_rest_neq_width,
            aux_rest_neq_width,
            combine_grad_width,
            combine_leap_width,
            combine_leap_snap_width,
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
            init_ekin_pipe,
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
            step_int_unis: Shared::new(&device, MAX_BATCH_STEPS + 1)?,
            step_neq_unis: Shared::new(&device, MAX_BATCH_STEPS)?,
            ke_tg: Shared::new(&device, combine_num_tg.max(1))?,
            grms_tg: Shared::new(&device, combine_num_tg.max(1))?,
            step_temps: Shared::new(&device, MAX_BATCH_STEPS)?,
            snap_x_hi: [None, None],
            snap_x_lo: [None, None],
            snap_buf_idx: 0,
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
            shake_small_pipe,
            shake_general_pipe,
            inject_batch_error_pipe,
            shake_small_width,
            shake_general_width,
            shake_comps: Shared::new(&device, 1)?,
            shake_mols: Shared::new(&device, 1)?,
            shake_atoms: Shared::new(&device, 1)?,
            shake_constrs: Shared::new(&device, 1)?,
            shake_ready: Shared::new(&device, 1)?,
            shake_iters: Shared::new(&device, 1)?,
            shake_uniforms: Shared::new(&device, 1)?,
            shake_uni: ShakeUniforms::default(),
            n_shake_small: 0,
            n_shake_general: 0,
            key: None,
            active: false,
            state_resident: false,
            morse_resident: false,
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
            sol_group_f4: Shared::new(&device, 1)?,
            sol_group_nonq: Shared::new(&device, 1)?,
            sol_nonq_group: Shared::new(&device, 1)?,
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
        let tile_fill_ww_width = tile_fill_ww_pipe.threadExecutionWidth().max(1);
        let tile_sol_grad_width = tile_sol_grad_pipe.threadExecutionWidth().max(1);
        let tile_wat_grad_width = tile_wat_grad_pipe.threadExecutionWidth().max(1);
        let tile_sol_en_width = tile_sol_en_pipe.threadExecutionWidth().max(1);
        let tile_wat_en_width = tile_wat_en_pipe.threadExecutionWidth().max(1);
        let tile = TilePairState {
            build_pw_pipe: tile_build_pw_pipe,
            count_ww_pipe: tile_count_ww_pipe,
            fill_ww_pipe: tile_fill_ww_pipe,
            finalize_pipe: tile_finalize_pipe,
            sol_grad_pipe: tile_sol_grad_pipe,
            wat_grad_pipe: tile_wat_grad_pipe,
            sol_en_pipe: tile_sol_en_pipe,
            wat_en_pipe: tile_wat_en_pipe,
            fill_ww_width: tile_fill_ww_width,
            sol_grad_width: tile_sol_grad_width,
            wat_grad_width: tile_wat_grad_width,
            sol_en_width: tile_sol_en_width,
            wat_en_width: tile_wat_en_width,
            p_a4: Shared::new(&device, ns.max(1))?,
            p_lj: Shared::new(&device, ns.max(1))?,
            p_pwo: Shared::new(&device, ns.max(1))?,
            p_typ: Shared::new(&device, ns.max(1))?,
            packed_to_atom: Shared::new(&device, ns.max(1))?,
            atom_to_packed: Shared::new(&device, ns.max(1))?,
            packed_to_group: Shared::new(&device, ns.max(1))?,
            group_prange: Shared::new(&device, 1)?,
            pp_special_bits: Shared::new(&device, 1)?,
            p_excl_near: Shared::new(&device, 1)?,
            p_excl_long_off: Shared::new(&device, 2)?,
            p_excl_long_par: Shared::new(&device, 1)?,
            p_p14_near: Shared::new(&device, 1)?,
            p_p14_long_off: Shared::new(&device, 2)?,
            p_p14_long_par: Shared::new(&device, 1)?,
            p_lj2_near: Shared::new(&device, 1)?,
            p_lj2_long_off: Shared::new(&device, 2)?,
            p_lj2_long_par: Shared::new(&device, 1)?,
            group_wrange: Shared::new(&device, 1)?,
            pw_waters: Shared::new(&device, 1)?,
            ww_offsets: Shared::new(&device, nwat + 1)?,
            ww_partners: Shared::new(&device, 1)?,
            tile_counts: Shared::new(&device, 8)?,
            uniforms: Shared::new(&device, 1)?,
            uni: TileUniforms::default(),
            host_packed_to_atom: Vec::new(),
            host_atom_group: Vec::new(),
            key: None,
            active: false,
            lists_valid: false,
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
            bonded_pipeline_acc,
            bonded_pipeline_acc_en,
            bonded_reduce,
            lj,
            uniforms,
            q,
            bonded: None,
            full,
            resident,
            lists,
            tile,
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
            bonded_acc_width,
            bonded_reduce_width,
            stats: Stats::default(),
        };
        pairs.write_params();
        pairs.sync_tile_topology(sp, sv)?;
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
        if self.tile.active {
            let p_a4 = self.tile.p_a4.as_mut_slice();
            for (p, &a) in self.tile.host_packed_to_atom.iter().enumerate() {
                p_a4[p][3] = f4_main[a as usize][3];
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
            self.sync_tile_topology(sp, sv)?;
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
        self.tile.key = None;
        self.sync_tile_topology(sp, sv)?;
        self.stats.sync += started.elapsed().as_secs_f64();
        Ok(())
    }

    /// Whether fast Gapsys force kernels (`pair_forces_fast`) are enabled.
    pub fn fast_kernels(&self) -> bool {
        self.fast_kernels
    }

    /// Enables or disables fast Gapsys force kernels (default `true`).
    pub fn set_fast_kernels(&mut self, on: bool) {
        if self.fast_kernels != on {
            self.fast_kernels = on;
            self.resident.state_resident = false;
        }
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
        self.q.host_cpu_qp = cpu_qp.clone();
        self.q.cpu_qp_fallback_len = cpu_qp.len();
        self.q.list_gen += 1;
        self.q.key = None;
        self.q.key_c1 = None;
        self.q.batch_kind = QKind::None;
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

        let mut underflow = false;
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
        // Sort by `(ctyp, atom)` so lanes in a SIMD share uniform `lj_row[ctyp]` broadcasts.
        qp_partners.sort_unstable_by_key(|p| (p.ctyp, p.atom));
        let max_qj_abs = qp_partners.iter().map(|p| p.qj_abs).fold(0.0f32, f32::max);

        // Build flattened active `(Q atom, state)` records and LJ/soft-interior tables for qp.
        let mut qp_qstates = Vec::new();
        let mut qp_lj = Vec::new();
        let mut qp_lj2 = Vec::new();
        let mut qp_rsoft2 = Vec::new();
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
                let lam = lambdas[s];
                let q_lam = f32_chk(f64::from(qcrg) * lam);
                if qcrg != 0.0 && q_lam == 0.0 {
                    underflow = true;
                }
                let mut max_rlj2 = 0.0f32;
                for &jt in &used_types {
                    let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                    let rlj = if on { nl.rsc_table(iq, jt, s) } else { 0.0 };
                    let (rlj2, inv_rlj, k_rep, k_att) = if rlj > 0.0 {
                        let inv = 1.0 / rlj;
                        (
                            f32_chk(rlj * rlj),
                            f32_chk(inv),
                            f32_chk(c12 * inv.powi(13) * lam),
                            f32_chk(c6 * inv.powi(7) * lam),
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    let c12_lam = f32_chk(c12 * lam);
                    let c6_lam = f32_chk(c6 * lam);
                    if (c12 != 0.0 && c12_lam == 0.0) || (c6 != 0.0 && c6_lam == 0.0) {
                        underflow = true;
                    }
                    if c12_lam != 0.0 || c6_lam != 0.0 {
                        max_rlj2 = max_rlj2.max(rlj2);
                    }
                    qp_lj.push(QpLj {
                        c12: c12_lam,
                        c6: c6_lam,
                        rlj2,
                        inv_rlj,
                    });
                    qp_lj2.push([c12_lam, c6_lam]);
                    qp_soft.push(QpSoft { k_rep, k_att });
                }
                let max_rq2 = if q_lam != 0.0 && qf > 0.0 {
                    let rq = f64::from(qf) * (1.0 + f64::from(sigma_qi) * f64::from(max_qj_abs));
                    f32_chk((rq * rq) * (1.0 + 1.0e-5))
                } else {
                    0.0
                };
                qp_rsoft2.push(max_rlj2.max(max_rq2).max(1.0f32));
                q_slots[iq][s] = lj_row;
                qp_qstates.push(QpQState {
                    atom: atom as u32,
                    lj_row,
                    q: q_lam,
                    qf,
                    sigma_qi,
                    pad0: 0,
                });
            }
        }

        // Build flattened active `(Q atom, state)` water-site tables for qw.
        let mut qw_qstates = Vec::new();
        let mut qw_h_lj = Vec::new();
        let mut qw_h_soft = Vec::new();
        if sv.nwat > 0 && !self.q.host_qw_waters.is_empty() {
            let wp = nl.water_params(qp, sp, sv, lambdas);
            let pack_lj =
                |w: &crate::softcore::WaterSite, lam: f64, ok: &mut bool| -> (QpLj, QpSoft) {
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
                            chk(w.c12 * inv.powi(13) * lam),
                            chk(w.c6 * inv.powi(7) * lam),
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    let c12_lam = chk(w.c12 * lam);
                    let c6_lam = chk(w.c6 * lam);
                    if (w.c12 != 0.0 && c12_lam == 0.0) || (w.c6 != 0.0 && c6_lam == 0.0) {
                        *ok = false;
                    }
                    (
                        QpLj {
                            c12: c12_lam,
                            c6: c6_lam,
                            rlj2,
                            inv_rlj,
                        },
                        QpSoft { k_rep, k_att },
                    )
                };
            let pack_el = |w: &crate::softcore::WaterSite, lam: f64, ok: &mut bool| -> [f32; 4] {
                let mut chk = |v: f64| -> f32 {
                    let f = v as f32;
                    if !f.is_finite() {
                        *ok = false;
                    }
                    f
                };
                let (rq2, inv_rq, k_el) = if w.rq > 0.0 {
                    let inv = 1.0 / w.rq;
                    (chk(w.rq * w.rq), chk(inv), chk(w.qq * inv * inv * lam))
                } else {
                    (0.0, 0.0, 0.0)
                };
                let qq_lam = chk(w.qq * lam);
                if w.qq != 0.0 && qq_lam == 0.0 {
                    *ok = false;
                }
                [qq_lam, rq2, inv_rq, k_el]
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
                    let lam = lambdas[s];
                    let (o_lj, o_sf) = pack_lj(&w[0], lam, &mut all_finite);
                    let o_el = pack_el(&w[0], lam, &mut all_finite);
                    let (h_lj, h_sf) = pack_lj(&w[1], lam, &mut all_finite);
                    let h_el = pack_el(&w[1], lam, &mut all_finite);
                    let h_has_lj = u32::from(w[1].c12 != 0.0 || w[1].c6 != 0.0);
                    let slot = qw_qstates.len() as u32;
                    q_slots[iq][2 + s] = slot;
                    qw_h_lj.push(h_lj);
                    qw_h_soft.push(h_sf);
                    qw_qstates.push(QwQState {
                        atom: atom as u32,
                        h_has_lj,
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
                    });
                }
            }
        }

        if !all_finite || underflow {
            // An f32 soft-core coefficient overflowed: leave Q pairs on the CPU (P7).
            disable(&mut self.q);
            return Ok(());
        }

        assert!(nqat < u16::MAX as usize, "Metal: too many Q atoms");
        let mut q_reduce_atoms = Vec::with_capacity(nqat);
        let mut q_reduce_slots = Vec::with_capacity(nqat);
        let mut q_atom_reduce_idx = vec![u16::MAX; self.natom];
        for (iq, &atom) in qp.iqseq.iter().enumerate() {
            q_atom_reduce_idx[atom] = iq as u16;
            let mut slots = q_slots[iq];
            if qp_partners.is_empty() {
                slots[0] = u32::MAX;
                slots[1] = u32::MAX;
            }
            if slots != [u32::MAX; 4] {
                q_reduce_atoms.push(atom as u32);
                q_reduce_slots.push(slots);
            }
        }

        const QW_TG: usize = 64;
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

        // Zero `q_out` and `q_f_acc` on parameter/list change; active partners, waters and Q atoms
        // overwrite/consume their disjoint slots on every subsequent step without a per-step zero kernel.
        self.q.q_out.as_mut_slice().fill([0.0; 8]);
        if self.q.q_f_acc.len < nqat {
            self.q.q_f_acc = Shared::new(&self.device, nqat.max(1))?;
        }
        self.q.q_f_acc.as_mut_slice().fill([0; 6]);

        if self.q.qp_qstates.len < qp_qstates.len() {
            self.q.qp_qstates = Shared::new(&self.device, qp_qstates.len().max(1))?;
            self.q.qp_rsoft2 = Shared::new(&self.device, qp_rsoft2.len().max(1))?;
        }
        self.q.qp_qstates.as_mut_slice()[..qp_qstates.len()].copy_from_slice(&qp_qstates);
        self.q.qp_rsoft2.as_mut_slice()[..qp_rsoft2.len()].copy_from_slice(&qp_rsoft2);
        if self.q.qp_lj.len < qp_lj.len() {
            self.q.qp_lj = Shared::new(&self.device, qp_lj.len().max(1))?;
            self.q.qp_lj2 = Shared::new(&self.device, qp_lj2.len().max(1))?;
            self.q.qp_soft = Shared::new(&self.device, qp_soft.len().max(1))?;
        }
        self.q.qp_lj.as_mut_slice()[..qp_lj.len()].copy_from_slice(&qp_lj);
        self.q.qp_lj2.as_mut_slice()[..qp_lj2.len()].copy_from_slice(&qp_lj2);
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
        self.q
            .q_atom_reduce_idx
            .as_mut_slice()
            .copy_from_slice(&q_atom_reduce_idx);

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
            pad0: 0,
        };
        self.q.uni = qu;
        self.q.uniforms.as_mut_slice()[0] = qu;
        self.q.key = Some(key);
        self.q.key_c1 = None;
        self.q.active = true;
        self.q.batch_kind = QKind::Gapsys;
        Ok(())
    }

    /// Refreshes GPU Q-pair parameter tables for the GPU-resident batch path,
    /// supporting Gapsys, Beutler, and linear (plain + softcore table) Q atoms.
    /// Leaves `self.q.active` unchanged (Gapsys-only) so single-step behavior
    /// is preserved, and sets `self.q.batch_kind`.
    pub fn sync_q_batch(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        qp: Option<&QPairs>,
        lambdas: &[f64],
    ) -> Result<bool, String> {
        self.sync_q_batch_mode(sp, sv, qp, lambdas, false)
    }

    /// Refreshes λ-independent GPU Q-pair parameter tables for NEQ switching
    /// batches (2-state Gapsys and linear; per-step λ supplied via `NeqStepSlot`).
    pub fn sync_q_batch_neq(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        qp: Option<&QPairs>,
        lambdas: &[f64],
    ) -> Result<bool, String> {
        self.sync_q_batch_mode(sp, sv, qp, lambdas, true)
    }

    fn sync_q_batch_mode(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        qp: Option<&QPairs>,
        lambdas: &[f64],
        neq_mode: bool,
    ) -> Result<bool, String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: Q parameters changed during a force call"
        );
        let Some(qp) = qp else {
            self.q.batch_kind = QKind::None;
            self.q.neq_active = false;
            return Ok(true);
        };
        if neq_mode {
            if lambdas.len() != 2 || qp.nstates != 2 {
                self.q.batch_kind = QKind::None;
                self.q.neq_active = false;
                return Ok(false);
            }
            if let Some(nl) = qp.nonlinear.as_deref() {
                return match nl.method {
                    SoftcoreMethod::Gapsys { .. } => self.sync_q_gapsys_neq(sp, sv, qp, nl),
                    _ => {
                        self.q.batch_kind = QKind::None;
                        self.q.neq_active = false;
                        Ok(false)
                    }
                };
            }
            return self.sync_q_linear_neq(sp, sv, qp);
        }
        self.q.neq_active = false;
        self.q.key_neq = None;
        if let Some(nl) = qp.nonlinear.as_deref() {
            match nl.method {
                SoftcoreMethod::Gapsys { .. } => {
                    self.sync_q(sp, sv, Some(qp), lambdas)?;
                    self.q.batch_kind = if self.q.active {
                        QKind::Gapsys
                    } else {
                        QKind::None
                    };
                    return Ok(self.q.active);
                }
                SoftcoreMethod::Beutler { .. } => {
                    return self.sync_q_beutler(sp, sv, qp, nl, lambdas);
                }
                SoftcoreMethod::Standard => {
                    self.q.batch_kind = QKind::None;
                    return Ok(false);
                }
            }
        }
        self.sync_q_linear(sp, sv, qp, lambdas)
    }

    fn sync_q_gapsys_neq(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        qp: &QPairs,
        nl: &crate::softcore::Nonlinear,
    ) -> Result<bool, String> {
        self.q.active = false;
        self.q.key = None;
        self.q.key_c1 = None;
        if nl.general || nl.nstates != 2 || qp.iqseq.is_empty() {
            self.q.batch_kind = QKind::None;
            self.q.neq_active = false;
            return Ok(false);
        }
        let SoftcoreMethod::Gapsys { sigma_q, .. } = nl.method else {
            self.q.batch_kind = QKind::None;
            self.q.neq_active = false;
            return Ok(false);
        };
        let key = QKeyC1 {
            kind: QKind::Gapsys,
            tables_id: sp.tables_id(),
            nat_solute: sp.nat_solute,
            natom: sp.iac.len(),
            geometric: sp.geometric,
            three_atom: sv.three_atom,
            qvdw_flag: qp.qvdw_flag,
            crg_ow: sv.crg_ow.to_bits(),
            crg_hw: sv.crg_hw.to_bits(),
            lambdas: Vec::new(),
            table_lambdas: Vec::new(),
            list_gen: self.q.list_gen,
        };
        if self.q.key_neq.as_ref() == Some(&key) {
            if !self.q.neq_active || self.q.batch_kind != QKind::Gapsys {
                self.q.q_out.as_mut_slice().fill([0.0; 8]);
                self.q.q_f_acc.as_mut_slice().fill([0; 6]);
                self.q.batch_kind = QKind::Gapsys;
                self.q.neq_active = true;
            }
            return Ok(true);
        }

        let nqat = qp.iqseq.len();
        let mut seen_q_atom = vec![false; self.natom];
        for &atom in &qp.iqseq {
            if atom >= self.natom || !sp.is_q[atom] || seen_q_atom[atom] {
                self.q.batch_kind = QKind::None;
                self.q.neq_active = false;
                return Ok(false);
            }
            seen_q_atom[atom] = true;
        }
        let natyps = nl.natyps;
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
            let qj = sp.atoms[j as usize].crg;
            qp_partners.push(QpPartner {
                atom: j,
                ctyp: type_map[sp.iac[j as usize]],
                qj_abs: f32_chk((f64::from(qj) / nl.sqrt_cc).abs()),
                pad: 0,
            });
        }
        // Sort by `(ctyp, atom)` so lanes in a SIMD share uniform `lj_row[ctyp]` broadcasts.
        qp_partners.sort_unstable_by_key(|p| (p.ctyp, p.atom));
        let max_qj_abs = qp_partners.iter().map(|p| p.qj_abs).fold(0.0f32, f32::max);

        let mut qp_qstates = Vec::new();
        let mut qp_lj = Vec::new();
        let mut qp_lj2 = Vec::new();
        let mut q_slots = vec![[u32::MAX; 4]; nqat];
        for iq in 0..nqat {
            let atom = qp.iqseq[iq];
            for s in 0..2 {
                let qi = qp.qcrg[iq][s];
                let any_lj = used_types.iter().any(|&jt| {
                    let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                    c12 != 0.0 || c6 != 0.0
                });
                if qi == 0.0 && !any_lj {
                    continue;
                }
                let lj_row = qp_qstates.len() as u32;
                let en = nl.enabled[iq][s];
                let mut max_rlj_unit = 0.0f32;
                for &jt in &used_types {
                    let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                    let rlj_unit = if en { nl.lj_unit_table(iq, jt, s) } else { 0.0 };
                    let c12_f = f32_chk(c12);
                    let c6_f = f32_chk(c6);
                    let rlj_f = f32_chk(rlj_unit);
                    if c12_f != 0.0 || c6_f != 0.0 {
                        max_rlj_unit = max_rlj_unit.max(rlj_f);
                    }
                    qp_lj.push(QpLjGapsysNeq {
                        c12: c12_f,
                        c6: c6_f,
                        rlj_unit: rlj_f,
                        pad: 0.0,
                    });
                    qp_lj2.push([c12_f, c6_f]);
                }
                let qi_e = f64::from(qi) / nl.sqrt_cc;
                let sigma_qi = f32_chk(sigma_q * qi_e.abs());
                let max_rq_unit = if en && qi != 0.0 {
                    f32_chk(1.0 + f64::from(sigma_qi) * f64::from(max_qj_abs))
                } else {
                    0.0
                };
                let slot = qp_qstates.len() as u32;
                qp_qstates.push(QpQStateGapsysNeq {
                    atom: atom as u32,
                    lj_row,
                    state: s as u32,
                    enabled: u32::from(en),
                    q: qi,
                    sigma_qi,
                    max_rlj_unit,
                    max_rq_unit,
                });
                q_slots[iq][s] = slot;
            }
        }

        let mut qw_qstates = Vec::new();
        let mut qw_h_lj = Vec::new();
        if sv.nwat > 0 {
            let (iac_ow, iac_hw) = (sp.iac[sp.nat_solute], sp.iac[sp.nat_solute + 1]);
            let (crg_ow, crg_hw) = (sv.crg_ow, sv.crg_hw);
            let (ow_e, hw_e) = (
                f64::from(crg_ow) / nl.sqrt_cc,
                f64::from(crg_hw) / nl.sqrt_cc,
            );
            for iq in 0..nqat {
                let atom = qp.iqseq[iq];
                let ti_top = sp.iac[atom];
                let ljcod_o = usize::from(sp.ljcod[iac_ow][ti_top]).saturating_sub(1);
                let ljcod_h = usize::from(sp.ljcod[iac_hw][ti_top]).saturating_sub(1);
                if ljcod_o >= 3 || ljcod_h >= 3 {
                    self.q.batch_kind = QKind::None;
                    self.q.neq_active = false;
                    return Ok(false);
                }
                for s in 0..2 {
                    let qi = qp.qcrg[iq][s];
                    let ti = qp.qiac[iq][s];
                    let (o_c12, o_c6, _) = lj_pair(
                        sp.geometric,
                        qp.qavdw[ti][0],
                        qp.qbvdw[ti][0],
                        sp.avdw[iac_ow][ljcod_o],
                        sp.bvdw[iac_ow][ljcod_o],
                    );
                    let (h_c12, h_c6, _) = lj_pair(
                        sp.geometric,
                        qp.qavdw[ti][0],
                        qp.qbvdw[ti][0],
                        sp.avdw[iac_hw][ljcod_h],
                        sp.bvdw[iac_hw][ljcod_h],
                    );
                    let o_qq = f64::from(qi * crg_ow);
                    let h_qq = f64::from(qi * crg_hw);
                    if o_c12 == 0.0
                        && o_c6 == 0.0
                        && h_c12 == 0.0
                        && h_c6 == 0.0
                        && o_qq == 0.0
                        && h_qq == 0.0
                    {
                        continue;
                    }
                    let en = nl.enabled[iq][s];
                    let qi_e = f64::from(qi) / nl.sqrt_cc;
                    let o_rlj_unit = if en {
                        nl.lj_unit_table(iq, iac_ow, s)
                    } else {
                        0.0
                    };
                    let h_rlj_unit = if en {
                        nl.lj_unit_table(iq, iac_hw, s)
                    } else {
                        0.0
                    };
                    let o_rq_unit = if en {
                        nl.method.charge_factor(qi_e, ow_e)
                    } else {
                        0.0
                    };
                    let h_rq_unit = if en {
                        nl.method.charge_factor(qi_e, hw_e)
                    } else {
                        0.0
                    };
                    let h_has_lj = u32::from(h_c12 != 0.0 || h_c6 != 0.0);
                    let slot = qw_qstates.len() as u32;
                    qw_qstates.push(QwQStateGapsysNeq {
                        atom: atom as u32,
                        h_has_lj,
                        state: s as u32,
                        enabled: u32::from(en),
                        o_c12: f32_chk(o_c12),
                        o_c6: f32_chk(o_c6),
                        o_rlj_unit: f32_chk(o_rlj_unit),
                        o_qq: f32_chk(o_qq),
                        o_rq_unit: f32_chk(o_rq_unit),
                        h_qq: f32_chk(h_qq),
                        h_rq_unit: f32_chk(h_rq_unit),
                        pad: 0.0,
                    });
                    qw_h_lj.push(QpLjGapsysNeq {
                        c12: f32_chk(h_c12),
                        c6: f32_chk(h_c6),
                        rlj_unit: f32_chk(h_rlj_unit),
                        pad: 0.0,
                    });
                    q_slots[iq][2 + s] = slot;
                }
            }
        }
        if !all_finite {
            self.q.batch_kind = QKind::None;
            self.q.neq_active = false;
            return Ok(false);
        }

        if nqat >= u16::MAX as usize {
            self.q.batch_kind = QKind::None;
            self.q.neq_active = false;
            return Ok(false);
        }
        let n_q_reduce = q_slots
            .iter()
            .filter(|slots| slots.iter().any(|&v| v != u32::MAX))
            .count();
        let qw_atoms = if !self.q.host_qw_waters.is_empty() && !qw_qstates.is_empty() {
            self.q.host_qw_waters.clone()
        } else {
            Vec::new()
        };

        self.q.q_out.as_mut_slice().fill([0.0; 8]);
        if self.q.q_f_acc.len < nqat {
            self.q.q_f_acc = Shared::new(&self.device, nqat.max(1))?;
        }
        self.q.q_f_acc.as_mut_slice().fill([0; 6]);
        if self.q.qp_qstates_gapsys_neq.len < qp_qstates.len() {
            self.q.qp_qstates_gapsys_neq = Shared::new(&self.device, qp_qstates.len().max(1))?;
        }
        self.q.qp_qstates_gapsys_neq.as_mut_slice()[..qp_qstates.len()]
            .copy_from_slice(&qp_qstates);
        if self.q.qp_lj_gapsys_neq.len < qp_lj.len() {
            self.q.qp_lj_gapsys_neq = Shared::new(&self.device, qp_lj.len().max(1))?;
            self.q.qp_lj2_gapsys_neq = Shared::new(&self.device, qp_lj2.len().max(1))?;
        }
        self.q.qp_lj_gapsys_neq.as_mut_slice()[..qp_lj.len()].copy_from_slice(&qp_lj);
        self.q.qp_lj2_gapsys_neq.as_mut_slice()[..qp_lj2.len()].copy_from_slice(&qp_lj2);
        if self.q.qp_partners.len < qp_partners.len() {
            self.q.qp_partners = Shared::new(&self.device, qp_partners.len().max(1))?;
        }
        self.q.qp_partners.as_mut_slice()[..qp_partners.len()].copy_from_slice(&qp_partners);
        if self.q.qw_qstates_gapsys_neq.len < qw_qstates.len() {
            self.q.qw_qstates_gapsys_neq = Shared::new(&self.device, qw_qstates.len().max(1))?;
            self.q.qw_h_lj_gapsys_neq = Shared::new(&self.device, qw_h_lj.len().max(1))?;
        }
        self.q.qw_qstates_gapsys_neq.as_mut_slice()[..qw_qstates.len()]
            .copy_from_slice(&qw_qstates);
        self.q.qw_h_lj_gapsys_neq.as_mut_slice()[..qw_h_lj.len()].copy_from_slice(&qw_h_lj);
        if self.q.qw_atoms.len < qw_atoms.len() {
            self.q.qw_atoms = Shared::new(&self.device, qw_atoms.len().max(1))?;
        }
        self.q.qw_atoms.as_mut_slice()[..qw_atoms.len()].copy_from_slice(&qw_atoms);
        {
            let idx_map = self.q.q_atom_reduce_idx.as_mut_slice();
            idx_map.fill(u16::MAX);
            for (iq, &atom) in qp.iqseq.iter().enumerate() {
                idx_map[atom] = iq as u16;
            }
        }

        let any_h_has_lj = u32::from(qw_qstates.iter().any(|s| s.h_has_lj != 0));
        let qu = QUniforms {
            natom: self.natom as u32,
            n_qp_q: qp_qstates.len() as u32,
            n_qp_partners: qp_partners.len() as u32,
            n_qp_types: n_qp_types as u32,
            n_qw_q: qw_qstates.len() as u32,
            n_qw_waters: self.q.host_qw_waters.len() as u32,
            n_qw_o_sg: 0,
            n_qw_sg: 0,
            n_q_reduce: n_q_reduce as u32,
            n_qw_h_base: 0,
            any_h_has_lj,
            pad0: 0,
        };
        self.q.uni = qu;
        self.q.uniforms.as_mut_slice()[0] = qu;
        self.q.key_neq = Some(key);
        self.q.batch_kind = QKind::Gapsys;
        self.q.neq_active = true;
        Ok(true)
    }

    fn sync_q_linear_neq(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        qp: &QPairs,
    ) -> Result<bool, String> {
        self.q.active = false;
        self.q.key = None;
        self.q.key_c1 = None;
        if qp.nstates != 2 || qp.iqseq.is_empty() {
            self.q.batch_kind = QKind::None;
            self.q.neq_active = false;
            return Ok(false);
        }
        let key = QKeyC1 {
            kind: QKind::Linear,
            tables_id: sp.tables_id(),
            nat_solute: sp.nat_solute,
            natom: sp.iac.len(),
            geometric: sp.geometric,
            three_atom: sv.three_atom,
            qvdw_flag: qp.qvdw_flag,
            crg_ow: sv.crg_ow.to_bits(),
            crg_hw: sv.crg_hw.to_bits(),
            lambdas: Vec::new(),
            table_lambdas: Vec::new(),
            list_gen: self.q.list_gen,
        };
        if self.q.key_neq.as_ref() == Some(&key) {
            if !self.q.neq_active || self.q.batch_kind != QKind::Linear {
                self.q.q_out.as_mut_slice().fill([0.0; 8]);
                self.q.q_f_acc.as_mut_slice().fill([0; 6]);
                self.q.batch_kind = QKind::Linear;
                self.q.neq_active = true;
            }
            return Ok(true);
        }

        let nqat = qp.iqseq.len();
        let mut seen_q_atom = vec![false; self.natom];
        for &atom in &qp.iqseq {
            if atom >= self.natom || !sp.is_q[atom] || seen_q_atom[atom] {
                self.q.batch_kind = QKind::None;
                self.q.neq_active = false;
                return Ok(false);
            }
            seen_q_atom[atom] = true;
        }
        let natyps = qp.natyps;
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
            qp_partners.push(QpPartner {
                atom: j,
                ctyp: type_map[sp.iac[j as usize]],
                qj_abs: 0.0,
                pad: 0,
            });
        }
        qp_partners.sort_unstable_by_key(|p| (p.ctyp, p.atom));

        let mut qp_qstates = Vec::new();
        let mut qp_lj = Vec::new();
        let mut q_slots = vec![[u32::MAX; 4]; nqat];
        for iq in 0..nqat {
            let atom = qp.iqseq[iq];
            for s in 0..2 {
                let state = qp.state(iq, s);
                let any_lj = used_types.iter().any(|&jt| {
                    let [a, b] = if qp.qvdw_flag {
                        qp.q_lj(state.typ, jt as u32, 1)
                    } else {
                        sp.mixed(state.typ, jt as u32, 1)
                    };
                    a != 0.0 || b != 0.0
                });
                if state.crg == 0.0 && !any_lj {
                    continue;
                }
                let lj_row = qp_qstates.len() as u32;
                for &jt in &used_types {
                    let ([a, b], sc) = if qp.qvdw_flag {
                        (qp.q_lj(state.typ, jt as u32, 1), qp.sc(iq, jt, s))
                    } else {
                        (sp.mixed(state.typ, jt as u32, 1), 0.0)
                    };
                    qp_lj.push(QpLjLinear {
                        c12: f32_chk(a),
                        c6: f32_chk(b),
                        sc: f32_chk(sc),
                        pad: 0.0,
                    });
                }
                let slot = qp_qstates.len() as u32;
                qp_qstates.push(QpQStateLinearNeq {
                    atom: atom as u32,
                    lj_row,
                    q: state.crg,
                    state: s as u32,
                });
                q_slots[iq][s] = slot;
            }
        }

        let mut qw_qstates = Vec::new();
        let mut qw_h_lj = Vec::new();
        if sv.nwat > 0 && !self.q.host_qw_waters.is_empty() {
            let ns_sol = sv.nat_solute;
            for iq in 0..nqat {
                let atom = qp.iqseq[iq];
                for s in 0..2 {
                    let qcrg = qp.qcrg[iq][s];
                    let (o_lj, h_lj, o_qq, h_qq) = if sv.uniform {
                        let w = qp.water_params(iq, s);
                        let o = if qp.qvdw_flag {
                            w[0]
                        } else {
                            [w[0][0], w[0][1], 0.0]
                        };
                        let h = if qp.qvdw_flag {
                            w[1]
                        } else {
                            [w[1][0], w[1][1], 0.0]
                        };
                        (
                            o,
                            h,
                            f64::from(sv.crg_ow * qcrg),
                            f64::from(sv.crg_hw * qcrg),
                        )
                    } else if !sv.three_atom {
                        let w0 = if qp.qvdw_flag {
                            qp.water_params(iq, s)[0]
                        } else {
                            let p = qp.water_params(iq, 0)[0];
                            [p[0], p[1], 0.0]
                        };
                        (
                            w0,
                            [0.0; 3],
                            f64::from(sv.crg_ow * qcrg),
                            f64::from(sv.crg_hw * qcrg),
                        )
                    } else {
                        let q_sites = [sp.crg[ns_sol], sp.crg[ns_sol + 1], sp.crg[ns_sol + 2]];
                        let w = if qp.qvdw_flag {
                            *qp.water_params(iq, s)
                        } else {
                            let p = qp.water_params(iq, 0);
                            [
                                [p[0][0], p[0][1], 0.0],
                                [p[1][0], p[1][1], 0.0],
                                [p[2][0], p[2][1], 0.0],
                            ]
                        };
                        if q_sites[1] != q_sites[2] || w[1] != w[2] {
                            self.q.batch_kind = QKind::None;
                            self.q.neq_active = false;
                            return Ok(false);
                        }
                        (
                            w[0],
                            w[1],
                            f64::from(q_sites[0] * qcrg),
                            f64::from(q_sites[1] * qcrg),
                        )
                    };
                    let [o_c12, o_c6, o_sc] = o_lj;
                    let [h_c12, h_c6, h_sc] = h_lj;
                    if o_c12 == 0.0
                        && o_c6 == 0.0
                        && h_c12 == 0.0
                        && h_c6 == 0.0
                        && o_qq == 0.0
                        && h_qq == 0.0
                    {
                        continue;
                    }
                    let h_has_lj = u32::from(h_c12 != 0.0 || h_c6 != 0.0);
                    let slot = qw_qstates.len() as u32;
                    qw_qstates.push(QwQStateLinearNeq {
                        atom: atom as u32,
                        h_has_lj,
                        state: s as u32,
                        pad0: 0,
                        o_c12: f32_chk(o_c12),
                        o_c6: f32_chk(o_c6),
                        o_sc: f32_chk(o_sc),
                        o_qq: f32_chk(o_qq),
                        h_qq: f32_chk(h_qq),
                        pad1: 0,
                        pad2: 0,
                        pad3: 0,
                    });
                    qw_h_lj.push(QpLjLinear {
                        c12: f32_chk(h_c12),
                        c6: f32_chk(h_c6),
                        sc: f32_chk(h_sc),
                        pad: 0.0,
                    });
                    q_slots[iq][2 + s] = slot;
                }
            }
        }
        if !all_finite {
            self.q.batch_kind = QKind::None;
            self.q.neq_active = false;
            return Ok(false);
        }

        if nqat >= u16::MAX as usize {
            self.q.batch_kind = QKind::None;
            self.q.neq_active = false;
            return Ok(false);
        }
        let n_q_reduce = q_slots
            .iter()
            .filter(|slots| slots.iter().any(|&v| v != u32::MAX))
            .count();
        let qw_atoms = if !self.q.host_qw_waters.is_empty() && !qw_qstates.is_empty() {
            self.q.host_qw_waters.clone()
        } else {
            Vec::new()
        };

        self.q.q_out.as_mut_slice().fill([0.0; 8]);
        if self.q.q_f_acc.len < nqat {
            self.q.q_f_acc = Shared::new(&self.device, nqat.max(1))?;
        }
        self.q.q_f_acc.as_mut_slice().fill([0; 6]);
        if self.q.qp_qstates_linear_neq.len < qp_qstates.len() {
            self.q.qp_qstates_linear_neq = Shared::new(&self.device, qp_qstates.len().max(1))?;
        }
        self.q.qp_qstates_linear_neq.as_mut_slice()[..qp_qstates.len()]
            .copy_from_slice(&qp_qstates);
        if self.q.qp_lj_linear.len < qp_lj.len() {
            self.q.qp_lj_linear = Shared::new(&self.device, qp_lj.len().max(1))?;
        }
        self.q.qp_lj_linear.as_mut_slice()[..qp_lj.len()].copy_from_slice(&qp_lj);
        if self.q.qp_partners.len < qp_partners.len() {
            self.q.qp_partners = Shared::new(&self.device, qp_partners.len().max(1))?;
        }
        self.q.qp_partners.as_mut_slice()[..qp_partners.len()].copy_from_slice(&qp_partners);
        if self.q.qw_qstates_linear_neq.len < qw_qstates.len() {
            self.q.qw_qstates_linear_neq = Shared::new(&self.device, qw_qstates.len().max(1))?;
            self.q.qw_h_lj_linear = Shared::new(&self.device, qw_h_lj.len().max(1))?;
        }
        self.q.qw_qstates_linear_neq.as_mut_slice()[..qw_qstates.len()]
            .copy_from_slice(&qw_qstates);
        self.q.qw_h_lj_linear.as_mut_slice()[..qw_h_lj.len()].copy_from_slice(&qw_h_lj);
        if self.q.qw_atoms.len < qw_atoms.len() {
            self.q.qw_atoms = Shared::new(&self.device, qw_atoms.len().max(1))?;
        }
        self.q.qw_atoms.as_mut_slice()[..qw_atoms.len()].copy_from_slice(&qw_atoms);
        {
            let idx_map = self.q.q_atom_reduce_idx.as_mut_slice();
            idx_map.fill(u16::MAX);
            for (iq, &atom) in qp.iqseq.iter().enumerate() {
                idx_map[atom] = iq as u16;
            }
        }

        let any_h_has_lj = u32::from(qw_qstates.iter().any(|s| s.h_has_lj != 0));
        let qu = QUniforms {
            natom: self.natom as u32,
            n_qp_q: qp_qstates.len() as u32,
            n_qp_partners: qp_partners.len() as u32,
            n_qp_types: n_qp_types as u32,
            n_qw_q: qw_qstates.len() as u32,
            n_qw_waters: self.q.host_qw_waters.len() as u32,
            n_qw_o_sg: 0,
            n_qw_sg: 0,
            n_q_reduce: n_q_reduce as u32,
            n_qw_h_base: 0,
            any_h_has_lj,
            pad0: 0,
        };
        self.q.uni = qu;
        self.q.uniforms.as_mut_slice()[0] = qu;
        self.q.key_neq = Some(key);
        self.q.batch_kind = QKind::Linear;
        self.q.neq_active = true;
        Ok(true)
    }

    fn sync_q_beutler(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        qp: &QPairs,
        nl: &crate::softcore::Nonlinear,
        lambdas: &[f64],
    ) -> Result<bool, String> {
        self.q.active = false;
        self.q.key = None;
        if nl.general || nl.nstates != 2 || lambdas.len() != 2 || qp.iqseq.is_empty() {
            self.q.batch_kind = QKind::None;
            return Ok(false);
        }
        let key = QKeyC1 {
            kind: QKind::Beutler,
            tables_id: sp.tables_id(),
            nat_solute: sp.nat_solute,
            natom: sp.iac.len(),
            geometric: sp.geometric,
            three_atom: sv.three_atom,
            qvdw_flag: qp.qvdw_flag,
            crg_ow: sv.crg_ow.to_bits(),
            crg_hw: sv.crg_hw.to_bits(),
            lambdas: lambdas.iter().map(|v| v.to_bits()).collect(),
            table_lambdas: nl.table_lambdas.clone(),
            list_gen: self.q.list_gen,
        };
        if self.q.key_c1.as_ref() == Some(&key) {
            if self.q.batch_kind != QKind::Beutler {
                self.q.q_out.as_mut_slice().fill([0.0; 8]);
                self.q.q_f_acc.as_mut_slice().fill([0; 6]);
                self.q.batch_kind = QKind::Beutler;
            }
            return Ok(true);
        }

        let nqat = qp.iqseq.len();
        let mut seen_q_atom = vec![false; self.natom];
        for &atom in &qp.iqseq {
            if atom >= self.natom || !sp.is_q[atom] || seen_q_atom[atom] {
                self.q.batch_kind = QKind::None;
                return Ok(false);
            }
            seen_q_atom[atom] = true;
        }
        let natyps = nl.natyps;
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
            qp_partners.push(QpPartner {
                atom: j,
                ctyp: type_map[sp.iac[ju]],
                qj_abs: 0.0,
                pad: 0,
            });
        }
        qp_partners.sort_unstable_by_key(|p| (p.ctyp, p.atom));

        let mut qp_qstates = Vec::new();
        let mut qp_lj = Vec::new();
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
                let rq = if on { nl.q_factor(iq, s) } else { 0.0 };
                let rq2 = f32_chk(rq * rq);
                for &jt in &used_types {
                    let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                    let rlj = if on { nl.rsc_table(iq, jt, s) } else { 0.0 };
                    qp_lj.push(QpLjBeutler {
                        c12: f32_chk(c12),
                        c6: f32_chk(c6),
                        rlj6: f32_chk(rlj.powi(6)),
                        pad: 0.0,
                    });
                }
                q_slots[iq][s] = lj_row;
                qp_qstates.push(QpQStateBeutler {
                    atom: atom as u32,
                    lj_row,
                    q: qcrg,
                    lam: f32_chk(lambdas[s]),
                    rq2,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                });
            }
        }

        let mut qw_qstates = Vec::new();
        let mut qw_h_lj = Vec::new();
        if sv.nwat > 0 && !self.q.host_qw_waters.is_empty() {
            let wp = nl.water_params(qp, sp, sv, lambdas);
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
                    let h_has_lj = u32::from(w[1].c12 != 0.0 || w[1].c6 != 0.0);
                    let slot = qw_qstates.len() as u32;
                    q_slots[iq][2 + s] = slot;
                    qw_h_lj.push(QpLjBeutler {
                        c12: f32_chk(w[1].c12),
                        c6: f32_chk(w[1].c6),
                        rlj6: f32_chk(w[1].rlj.powi(6)),
                        pad: 0.0,
                    });
                    qw_qstates.push(QwQStateBeutler {
                        atom: atom as u32,
                        h_has_lj,
                        lam: f32_chk(lambdas[s]),
                        pad0: 0,
                        o_c12: f32_chk(w[0].c12),
                        o_c6: f32_chk(w[0].c6),
                        o_rlj6: f32_chk(w[0].rlj.powi(6)),
                        o_qq: f32_chk(w[0].qq),
                        o_rq2: f32_chk(w[0].rq * w[0].rq),
                        h_qq: f32_chk(w[1].qq),
                        h_rq2: f32_chk(w[1].rq * w[1].rq),
                        pad1: 0,
                    });
                }
            }
        }

        if !all_finite {
            self.q.batch_kind = QKind::None;
            return Ok(false);
        }

        if nqat >= u16::MAX as usize {
            self.q.batch_kind = QKind::None;
            return Ok(false);
        }
        let mut q_atom_reduce_idx = vec![u16::MAX; self.natom];
        for (iq, &atom) in qp.iqseq.iter().enumerate() {
            q_atom_reduce_idx[atom] = iq as u16;
        }
        let n_q_reduce = q_slots
            .iter()
            .filter(|&&slots| {
                let mut s = slots;
                if qp_partners.is_empty() {
                    s[0] = u32::MAX;
                    s[1] = u32::MAX;
                }
                s != [u32::MAX; 4]
            })
            .count();

        let qw_atoms = if !qw_qstates.is_empty() && !self.q.host_qw_waters.is_empty() {
            self.q.host_qw_waters.clone()
        } else {
            Vec::new()
        };

        self.q.q_out.as_mut_slice().fill([0.0; 8]);
        if self.q.q_f_acc.len < nqat {
            self.q.q_f_acc = Shared::new(&self.device, nqat.max(1))?;
        }
        self.q.q_f_acc.as_mut_slice().fill([0; 6]);
        if self.q.qp_qstates_beutler.len < qp_qstates.len() {
            self.q.qp_qstates_beutler = Shared::new(&self.device, qp_qstates.len().max(1))?;
        }
        self.q.qp_qstates_beutler.as_mut_slice()[..qp_qstates.len()].copy_from_slice(&qp_qstates);
        if self.q.qp_lj_beutler.len < qp_lj.len() {
            self.q.qp_lj_beutler = Shared::new(&self.device, qp_lj.len().max(1))?;
        }
        self.q.qp_lj_beutler.as_mut_slice()[..qp_lj.len()].copy_from_slice(&qp_lj);
        if self.q.qp_partners.len < qp_partners.len() {
            self.q.qp_partners = Shared::new(&self.device, qp_partners.len().max(1))?;
        }
        self.q.qp_partners.as_mut_slice()[..qp_partners.len()].copy_from_slice(&qp_partners);
        if self.q.qw_qstates_beutler.len < qw_qstates.len() {
            self.q.qw_qstates_beutler = Shared::new(&self.device, qw_qstates.len().max(1))?;
            self.q.qw_h_lj_beutler = Shared::new(&self.device, qw_h_lj.len().max(1))?;
        }
        self.q.qw_qstates_beutler.as_mut_slice()[..qw_qstates.len()].copy_from_slice(&qw_qstates);
        self.q.qw_h_lj_beutler.as_mut_slice()[..qw_h_lj.len()].copy_from_slice(&qw_h_lj);
        if self.q.qw_atoms.len < qw_atoms.len() {
            self.q.qw_atoms = Shared::new(&self.device, qw_atoms.len().max(1))?;
        }
        self.q.qw_atoms.as_mut_slice()[..qw_atoms.len()].copy_from_slice(&qw_atoms);
        self.q
            .q_atom_reduce_idx
            .as_mut_slice()
            .copy_from_slice(&q_atom_reduce_idx);

        let any_h_has_lj = u32::from(qw_qstates.iter().any(|s| s.h_has_lj != 0));
        let qu = QUniforms {
            natom: self.natom as u32,
            n_qp_q: qp_qstates.len() as u32,
            n_qp_partners: qp_partners.len() as u32,
            n_qp_types: n_qp_types as u32,
            n_qw_q: qw_qstates.len() as u32,
            n_qw_waters: self.q.host_qw_waters.len() as u32,
            n_qw_o_sg: 0,
            n_qw_sg: 0,
            n_q_reduce: n_q_reduce as u32,
            n_qw_h_base: 0,
            any_h_has_lj,
            pad0: 0,
        };
        self.q.uni = qu;
        self.q.uniforms.as_mut_slice()[0] = qu;
        self.q.key_c1 = Some(key);
        self.q.batch_kind = QKind::Beutler;
        Ok(true)
    }

    fn sync_q_linear(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        qp: &QPairs,
        lambdas: &[f64],
    ) -> Result<bool, String> {
        self.q.active = false;
        self.q.key = None;
        let ns = qp.nstates;
        if !(1..=MAX_STATES).contains(&ns) || lambdas.len() != ns || qp.iqseq.is_empty() {
            self.q.batch_kind = QKind::None;
            return Ok(false);
        }
        let key = QKeyC1 {
            kind: QKind::Linear,
            tables_id: sp.tables_id(),
            nat_solute: sp.nat_solute,
            natom: sp.iac.len(),
            geometric: sp.geometric,
            three_atom: sv.three_atom,
            qvdw_flag: qp.qvdw_flag,
            crg_ow: sv.crg_ow.to_bits(),
            crg_hw: sv.crg_hw.to_bits(),
            lambdas: lambdas.iter().map(|v| v.to_bits()).collect(),
            table_lambdas: Vec::new(),
            list_gen: self.q.list_gen,
        };
        if self.q.key_c1.as_ref() == Some(&key) {
            if self.q.batch_kind != QKind::Linear {
                self.q.q_out.as_mut_slice().fill([0.0; 8]);
                self.q.q_f_acc.as_mut_slice().fill([0; 6]);
                self.q.batch_kind = QKind::Linear;
            }
            return Ok(true);
        }

        let nqat = qp.iqseq.len();
        let mut seen_q_atom = vec![false; self.natom];
        for &atom in &qp.iqseq {
            if atom >= self.natom || !sp.is_q[atom] || seen_q_atom[atom] {
                self.q.batch_kind = QKind::None;
                return Ok(false);
            }
            seen_q_atom[atom] = true;
        }
        let natyps = qp.natyps;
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
            qp_partners.push(QpPartner {
                atom: j,
                ctyp: type_map[sp.iac[j as usize]],
                qj_abs: 0.0,
                pad: 0,
            });
        }
        qp_partners.sort_unstable_by_key(|p| (p.ctyp, p.atom));
        qp_partners.sort_unstable_by_key(|p| (p.ctyp, p.atom));

        let mut qp_qstates = Vec::new();
        let mut qp_lj = Vec::new();
        let mut q_slots_2 = if ns == 2 {
            vec![[u32::MAX; 4]; nqat]
        } else {
            Vec::new()
        };
        let mut q_slots_multi: Vec<Vec<u32>> = if ns != 2 {
            vec![Vec::new(); nqat]
        } else {
            Vec::new()
        };
        for iq in 0..nqat {
            let atom = qp.iqseq[iq];
            for s in 0..ns {
                if lambdas[s] == 0.0 {
                    continue;
                }
                let state = qp.state(iq, s);
                let any_lj = used_types.iter().any(|&jt| {
                    let [a, b] = if qp.qvdw_flag {
                        qp.q_lj(state.typ, jt as u32, 1)
                    } else {
                        sp.mixed(state.typ, jt as u32, 1)
                    };
                    a != 0.0 || b != 0.0
                });
                if state.crg == 0.0 && !any_lj {
                    continue;
                }
                let lj_row = qp_qstates.len() as u32;
                for &jt in &used_types {
                    let ([a, b], sc) = if qp.qvdw_flag {
                        (qp.q_lj(state.typ, jt as u32, 1), qp.sc(iq, jt, s))
                    } else {
                        (sp.mixed(state.typ, jt as u32, 1), 0.0)
                    };
                    qp_lj.push(QpLjLinear {
                        c12: f32_chk(a),
                        c6: f32_chk(b),
                        sc: f32_chk(sc),
                        pad: 0.0,
                    });
                }
                if ns == 2 {
                    q_slots_2[iq][s] = lj_row;
                } else {
                    q_slots_multi[iq].push(lj_row);
                }
                qp_qstates.push(QpQStateLinear {
                    atom: atom as u32,
                    lj_row,
                    q: state.crg,
                    lam: f32_chk(lambdas[s]),
                });
            }
        }

        let mut qw_qstates = Vec::new();
        let mut qw_h_lj = Vec::new();
        if sv.nwat > 0 && !self.q.host_qw_waters.is_empty() {
            let ns_sol = sp.nat_solute;
            for iq in 0..nqat {
                let atom = qp.iqseq[iq];
                for s in 0..ns {
                    if lambdas[s] == 0.0 {
                        continue;
                    }
                    let qcrg = qp.state(iq, s).crg;
                    let (o_lj, h_lj, o_qq, h_qq) = if !sp.geometric {
                        let w = qp.water_params(iq, s);
                        let o = if qp.qvdw_flag {
                            w[0]
                        } else {
                            [w[0][0], w[0][1], 0.0]
                        };
                        let h = if qp.qvdw_flag {
                            w[1]
                        } else {
                            [w[1][0], w[1][1], 0.0]
                        };
                        (
                            o,
                            h,
                            f64::from(sv.crg_ow * qcrg),
                            f64::from(sv.crg_hw * qcrg),
                        )
                    } else if !sv.three_atom {
                        let w0 = if qp.qvdw_flag {
                            qp.water_params(iq, s)[0]
                        } else {
                            let p = qp.water_params(iq, 0)[0];
                            [p[0], p[1], 0.0]
                        };
                        (
                            w0,
                            [0.0; 3],
                            f64::from(sv.crg_ow * qcrg),
                            f64::from(sv.crg_hw * qcrg),
                        )
                    } else {
                        let q_sites = [sp.crg[ns_sol], sp.crg[ns_sol + 1], sp.crg[ns_sol + 2]];
                        let w = if qp.qvdw_flag {
                            *qp.water_params(iq, s)
                        } else {
                            let p = qp.water_params(iq, 0);
                            [
                                [p[0][0], p[0][1], 0.0],
                                [p[1][0], p[1][1], 0.0],
                                [p[2][0], p[2][1], 0.0],
                            ]
                        };
                        if q_sites[1] != q_sites[2] || w[1] != w[2] {
                            self.q.batch_kind = QKind::None;
                            return Ok(false);
                        }
                        (
                            w[0],
                            w[1],
                            f64::from(q_sites[0] * qcrg),
                            f64::from(q_sites[1] * qcrg),
                        )
                    };
                    if o_lj[0] == 0.0
                        && o_lj[1] == 0.0
                        && h_lj[0] == 0.0
                        && h_lj[1] == 0.0
                        && o_qq == 0.0
                        && h_qq == 0.0
                    {
                        continue;
                    }
                    let h_has_lj = u32::from(h_lj[0] != 0.0 || h_lj[1] != 0.0);
                    let slot = qw_qstates.len() as u32;
                    if ns == 2 {
                        q_slots_2[iq][2 + s] = slot;
                    } else {
                        q_slots_multi[iq].push(slot | 0x8000_0000u32);
                    }
                    qw_h_lj.push(QpLjLinear {
                        c12: f32_chk(h_lj[0]),
                        c6: f32_chk(h_lj[1]),
                        sc: f32_chk(h_lj[2]),
                        pad: 0.0,
                    });
                    qw_qstates.push(QwQStateLinear {
                        atom: atom as u32,
                        h_has_lj,
                        lam: f32_chk(lambdas[s]),
                        pad0: 0,
                        o_c12: f32_chk(o_lj[0]),
                        o_c6: f32_chk(o_lj[1]),
                        o_sc: f32_chk(o_lj[2]),
                        o_qq: f32_chk(o_qq),
                        h_qq: f32_chk(h_qq),
                        pad1: 0,
                        pad2: 0,
                        pad3: 0,
                    });
                }
            }
        }

        if !all_finite {
            self.q.batch_kind = QKind::None;
            return Ok(false);
        }

        if nqat >= u16::MAX as usize {
            self.q.batch_kind = QKind::None;
            return Ok(false);
        }
        let mut q_atom_reduce_idx = vec![u16::MAX; self.natom];
        for (iq, &atom) in qp.iqseq.iter().enumerate() {
            q_atom_reduce_idx[atom] = iq as u16;
        }
        let n_q_reduce = if ns == 2 {
            q_slots_2
                .iter()
                .filter(|&&slots| {
                    let mut s = slots;
                    if qp_partners.is_empty() {
                        s[0] = u32::MAX;
                        s[1] = u32::MAX;
                    }
                    s != [u32::MAX; 4]
                })
                .count()
        } else {
            q_slots_multi.iter().filter(|v| !v.is_empty()).count()
        };

        let qw_atoms = if !qw_qstates.is_empty() && !self.q.host_qw_waters.is_empty() {
            self.q.host_qw_waters.clone()
        } else {
            Vec::new()
        };

        self.q.q_out.as_mut_slice().fill([0.0; 8]);
        if self.q.q_f_acc.len < nqat {
            self.q.q_f_acc = Shared::new(&self.device, nqat.max(1))?;
        }
        self.q.q_f_acc.as_mut_slice().fill([0; 6]);
        if self.q.qp_qstates_linear.len < qp_qstates.len() {
            self.q.qp_qstates_linear = Shared::new(&self.device, qp_qstates.len().max(1))?;
        }
        self.q.qp_qstates_linear.as_mut_slice()[..qp_qstates.len()].copy_from_slice(&qp_qstates);
        if self.q.qp_lj_linear.len < qp_lj.len() {
            self.q.qp_lj_linear = Shared::new(&self.device, qp_lj.len().max(1))?;
        }
        self.q.qp_lj_linear.as_mut_slice()[..qp_lj.len()].copy_from_slice(&qp_lj);
        if self.q.qp_partners.len < qp_partners.len() {
            self.q.qp_partners = Shared::new(&self.device, qp_partners.len().max(1))?;
        }
        self.q.qp_partners.as_mut_slice()[..qp_partners.len()].copy_from_slice(&qp_partners);
        if self.q.qw_qstates_linear.len < qw_qstates.len() {
            self.q.qw_qstates_linear = Shared::new(&self.device, qw_qstates.len().max(1))?;
            self.q.qw_h_lj_linear = Shared::new(&self.device, qw_h_lj.len().max(1))?;
        }
        self.q.qw_qstates_linear.as_mut_slice()[..qw_qstates.len()].copy_from_slice(&qw_qstates);
        self.q.qw_h_lj_linear.as_mut_slice()[..qw_h_lj.len()].copy_from_slice(&qw_h_lj);
        if self.q.qw_atoms.len < qw_atoms.len() {
            self.q.qw_atoms = Shared::new(&self.device, qw_atoms.len().max(1))?;
        }
        self.q.qw_atoms.as_mut_slice()[..qw_atoms.len()].copy_from_slice(&qw_atoms);
        self.q
            .q_atom_reduce_idx
            .as_mut_slice()
            .copy_from_slice(&q_atom_reduce_idx);

        let any_h_has_lj = u32::from(qw_qstates.iter().any(|s| s.h_has_lj != 0));
        let qu = QUniforms {
            natom: self.natom as u32,
            n_qp_q: qp_qstates.len() as u32,
            n_qp_partners: qp_partners.len() as u32,
            n_qp_types: n_qp_types as u32,
            n_qw_q: qw_qstates.len() as u32,
            n_qw_waters: self.q.host_qw_waters.len() as u32,
            n_qw_o_sg: 0,
            n_qw_sg: 0,
            n_q_reduce: n_q_reduce as u32,
            n_qw_h_base: 0,
            any_h_has_lj,
            pad0: 0,
        };
        self.q.uni = qu;
        self.q.uniforms.as_mut_slice()[0] = qu;
        self.q.key_c1 = Some(key);
        self.q.batch_kind = QKind::Linear;
        Ok(true)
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
        if self.tile.active {
            let p_a4 = self.tile.p_a4.as_mut_slice();
            for (p, &a) in self.tile.host_packed_to_atom.iter().enumerate() {
                p_a4[p] = f4_main[a as usize];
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
            let n_qp_tg = (qu.n_qp_partners as usize).div_ceil(64);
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
                // SAFETY: bindings 0..7 of `qp_forces_gapsys`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(n_qp_tg), size(64));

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
                // SAFETY: bindings 0..7 of `qp_q_forces_gapsys`, offset 0, buffers owned by `self`.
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
                // SAFETY: bindings 0..7 of `qw_forces_gapsys`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(qu.n_qw_sg as usize), size(64));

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
                // SAFETY: bindings 0..7 of `qw_q_forces_gapsys`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(qu.n_qw_q as usize), size(128));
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

    /// Phase 1 single-pass Q-pair dispatch for NEQ GPU-resident batches (Gapsys
    /// or linear, reading per-step `NeqStepSlot` at `neq_offset`). Writes non-Q
    /// partner/water forces to `q_out` and accumulates Q-atom reaction forces
    /// directly into `q_f_acc`/`f_acc` at exact 64-bit fixed-point precision
    /// (`q_active = 2`, no Phase 2 pass).
    #[allow(unsafe_code)]
    fn encode_q_phase1_batch_neq(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        neq_offset: usize,
    ) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let qu = self.q.uni;
        match self.q.batch_kind {
            QKind::Gapsys => {
                if qu.n_qp_q > 0 && qu.n_qp_partners > 0 {
                    encoder.setComputePipelineState(&self.q.qp_gapsys_neq_1pass_pipe);
                    for (index, buffer) in [
                        &self.atoms.buf,
                        &self.q.qp_qstates_gapsys_neq.buf,
                        &self.q.qp_lj2_gapsys_neq.buf,
                        &self.q.qp_lj_gapsys_neq.buf,
                        &self.q.qp_partners.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..11 of `qp_forces_gapsys_neq_1pass`, offset 0,
                        // buffers owned by `self`. Partner indices validated `< natom` and non-Q;
                        // writes disjoint partner slots of `q_out` and accumulates Q-atom
                        // reaction forces into `q_f_acc`/`f_acc`.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    // SAFETY: binding 11 (`NeqStepSlot`), 256-byte aligned offset into `step_neq_unis`.
                    unsafe {
                        encoder.setBuffer_offset_atIndex(
                            Some(&self.resident.step_neq_unis.buf),
                            neq_offset,
                            11,
                        );
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qp_partners as usize).div_ceil(64)),
                        size(128),
                    );
                }
                if qu.n_qw_q > 0 && qu.n_qw_waters > 0 {
                    encoder.setComputePipelineState(&self.q.qw_gapsys_neq_1pass_pipe);
                    for (index, buffer) in [
                        &self.atoms.buf,
                        &self.q.qw_qstates_gapsys_neq.buf,
                        &self.q.qw_h_lj_gapsys_neq.buf,
                        &self.q.qw_atoms.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..10 of `qw_forces_gapsys_neq_1pass`, offset 0,
                        // buffers owned by `self`. `qw_atoms[..n_qw_waters]` holds validated
                        // non-Q water oxygen indices; writes disjoint water slots of `q_out`
                        // and accumulates Q-atom reaction forces into `q_f_acc`/`f_acc`.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    // SAFETY: binding 10 (`NeqStepSlot`), 256-byte aligned offset into `step_neq_unis`.
                    unsafe {
                        encoder.setBuffer_offset_atIndex(
                            Some(&self.resident.step_neq_unis.buf),
                            neq_offset,
                            10,
                        );
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qw_waters as usize).div_ceil(32)),
                        size(128),
                    );
                }
            }
            QKind::Linear => {
                if qu.n_qp_q > 0 && qu.n_qp_partners > 0 {
                    encoder.setComputePipelineState(&self.q.qp_linear_neq_1pass_pipe);
                    for (index, buffer) in [
                        &self.atoms_f4.buf,
                        &self.atoms.buf,
                        &self.q.qp_qstates_linear_neq.buf,
                        &self.q.qp_lj_linear.buf,
                        &self.q.qp_partners.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..11 of `qp_forces_linear_neq_1pass`, offset 0,
                        // buffers owned by `self`. Writes disjoint partner slots of `q_out`
                        // and accumulates Q-atom forces in `q_f_acc`/`f_acc`.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    // SAFETY: binding 11 (`NeqStepSlot`), 256-byte aligned offset into `step_neq_unis`.
                    unsafe {
                        encoder.setBuffer_offset_atIndex(
                            Some(&self.resident.step_neq_unis.buf),
                            neq_offset,
                            11,
                        );
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qp_partners as usize).div_ceil(64)),
                        size(128),
                    );
                }
                if qu.n_qw_q > 0 && qu.n_qw_waters > 0 {
                    encoder.setComputePipelineState(&self.q.qw_linear_neq_1pass_pipe);
                    for (index, buffer) in [
                        &self.atoms_f4.buf,
                        &self.atoms.buf,
                        &self.q.qw_qstates_linear_neq.buf,
                        &self.q.qw_h_lj_linear.buf,
                        &self.q.qw_atoms.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..11 of `qw_forces_linear_neq_1pass`, offset 0,
                        // buffers owned by `self`. Writes disjoint water slots of `q_out`
                        // and accumulates Q-atom forces in `q_f_acc`/`f_acc`.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    // SAFETY: binding 11 (`NeqStepSlot`), 256-byte aligned offset into `step_neq_unis`.
                    unsafe {
                        encoder.setBuffer_offset_atIndex(
                            Some(&self.resident.step_neq_unis.buf),
                            neq_offset,
                            11,
                        );
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qw_waters as usize).div_ceil(32)),
                        size(128),
                    );
                }
            }
            _ => {}
        }
    }

    /// Phase 1 single-pass Q-pair dispatch for GPU-resident batches and full-step
    /// evaluation (Gapsys, Beutler, or linear, any `nstates >= 2`). Writes
    /// non-Q partner/water forces to `q_out` and accumulates Q-atom forces directly
    /// into `q_f_acc`/`f_acc` at exact 64-bit fixed-point precision (no Phase 2 pass).
    #[allow(unsafe_code)]
    fn encode_q_phase1_batch(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let qu = self.q.uni;
        match self.q.batch_kind {
            QKind::None => {}
            QKind::Gapsys => {
                if qu.n_qp_q > 0 && qu.n_qp_partners > 0 {
                    encoder.setComputePipelineState(&self.q.qp_1pass_pipe);
                    for (index, buffer) in [
                        &self.atoms.buf,
                        &self.q.qp_qstates.buf,
                        &self.q.qp_lj2.buf,
                        &self.q.qp_rsoft2.buf,
                        &self.q.qp_lj.buf,
                        &self.q.qp_soft.buf,
                        &self.q.qp_partners.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..13 of `qp_forces_gapsys_1pass`, offset 0,
                        // buffers owned by `self`. Partner indices validated `< natom`
                        // and non-Q; writes disjoint partner slots of `q_out` and
                        // accumulates Q-atom reaction forces into `q_f_acc`/`f_acc`.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qp_partners as usize).div_ceil(64)),
                        size(128),
                    );
                }
                if qu.n_qw_q > 0 && qu.n_qw_waters > 0 {
                    encoder.setComputePipelineState(&self.q.qw_1pass_pipe);
                    for (index, buffer) in [
                        &self.atoms.buf,
                        &self.q.qw_qstates.buf,
                        &self.q.qw_h_lj.buf,
                        &self.q.qw_h_soft.buf,
                        &self.q.qw_atoms.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..11 of `qw_forces_gapsys_1pass`, offset 0,
                        // buffers owned by `self`. `qw_atoms[..n_qw_waters]` holds
                        // validated non-Q water oxygen indices; writes disjoint
                        // `(o, o+1, o+2)` slots of `q_out` and accumulates Q-atom
                        // reaction forces into `q_f_acc`/`f_acc`.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qw_waters as usize).div_ceil(32)),
                        size(128),
                    );
                }
            }
            QKind::Beutler | QKind::Linear => {
                let is_beutler = self.q.batch_kind == QKind::Beutler;
                if qu.n_qp_q > 0 && qu.n_qp_partners > 0 {
                    let (qp_pipe, qs_buf, lj_buf) = if is_beutler {
                        (
                            &self.q.qp_beutler_1pass_pipe,
                            &self.q.qp_qstates_beutler.buf,
                            &self.q.qp_lj_beutler.buf,
                        )
                    } else {
                        (
                            &self.q.qp_linear_1pass_pipe,
                            &self.q.qp_qstates_linear.buf,
                            &self.q.qp_lj_linear.buf,
                        )
                    };
                    encoder.setComputePipelineState(qp_pipe);
                    for (index, buffer) in [
                        &self.atoms_f4.buf,
                        &self.atoms.buf,
                        qs_buf,
                        lj_buf,
                        &self.q.qp_partners.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..11 of `qp_forces_beutler_1pass`/
                        // `qp_forces_linear_1pass`, offset 0, buffers owned by `self`.
                        // Partner indices validated `< natom` and non-Q; writes disjoint
                        // partner slots of `q_out` and accumulates Q-atom forces in `q_f_acc`/`f_acc`.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qp_partners as usize).div_ceil(64)),
                        size(128),
                    );
                }
                if qu.n_qw_q > 0 && qu.n_qw_waters > 0 {
                    let (qw_pipe, qs_buf, h_lj_buf) = if is_beutler {
                        (
                            &self.q.qw_beutler_1pass_pipe,
                            &self.q.qw_qstates_beutler.buf,
                            &self.q.qw_h_lj_beutler.buf,
                        )
                    } else {
                        (
                            &self.q.qw_linear_1pass_pipe,
                            &self.q.qw_qstates_linear.buf,
                            &self.q.qw_h_lj_linear.buf,
                        )
                    };
                    encoder.setComputePipelineState(qw_pipe);
                    for (index, buffer) in [
                        &self.atoms_f4.buf,
                        &self.atoms.buf,
                        qs_buf,
                        h_lj_buf,
                        &self.q.qw_atoms.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..11 of `qw_forces_beutler_1pass`/
                        // `qw_forces_linear_1pass`, offset 0, buffers owned by `self`.
                        // `qw_atoms[..n_qw_waters]` holds validated non-Q water oxygen
                        // indices; writes disjoint water slots of `q_out` and accumulates
                        // Q-atom forces in `q_f_acc`/`f_acc`.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qw_waters as usize).div_ceil(32)),
                        size(128),
                    );
                }
            }
        }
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

    /// A priori f64 bound quantities (`S_k`, `Σ 2t²`, and soft-core pair-state
    /// count) over the GPU's Q-pair terms (Gapsys, Beutler, or linear) at `x`
    /// (`docs/metal-12x.md`, C1 validation).
    pub fn q_reference_c1(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &Solvent,
        lambdas: &[f64],
        x: &[f64],
    ) -> QReference {
        if let Some(nl) = qp.nonlinear.as_deref()
            && matches!(nl.method, SoftcoreMethod::Gapsys { .. })
        {
            return self.q_reference(qp, sp, sv, lambdas, x);
        }
        let mut qr = QReference {
            abs: vec![0.0; 3 * self.natom],
            squares: 0.0,
            soft_count: 0,
        };
        let x3 = x.as_chunks::<3>().0;
        let nqat = qp.iqseq.len();
        let ns = lambdas.len();

        if let Some(nl) = qp.nonlinear.as_deref() {
            let SoftcoreMethod::Beutler { .. } = nl.method else {
                return qr;
            };
            let mut accum =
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
                    let r4 = r2 * r2;
                    let d_lj = r4 * r2 + rlj.powi(6);
                    let d_q = r2 + rq * rq;
                    if rlj > 0.0 || rq > 0.0 {
                        qr.soft_count += 1;
                    }
                    let f_el = if qq == 0.0 || d_q <= 0.0 {
                        0.0
                    } else {
                        qq.abs() / (d_q * d_q.sqrt())
                    };
                    let (f_rep, f_att) = if (c12 == 0.0 && c6 == 0.0) || d_lj <= 0.0 {
                        (0.0, 0.0)
                    } else {
                        let inv = 1.0 / d_lj;
                        (
                            12.0 * c12.abs() * r4 * inv * inv * inv,
                            6.0 * c6.abs() * r4 * inv * inv,
                        )
                    };
                    let mag = lam * (f_el + f_rep + f_att);
                    for c in 0..3 {
                        let t = mag * dx[c].abs();
                        qr.abs[3 * i + c] += t;
                        qr.abs[3 * j + c] += t;
                        qr.squares += 2.0 * t * t;
                    }
                };
            for &j_u32 in &self.q.host_qp_partners {
                let j = j_u32 as usize;
                let jt = sp.iac[j];
                let crg_j = sp.atoms[j].crg;
                for iq in 0..nqat {
                    let i = qp.iqseq[iq];
                    for s in 0..ns {
                        let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                        let qq = f64::from(qp.qcrg[iq][s] * crg_j);
                        let (rlj, rq) = if nl.enabled[iq][s] {
                            (nl.rsc_table(iq, jt, s), nl.q_factor(iq, s))
                        } else {
                            (0.0, 0.0)
                        };
                        accum(i, j, lambdas[s], c12, c6, rlj, qq, rq);
                    }
                }
            }
            if sv.nwat > 0 && !self.q.host_qw_waters.is_empty() {
                let wp = nl.water_params(qp, sp, sv, lambdas);
                for &o_u32 in &self.q.host_qw_waters {
                    let o = o_u32 as usize;
                    for iq in 0..nqat {
                        let i = qp.iqseq[iq];
                        for s in 0..ns {
                            let w = &wp[iq * ns + s];
                            accum(
                                i, o, lambdas[s], w[0].c12, w[0].c6, w[0].rlj, w[0].qq, w[0].rq,
                            );
                            for h in [o + 1, o + 2] {
                                accum(
                                    i, h, lambdas[s], w[1].c12, w[1].c6, w[1].rlj, w[1].qq, w[1].rq,
                                );
                            }
                        }
                    }
                }
            }
            return qr;
        }

        // Linear (plain LJ/Coulomb + per-pair softcore table `sc`).
        let mut accum_lin = |i: usize, j: usize, lam: f64, c12: f64, c6: f64, sc: f64, qq: f64| {
            if lam == 0.0 || (c12 == 0.0 && c6 == 0.0 && qq == 0.0) {
                return;
            }
            let dx = [
                x3[j][0] - x3[i][0],
                x3[j][1] - x3[i][1],
                x3[j][2] - x3[i][2],
            ];
            let r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            if !r2.is_finite() || r2 <= 0.0 {
                return;
            }
            if sc > 0.0 && (c12 != 0.0 || c6 != 0.0) {
                qr.soft_count += 1;
            }
            let r = r2.sqrt();
            let f_el = if qq == 0.0 { 0.0 } else { qq.abs() / (r * r2) };
            let (f_rep, f_att) = if c12 == 0.0 && c6 == 0.0 {
                (0.0, 0.0)
            } else {
                let r4 = r2 * r2;
                let inv = 1.0 / (r4 * r2 + sc);
                (
                    12.0 * c12.abs() * r4 * inv * inv * inv,
                    6.0 * c6.abs() * r4 * inv * inv,
                )
            };
            let mag = lam * (f_el + f_rep + f_att);
            for c in 0..3 {
                let t = mag * dx[c].abs();
                qr.abs[3 * i + c] += t;
                qr.abs[3 * j + c] += t;
                qr.squares += 2.0 * t * t;
            }
        };
        for &j_u32 in &self.q.host_qp_partners {
            let j = j_u32 as usize;
            let jt = sp.iac[j];
            let crg_j = sp.atoms[j].crg;
            for iq in 0..nqat {
                let i = qp.iqseq[iq];
                for s in 0..ns {
                    let st = qp.state(iq, s);
                    let ([a, b], sc) = if qp.qvdw_flag {
                        (qp.q_lj(st.typ, jt as u32, 1), qp.sc(iq, jt, s))
                    } else {
                        (sp.mixed(st.typ, jt as u32, 1), 0.0)
                    };
                    let qq = f64::from(st.crg) * f64::from(crg_j);
                    accum_lin(i, j, lambdas[s], a, b, sc, qq);
                }
            }
        }
        if sv.nwat > 0 && !self.q.host_qw_waters.is_empty() {
            let ns_sol = sp.nat_solute;
            for &o_u32 in &self.q.host_qw_waters {
                let o = o_u32 as usize;
                for iq in 0..nqat {
                    let i = qp.iqseq[iq];
                    for s in 0..ns {
                        let qcrg = qp.state(iq, s).crg;
                        let (o_lj, h_lj, o_qq, h_qq) = if !sp.geometric {
                            let w = qp.water_params(iq, s);
                            let ol = if qp.qvdw_flag {
                                w[0]
                            } else {
                                [w[0][0], w[0][1], 0.0]
                            };
                            let hl = if qp.qvdw_flag {
                                w[1]
                            } else {
                                [w[1][0], w[1][1], 0.0]
                            };
                            (
                                ol,
                                hl,
                                f64::from(sv.crg_ow * qcrg),
                                f64::from(sv.crg_hw * qcrg),
                            )
                        } else if !sv.three_atom {
                            let w0 = if qp.qvdw_flag {
                                qp.water_params(iq, s)[0]
                            } else {
                                let p = qp.water_params(iq, 0)[0];
                                [p[0], p[1], 0.0]
                            };
                            (
                                w0,
                                [0.0; 3],
                                f64::from(sv.crg_ow * qcrg),
                                f64::from(sv.crg_hw * qcrg),
                            )
                        } else {
                            let w = if qp.qvdw_flag {
                                *qp.water_params(iq, s)
                            } else {
                                let p = qp.water_params(iq, 0);
                                [
                                    [p[0][0], p[0][1], 0.0],
                                    [p[1][0], p[1][1], 0.0],
                                    [p[2][0], p[2][1], 0.0],
                                ]
                            };
                            (
                                w[0],
                                w[1],
                                f64::from(sp.crg[ns_sol] * qcrg),
                                f64::from(sp.crg[ns_sol + 1] * qcrg),
                            )
                        };
                        accum_lin(i, o, lambdas[s], o_lj[0], o_lj[1], o_lj[2], o_qq);
                        for h in [o + 1, o + 2] {
                            accum_lin(i, h, lambdas[s], h_lj[0], h_lj[1], h_lj[2], h_qq);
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
        self.build_tile_lists_cpu(pairs, pw, ww);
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
        if self.use_tile_pairs() {
            self.encode_pair_forces_tile(&encoder, energies);
        } else {
            self.encode_pair_forces(&encoder, energies, true);
        }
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
            self.sync_tile_topology(sp, sv)?;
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
        let mut sol_nonq_group = Vec::with_capacity(ns);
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
            sol_nonq_group.resize(sol_group_nonq.len(), g as u16);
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
        if self.lists.sol_group_f4.len < sol_group_atoms.len() {
            self.lists.sol_group_f4 = Shared::new(&self.device, sol_group_atoms.len().max(1))?;
        }
        upload_u32(&mut self.lists.sol_group_nonq, &sol_group_nonq)?;
        if self.lists.sol_nonq_group.len < sol_nonq_group.len() {
            self.lists.sol_nonq_group = Shared::new(&self.device, sol_nonq_group.len().max(1))?;
        }
        self.lists.sol_nonq_group.as_mut_slice()[..sol_nonq_group.len()]
            .copy_from_slice(&sol_nonq_group);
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
        self.sync_tile_topology(sp, sv)?;
        Ok(true)
    }

    /// Builds static 16-atom solute chunks, sparse special-tile masks (diagonal,
    /// exclusions, 1-4, `lj2`), and inline LJ / water-O parameter tables for
    /// Stage 2 half-list pair evaluation (`pair_tile.metal`).
    fn sync_tile_topology(&mut self, sp: &SolutePairs, sv: &Solvent) -> Result<(), String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: tile topology changed during a GPU pass"
        );
        let n = self.natom;
        let ns = self.nat_solute;
        let nwat = sv.nwat;
        let ncgp_sol = sp.ncgp_solute;
        let ng_total = sp.groups.len();
        let ntypes = sp.avdw.len();
        if let Some(k) = &self.tile.key
            && k.tables_id == sp.tables_id()
            && k.natom == n
            && k.nat_solute == ns
            && k.nwat == nwat
            && k.ncgp_solute == ncgp_sol
            && k.ng_total == ng_total
            && k.ntypes == ntypes
            && k.switch_atoms == sp.switch_atoms
            && k.geometric == sp.geometric
            && k.spc_water_zero_h_lj == self.uni.spc_water_zero_h_lj
            && k.el14 == sp.el14_scale.to_bits()
            && k.excl == sp.excl
            && k.is_q == sp.is_q
            && k.ljcod == sp.ljcod
        {
            if self.tile.uni.neigh_capacity != self.neigh.len as u32 {
                self.tile.uni.neigh_capacity = self.neigh.len as u32;
                self.tile.uniforms.as_mut_slice()[0] = self.tile.uni;
            }
            return Ok(());
        }
        let key = TileTopoKey {
            tables_id: sp.tables_id(),
            natom: n,
            nat_solute: ns,
            nwat,
            ncgp_solute: ncgp_sol,
            ng_total,
            ntypes,
            switch_atoms: sp.switch_atoms,
            geometric: sp.geometric,
            spc_water_zero_h_lj: self.uni.spc_water_zero_h_lj,
            el14: sp.el14_scale.to_bits(),
            excl: sp.excl.clone(),
            is_q: sp.is_q.clone(),
            ljcod: sp.ljcod.clone(),
        };
        let fail = |this: &mut Self, key: TileTopoKey| -> Result<(), String> {
            this.tile.active = false;
            this.tile.lists_valid = false;
            this.tile.key = Some(key);
            Ok(())
        };
        if self.uni.spc_water_zero_h_lj == 0
            || sp.switch_atoms
            || sp.iac.len() != n
            || sp.crg.len() != n
            || sp.atoms.len() != n
            || sv.nat_solute != ns
            || n != ns + 3 * nwat
            || nwat == 0
            || nwat > 4096
            || ncgp_sol == 0
            || ncgp_sol > 1024
            || ncgp_sol + nwat != ng_total
            || sp.excl.len() != n
            || sp.is_q.len() != n
        {
            return fail(self, key);
        }
        for w in 0..nwat {
            let o = ns + 3 * w;
            let (_, ref members) = sp.groups[ncgp_sol + w];
            if members.len() != 3 || members[0] != o || members[1] != o + 1 || members[2] != o + 2 {
                return fail(self, key);
            }
        }

        // Pack active non-Q solute atoms contiguously in charge-group order (`0..n_act`).
        let mut group_prange = Vec::with_capacity(ncgp_sol);
        let mut packed_to_atom = Vec::with_capacity(ns);
        let mut packed_to_group = Vec::with_capacity(ns);
        let mut atom_to_packed = vec![u32::MAX; ns];
        let mut host_atom_group = vec![u16::MAX; ns];
        for (g, &(si, ref members)) in sp.groups[..ncgp_sol].iter().enumerate() {
            if members.is_empty() || si >= ns {
                return fail(self, key);
            }
            let p_start = packed_to_atom.len() as u32;
            if !sp.excl[si] {
                let mut nonq = Vec::with_capacity(members.len());
                for &a in members {
                    if a >= ns {
                        return fail(self, key);
                    }
                    if !sp.is_q[a] {
                        nonq.push(a as u32);
                    }
                }
                // Group zero-LJ atoms (e.g. polar hydrogens with `bvdw == 0`) together
                // within each charge group so Phase A and Phase C (`pw`) branches are
                // warp-uniform without breaking per-group contiguity.
                nonq.sort_unstable_by_key(|&a32| {
                    let ti = sp.iac[a32 as usize];
                    let zero_lj = sp.bvdw[ti][0] == 0.0;
                    (zero_lj, a32)
                });
                for a32 in nonq {
                    let a = a32 as usize;
                    if atom_to_packed[a] != u32::MAX {
                        return fail(self, key);
                    }
                    let p = packed_to_atom.len() as u32;
                    atom_to_packed[a] = p;
                    host_atom_group[a] = g as u16;
                    packed_to_atom.push(a32);
                    packed_to_group.push(g as u16);
                }
            }
            group_prange.push([p_start, packed_to_atom.len() as u32]);
        }
        let n_act = packed_to_atom.len();
        if n_act == 0 {
            return fail(self, key);
        }

        // Per-packed-atom inline code-1 LJ, precomputed water-O LJ, and `atom_typ`.
        let nt = self.uni.nt as usize;
        let o_typ = self.params[ns][0].1 as usize;
        let o_iac = sp.iac[ns];
        let mut p_lj = Vec::with_capacity(n_act);
        let mut p_pwo = Vec::with_capacity(n_act);
        let mut p_typ = Vec::with_capacity(n_act);
        for &a32 in &packed_to_atom {
            let i = a32 as usize;
            let ti = sp.iac[i];
            let (a0, b0) = (sp.avdw[ti][0] as f32, sp.bvdw[ti][0] as f32);
            if !a0.is_finite() || !b0.is_finite() {
                return fail(self, key);
            }
            p_lj.push([a0, b0]);
            let ptyp = self.params[i][0].1 as usize;
            p_typ.push(ptyp as u16);
            let code_o = sp.ljcod[ti][o_iac];
            if code_o != 1 && code_o != 2 {
                return fail(self, key);
            }
            let idx_o = (ptyp * nt + o_typ) * 3 + usize::from(code_o - 1);
            let cc = self.lj64[idx_o];
            let (c12, c6) = (cc[0] as f32, cc[1] as f32);
            if !c12.is_finite() || !c6.is_finite() {
                return fail(self, key);
            }
            p_pwo.push([c12, c6]);
        }

        let q_ow = self.params[ns][0].0;
        let q_h1w = self.params[ns + 1][0].0;
        let q_h2w = self.params[ns + 2][0].0;
        let qbo = self.params[ns][1].0;
        let qbh1 = self.params[ns + 1][1].0;
        let qbh2 = self.params[ns + 2][1].0;
        let o_ww_typ = self.params[ns][1].1 as usize;
        let ww_idx = self.uni.ww_base as usize + o_ww_typ * self.uni.ww_nt as usize + o_ww_typ;
        let cc_oo_x = self.lj64[ww_idx][0] as f32;
        let cc_oo_y = self.lj64[ww_idx][1] as f32;
        let qq_oo = qbo * qbo;
        let qq_oh1 = qbo * qbh1;
        let qq_oh2 = qbo * qbh2;
        let qq_h1h1 = qbh1 * qbh1;
        let qq_h1h2 = qbh1 * qbh2;
        let qq_h2h2 = qbh2 * qbh2;
        if ![
            q_ow,
            q_h1w,
            q_h2w,
            cc_oo_x,
            cc_oo_y,
            qq_oo,
            qq_oh1,
            qq_oh2,
            qq_h1h1,
            qq_h1h2,
            qq_h2h2,
            self.uni.el14,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return fail(self, key);
        }

        // Build `pp_special_bits` (5.6 KB on thrombin) and packed rel-masks for excl / 1-4 / lj2.
        let pp_words = ncgp_sol.div_ceil(32);
        let pw_words = nwat.div_ceil(32);
        let mut pp_special_bits = vec![0u32; ncgp_sol * pp_words];
        for g in 0..ncgp_sol {
            pp_special_bits[g * pp_words + (g >> 5)] |= 1u32 << (g & 31);
        }
        let mut excl_near = vec![[0u32; 2]; n_act];
        let mut excl_long: Vec<Vec<u32>> = vec![Vec::new(); n_act];
        let mut p14_near = vec![[0u32; 2]; n_act];
        let mut p14_long: Vec<Vec<u32>> = vec![Vec::new(); n_act];
        let mut lj2_near = vec![[0u32; 2]; n_act];
        let mut lj2_long: Vec<Vec<u32>> = vec![Vec::new(); n_act];
        let add_rel = |p: usize,
                       q: usize,
                       near: &mut [[u32; 2]],
                       long: &mut [Vec<u32>],
                       sp_bits: &mut [u32]| {
            let ig = packed_to_group[p] as usize;
            let jg = packed_to_group[q] as usize;
            sp_bits[ig * pp_words + (jg >> 5)] |= 1u32 << (jg & 31);
            sp_bits[jg * pp_words + (ig >> 5)] |= 1u32 << (ig & 31);
            let (lo, hi) = if p < q { (p, q) } else { (q, p) };
            let d = hi - lo;
            if d <= 32 {
                near[lo][1] |= 1u32 << (d - 1);
                near[hi][0] |= 1u32 << (d - 1);
            } else {
                long[lo].push(hi as u32);
                long[hi].push(lo as u32);
            }
        };

        let masks = sp.gpu_excl_and_14();
        for i in 0..ns {
            let p32 = atom_to_packed[i];
            if p32 == u32::MAX {
                continue;
            }
            let p = p32 as usize;
            let mut m_hi = masks.excl_near[i][1];
            while m_hi != 0 {
                let d = m_hi.trailing_zeros() as usize + 1;
                m_hi &= m_hi - 1;
                if i + d < ns {
                    let q32 = atom_to_packed[i + d];
                    if q32 != u32::MAX {
                        add_rel(
                            p,
                            q32 as usize,
                            &mut excl_near,
                            &mut excl_long,
                            &mut pp_special_bits,
                        );
                    }
                }
            }
            let lo = masks.excl_long_offsets[i] as usize;
            let hi = masks.excl_long_offsets[i + 1] as usize;
            for &j32 in &masks.excl_long_partners[lo..hi] {
                let j = j32 as usize;
                if j > i && j < ns {
                    let q32 = atom_to_packed[j];
                    if q32 != u32::MAX {
                        add_rel(
                            p,
                            q32 as usize,
                            &mut excl_near,
                            &mut excl_long,
                            &mut pp_special_bits,
                        );
                    }
                }
            }
            let mut p_hi = masks.p14_near[i][1];
            while p_hi != 0 {
                let d = p_hi.trailing_zeros() as usize + 1;
                p_hi &= p_hi - 1;
                if i + d < ns {
                    let q32 = atom_to_packed[i + d];
                    if q32 != u32::MAX {
                        add_rel(
                            p,
                            q32 as usize,
                            &mut p14_near,
                            &mut p14_long,
                            &mut pp_special_bits,
                        );
                    }
                }
            }
            let plo = masks.p14_long_offsets[i] as usize;
            let phi = masks.p14_long_offsets[i + 1] as usize;
            for &j32 in &masks.p14_long_partners[plo..phi] {
                let j = j32 as usize;
                if j > i && j < ns {
                    let q32 = atom_to_packed[j];
                    if q32 != u32::MAX {
                        add_rel(
                            p,
                            q32 as usize,
                            &mut p14_near,
                            &mut p14_long,
                            &mut pp_special_bits,
                        );
                    }
                }
            }
        }
        let mut any_lj2 = false;
        let has_lj2_type: Vec<bool> = (0..ntypes)
            .map(|ti| (0..ntypes).any(|tj| sp.ljcod[ti][tj] == 2))
            .collect();
        if has_lj2_type.iter().any(|&v| v) {
            let lj2_atoms: Vec<(usize, usize)> = (0..n_act)
                .filter_map(|p| {
                    let ti = sp.iac[packed_to_atom[p] as usize];
                    has_lj2_type[ti].then_some((p, ti))
                })
                .collect();
            for a_idx in 0..lj2_atoms.len() {
                let (pa, ti) = lj2_atoms[a_idx];
                for &(pb, tj) in &lj2_atoms[a_idx + 1..] {
                    if sp.ljcod[ti][tj] == 2 {
                        any_lj2 = true;
                        add_rel(pa, pb, &mut lj2_near, &mut lj2_long, &mut pp_special_bits);
                    }
                }
            }
        }
        let flatten_long = |mut adj: Vec<Vec<u32>>| -> (Vec<u32>, Vec<u32>) {
            let mut off = Vec::with_capacity(adj.len() + 1);
            let mut par = Vec::new();
            for list in &mut adj {
                list.sort_unstable();
                list.dedup();
                off.push(par.len() as u32);
                par.extend_from_slice(list);
            }
            off.push(par.len() as u32);
            (off, par)
        };
        let (excl_long_off, excl_long_par) = flatten_long(excl_long);
        let (p14_long_off, p14_long_par) = flatten_long(p14_long);
        let (lj2_long_off, lj2_long_par) = flatten_long(lj2_long);

        // Upload static packed buffers.
        if self.tile.p_a4.len < n_act {
            self.tile.p_a4 = Shared::new(&self.device, n_act)?;
        }
        if self.tile.p_lj.len < n_act {
            self.tile.p_lj = Shared::new(&self.device, n_act)?;
        }
        self.tile.p_lj.as_mut_slice()[..n_act].copy_from_slice(&p_lj);
        if self.tile.p_pwo.len < n_act {
            self.tile.p_pwo = Shared::new(&self.device, n_act)?;
        }
        self.tile.p_pwo.as_mut_slice()[..n_act].copy_from_slice(&p_pwo);
        if self.tile.p_typ.len < n_act {
            self.tile.p_typ = Shared::new(&self.device, n_act)?;
        }
        self.tile.p_typ.as_mut_slice()[..n_act].copy_from_slice(&p_typ);
        if self.tile.packed_to_atom.len < n_act {
            self.tile.packed_to_atom = Shared::new(&self.device, n_act)?;
        }
        self.tile.packed_to_atom.as_mut_slice()[..n_act].copy_from_slice(&packed_to_atom);
        if self.tile.atom_to_packed.len < ns {
            self.tile.atom_to_packed = Shared::new(&self.device, ns)?;
        }
        self.tile.atom_to_packed.as_mut_slice()[..ns].copy_from_slice(&atom_to_packed);
        if self.tile.packed_to_group.len < n_act {
            self.tile.packed_to_group = Shared::new(&self.device, n_act)?;
        }
        self.tile.packed_to_group.as_mut_slice()[..n_act].copy_from_slice(&packed_to_group);
        if self.tile.group_prange.len < ncgp_sol {
            self.tile.group_prange = Shared::new(&self.device, ncgp_sol)?;
        }
        self.tile.group_prange.as_mut_slice()[..ncgp_sol].copy_from_slice(&group_prange);
        if self.tile.pp_special_bits.len < pp_special_bits.len() {
            self.tile.pp_special_bits = Shared::new(&self.device, pp_special_bits.len())?;
        }
        self.tile.pp_special_bits.as_mut_slice()[..pp_special_bits.len()]
            .copy_from_slice(&pp_special_bits);
        if self.tile.p_excl_near.len < n_act {
            self.tile.p_excl_near = Shared::new(&self.device, n_act)?;
        }
        self.tile.p_excl_near.as_mut_slice()[..n_act].copy_from_slice(&excl_near);
        if self.tile.p_excl_long_off.len < excl_long_off.len() {
            self.tile.p_excl_long_off = Shared::new(&self.device, excl_long_off.len())?;
        }
        self.tile.p_excl_long_off.as_mut_slice()[..excl_long_off.len()]
            .copy_from_slice(&excl_long_off);
        if self.tile.p_excl_long_par.len < excl_long_par.len().max(1) {
            self.tile.p_excl_long_par = Shared::new(&self.device, excl_long_par.len().max(1))?;
        }
        if !excl_long_par.is_empty() {
            self.tile.p_excl_long_par.as_mut_slice()[..excl_long_par.len()]
                .copy_from_slice(&excl_long_par);
        }
        if self.tile.p_p14_near.len < n_act {
            self.tile.p_p14_near = Shared::new(&self.device, n_act)?;
        }
        self.tile.p_p14_near.as_mut_slice()[..n_act].copy_from_slice(&p14_near);
        if self.tile.p_p14_long_off.len < p14_long_off.len() {
            self.tile.p_p14_long_off = Shared::new(&self.device, p14_long_off.len())?;
        }
        self.tile.p_p14_long_off.as_mut_slice()[..p14_long_off.len()]
            .copy_from_slice(&p14_long_off);
        if self.tile.p_p14_long_par.len < p14_long_par.len().max(1) {
            self.tile.p_p14_long_par = Shared::new(&self.device, p14_long_par.len().max(1))?;
        }
        if !p14_long_par.is_empty() {
            self.tile.p_p14_long_par.as_mut_slice()[..p14_long_par.len()]
                .copy_from_slice(&p14_long_par);
        }
        if self.tile.p_lj2_near.len < n_act {
            self.tile.p_lj2_near = Shared::new(&self.device, n_act)?;
        }
        self.tile.p_lj2_near.as_mut_slice()[..n_act].copy_from_slice(&lj2_near);
        if self.tile.p_lj2_long_off.len < lj2_long_off.len() {
            self.tile.p_lj2_long_off = Shared::new(&self.device, lj2_long_off.len())?;
        }
        self.tile.p_lj2_long_off.as_mut_slice()[..lj2_long_off.len()]
            .copy_from_slice(&lj2_long_off);
        if self.tile.p_lj2_long_par.len < lj2_long_par.len().max(1) {
            self.tile.p_lj2_long_par = Shared::new(&self.device, lj2_long_par.len().max(1))?;
        }
        if !lj2_long_par.is_empty() {
            self.tile.p_lj2_long_par.as_mut_slice()[..lj2_long_par.len()]
                .copy_from_slice(&lj2_long_par);
        }

        // Ensure shared bitmasks (`pp_near`, `wp_near`) and compact partner buffers are sized.
        if self.lists.pp_near.len < ncgp_sol * pp_words {
            self.lists.pp_near = Shared::new(&self.device, (ncgp_sol * pp_words).max(1))?;
        }
        if self.lists.wp_near.len < nwat * pp_words {
            self.lists.wp_near = Shared::new(&self.device, (nwat * pp_words).max(1))?;
        }
        let max_pw_waters = (ncgp_sol * nwat).clamp(16_384, 524_288);
        let max_ww_partners = (nwat * 256).min(nwat * nwat).max(32_768);
        if self.tile.group_wrange.len < ncgp_sol {
            self.tile.group_wrange = Shared::new(&self.device, ncgp_sol)?;
        }
        if self.tile.pw_waters.len < max_pw_waters {
            self.tile.pw_waters = Shared::new(&self.device, max_pw_waters)?;
        }
        if self.tile.ww_offsets.len < nwat + 1 {
            self.tile.ww_offsets = Shared::new(&self.device, nwat + 1)?;
        }
        if self.tile.ww_partners.len < max_ww_partners {
            self.tile.ww_partners = Shared::new(&self.device, max_ww_partners)?;
        }

        // Sync `p_a4` from current `atoms_f4` and clear `out`/`out_grad` so inactive/Q solute
        // slots remain exact zeros when `pair_solute_packed` writes only `0..n_act`.
        let f4_main = &self.atoms_f4.as_slice()[..n];
        let p_a4 = self.tile.p_a4.as_mut_slice();
        for (p, &a32) in packed_to_atom.iter().enumerate() {
            p_a4[p] = f4_main[a32 as usize];
        }
        self.out.as_mut_slice().fill([0.0; 16]);
        self.out_grad.as_mut_slice().fill([0.0; 8]);

        let uni = TileUniforms {
            natom: n as u32,
            nat_solute: ns as u32,
            nwat: nwat as u32,
            ncgp_solute: ncgp_sol as u32,
            n_act: n_act as u32,
            nt: nt as u32,
            pp_words: pp_words as u32,
            pw_words: pw_words as u32,
            is_geometric: u32::from(sp.geometric),
            has_lj2: u32::from(any_lj2),
            el14: self.uni.el14,
            q_ow,
            q_h1w,
            q_h2w,
            cc_oo_x,
            cc_oo_y,
            qq_oo,
            qq_oh1,
            qq_oh2,
            qq_h1h1,
            qq_h1h2,
            qq_h2h2,
            max_pw_waters: self.tile.pw_waters.len as u32,
            max_ww_partners: self.tile.ww_partners.len as u32,
            neigh_capacity: self.neigh.len as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        self.tile.uni = uni;
        self.tile.uniforms.as_mut_slice()[0] = uni;
        self.tile.host_packed_to_atom = packed_to_atom;
        self.tile.host_atom_group = host_atom_group;
        self.tile.active = true;
        self.tile.lists_valid = false;
        self.tile.key = Some(key);
        Ok(())
    }

    /// Populates the GPU packed-list buffers (`pp_near`, `wp_near`, `group_wrange`,
    /// `pw_waters`, `ww_offsets`, `ww_partners`) on the CPU from `(pairs, pw, ww)`
    /// so single-step `submit_full_step`, `submit_check`, and `metal_full_force_check`
    /// run the exact same packed pair engine as GPU-resident multi-epoch batches.
    fn build_tile_lists_cpu(&mut self, pairs: &[Pair], pw: &[Pair], ww: &[Option<usize>]) {
        if !self.tile.active {
            self.tile.lists_valid = false;
            return;
        }
        let ncgp_sol = self.tile.uni.ncgp_solute as usize;
        let nwat = self.tile.uni.nwat as usize;
        let pp_words = self.tile.uni.pp_words as usize;
        let ns = self.nat_solute;

        // 1. Symmetric `pp_near` group bitmask (`ncgp_sol * pp_words`).
        let pp_near = &mut self.lists.pp_near.as_mut_slice()[..ncgp_sol * pp_words];
        pp_near.fill(0);
        for p in pairs {
            let ig = self.tile.host_atom_group[p.i()];
            let jg = self.tile.host_atom_group[p.j()];
            if ig != u16::MAX && jg != u16::MAX {
                let (ig, jg) = (ig as usize, jg as usize);
                pp_near[ig * pp_words + (jg >> 5)] |= 1u32 << (jg & 31);
                pp_near[jg * pp_words + (ig >> 5)] |= 1u32 << (ig & 31);
            }
        }

        // 2. `wp_near` bitmask (`nwat * pp_words`) + compact `group_wrange` / `pw_waters`.
        let wp_near = &mut self.lists.wp_near.as_mut_slice()[..nwat * pp_words];
        wp_near.fill(0);
        let mut pw_bits = vec![0u64; (ncgp_sol * nwat).div_ceil(64)];
        for p in pw {
            let i = p.i();
            let j = p.j();
            if i < ns && j >= ns {
                let ig = self.tile.host_atom_group[i];
                let w = (j - ns) / 3;
                if ig != u16::MAX && w < nwat {
                    let ig = ig as usize;
                    wp_near[w * pp_words + (ig >> 5)] |= 1u32 << (ig & 31);
                    let idx = ig * nwat + w;
                    pw_bits[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        }
        let mut group_wrange = Vec::with_capacity(ncgp_sol);
        let mut pw_waters: Vec<u16> = Vec::new();
        for ig in 0..ncgp_sol {
            let w_base = pw_waters.len() as u32;
            for w in 0..nwat {
                let idx = ig * nwat + w;
                if (pw_bits[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                    pw_waters.push(w as u16);
                }
            }
            group_wrange.push([w_base, pw_waters.len() as u32]);
        }

        // 3. Full symmetric water-water CSR (`ww_offsets`, `ww_partners`).
        let mut ww_adj: Vec<Vec<u16>> = vec![Vec::new(); nwat];
        let mut w1 = 0usize;
        for &entry in ww {
            match entry {
                None => w1 += 1,
                Some(o2) => {
                    if w1 < nwat && o2 >= ns {
                        let w2 = (o2 - ns) / 3;
                        if w2 < nwat && w1 != w2 {
                            ww_adj[w1].push(w2 as u16);
                            ww_adj[w2].push(w1 as u16);
                        }
                    }
                }
            }
        }
        let mut ww_offsets = Vec::with_capacity(nwat + 1);
        let mut ww_partners: Vec<u16> = Vec::new();
        for list in &mut ww_adj {
            list.sort_unstable();
            list.dedup();
            ww_offsets.push(ww_partners.len() as u32);
            ww_partners.extend_from_slice(list);
        }
        ww_offsets.push(ww_partners.len() as u32);

        if self.tile.pw_waters.len < pw_waters.len() {
            self.tile.pw_waters = Shared::new(&self.device, (pw_waters.len() * 3 / 2).max(1024))
                .unwrap_or_else(|e| panic!("{e}"));
        }
        if self.tile.ww_partners.len < ww_partners.len() {
            self.tile.ww_partners =
                Shared::new(&self.device, (ww_partners.len() * 3 / 2).max(1024))
                    .unwrap_or_else(|e| panic!("{e}"));
        }
        self.tile.group_wrange.as_mut_slice()[..ncgp_sol].copy_from_slice(&group_wrange);
        self.tile.pw_waters.as_mut_slice()[..pw_waters.len()].copy_from_slice(&pw_waters);
        self.tile.ww_offsets.as_mut_slice()[..ww_offsets.len()].copy_from_slice(&ww_offsets);
        self.tile.ww_partners.as_mut_slice()[..ww_partners.len()].copy_from_slice(&ww_partners);

        let tc = self.tile.tile_counts.as_mut_slice();
        tc[0] = pw_waters.len() as u32;
        tc[1] = ww_partners.len() as u32;
        tc[2] = 0;
        tc[3] = 0;
        tc[4] = (pw_waters.len() + ww_partners.len()) as u32;

        self.tile.uni.max_pw_waters = self.tile.pw_waters.len as u32;
        self.tile.uni.max_ww_partners = self.tile.ww_partners.len as u32;
        self.tile.uni.neigh_capacity = self.neigh.len as u32;
        self.tile.uniforms.as_mut_slice()[0] = self.tile.uni;
        self.tile.lists_valid = true;
    }

    fn use_tile_pairs(&self) -> bool {
        self.fast_kernels
            && self.uni.spc_water_zero_h_lj != 0
            && self.tile.active
            && self.tile.lists_valid
    }

    fn use_tile_pairs_for_rebuild(&self) -> bool {
        self.fast_kernels && self.uni.spc_water_zero_h_lj != 0 && self.tile.active
    }

    #[allow(unsafe_code)]
    fn encode_tile_builders(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.tile.build_pw_pipe);
        for (index, buffer) in [
            &self.lists.pw_near.buf,
            &self.tile.group_wrange.buf,
            &self.tile.pw_waters.buf,
            &self.tile.tile_counts.buf,
            &self.tile.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..5 of `build_pw_compact`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(256));

        encoder.setComputePipelineState(&self.tile.count_ww_pipe);
        for (index, buffer) in [
            &self.lists.ww_near.buf,
            &self.tile.ww_offsets.buf,
            &self.tile.tile_counts.buf,
            &self.tile.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..4 of `count_ww_full_compact`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(256));
    }

    #[allow(unsafe_code)]
    fn encode_tile_finalize(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let nwat = self.tile.uni.nwat as usize;
        if nwat > 0 {
            encoder.setComputePipelineState(&self.tile.fill_ww_pipe);
            for (index, buffer) in [
                &self.lists.ww_near.buf,
                &self.tile.ww_offsets.buf,
                &self.tile.ww_partners.buf,
                &self.tile.tile_counts.buf,
                &self.tile.uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: bindings 0..5 of `fill_ww_full_compact`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            let tg = self.tile.fill_ww_width.max(64).min(
                self.tile
                    .fill_ww_pipe
                    .maxTotalThreadsPerThreadgroup()
                    .max(1),
            );
            encoder.dispatchThreads_threadsPerThreadgroup(size(nwat), size(tg));
        }
        encoder.setComputePipelineState(&self.tile.finalize_pipe);
        for (index, buffer) in [
            &self.tile.tile_counts.buf,
            &self.lists.total_neigh.buf,
            &self.resident.batch_error_flag.buf,
            &self.tile.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..4 of `finalize_packed_lists`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(1));
    }

    /// Compact Stage 2 GPU pair-list + LRF rebuild: replaces `count_neigh` +
    /// `prefix_sum_offsets` + `fill_neigh` with concurrent compact partner builders.
    fn encode_gpu_rebuild_tile(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let u = self.lists.uni;
        // Stage 1 (concurrent): `rebuild_group_bounds` + `rebuild_ww_shells`.
        self.encode_rebuild_bounds(encoder);
        self.encode_rebuild_ww(encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

        // Stage 2 (concurrent): `rebuild_pp_shells` + `rebuild_pw_shells`.
        self.encode_rebuild_pp(encoder);
        self.encode_rebuild_pw(encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

        // Stage 3 (concurrent): `transpose_pw_to_wp` (`wp_near` + `wp_field`) + compact builders.
        if u.nwat > 0 && u.pp_words > 0 {
            self.encode_rebuild_transpose(encoder);
        }
        self.encode_tile_builders(encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

        // Stage 4 (concurrent): `build_lrf_fields_fast` + `finalize_packed_lists`.
        self.encode_rebuild_lrf(encoder);
        self.encode_tile_finalize(encoder);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    #[allow(unsafe_code)]
    fn encode_pair_forces_tile(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        energies: bool,
    ) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let (sol_pipe, wat_pipe, out_buf, sol_w, wat_w) = if energies {
            (
                &self.tile.sol_en_pipe,
                &self.tile.wat_en_pipe,
                &self.out.buf,
                self.tile.sol_en_width,
                self.tile.wat_en_width,
            )
        } else {
            (
                &self.tile.sol_grad_pipe,
                &self.tile.wat_grad_pipe,
                &self.out_grad.buf,
                self.tile.sol_grad_width,
                self.tile.wat_grad_width,
            )
        };
        let sol_tg = sol_w
            .max(64)
            .min(sol_pipe.maxTotalThreadsPerThreadgroup().max(1));
        let wat_tg = wat_w
            .max(64)
            .min(wat_pipe.maxTotalThreadsPerThreadgroup().max(1));

        // 1. `pair_solute_packed` (`pp` + `pw`, 8 lanes per active non-Q solute atom).
        let n_act = self.tile.uni.n_act as usize;
        if n_act > 0 {
            let sol_threads = (n_act * PACKED_SOL_LANES).div_ceil(sol_w) * sol_w;
            encoder.setComputePipelineState(sol_pipe);
            for (index, buffer) in [
                &self.tile.p_a4.buf,
                &self.tile.p_lj.buf,
                &self.tile.p_pwo.buf,
                &self.tile.p_typ.buf,
                &self.tile.packed_to_atom.buf,
                &self.tile.packed_to_group.buf,
                &self.tile.group_prange.buf,
                &self.lists.pp_near.buf,
                &self.tile.pp_special_bits.buf,
                &self.tile.p_excl_near.buf,
                &self.tile.p_excl_long_off.buf,
                &self.tile.p_excl_long_par.buf,
                &self.tile.p_p14_near.buf,
                &self.tile.p_p14_long_off.buf,
                &self.tile.p_p14_long_par.buf,
                &self.tile.p_lj2_near.buf,
                &self.tile.p_lj2_long_off.buf,
                &self.tile.p_lj2_long_par.buf,
                &self.lj.buf,
                &self.atoms_f4.buf,
                &self.tile.group_wrange.buf,
                &self.tile.pw_waters.buf,
                out_buf,
                &self.tile.uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: bindings 0..24 of `pair_solute_packed`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreads_threadsPerThreadgroup(size(sol_threads), size(sol_tg));
        }

        // 2. `pair_water_packed` (`wp` + `ww`, 8 lanes per water molecule).
        let nwat = self.tile.uni.nwat as usize;
        if nwat > 0 {
            let wat_threads = (nwat * PACKED_WAT_LANES).div_ceil(wat_w) * wat_w;
            encoder.setComputePipelineState(wat_pipe);
            for (index, buffer) in [
                &self.atoms_f4.buf,
                &self.tile.p_a4.buf,
                &self.tile.p_pwo.buf,
                &self.tile.group_prange.buf,
                &self.lists.wp_near.buf,
                &self.tile.ww_offsets.buf,
                &self.tile.ww_partners.buf,
                out_buf,
                &self.tile.uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: bindings 0..9 of `pair_water_packed`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreads_threadsPerThreadgroup(size(wat_threads), size(wat_tg));
        }
    }

    /// Grows the shared GPU `neigh` buffer to at least `min_cap` entries and
    /// refreshes `ListUniforms::neigh_capacity` (and any undersized packed buffers).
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
        if self.tile.active {
            let tc = self.tile.tile_counts.as_slice();
            let (n_pw_w, n_ww_p) = (tc[0] as usize, tc[1] as usize);
            let grow = |req: usize| ((req.saturating_mul(3) / 2).max(req + 1024)).max(1024);
            if n_pw_w > self.tile.pw_waters.len {
                self.tile.pw_waters = Shared::new(&self.device, grow(n_pw_w))?;
            }
            if n_ww_p > self.tile.ww_partners.len {
                self.tile.ww_partners = Shared::new(&self.device, grow(n_ww_p))?;
            }
            self.tile.uni.max_pw_waters = self.tile.pw_waters.len as u32;
            self.tile.uni.max_ww_partners = self.tile.ww_partners.len as u32;
            self.tile.uni.neigh_capacity = new_cap as u32;
            self.tile.uniforms.as_mut_slice()[0] = self.tile.uni;
        }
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
        self.tile.uni.neigh_capacity = cap as u32;
        self.tile.uniforms.as_mut_slice()[0] = self.tile.uni;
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
            &self.lists.sol_group_f4.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..8 of `rebuild_group_bounds`, offset 0, buffers owned by `self`.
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
            &self.atoms_f4.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..6 of `rebuild_ww_shells`, offset 0, buffers owned by `self`.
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
            &self.lists.sol_group_f4.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..8 of `rebuild_pp_shells`, offset 0, buffers owned by `self`.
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
            &self.lists.sol_group_f4.buf,
            &self.atoms_f4.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..10 of `rebuild_pw_shells`, offset 0, buffers owned by `self`.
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
            &self.atoms.buf,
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
            &self.lists.sol_nonq_group.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..12 of tiled `build_lrf_fields_fast`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(ng_total.div_ceil(8)), size(128));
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

    fn rebuild_lists_inner(&mut self, x: &[f64], use_tile: bool) -> Result<usize, String> {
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
            if use_tile {
                self.encode_gpu_rebuild_tile(&encoder);
            } else {
                self.encode_gpu_rebuild(&encoder);
            }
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
            if use_tile {
                self.tile.lists_valid = true;
                return Ok(self.tile.tile_counts.as_slice()[4] as usize);
            }
            return Ok(total);
        }
        Err("GPU list rebuild exceeded capacity retry limit".into())
    }

    /// Runs one standalone GPU list + LRF rebuild at `x`, growing buffers
    /// transparently if needed (used for mid-epoch overflow recovery).
    pub fn rebuild_lists_at(&mut self, x: &[f64]) -> Result<usize, String> {
        self.rebuild_lists_inner(x, self.use_tile_pairs_for_rebuild())
    }

    /// Diagnostic hook for `I8.a(1)`: runs GPU pair-list + LRF rebuild at `x`
    /// via the legacy CSR path and returns `offsets`, `neigh`, and LRF buffers.
    pub fn rebuild_lists_isolated(&mut self, x: &[f64]) -> Result<GpuRebuildCheck, String> {
        let total_neigh = self.rebuild_lists_inner(x, false)?;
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
        self.sync_aux_inner(sp, input, qp, None, None, lambdas, false, false)
    }

    /// Syncs `fix_shell`/`radial` and `aux_terms` (including Beutler/linear
    /// `Q–Q` + fallback pairs, LJ code-2 exponential Q–Q, `seq` mode 1/2,
    /// solvent/flexible-water bonded terms, and Q-atom bonded terms) for the
    /// GPU-resident batch path.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_full_terms_batch(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        restraints: &SphereRestraints,
        input: &InputRestraints,
        bonded: &BondedTerms,
        qp: Option<&QPairs>,
        qb: Option<&QBonded>,
        lambdas: &[f64],
    ) -> Result<bool, String> {
        self.sync_full_terms_batch_mode(sp, sv, restraints, input, bonded, qp, qb, lambdas, false)
    }

    /// Syncs λ-independent `fix_shell`/`radial` and `aux_terms` for NEQ switching
    /// batches (2-state Gapsys and linear; per-step λ supplied via `NeqStepSlot`).
    #[allow(clippy::too_many_arguments)]
    pub fn sync_full_terms_batch_neq(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        restraints: &SphereRestraints,
        input: &InputRestraints,
        bonded: &BondedTerms,
        qp: Option<&QPairs>,
        qb: Option<&QBonded>,
        lambdas: &[f64],
    ) -> Result<bool, String> {
        self.sync_full_terms_batch_mode(sp, sv, restraints, input, bonded, qp, qb, lambdas, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_full_terms_batch_mode(
        &mut self,
        sp: &SolutePairs,
        sv: &Solvent,
        restraints: &SphereRestraints,
        input: &InputRestraints,
        bonded: &BondedTerms,
        qp: Option<&QPairs>,
        qb: Option<&QBonded>,
        lambdas: &[f64],
        neq_mode: bool,
    ) -> Result<bool, String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: full-force parameters changed during a force call"
        );
        if !self.sync_fix_and_radial(sv, restraints)? {
            return Ok(false);
        }
        self.sync_aux_inner(sp, input, qp, Some(bonded), qb, lambdas, true, neq_mode)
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

    #[allow(clippy::too_many_arguments)]
    fn sync_aux_inner(
        &mut self,
        sp: &SolutePairs,
        input: &InputRestraints,
        qp: Option<&QPairs>,
        bonded: Option<&BondedTerms>,
        qb: Option<&QBonded>,
        lambdas: &[f64],
        allow_c1: bool,
        neq_mode: bool,
    ) -> Result<bool, String> {
        if neq_mode && lambdas.len() != 2 {
            self.full.aux.key = None;
            return Ok(false);
        }
        if !allow_c1 && !input.gpu_covered() {
            self.full.aux.key = None;
            return Ok(false);
        }
        let has_water_bonded = allow_c1
            && bonded.is_some_and(|b| {
                b.bonds.len() > b.nbonds_solute
                    || b.angles.len() > b.nangles_solute
                    || b.torsions.len() > b.ntors_solute
                    || b.impropers.len() > b.nimps_solute
            });
        let has_q_bonded = allow_c1
            && qb.is_some_and(|q| {
                !q.bonds.is_empty()
                    || !q.angles.is_empty()
                    || !q.torsions.is_empty()
                    || !q.impropers.is_empty()
            });
        let q_kind = match qp {
            None => QKind::None,
            Some(q) => match q.nonlinear.as_deref() {
                Some(nl) => match nl.method {
                    SoftcoreMethod::Gapsys { .. } => QKind::Gapsys,
                    SoftcoreMethod::Beutler { .. } => QKind::Beutler,
                    SoftcoreMethod::Standard => QKind::None,
                },
                None => QKind::Linear,
            },
        };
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
            allow_c1,
            neq_mode,
            q_kind,
            q_list_gen: self.q.list_gen,
            qvdw_flag: qp.is_some_and(|q| q.qvdw_flag),
            lib_charges: qp.is_some_and(|q| q.lib_charges),
            qsolute_atom_type: qp.is_some_and(|q| q.qsolute_atom_type),
            tables_id: sp.tables_id(),
            el14: sp.el14_scale.to_bits(),
            lambdas: if neq_mode {
                Vec::new()
            } else {
                lambdas.iter().map(|v| v.to_bits()).collect()
            },
            nl_table_lambdas: if neq_mode {
                Vec::new()
            } else {
                nl_table_lambdas
            },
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
            water_bonded: if has_water_bonded {
                bonded.map(BondedKey::new)
            } else {
                None
            },
            q_bonded: if has_q_bonded { qb.cloned() } else { None },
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

        // 1. Q-Q / Q-solute-in-qq terms (Gapsys, or Beutler/linear on the C1/C2 batch path).
        let mut qqs: Vec<AuxQq> = Vec::new();
        let mut qqs_gapsys_neq: Vec<AuxQqGapsysNeq> = Vec::new();
        let mut qqs_beutler: Vec<AuxQqBeutler> = Vec::new();
        let mut qqs_linear: Vec<AuxQqLinear> = Vec::new();
        let mut qqs_exp: Vec<AuxQqExp> = Vec::new();
        let mut c1_kind = QKind::None;
        if let Some(qp) = qp {
            match q_kind {
                QKind::Gapsys => {
                    let nl = qp.nonlinear.as_deref().unwrap();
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
                            if neq_mode {
                                if c12 == 0.0 && c6 == 0.0 && qq == 0.0 {
                                    continue;
                                }
                                let pair_on =
                                    nl.enabled[p.iq][s] || p.jq.is_some_and(|jq| nl.enabled[jq][s]);
                                let (rlj_unit, rq_unit) = if pair_on {
                                    let (qi_e, qj_e) = (qi / nl.sqrt_cc, qj / nl.sqrt_cc);
                                    let lu = if code == 1 {
                                        nl.lj_unit_table(p.iq, col, s)
                                    } else {
                                        nl.method.lj_radius(sigma, 1.0)
                                    };
                                    (lu, nl.method.charge_factor(qi_e, qj_e))
                                } else {
                                    (0.0, 0.0)
                                };
                                qqs_gapsys_neq.push(AuxQqGapsysNeq {
                                    i: i as u32,
                                    j: j as u32,
                                    slot_i: 0,
                                    slot_j: 0,
                                    state: s as u32,
                                    enabled: u32::from(pair_on),
                                    pad0: 0,
                                    pad1: 0,
                                    c12: f32_chk(c12),
                                    c6: f32_chk(c6),
                                    rlj_unit: f32_chk(rlj_unit),
                                    qq: f32_chk(qq),
                                    rq_unit: f32_chk(rq_unit),
                                    pad2: 0.0,
                                    pad3: 0.0,
                                    pad4: 0.0,
                                });
                                continue;
                            }
                            if lam == 0.0 || (c12 == 0.0 && c6 == 0.0 && qq == 0.0) {
                                continue;
                            }
                            let pair_on =
                                nl.enabled[p.iq][s] || p.jq.is_some_and(|jq| nl.enabled[jq][s]);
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
                QKind::Beutler => {
                    if !allow_c1 {
                        self.full.aux.key = None;
                        return Ok(false);
                    }
                    let nl = qp.nonlinear.as_deref().unwrap();
                    if nl.general || nl.nstates != lambdas.len() {
                        self.full.aux.key = None;
                        return Ok(false);
                    }
                    c1_kind = QKind::Beutler;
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
                            let pair_on =
                                nl.enabled[p.iq][s] || p.jq.is_some_and(|jq| nl.enabled[jq][s]);
                            let (rsc_lj, rsc_q) = if pair_on {
                                let (qi_e, qj_e) = (qi / nl.sqrt_cc, qj / nl.sqrt_cc);
                                if nl.general || code != 1 {
                                    let dec = (1.0 - lam).max(0.0);
                                    (
                                        nl.method.lj_radius(sigma, dec),
                                        nl.method.coulomb_radius(qi_e, qj_e, dec),
                                    )
                                } else {
                                    (nl.rsc_table(p.iq, col, s), nl.q_factor(p.iq, s))
                                }
                            } else {
                                (0.0, 0.0)
                            };
                            qqs_beutler.push(AuxQqBeutler {
                                i: i as u32,
                                j: j as u32,
                                slot_i: 0,
                                slot_j: 0,
                                c12: f32_chk(c12),
                                c6: f32_chk(c6),
                                rlj6: f32_chk(rsc_lj.powi(6)),
                                qq: f32_chk(qq),
                                rq2: f32_chk(rsc_q * rsc_q),
                                lam: f32_chk(lam),
                                overlap_active: u32::from(lam > 1.0e-12),
                                pad: 0,
                            });
                        }
                        // Also pack any code-1/3 `cpu_qp` fallback pairs (partial runs or 1-4).
                        for &p in &self.q.host_cpu_qp {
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
                            let jt = sp.iac[j];
                            let (c12, c6, sigma) = nl.qp_pair(p.iq, jt, s, p.ljcod);
                            let qcrg = qp.qcrg[p.iq][s];
                            let mut qq = f64::from(qcrg * sp.atoms[j].crg);
                            if p.ljcod == 3 {
                                qq *= sp.el14_scale;
                            }
                            if lam == 0.0 || (c12 == 0.0 && c6 == 0.0 && qq == 0.0) {
                                continue;
                            }
                            let (rsc_lj, rsc_q) = if nl.enabled[p.iq][s] {
                                if p.ljcod != 1 {
                                    let dec = (1.0 - lam).max(0.0);
                                    (
                                        nl.method.lj_radius(sigma, dec),
                                        nl.method.coulomb_radius(0.0, 0.0, dec),
                                    )
                                } else {
                                    (nl.rsc_table(p.iq, jt, s), nl.q_factor(p.iq, s))
                                }
                            } else {
                                (0.0, 0.0)
                            };
                            qqs_beutler.push(AuxQqBeutler {
                                i: i as u32,
                                j: j as u32,
                                slot_i: 0,
                                slot_j: 0,
                                c12: f32_chk(c12),
                                c6: f32_chk(c6),
                                rlj6: f32_chk(rsc_lj.powi(6)),
                                qq: f32_chk(qq),
                                rq2: f32_chk(rsc_q * rsc_q),
                                lam: f32_chk(lam),
                                overlap_active: u32::from(lam > 1.0e-12),
                                pad: 0,
                            });
                        }
                    }
                }
                QKind::Linear => {
                    if !allow_c1 || qp.nstates != lambdas.len() {
                        self.full.aux.key = None;
                        return Ok(false);
                    }
                    c1_kind = QKind::Linear;
                    for s in 0..qp.nstates {
                        let lam = lambdas[s];
                        for p in &qp.qq[s] {
                            if p.ljcod < 1 || p.ljcod > 3 {
                                self.full.aux.key = None;
                                return Ok(false);
                            }
                            let i = qp.iqseq[p.iq];
                            let j = p.j;
                            if i >= n || j >= n {
                                self.full.aux.key = None;
                                return Ok(false);
                            }
                            let qi = qp.state(p.iq, s);
                            let pj = sp.atoms[j];
                            let qj = p.jq.map(|jq| qp.state(jq, s));
                            let (ci, cj) = if qp.lib_charges {
                                let ci = if sp.geometric && p.jq.is_none() {
                                    qi.crg
                                } else {
                                    sp.atoms[i].crg
                                };
                                (ci, pj.crg)
                            } else {
                                (qi.crg, qj.unwrap_or(pj).crg)
                            };
                            let [a, b] = if !qp.qvdw_flag {
                                sp.mixed(qi.typ, pj.typ, p.ljcod)
                            } else if let Some(qu) = qj {
                                qp.qq_lj[(qi.typ as usize * qp.qavdw.len() + qu.typ as usize) * 3
                                    + usize::from(p.ljcod - 1)]
                            } else {
                                qp.q_lj(qi.typ, pj.typ, p.ljcod)
                            };
                            let column = match p.jq {
                                Some(q) => qp.natyps + q,
                                None if qp.qsolute_atom_type && !sp.geometric => pj.typ as usize,
                                None => qp.natyps - 1,
                            };
                            let sc = qp.sc(p.iq, column, s);
                            let mut qq = f64::from(ci) * f64::from(cj) * p.el_scale;
                            if p.ljcod == 3 {
                                qq *= sp.el14_scale;
                            }
                            if let Some(qu) = qj
                                && qp.qvdw_flag
                                && p.ljcod == 2
                            {
                                let has_lib_disp = qp.lib_charges && !sp.geometric;
                                let b_lib = if has_lib_disp {
                                    qp.qbvdw[qi.typ as usize][0] * qp.qbvdw[qu.typ as usize][0]
                                } else {
                                    0.0
                                };
                                if (!neq_mode && lam == 0.0)
                                    || (a == 0.0 && b_lib == 0.0 && qq == 0.0)
                                {
                                    continue;
                                }
                                qqs_exp.push(AuxQqExp {
                                    i: i as u32,
                                    j: j as u32,
                                    slot_i: 0,
                                    slot_j: 0,
                                    a: f32_chk(a),
                                    b: f32_chk(b),
                                    b_lib: f32_chk(b_lib),
                                    sc: f32_chk(sc),
                                    qq: f32_chk(qq),
                                    lam: f32_chk(lam),
                                    has_lib_disp: u32::from(has_lib_disp),
                                    pad: s as u32,
                                });
                            } else {
                                if (!neq_mode && lam == 0.0) || (a == 0.0 && b == 0.0 && qq == 0.0)
                                {
                                    continue;
                                }
                                qqs_linear.push(AuxQqLinear {
                                    i: i as u32,
                                    j: j as u32,
                                    slot_i: 0,
                                    slot_j: 0,
                                    c12: f32_chk(a),
                                    c6: f32_chk(b),
                                    sc: f32_chk(sc),
                                    qq: f32_chk(qq),
                                    lam: f32_chk(lam),
                                    pad0: s as u32,
                                    pad1: 0,
                                    pad2: 0,
                                });
                            }
                        }
                        // Also pack any code-1/2/3 `cpu_qp` fallback pairs (partial runs or 1-4).
                        for &p in &self.q.host_cpu_qp {
                            if p.ljcod < 1 || p.ljcod > 3 {
                                self.full.aux.key = None;
                                return Ok(false);
                            }
                            let i = qp.iqseq[p.iq];
                            let j = p.j;
                            if i >= n || j >= n {
                                self.full.aux.key = None;
                                return Ok(false);
                            }
                            let st = qp.state(p.iq, s);
                            let pj = sp.atoms[j];
                            let ([a, b], sc) = if qp.qvdw_flag {
                                (
                                    qp.q_lj(st.typ, pj.typ, p.ljcod),
                                    qp.sc(p.iq, pj.typ as usize, s),
                                )
                            } else {
                                (sp.mixed(st.typ, pj.typ, p.ljcod), 0.0)
                            };
                            let mut qq = f64::from(st.crg) * f64::from(pj.crg);
                            if p.ljcod == 3 {
                                qq *= sp.el14_scale;
                            }
                            if (!neq_mode && lam == 0.0) || (a == 0.0 && b == 0.0 && qq == 0.0) {
                                continue;
                            }
                            qqs_linear.push(AuxQqLinear {
                                i: i as u32,
                                j: j as u32,
                                slot_i: 0,
                                slot_j: 0,
                                c12: f32_chk(a),
                                c6: f32_chk(b),
                                sc: f32_chk(sc),
                                qq: f32_chk(qq),
                                lam: f32_chk(lam),
                                pad0: s as u32,
                                pad1: 0,
                                pad2: 0,
                            });
                        }
                    }
                }
                QKind::None => {}
            }
        }

        // 2. Input restraints: seq0 + pos -> AuxPos, seq1/2 -> AuxSeqGroup/Member,
        //    dist -> AuxDist, angle -> AuxAngle, wall -> AuxWall.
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
        let mut seq_groups: Vec<AuxSeqGroup> = Vec::new();
        let mut seq_members: Vec<AuxSeqMember> = Vec::new();
        for &(a, b, fk, ih, mode) in input.seq() {
            if a > b || b >= n || xtop.len() < 3 * (b + 1) {
                self.full.aux.key = None;
                return Ok(false);
            }
            if mode == 1 || mode == 2 {
                if !allow_c1 || input.mass().len() <= b {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let members = input.centre_members(a, b, ih, mode);
                let div: f64 = members.clone().map(|(_, weight)| weight).sum();
                if div <= 0.0 {
                    continue;
                }
                let start = seq_members.len() as u32;
                for (i, weight) in members {
                    let (x0_hi, x0_lo) =
                        split_vec3([xtop[3 * i], xtop[3 * i + 1], xtop[3 * i + 2]], self.origin);
                    if !x0_hi.iter().chain(&x0_lo).all(|v| v.is_finite()) {
                        self.full.aux.key = None;
                        return Ok(false);
                    }
                    // The same fraction defines the centre and its derivative.
                    let w_pos = weight / div;
                    seq_members.push(AuxSeqMember {
                        atom: i as u32,
                        slot: 0,
                        w_pos: f32_chk(w_pos),
                        w_force: f32_chk(fk * w_pos),
                        x0_hi,
                        pad0: 0.0,
                        x0_lo,
                        pad1: 0.0,
                    });
                }
                let cnt = seq_members.len() as u32 - start;
                if cnt > 0 {
                    seq_groups.push(AuxSeqGroup {
                        start,
                        count: cnt,
                        pad0: 0,
                        pad1: 0,
                    });
                }
                continue;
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
        let mut neq_poses: Vec<AuxPosNeq> = Vec::new();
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
            if neq_mode && s > 0 {
                neq_poses.push(AuxPosNeq {
                    atom: i as u32,
                    slot: 0,
                    x0_hi,
                    fk_x: f32_chk(fk[0]),
                    x0_lo,
                    fk_y: f32_chk(fk[1]),
                    fk_z: f32_chk(fk[2]),
                    state: (s - 1) as u32,
                });
                continue;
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
        let mut neq_dists: Vec<AuxDistNeq> = Vec::new();
        for &(i, j, d1, d2, fk, s) in input.dist() {
            let Some(w) = wgt(s) else {
                self.full.aux.key = None;
                return Ok(false);
            };
            if i >= n || j >= n {
                self.full.aux.key = None;
                return Ok(false);
            }
            if neq_mode && s > 0 {
                neq_dists.push(AuxDistNeq {
                    i: i as u32,
                    j: j as u32,
                    slot_i: 0,
                    slot_j: 0,
                    d1: f32_chk(d1),
                    d2: f32_chk(d2),
                    fk: f32_chk(fk),
                    state: (s - 1) as u32,
                });
                continue;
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
        let mut neq_angles: Vec<AuxAngleNeq> = Vec::new();
        for &(i, j, k, ang, fk, s) in input.angle() {
            let Some(w) = wgt(s) else {
                self.full.aux.key = None;
                return Ok(false);
            };
            if i >= n || j >= n || k >= n {
                self.full.aux.key = None;
                return Ok(false);
            }
            if neq_mode && s > 0 {
                neq_angles.push(AuxAngleNeq {
                    i: i as u32,
                    j: j as u32,
                    k: k as u32,
                    slot_i: 0,
                    slot_j0: 0,
                    slot_j1: 0,
                    slot_k: 0,
                    ang_rad: f32_chk(ang * deg2rad),
                    fk: f32_chk(fk),
                    state: (s - 1) as u32,
                });
                continue;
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

        // 3. Solvent / flexible-water bonded terms (C2 batch path).
        let mut wb_bonds: Vec<GpuBond> = Vec::new();
        let mut wb_angles: Vec<GpuAngle> = Vec::new();
        let mut wb_torsions: Vec<GpuTorsion> = Vec::new();
        let mut wb_impropers: Vec<GpuImproper> = Vec::new();
        let (mut wb_ff_type, mut wb_qgpu_sing) = (0u32, 0u32);
        if has_water_bonded && let Some(b) = bonded {
            if !matches!(b.ff_type, FF_GROMOS | FF_AMBER | FF_CHARMM)
                || b.nbonds_solute > b.bonds.len()
                || b.nangles_solute > b.angles.len()
                || b.ntors_solute > b.torsions.len()
                || b.nimps_solute > b.impropers.len()
            {
                self.full.aux.key = None;
                return Ok(false);
            }
            wb_ff_type = b.ff_type as u32;
            wb_qgpu_sing = u32::from(b.qgpu_singularity);
            for t in &b.bonds[b.nbonds_solute..] {
                if t.i >= n || t.j >= n || t.cod < 1 {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let Some(&(fk64, bnd064)) = b.bond_params.get(t.cod as usize - 1) else {
                    self.full.aux.key = None;
                    return Ok(false);
                };
                let fk_hi = f32_chk(fk64);
                let fk_lo = f32_chk(fk64 - f64::from(fk_hi));
                let bnd0_hi = f32_chk(bnd064);
                let bnd0_lo = f32_chk(bnd064 - f64::from(bnd0_hi));
                wb_bonds.push(GpuBond {
                    i: t.i as u32,
                    j: t.j as u32,
                    fk_hi,
                    fk_lo,
                    bnd0_hi,
                    bnd0_lo,
                });
            }
            for t in &b.angles[b.nangles_solute..] {
                if t.i >= n || t.j >= n || t.k >= n || t.cod < 1 {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let Some(&p) = b.angle_params.get(t.cod as usize - 1) else {
                    self.full.aux.key = None;
                    return Ok(false);
                };
                if b.ff_type == FF_CHARMM {
                    if !p.ureyfk.is_finite() {
                        self.full.aux.key = None;
                        return Ok(false);
                    }
                    if p.ureyfk > 0.0 {
                        let fk2 = 2.0 * p.ureyfk;
                        let fk2_hi = f32_chk(fk2);
                        let fk2_lo = f32_chk(fk2 - f64::from(fk2_hi));
                        let ur0_hi = f32_chk(p.ureyr0);
                        let ur0_lo = f32_chk(p.ureyr0 - f64::from(ur0_hi));
                        wb_bonds.push(GpuBond {
                            i: t.i as u32,
                            j: t.k as u32,
                            fk_hi: fk2_hi,
                            fk_lo: fk2_lo,
                            bnd0_hi: ur0_hi,
                            bnd0_lo: ur0_lo,
                        });
                    }
                }
                let fk_hi = f32_chk(p.fk);
                let fk_lo = f32_chk(p.fk - f64::from(fk_hi));
                let ang0_hi = f32_chk(p.ang0);
                let ang0_lo = f32_chk(p.ang0 - f64::from(ang0_hi));
                wb_angles.push(GpuAngle {
                    i: t.i as u32,
                    j: t.j as u32,
                    k: t.k as u32,
                    fk_hi,
                    fk_lo,
                    ang0_hi,
                    ang0_lo,
                    _pad: 0,
                });
            }
            for t in &b.torsions[b.ntors_solute..] {
                if t.cod < 1 {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let Some(&p) = b.torsion_params.get(t.cod as usize - 1) else {
                    self.full.aux.key = None;
                    return Ok(false);
                };
                if p.fk == 0.0 {
                    continue;
                }
                if t.i >= n || t.j >= n || t.k >= n || t.l >= n {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                if !p.fk.is_finite()
                    || !p.rmult.is_finite()
                    || !p.deltor.is_finite()
                    || !p.paths.is_finite()
                {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let rmult_fk = p.rmult * p.fk;
                let limit_k = p.fk * (p.rmult * p.rmult) * p.paths;
                if !rmult_fk.is_finite() || !limit_k.is_finite() {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let rmult_int = if (1.0..=6.0).contains(&p.rmult) && p.rmult == p.rmult.round() {
                    p.rmult as u32
                } else {
                    0
                };
                let (ps, pc) = crate::bonded::sin_cos(f64::from(p.deltor));
                wb_torsions.push(GpuTorsion {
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
            for t in &b.impropers[b.nimps_solute..] {
                if t.i >= n || t.j >= n || t.k >= n || t.l >= n || t.cod < 1 {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let Some(&p) = b.improper_params.get(t.cod as usize - 1) else {
                    self.full.aux.key = None;
                    return Ok(false);
                };
                if !p.fk.is_finite() || !p.imp0.is_finite() {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                if b.ff_type == FF_AMBER && (!(2.0 * p.fk).is_finite() || !(4.0 * p.fk).is_finite())
                {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let (ps, pc) = crate::bonded::sin_cos(f64::from(p.imp0));
                wb_impropers.push(GpuImproper {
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
        }

        // 4. Q-atom bonded terms (C2 batch path).
        let mut qb_bonds: Vec<GpuQBond> = Vec::new();
        let mut qb_bond_states: Vec<GpuQBondState> = Vec::new();
        let mut qb_angles: Vec<GpuQAngle> = Vec::new();
        let mut qb_ureys: Vec<GpuQUrey> = Vec::new();
        let mut qb_torsions: Vec<GpuQTorsion> = Vec::new();
        let mut qb_impropers: Vec<GpuQImproper> = Vec::new();
        let mut qb_qgpu_sing = 0u32;
        let mut qb_lambdas = [0.0f32; 16];
        let mut qb_lambdas_lo = [0.0f32; 16];
        let mut qb_nstates = 0usize;
        if has_q_bonded && let Some(qb) = qb {
            let ns = lambdas.len();
            if ns == 0 || ns > MAX_STATES {
                self.full.aux.key = None;
                return Ok(false);
            }
            qb_nstates = ns;
            qb_qgpu_sing = u32::from(qb.qgpu_singularity);
            for (s, &lam) in lambdas.iter().enumerate() {
                let hi = f32_chk(lam);
                qb_lambdas[s] = hi;
                qb_lambdas_lo[s] = f32_chk(lam - f64::from(hi));
            }
            let find_coupling = |list: &[crate::qbonded::Coupling],
                                 idx: usize,
                                 first: bool|
             -> Option<crate::qbonded::Coupling> {
                let mut found = None;
                for c in list {
                    if c.term == idx {
                        found = Some(*c);
                        if first {
                            break;
                        }
                    }
                }
                found
            };
            for t in &qb.bonds {
                if t.atoms.len() != 2 || t.cod.len() < ns || t.atoms[0] >= n || t.atoms[1] >= n {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                qb_bonds.push(GpuQBond {
                    i: t.atoms[0] as u32,
                    j: t.atoms[1] as u32,
                    pad0: 0,
                    pad1: 0,
                });
                for s in 0..ns {
                    let ic = t.cod[s];
                    if ic > 0 {
                        let Some(&p) = qb.bond_types.get(ic as usize - 1) else {
                            self.full.aux.key = None;
                            return Ok(false);
                        };
                        let dmz_hi = f32_chk(p.dmz);
                        let dmz_lo = f32_chk(p.dmz - f64::from(dmz_hi));
                        let amz_hi = f32_chk(p.amz);
                        let amz_lo = f32_chk(p.amz - f64::from(amz_hi));
                        let r0_hi = f32_chk(p.r0);
                        let r0_lo = f32_chk(p.r0 - f64::from(r0_hi));
                        let fk_hi = f32_chk(p.fk);
                        let fk_lo = f32_chk(p.fk - f64::from(fk_hi));
                        qb_bond_states.push(GpuQBondState {
                            active: 1,
                            slot_i: 0,
                            slot_j: 0,
                            pad: 0,
                            dmz_hi,
                            dmz_lo,
                            amz_hi,
                            amz_lo,
                            r0_hi,
                            r0_lo,
                            fk_hi,
                            fk_lo,
                        });
                    } else {
                        qb_bond_states.push(GpuQBondState::default());
                    }
                }
            }
            for (ia, t) in qb.angles.iter().enumerate() {
                if t.atoms.len() != 3
                    || t.cod.len() < ns
                    || t.atoms[0] >= n
                    || t.atoms[1] >= n
                    || t.atoms[2] >= n
                {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let coup_first = find_coupling(&qb.angle_couplings, ia, true);
                let coup_last = find_coupling(&qb.angle_couplings, ia, false);
                if let Some(c) = coup_first
                    && c.bond >= qb.bonds.len()
                {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                if let Some(c) = coup_last
                    && c.bond >= qb.bonds.len()
                {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                for s in 0..ns {
                    let ic = t.cod[s];
                    if ic <= 0 {
                        continue;
                    }
                    let Some(&p) = qb.angle_types.get(ic as usize - 1) else {
                        self.full.aux.key = None;
                        return Ok(false);
                    };
                    let fk_hi = f32_chk(p.fk);
                    let fk_lo = f32_chk(p.fk - f64::from(fk_hi));
                    let ang0_hi = f32_chk(p.ang0);
                    let ang0_lo = f32_chk(p.ang0 - f64::from(ang0_hi));
                    let lam_hi = f32_chk(lambdas[s]);
                    let lam_lo = f32_chk(lambdas[s] - f64::from(lam_hi));
                    qb_angles.push(GpuQAngle {
                        i: t.atoms[0] as u32,
                        j: t.atoms[1] as u32,
                        k: t.atoms[2] as u32,
                        state: s as u32,
                        slot_i: 0,
                        slot_j0: 0,
                        slot_j1: 0,
                        slot_k: 0,
                        couple_bond: coup_first.map_or(-1, |c| c.bond as i32),
                        bi: coup_first.map_or(0, |c| qb_bonds[c.bond].i),
                        bj: coup_first.map_or(0, |c| qb_bonds[c.bond].j),
                        pad: 0,
                        fk_hi,
                        fk_lo,
                        ang0_hi,
                        ang0_lo,
                        lam_hi,
                        lam_lo,
                        pad2: 0.0,
                        pad3: 0.0,
                    });
                    if qb.charmm && p.ureyfk != 0.0 {
                        let ureyfk_hi = f32_chk(p.ureyfk);
                        let ureyfk_lo = f32_chk(p.ureyfk - f64::from(ureyfk_hi));
                        let ureyr0_hi = f32_chk(p.ureyr0);
                        let ureyr0_lo = f32_chk(p.ureyr0 - f64::from(ureyr0_hi));
                        qb_ureys.push(GpuQUrey {
                            i: t.atoms[0] as u32,
                            k: t.atoms[2] as u32,
                            state: s as u32,
                            couple_bond: coup_last.map_or(-1, |c| c.bond as i32),
                            bi: coup_last.map_or(0, |c| qb_bonds[c.bond].i),
                            bj: coup_last.map_or(0, |c| qb_bonds[c.bond].j),
                            pad0: 0,
                            pad1: 0,
                            ureyfk_hi,
                            ureyfk_lo,
                            ureyr0_hi,
                            ureyr0_lo,
                        });
                    }
                }
            }
            for (ip, t) in qb.torsions.iter().enumerate() {
                if t.atoms.len() != 4 || t.cod.len() < ns || t.atoms.iter().any(|&a| a >= n) {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let coup = find_coupling(&qb.torsion_couplings, ip, false);
                if let Some(c) = coup
                    && c.bond >= qb.bonds.len()
                {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                for s in 0..ns {
                    let ic = t.cod[s];
                    if ic <= 0 {
                        continue;
                    }
                    let Some(&p) = qb.torsion_types.get(ic as usize - 1) else {
                        self.full.aux.key = None;
                        return Ok(false);
                    };
                    let rm_abs = p.rmult.abs();
                    let rmult_abs_int = if (1.0..=6.0).contains(&rm_abs) && rm_abs == rm_abs.round()
                    {
                        rm_abs as u32
                    } else {
                        0
                    };
                    let rmult_sign = if p.rmult < 0.0 { -1 } else { 1 };
                    let (ps, pc) = crate::bonded::sin_cos(p.deltor);
                    qb_torsions.push(GpuQTorsion {
                        i: t.atoms[0] as u32,
                        j: t.atoms[1] as u32,
                        k: t.atoms[2] as u32,
                        l: t.atoms[3] as u32,
                        state: s as u32,
                        slot0: 0,
                        couple_bond: coup.map_or(-1, |c| c.bond as i32),
                        bi: coup.map_or(0, |c| qb_bonds[c.bond].i),
                        bj: coup.map_or(0, |c| qb_bonds[c.bond].j),
                        rmult_abs_int,
                        rmult_sign,
                        pad: 0,
                        fk: f32_chk(p.fk),
                        rmult: f32_chk(p.rmult),
                        deltor: f32_chk(p.deltor),
                        lam: f32_chk(lambdas[s]),
                        phase_sin: f32_chk(ps),
                        phase_cos: f32_chk(pc),
                        pad1: 0.0,
                        pad2: 0.0,
                    });
                }
            }
            for (ip, t) in qb.impropers.iter().enumerate() {
                if t.atoms.len() != 4 || t.cod.len() < ns || t.atoms.iter().any(|&a| a >= n) {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                let coup = find_coupling(&qb.improper_couplings, ip, false);
                if let Some(c) = coup
                    && c.bond >= qb.bonds.len()
                {
                    self.full.aux.key = None;
                    return Ok(false);
                }
                for s in 0..ns {
                    let ic = t.cod[s];
                    if ic <= 0 {
                        continue;
                    }
                    let Some(&p) = qb.improper_types.get(ic as usize - 1) else {
                        self.full.aux.key = None;
                        return Ok(false);
                    };
                    let (ps, pc) = crate::bonded::sin_cos(p.imp0);
                    qb_impropers.push(GpuQImproper {
                        i: t.atoms[0] as u32,
                        j: t.atoms[1] as u32,
                        k: t.atoms[2] as u32,
                        l: t.atoms[3] as u32,
                        state: s as u32,
                        slot0: 0,
                        couple_bond: coup.map_or(-1, |c| c.bond as i32),
                        couple_flag: coup.map_or(0, |c| u32::from(c.flag == 1)),
                        bi: coup.map_or(0, |c| qb_bonds[c.bond].i),
                        bj: coup.map_or(0, |c| qb_bonds[c.bond].j),
                        fk: f32_chk(p.fk),
                        phase_sin: f32_chk(ps),
                        lam: f32_chk(lambdas[s]),
                        phase_cos: f32_chk(pc),
                        pad1: 0.0,
                        pad2: 0.0,
                    });
                }
            }
        }

        let (xwcent_hi, xwcent_lo) = split_vec3(input.xwcent(), self.origin);
        if !all_finite || !xwcent_hi.iter().chain(&xwcent_lo).all(|v| v.is_finite()) {
            self.full.aux.key = None;
            return Ok(false);
        }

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
        if total_tids > (u32::MAX as usize / 2) {
            self.full.aux.key = None;
            return Ok(false);
        }

        if self.full.aux.qqs.len < qqs.len() {
            self.full.aux.qqs = Shared::new(&self.device, qqs.len().max(1))?;
        }
        self.full.aux.qqs.as_mut_slice()[..qqs.len()].copy_from_slice(&qqs);
        if self.full.aux.qqs_beutler.len < qqs_beutler.len() {
            self.full.aux.qqs_beutler = Shared::new(&self.device, qqs_beutler.len().max(1))?;
        }
        self.full.aux.qqs_beutler.as_mut_slice()[..qqs_beutler.len()].copy_from_slice(&qqs_beutler);
        if self.full.aux.qqs_linear.len < qqs_linear.len() {
            self.full.aux.qqs_linear = Shared::new(&self.device, qqs_linear.len().max(1))?;
        }
        self.full.aux.qqs_linear.as_mut_slice()[..qqs_linear.len()].copy_from_slice(&qqs_linear);
        let c1_n_qq = match c1_kind {
            QKind::Beutler => qqs_beutler.len(),
            QKind::Linear => qqs_linear.len(),
            _ => 0,
        };
        self.full.aux.c1_kind = c1_kind;
        self.full.aux.c1_n_qq = c1_n_qq;
        self.full.aux.c1_uniforms.as_mut_slice()[0] = AuxQqC1Uniforms {
            n_qq: c1_n_qq as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        if self.full.aux.qqs_exp.len < qqs_exp.len() {
            self.full.aux.qqs_exp = Shared::new(&self.device, qqs_exp.len().max(1))?;
        }
        self.full.aux.qqs_exp.as_mut_slice()[..qqs_exp.len()].copy_from_slice(&qqs_exp);
        self.full.aux.n_qq_exp = qqs_exp.len();
        self.full.aux.exp_uniforms.as_mut_slice()[0] = AuxQqExpUniforms {
            n_qq: qqs_exp.len() as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        if self.full.aux.seq_groups.len < seq_groups.len() {
            self.full.aux.seq_groups = Shared::new(&self.device, seq_groups.len().max(1))?;
        }
        self.full.aux.seq_groups.as_mut_slice()[..seq_groups.len()].copy_from_slice(&seq_groups);
        if self.full.aux.seq_members.len < seq_members.len() {
            self.full.aux.seq_members = Shared::new(&self.device, seq_members.len().max(1))?;
        }
        self.full.aux.seq_members.as_mut_slice()[..seq_members.len()].copy_from_slice(&seq_members);
        self.full.aux.n_seq_groups = seq_groups.len();

        let wb_angle_tid0 = round32(wb_bonds.len());
        let wb_tors_tid0 = wb_angle_tid0 + round32(wb_angles.len());
        let wb_imp_tid0 = wb_tors_tid0 + round32(wb_torsions.len());
        let wb_total_tids = if !wb_impropers.is_empty() {
            wb_imp_tid0 + wb_impropers.len()
        } else if !wb_torsions.is_empty() {
            wb_tors_tid0 + wb_torsions.len()
        } else if !wb_angles.is_empty() {
            wb_angle_tid0 + wb_angles.len()
        } else {
            wb_bonds.len()
        };
        if self.full.aux.wb_bonds.len < wb_bonds.len() {
            self.full.aux.wb_bonds = Shared::new(&self.device, wb_bonds.len().max(1))?;
        }
        self.full.aux.wb_bonds.as_mut_slice()[..wb_bonds.len()].copy_from_slice(&wb_bonds);
        if self.full.aux.wb_angles.len < wb_angles.len() {
            self.full.aux.wb_angles = Shared::new(&self.device, wb_angles.len().max(1))?;
        }
        self.full.aux.wb_angles.as_mut_slice()[..wb_angles.len()].copy_from_slice(&wb_angles);
        if self.full.aux.wb_torsions.len < wb_torsions.len() {
            self.full.aux.wb_torsions = Shared::new(&self.device, wb_torsions.len().max(1))?;
        }
        self.full.aux.wb_torsions.as_mut_slice()[..wb_torsions.len()].copy_from_slice(&wb_torsions);
        if self.full.aux.wb_impropers.len < wb_impropers.len() {
            self.full.aux.wb_impropers = Shared::new(&self.device, wb_impropers.len().max(1))?;
        }
        self.full.aux.wb_impropers.as_mut_slice()[..wb_impropers.len()]
            .copy_from_slice(&wb_impropers);
        let wb_uni = WaterBondedUniforms {
            nbonds: wb_bonds.len() as u32,
            nangles: wb_angles.len() as u32,
            ntors: wb_torsions.len() as u32,
            nimps: wb_impropers.len() as u32,
            angle_tid0: wb_angle_tid0 as u32,
            tors_tid0: wb_tors_tid0 as u32,
            imp_tid0: wb_imp_tid0 as u32,
            total_tids: wb_total_tids as u32,
            bond_slot0: 0,
            angle_slot0: 0,
            tors_slot0: 0,
            imp_slot0: 0,
            ff_type: wb_ff_type,
            qgpu_singularity: wb_qgpu_sing,
            two_pi: 2.0 * PI_F32,
            pad0: 0,
        };
        self.full.aux.wb_uni = wb_uni;
        self.full.aux.wb_uniforms.as_mut_slice()[0] = wb_uni;

        let qb_urey_tid0 = round32(qb_angles.len());
        let qb_tors_tid0 = qb_urey_tid0 + round32(qb_ureys.len());
        let qb_imp_tid0 = qb_tors_tid0 + round32(qb_torsions.len());
        let qb_rest_total_tids = if !qb_impropers.is_empty() {
            qb_imp_tid0 + qb_impropers.len()
        } else if !qb_torsions.is_empty() {
            qb_tors_tid0 + qb_torsions.len()
        } else if !qb_ureys.is_empty() {
            qb_urey_tid0 + qb_ureys.len()
        } else {
            qb_angles.len()
        };
        if self.full.aux.qb_bonds.len < qb_bonds.len() {
            self.full.aux.qb_bonds = Shared::new(&self.device, qb_bonds.len().max(1))?;
        }
        self.full.aux.qb_bonds.as_mut_slice()[..qb_bonds.len()].copy_from_slice(&qb_bonds);
        if self.full.aux.qb_bond_states.len < qb_bond_states.len() {
            self.full.aux.qb_bond_states = Shared::new(&self.device, qb_bond_states.len().max(1))?;
        }
        self.full.aux.qb_bond_states.as_mut_slice()[..qb_bond_states.len()]
            .copy_from_slice(&qb_bond_states);
        if self.full.aux.qb_angles.len < qb_angles.len() {
            self.full.aux.qb_angles = Shared::new(&self.device, qb_angles.len().max(1))?;
        }
        self.full.aux.qb_angles.as_mut_slice()[..qb_angles.len()].copy_from_slice(&qb_angles);
        if self.full.aux.qb_ureys.len < qb_ureys.len() {
            self.full.aux.qb_ureys = Shared::new(&self.device, qb_ureys.len().max(1))?;
        }
        self.full.aux.qb_ureys.as_mut_slice()[..qb_ureys.len()].copy_from_slice(&qb_ureys);
        if self.full.aux.qb_torsions.len < qb_torsions.len() {
            self.full.aux.qb_torsions = Shared::new(&self.device, qb_torsions.len().max(1))?;
        }
        self.full.aux.qb_torsions.as_mut_slice()[..qb_torsions.len()].copy_from_slice(&qb_torsions);
        if self.full.aux.qb_impropers.len < qb_impropers.len() {
            self.full.aux.qb_impropers = Shared::new(&self.device, qb_impropers.len().max(1))?;
        }
        self.full.aux.qb_impropers.as_mut_slice()[..qb_impropers.len()]
            .copy_from_slice(&qb_impropers);
        if self.full.aux.qb_morse_persist.len < qb_bonds.len() {
            self.full.aux.qb_morse_persist = Shared::new(&self.device, qb_bonds.len().max(1))?;
        }
        let morse_state_len = qb_bonds.len() * qb_nstates;
        if self.full.aux.qb_morse_by_state.len < morse_state_len {
            self.full.aux.qb_morse_by_state = Shared::new(&self.device, morse_state_len.max(1))?;
        }
        self.resident.morse_resident = false;
        let qb_uni = QBondedUniforms {
            nstates: qb_nstates as u32,
            n_qbonds: qb_bonds.len() as u32,
            n_qangles: qb_angles.len() as u32,
            n_qurey: qb_ureys.len() as u32,
            n_qtors: qb_torsions.len() as u32,
            n_qimps: qb_impropers.len() as u32,
            urey_tid0: qb_urey_tid0 as u32,
            tors_tid0: qb_tors_tid0 as u32,
            imp_tid0: qb_imp_tid0 as u32,
            rest_total_tids: qb_rest_total_tids as u32,
            qgpu_singularity: qb_qgpu_sing,
            two_pi: 2.0 * PI_F32,
            lambdas: qb_lambdas,
            lambdas_lo: qb_lambdas_lo,
        };
        self.full.aux.qb_uni = qb_uni;
        self.full.aux.qb_uniforms.as_mut_slice()[0] = qb_uni;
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
        self.full.aux.neq_mode = neq_mode;
        if self.full.aux.qqs_gapsys_neq.len < qqs_gapsys_neq.len() {
            self.full.aux.qqs_gapsys_neq = Shared::new(&self.device, qqs_gapsys_neq.len().max(1))?;
        }
        self.full.aux.qqs_gapsys_neq.as_mut_slice()[..qqs_gapsys_neq.len()]
            .copy_from_slice(&qqs_gapsys_neq);
        self.full.aux.n_qq_gapsys_neq = qqs_gapsys_neq.len();
        self.full.aux.qq_gapsys_neq_uniforms.as_mut_slice()[0] = AuxQqC1Uniforms {
            n_qq: qqs_gapsys_neq.len() as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let neq_dist_tid0 = round32(neq_poses.len());
        let neq_angle_tid0 = neq_dist_tid0 + round32(neq_dists.len());
        let neq_rest_total_tids = if !neq_angles.is_empty() {
            neq_angle_tid0 + neq_angles.len()
        } else if !neq_dists.is_empty() {
            neq_dist_tid0 + neq_dists.len()
        } else {
            neq_poses.len()
        };
        if self.full.aux.rest_neq_poses.len < neq_poses.len() {
            self.full.aux.rest_neq_poses = Shared::new(&self.device, neq_poses.len().max(1))?;
        }
        self.full.aux.rest_neq_poses.as_mut_slice()[..neq_poses.len()].copy_from_slice(&neq_poses);
        if self.full.aux.rest_neq_dists.len < neq_dists.len() {
            self.full.aux.rest_neq_dists = Shared::new(&self.device, neq_dists.len().max(1))?;
        }
        self.full.aux.rest_neq_dists.as_mut_slice()[..neq_dists.len()].copy_from_slice(&neq_dists);
        if self.full.aux.rest_neq_angles.len < neq_angles.len() {
            self.full.aux.rest_neq_angles = Shared::new(&self.device, neq_angles.len().max(1))?;
        }
        self.full.aux.rest_neq_angles.as_mut_slice()[..neq_angles.len()]
            .copy_from_slice(&neq_angles);
        let rest_neq_uni = AuxRestNeqUniforms {
            n_pos: neq_poses.len() as u32,
            n_dist: neq_dists.len() as u32,
            n_angle: neq_angles.len() as u32,
            dist_tid0: neq_dist_tid0 as u32,
            angle_tid0: neq_angle_tid0 as u32,
            total_tids: neq_rest_total_tids as u32,
            pad0: 0,
            pad1: 0,
        };
        self.full.aux.rest_neq_uni = rest_neq_uni;
        self.full.aux.rest_neq_uniforms.as_mut_slice()[0] = rest_neq_uni;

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
        if gb.uni.acc_total_tids == 0 || gb.uni.n_bonded_atoms == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let pipe = if energies {
            &self.bonded_pipeline_acc_en
        } else {
            &self.bonded_pipeline_acc
        };
        encoder.setComputePipelineState(pipe);
        let term_buffers = [
            &self.atoms.buf,
            &gb.bonds.buf,
            &gb.angles.buf,
            &gb.tors_groups.buf,
            &gb.impropers.buf,
            &self.full.f_acc.buf,
            &self.full.nonfinite_flag.buf,
            &gb.uniforms.buf,
            &self.full.f_acc32.buf,
            &gb.tors_terms.buf,
        ];
        for (index, buffer) in term_buffers.into_iter().enumerate() {
            // SAFETY: bindings 0..10 of `bonded_terms_acc`, offset 0, buffers owned by
            // `self`. Accumulates normal bonded forces into 32-bit `f_acc32` (with 64-bit
            // `f_acc` spillover for `|f| > 256`) and ORs `nonfinite_flag` on overflow/NaN.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        if energies {
            // SAFETY: binding 10 of `bonded_terms_acc` (`WANT_ENERGIES = 1`), `tg_energies`
            // sized to `gb.acc_num_tg` 8-float records matching `dispatchThreadgroups(gb.acc_num_tg, 256)`.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&gb.tg_energies.buf), 0, 10);
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(gb.acc_num_tg), size(256));
        } else {
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(gb.uni.acc_total_tids as usize),
                size(self.bonded_acc_width),
            );
        }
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
            &self.full.f_acc.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.aux.uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: the nine bindings of `aux_terms`, offset 0, buffers owned
            // by `self`. Every atom index `< natom` was validated in `sync_aux`,
            // accumulating fixed-point forces directly into `f_acc`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(self.full.aux.uni.total_tids as usize),
            size(self.full.aux_width),
        );
    }

    #[allow(unsafe_code)]
    fn encode_aux_qq_c1_phase1(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        if self.full.aux.c1_n_qq == 0 {
            return;
        }
        let (pipe, width, qq_buf) = match self.full.aux.c1_kind {
            QKind::Beutler => (
                &self.full.aux_qq_beutler_pipe,
                self.full.aux_qq_beutler_width,
                &self.full.aux.qqs_beutler.buf,
            ),
            QKind::Linear => (
                &self.full.aux_qq_linear_pipe,
                self.full.aux_qq_linear_width,
                &self.full.aux.qqs_linear.buf,
            ),
            _ => return,
        };
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            qq_buf,
            &self.full.f_acc.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.aux.c1_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..5 of `aux_qq_beutler`/`aux_qq_linear`, offset 0,
            // buffers owned by `self`. Atom indices `< natom` were validated in
            // `sync_aux_inner`, accumulating fixed-point forces directly into `f_acc`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size(self.full.aux.c1_n_qq), size(width));
    }

    #[allow(unsafe_code)]
    fn encode_aux_qq_exp_phase1(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        if self.full.aux.n_qq_exp == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.full.aux_qq_exp_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.full.aux.qqs_exp.buf,
            &self.full.f_acc.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.aux.exp_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..5 of `aux_qq_exp`, offset 0, buffers owned by `self`.
            // Atom indices `< natom` validated in `sync_aux_inner`; forces accumulate into `f_acc`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(self.full.aux.n_qq_exp),
            size(self.full.aux_qq_exp_width),
        );
    }

    #[allow(unsafe_code)]
    fn encode_aux_seq_center_phase1(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        if self.full.aux.n_seq_groups == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.full.aux_seq_center_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.full.aux.seq_groups.buf,
            &self.full.aux.seq_members.buf,
            &self.full.f_acc.buf,
            &self.full.nonfinite_flag.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..5 of `aux_seq_center`, offset 0, buffers owned by `self`.
            // Group ranges and member atom indices `< natom` validated in `sync_aux_inner`;
            // forces accumulate directly into `f_acc`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            size(self.full.aux.n_seq_groups),
            size(256),
        );
    }

    #[allow(unsafe_code)]
    fn encode_water_bonded_phase1(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let total = self.full.aux.wb_uni.total_tids as usize;
        if total == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.full.water_bonded_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.full.aux.wb_bonds.buf,
            &self.full.aux.wb_angles.buf,
            &self.full.aux.wb_torsions.buf,
            &self.full.aux.wb_impropers.buf,
            &self.full.f_acc.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.aux.wb_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..8 of `water_bonded_terms`, offset 0, buffers owned by `self`.
            // Atom indices `< natom` validated in `sync_aux_inner`; forces accumulate into `f_acc`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder
            .dispatchThreads_threadsPerThreadgroup(size(total), size(self.full.water_bonded_width));
    }

    #[allow(unsafe_code)]
    fn encode_q_bonded_bonds_phase1(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let n_qb = self.full.aux.qb_uni.n_qbonds as usize;
        if n_qb == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.full.q_bonded_bonds_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.full.aux.qb_bonds.buf,
            &self.full.aux.qb_bond_states.buf,
            &self.full.aux.qb_morse_persist.buf,
            &self.full.aux.qb_morse_by_state.buf,
            &self.full.f_acc.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.aux.qb_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..8 of `q_bonded_bonds`, offset 0, buffers owned by `self`.
            // All bond/state/atom indices validated in `sync_aux_inner`; forces accumulate into `f_acc`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(n_qb),
            size(self.full.q_bonded_bonds_width),
        );
    }

    #[allow(unsafe_code)]
    fn encode_q_bonded_rest_phase2(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let total = self.full.aux.qb_uni.rest_total_tids as usize;
        if total == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.full.q_bonded_rest_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.full.aux.qb_angles.buf,
            &self.full.aux.qb_ureys.buf,
            &self.full.aux.qb_torsions.buf,
            &self.full.aux.qb_impropers.buf,
            &self.full.aux.qb_morse_by_state.buf,
            &self.full.f_acc.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.aux.qb_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..9 of `q_bonded_rest`, offset 0, buffers owned by `self`.
            // All term, coupling-bond, and atom indices validated in `sync_aux_inner`;
            // forces accumulate directly into `f_acc`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(total),
            size(self.full.q_bonded_rest_width),
        );
    }

    fn upload_morse_state(&mut self, morse: &MorseState) {
        let n_qb = self.full.aux.qb_uni.n_qbonds as usize;
        if n_qb == 0 {
            return;
        }
        let dst = self.full.aux.qb_morse_persist.as_mut_slice();
        for ib in 0..n_qb {
            let e = morse.e_morse_d.get(ib).copied().unwrap_or(0.0);
            let dm = morse.d_morse_i.get(ib).copied().unwrap_or([0.0; 3]);
            let e_hi = e as f32;
            let dm0_hi = dm[0] as f32;
            let dm1_hi = dm[1] as f32;
            let dm2_hi = dm[2] as f32;
            dst[ib] = [
                e_hi,
                dm0_hi,
                dm1_hi,
                dm2_hi,
                (e - f64::from(e_hi)) as f32,
                (dm[0] - f64::from(dm0_hi)) as f32,
                (dm[1] - f64::from(dm1_hi)) as f32,
                (dm[2] - f64::from(dm2_hi)) as f32,
            ];
        }
    }

    fn download_morse_state(&self, morse: &mut MorseState) {
        let n_qb = self.full.aux.qb_uni.n_qbonds as usize;
        if n_qb == 0 {
            return;
        }
        let src = self.full.aux.qb_morse_persist.as_slice();
        if morse.e_morse_d.len() < n_qb {
            morse.e_morse_d.resize(n_qb, 0.0);
            morse.d_morse_i.resize(n_qb, [0.0; 3]);
            morse.d_morse_j.resize(n_qb, [0.0; 3]);
        }
        for ib in 0..n_qb {
            let v = src[ib];
            morse.e_morse_d[ib] = f64::from(v[0]) + f64::from(v[4]);
            let dmi = [
                f64::from(v[1]) + f64::from(v[5]),
                f64::from(v[2]) + f64::from(v[6]),
                f64::from(v[3]) + f64::from(v[7]),
            ];
            morse.d_morse_i[ib] = dmi;
            morse.d_morse_j[ib] = [-dmi[0], -dmi[1], -dmi[2]];
        }
    }

    fn has_any_aux_batch(&self) -> bool {
        self.full.aux.uni.total_tids > 0
            || (self.full.aux.c1_n_qq > 0
                && matches!(self.full.aux.c1_kind, QKind::Beutler | QKind::Linear))
            || self.full.aux.n_qq_exp > 0
            || self.full.aux.n_qq_gapsys_neq > 0
            || self.full.aux.rest_neq_uni.total_tids > 0
            || self.full.aux.n_seq_groups > 0
            || self.full.aux.wb_uni.total_tids > 0
            || self.full.aux.qb_uni.n_qbonds > 0
            || self.full.aux.qb_uni.rest_total_tids > 0
    }

    fn encode_aux_phase1_batch(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        self.encode_aux_phase1(encoder);
        self.encode_aux_qq_c1_phase1(encoder);
        self.encode_aux_qq_exp_phase1(encoder);
        self.encode_aux_seq_center_phase1(encoder);
        self.encode_water_bonded_phase1(encoder);
        self.encode_q_bonded_bonds_phase1(encoder);
    }

    #[allow(unsafe_code)]
    fn encode_aux_phase1_batch_neq(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        neq_offset: usize,
    ) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        // Static `ipsi == 0` restraints (`poses`/`dists`/`angles`/`walls`, `qqs` is empty in NEQ).
        self.encode_aux_phase1(encoder);
        self.encode_aux_seq_center_phase1(encoder);
        self.encode_water_bonded_phase1(encoder);
        // Dynamic Gapsys Q-Q NEQ.
        if self.full.aux.n_qq_gapsys_neq > 0 {
            encoder.setComputePipelineState(&self.full.aux_qq_gapsys_neq_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
                &self.full.aux.qqs_gapsys_neq.buf,
                &self.full.f_acc.buf,
                &self.full.nonfinite_flag.buf,
                &self.full.aux.qq_gapsys_neq_uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: bindings 0..5 of `aux_qq_gapsys_neq`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            // SAFETY: binding 5 (`NeqStepSlot`), 256-byte aligned offset into `step_neq_unis`.
            unsafe {
                encoder.setBuffer_offset_atIndex(
                    Some(&self.resident.step_neq_unis.buf),
                    neq_offset,
                    5,
                );
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(self.full.aux.n_qq_gapsys_neq),
                size(self.full.aux_qq_gapsys_neq_width),
            );
        }
        // Dynamic Linear Q-Q NEQ.
        if self.full.aux.c1_kind == QKind::Linear && self.full.aux.c1_n_qq > 0 {
            encoder.setComputePipelineState(&self.full.aux_qq_linear_neq_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
                &self.full.aux.qqs_linear.buf,
                &self.full.f_acc.buf,
                &self.full.nonfinite_flag.buf,
                &self.full.aux.c1_uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: bindings 0..5 of `aux_qq_linear_neq`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            // SAFETY: binding 5 (`NeqStepSlot`), 256-byte aligned offset into `step_neq_unis`.
            unsafe {
                encoder.setBuffer_offset_atIndex(
                    Some(&self.resident.step_neq_unis.buf),
                    neq_offset,
                    5,
                );
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(self.full.aux.c1_n_qq),
                size(self.full.aux_qq_linear_neq_width),
            );
        }
        // Dynamic Linear LJ code-2 exponential Q-Q NEQ.
        if self.full.aux.n_qq_exp > 0 {
            encoder.setComputePipelineState(&self.full.aux_qq_exp_neq_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
                &self.full.aux.qqs_exp.buf,
                &self.full.f_acc.buf,
                &self.full.nonfinite_flag.buf,
                &self.full.aux.exp_uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: bindings 0..5 of `aux_qq_exp_neq`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            // SAFETY: binding 5 (`NeqStepSlot`), 256-byte aligned offset into `step_neq_unis`.
            unsafe {
                encoder.setBuffer_offset_atIndex(
                    Some(&self.resident.step_neq_unis.buf),
                    neq_offset,
                    5,
                );
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(self.full.aux.n_qq_exp),
                size(self.full.aux_qq_exp_neq_width),
            );
        }
        // Dynamic state-weighted (`ipsi > 0`) input restraints NEQ.
        if self.full.aux.rest_neq_uni.total_tids > 0 {
            encoder.setComputePipelineState(&self.full.aux_rest_neq_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
                &self.full.aux.rest_neq_poses.buf,
                &self.full.aux.rest_neq_dists.buf,
                &self.full.aux.rest_neq_angles.buf,
                &self.full.f_acc.buf,
                &self.full.nonfinite_flag.buf,
                &self.full.aux.rest_neq_uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: bindings 0..7 of `aux_rest_neq`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            // SAFETY: binding 7 (`NeqStepSlot`), 256-byte aligned offset into `step_neq_unis`.
            unsafe {
                encoder.setBuffer_offset_atIndex(
                    Some(&self.resident.step_neq_unis.buf),
                    neq_offset,
                    7,
                );
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(self.full.aux.rest_neq_uni.total_tids as usize),
                size(self.full.aux_rest_neq_width),
            );
        }
        // Dynamic Q-bonded Phase 1 (harmonic & Morse bonds) NEQ.
        if self.full.aux.qb_uni.n_qbonds > 0 {
            encoder.setComputePipelineState(&self.full.q_bonded_bonds_neq_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
                &self.full.aux.qb_bonds.buf,
                &self.full.aux.qb_bond_states.buf,
                &self.full.aux.qb_morse_persist.buf,
                &self.full.aux.qb_morse_by_state.buf,
                &self.full.f_acc.buf,
                &self.full.nonfinite_flag.buf,
                &self.full.aux.qb_uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: bindings 0..8 of `q_bonded_bonds_neq`, offset 0, buffers owned by `self`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            // SAFETY: binding 8 (`NeqStepSlot`), 256-byte aligned offset into `step_neq_unis`.
            unsafe {
                encoder.setBuffer_offset_atIndex(
                    Some(&self.resident.step_neq_unis.buf),
                    neq_offset,
                    8,
                );
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(self.full.aux.qb_uni.n_qbonds as usize),
                size(self.full.q_bonded_bonds_neq_width),
            );
        }
    }

    #[allow(unsafe_code)]
    fn encode_q_bonded_rest_phase2_neq(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        neq_offset: usize,
    ) {
        if self.full.aux.qb_uni.rest_total_tids == 0 {
            return;
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.full.q_bonded_rest_neq_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.full.aux.qb_angles.buf,
            &self.full.aux.qb_ureys.buf,
            &self.full.aux.qb_torsions.buf,
            &self.full.aux.qb_impropers.buf,
            &self.full.aux.qb_morse_by_state.buf,
            &self.full.f_acc.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.aux.qb_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..9 of `q_bonded_rest_neq`, offset 0, buffers owned by `self`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        // SAFETY: binding 9 (`NeqStepSlot`), 256-byte aligned offset into `step_neq_unis`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&self.resident.step_neq_unis.buf), neq_offset, 9);
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(self.full.aux.qb_uni.rest_total_tids as usize),
            size(self.full.q_bonded_rest_neq_width),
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
            &self.full.f_acc.buf,
            &self.q.q_out.buf,
            &self.q.q_atom_reduce_idx.buf,
            &self.q.q_reduce_slots.buf,
            &self.q.qp_part.buf,
            &self.q.qw_part.buf,
            &self.full.lrf.atom_group.buf,
            &self.full.lrf.centre.buf,
            &self.full.lrf.phi.buf,
            &self.full.fix.fix_atoms.buf,
            &self.full.wpol.out.buf,
            &self.full.f_tot.buf,
            &self.full.nonfinite_flag.buf,
            &self.full.combine_uniforms.buf,
            &self.resident.thermo_state.buf,
            &self.full.f_acc32.buf,
            &self.q.q_f_acc.buf,
        ];
        for (index, buffer) in base_buffers.into_iter().enumerate() {
            // SAFETY: bindings 0..19 of `combine_forces`, offset 0, buffers owned
            // by `self`. Reads and clears `f_acc32[i]`, `f_acc[i]`, and `q_f_acc[qi]`,
            // and writes `f_tot[0..natom]`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        if energies {
            // SAFETY: binding 19 (`tg_energies`, `combine_num_tg` 20-float records).
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&self.full.tg_energies.buf), 0, 19);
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
        encoder.setComputePipelineState(&self.full.combine_leap_pipe);
        let buffers = [
            &self.atoms.buf,
            &self.out_grad.buf,
            &self.full.f_acc.buf,
            &self.q.q_out.buf,
            &self.q.q_atom_reduce_idx.buf,
            &self.q.q_reduce_slots.buf,
            &self.q.qp_part.buf,
            &self.q.qw_part.buf,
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
            &self.full.f_acc32.buf,
            &self.q.q_f_acc.buf,
        ];
        for (index, buffer) in buffers.into_iter().enumerate() {
            // SAFETY: bindings 0..24 of `combine_and_leap_grad`, offset 0, buffers owned by `self`.
            // Each thread `i < natom` exclusively reads/clears `f_acc32[i]`/`f_acc[i]`/`q_f_acc[qi]`,
            // updates `atoms`/`x_old`/`v`, and relaxed-ORs `batch_error_flag` on nonfinite gradient.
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

    #[allow(unsafe_code)]
    fn encode_combine_and_leap_grad_snap(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        step_offset: usize,
    ) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let sb = self.resident.snap_buf_idx;
        let (snap_hi, snap_lo) = match (&self.resident.snap_x_hi[sb], &self.resident.snap_x_lo[sb])
        {
            (Some(h), Some(l)) => (&h.buf, &l.buf),
            _ => (
                &self.resident.dummy_f32_4.buf,
                &self.resident.dummy_f32_4.buf,
            ),
        };
        encoder.setComputePipelineState(&self.full.combine_leap_snap_pipe);
        let buffers = [
            &self.atoms.buf,
            &self.out_grad.buf,
            &self.full.f_acc.buf,
            &self.q.q_out.buf,
            &self.q.q_atom_reduce_idx.buf,
            &self.q.q_reduce_slots.buf,
            &self.q.qp_part.buf,
            &self.q.qw_part.buf,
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
            &self.full.f_acc32.buf,
            &self.q.q_f_acc.buf,
            snap_hi,
            snap_lo,
        ];
        for (index, buffer) in buffers.into_iter().enumerate() {
            // SAFETY: bindings 0..26 of `combine_and_leap_grad_snap`, offset 0, buffers owned
            // by `self`. Each thread `i < natom` exclusively reads/clears `f_acc32[i]`/`f_acc[i]`/
            // `q_f_acc[qi]`, updates `atoms`/`x_old`/`v`, writes `snap_x[obs_slot * natom + i]`
            // when `obs_slot >= 0` (`< MAX_BATCH_SNAPS`), and relaxed-ORs `batch_error_flag` on
            // nonfinite coordinates or gradient.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        // SAFETY: binding 26 (`StepSnapUniform`), 256-byte aligned offset into `step_int_unis`.
        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(&self.resident.step_int_unis.buf),
                step_offset,
                26,
            );
        }
        let tg_w = self.full.combine_leap_snap_width.max(128).min(
            self.full
                .combine_leap_snap_pipe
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
        let use_tile = self.use_tile_pairs();
        self.full.combine_uniforms.as_mut_slice()[0] = CombineUniforms {
            natom: n as u32,
            nat_solute: self.nat_solute as u32,
            n_bonded_atoms,
            pairs_active: 1,
            bonded_active: u32::from(run_bonded),
            q_active: if run_q { 2 } else { 0 },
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
        if use_tile {
            self.encode_pair_forces_tile(&encoder, energies);
        } else {
            self.encode_pair_forces(&encoder, energies, true);
        }
        if run_q {
            self.encode_q_phase1_batch(&encoder);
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
        // Barrier 1: Phase 1 writes visible to Phase 3 `combine_forces` (Q-atom
        // reduction is fused inline in `combine_forces`, eliminating `q_phase2` + Barrier 2).
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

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
                && gb.acc_num_tg > 0
            {
                for r in &gb.tg_energies.as_slice()[..gb.acc_num_tg] {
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
            self.full.f_acc.as_mut_slice().fill([0; 6]);
            self.full.f_acc32.as_mut_slice().fill([0; 3]);
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
            self.q.q_f_acc.as_mut_slice().fill([0; 6]);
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

        // Validate and decompose SHAKE molecules into atom-disjoint GPU tasks.
        // Molecules that share an atom (e.g. disulfide-bridged protein chains
        // under `shake_solute on`) are clustered and run sequentially in exact
        // molecule order inside one `shake_general_components` thread; isolated
        // molecules are split into connected constraint components so waters
        // and H-bond stars hit the register-only `shake_small_components` path.
        let mut shake_comps_small: Vec<(Vec<usize>, Vec<crate::shake::Constraint>)> = Vec::new();
        let mut shake_general_clusters: Vec<Vec<Vec<crate::shake::Constraint>>> = Vec::new();
        let non_empty_mols: Vec<&[crate::shake::Constraint]> = p
            .shake
            .molecules
            .iter()
            .filter(|m| !m.is_empty())
            .map(Vec::as_slice)
            .collect();
        let nm = non_empty_mols.len();
        if nm > 0 {
            let mut mol_parent: Vec<usize> = (0..nm).collect();
            let find = |parent: &mut [usize], mut x: usize| -> usize {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            };
            let mut atom_owner = vec![usize::MAX; n];
            for (mi, m) in non_empty_mols.iter().enumerate() {
                for c in *m {
                    if c.i >= n || c.j >= n {
                        return fail(self);
                    }
                    for a in [c.i, c.j] {
                        if atom_owner[a] == usize::MAX {
                            atom_owner[a] = mi;
                        } else {
                            let ra = find(&mut mol_parent, atom_owner[a]);
                            let rb = find(&mut mol_parent, mi);
                            if ra != rb {
                                mol_parent[rb] = ra;
                            }
                        }
                    }
                }
            }
            let mut root_to_cluster = vec![usize::MAX; nm];
            let mut clusters: Vec<Vec<usize>> = Vec::new();
            for mi in 0..nm {
                let r = find(&mut mol_parent, mi);
                if root_to_cluster[r] == usize::MAX {
                    root_to_cluster[r] = clusters.len();
                    clusters.push(Vec::new());
                }
                clusters[root_to_cluster[r]].push(mi);
            }
            for cluster in clusters {
                if cluster.len() > 1 {
                    // Multi-molecule overlapping cluster: run molecules sequentially in order.
                    shake_general_clusters.push(
                        cluster
                            .into_iter()
                            .map(|mi| non_empty_mols[mi].to_vec())
                            .collect(),
                    );
                    continue;
                }
                let m = non_empty_mols[cluster[0]];
                let mut mol_atoms: Vec<usize> = Vec::with_capacity(m.len() + 1);
                for c in m {
                    mol_atoms.push(c.i);
                    mol_atoms.push(c.j);
                }
                mol_atoms.sort_unstable();
                mol_atoms.dedup();
                let mut parent: Vec<usize> = (0..mol_atoms.len()).collect();
                for c in m {
                    let li = mol_atoms.binary_search(&c.i).unwrap();
                    let lj = mol_atoms.binary_search(&c.j).unwrap();
                    let ri = find(&mut parent, li);
                    let rj = find(&mut parent, lj);
                    if ri != rj {
                        parent[rj] = ri;
                    }
                }
                let mut root_to_comp = vec![usize::MAX; mol_atoms.len()];
                let mut comp_atoms: Vec<Vec<usize>> = Vec::new();
                let mut comp_constrs: Vec<Vec<crate::shake::Constraint>> = Vec::new();
                for (idx, &a) in mol_atoms.iter().enumerate() {
                    let r = find(&mut parent, idx);
                    if root_to_comp[r] == usize::MAX {
                        root_to_comp[r] = comp_atoms.len();
                        comp_atoms.push(Vec::new());
                        comp_constrs.push(Vec::new());
                    }
                    comp_atoms[root_to_comp[r]].push(a);
                }
                for &c in m {
                    let li = mol_atoms.binary_search(&c.i).unwrap();
                    let r = find(&mut parent, li);
                    comp_constrs[root_to_comp[r]].push(c);
                }
                for (atoms, constrs) in comp_atoms.into_iter().zip(comp_constrs) {
                    if constrs.is_empty() {
                        continue;
                    }
                    if atoms.len() <= 4 && constrs.len() <= 3 {
                        shake_comps_small.push((atoms, constrs));
                    } else {
                        shake_general_clusters.push(vec![constrs]);
                    }
                }
            }
        }
        let n_shake_small = shake_comps_small.len();
        let n_shake_general = shake_general_clusters.len();
        let mut shake_comps: Vec<GpuShakeComp> =
            Vec::with_capacity(n_shake_small + n_shake_general);
        let mut shake_mols: Vec<GpuShakeMol> = Vec::new();
        let mut shake_atoms: Vec<GpuShakeAtom> = Vec::new();
        let mut shake_constrs: Vec<GpuShakeConstr> = Vec::new();
        let strict = p.shake.strict;
        let shake_tol_f64 = if strict {
            crate::shake::STRICT_TOL
        } else {
            f64::from(0.0001_f32)
        };
        let make_constr =
            |c: &crate::shake::Constraint, local_i: u32, local_j: u32| -> GpuShakeConstr {
                let wi = p.shake.winv[c.i];
                let wj = p.shake.winv[c.j];
                let inv_msum = if strict {
                    f64::from(wi) + f64::from(wj)
                } else {
                    f64::from(wi + wj)
                };
                let (dist2_hi, dist2_lo) = split_hi_lo(c.dist2);
                let (tol_dist2_hi, tol_dist2_lo) = split_hi_lo(shake_tol_f64 * c.dist2);
                let (two_inv_msum_hi, two_inv_msum_lo) = split_hi_lo(2.0 * inv_msum);
                let (min_proj_hi, min_proj_lo) = split_hi_lo(1.0e-6_f64 * c.dist2);
                GpuShakeConstr {
                    local_i,
                    local_j,
                    global_i: c.i as u32,
                    global_j: c.j as u32,
                    winv_i: wi,
                    winv_j: wj,
                    dist2_hi,
                    dist2_lo,
                    tol_dist2_hi,
                    tol_dist2_lo,
                    two_inv_msum_hi,
                    two_inv_msum_lo,
                    min_proj_hi,
                    min_proj_lo,
                    pad0: 0,
                    pad1: 0,
                }
            };
        for (atoms, constrs) in shake_comps_small {
            let atom_offset = shake_atoms.len() as u32;
            let constr_offset = shake_constrs.len() as u32;
            for &a in &atoms {
                shake_atoms.push(GpuShakeAtom {
                    global_atom: a as u32,
                    winv: p.shake.winv[a],
                    pad0: 0,
                    pad1: 0,
                });
            }
            for c in &constrs {
                let li = atoms.binary_search(&c.i).unwrap() as u32;
                let lj = atoms.binary_search(&c.j).unwrap() as u32;
                shake_constrs.push(make_constr(c, li, lj));
            }
            shake_comps.push(GpuShakeComp {
                atom_offset,
                n_atoms: atoms.len() as u32,
                constr_offset,
                n_constr: constrs.len() as u32,
            });
        }
        for mols in shake_general_clusters {
            let mol_offset = shake_mols.len() as u32;
            let n_mols = mols.len() as u32;
            let first_c = shake_constrs.len() as u32;
            let mut total_c = 0u32;
            for constrs in mols {
                let c0 = shake_constrs.len() as u32;
                let nc = constrs.len() as u32;
                for c in &constrs {
                    shake_constrs.push(make_constr(c, 0, 0));
                }
                shake_mols.push(GpuShakeMol {
                    constr_offset: c0,
                    n_constr: nc,
                    pad0: 0,
                    pad1: 0,
                });
                total_c += nc;
            }
            shake_comps.push(GpuShakeComp {
                atom_offset: mol_offset,
                n_atoms: n_mols,
                constr_offset: first_c,
                n_constr: total_c,
            });
        }
        let shake_uni = ShakeUniforms {
            n_small: n_shake_small as u32,
            n_general: n_shake_general as u32,
            strict: u32::from(strict),
            max_iter: 1000,
            record_iters: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        if self.resident.shake_comps.len < shake_comps.len() {
            self.resident.shake_comps = Shared::new(&self.device, shake_comps.len().max(1))?;
        }
        self.resident.shake_comps.as_mut_slice()[..shake_comps.len()].copy_from_slice(&shake_comps);
        if self.resident.shake_mols.len < shake_mols.len() {
            self.resident.shake_mols = Shared::new(&self.device, shake_mols.len().max(1))?;
        }
        self.resident.shake_mols.as_mut_slice()[..shake_mols.len()].copy_from_slice(&shake_mols);
        if self.resident.shake_atoms.len < shake_atoms.len() {
            self.resident.shake_atoms = Shared::new(&self.device, shake_atoms.len().max(1))?;
        }
        self.resident.shake_atoms.as_mut_slice()[..shake_atoms.len()].copy_from_slice(&shake_atoms);
        if self.resident.shake_constrs.len < shake_constrs.len() {
            self.resident.shake_constrs = Shared::new(&self.device, shake_constrs.len().max(1))?;
        }
        self.resident.shake_constrs.as_mut_slice()[..shake_constrs.len()]
            .copy_from_slice(&shake_constrs);
        if self.resident.shake_ready.len < shake_constrs.len() {
            self.resident.shake_ready = Shared::new(&self.device, shake_constrs.len().max(1))?;
        }
        if self.resident.shake_iters.len < shake_comps.len() {
            self.resident.shake_iters = Shared::new(&self.device, shake_comps.len().max(1))?;
        }
        self.resident.shake_uni = shake_uni;
        self.resident.shake_uniforms.as_mut_slice()[0] = shake_uni;
        self.resident.n_shake_small = n_shake_small;
        self.resident.n_shake_general = n_shake_general;

        let has_constraints =
            !lincs_comps.is_empty() || !settle_ox_u32.is_empty() || !shake_comps.is_empty();
        let (inv_dt_hi, inv_dt_lo) = split_hi_lo(1.0 / p.dt);
        let origin_bits = self.origin.map(f64::to_bits);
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
            pack_solute: 0,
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
            origin_bits_lo: origin_bits.map(|b| b as u32),
            origin_bits_hi: origin_bits.map(|b| (b >> 32) as u32),
            pad_origin: [0; 2],
        };
        self.resident.int_uniforms.as_mut_slice()[0] = self.resident.int_uni;
        self.resident.active = true;
        self.resident.key = Some(IntegratorKey::new(p));
        Ok(true)
    }

    fn ensure_snap_buffers(&mut self, sb: usize) -> Result<(), String> {
        if self.resident.snap_x_hi[sb].is_none() {
            let cap = MAX_BATCH_SNAPS * self.natom;
            self.resident.snap_x_hi[sb] = Some(Shared::new(&self.device, cap)?);
            self.resident.snap_x_lo[sb] = Some(Shared::new(&self.device, cap)?);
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

    /// Read-only slices `(snap_x_hi, snap_x_lo, origin)` of snapshot ring `snap_buf`
    /// for parallel CPU unpacking while the next GPU batch writes into `snap_buf ^ 1`.
    pub fn snap_x_slices(&self, snap_buf: usize) -> (&[[f32; 4]], &[[f32; 4]], [f64; 3]) {
        let sh = self.resident.snap_x_hi[snap_buf]
            .as_ref()
            .expect("snap_x_hi")
            .as_slice();
        let sl = self.resident.snap_x_lo[snap_buf]
            .as_ref()
            .expect("snap_x_lo")
            .as_slice();
        (sh, sl, self.origin)
    }

    pub fn download_snap_x_from(&self, snap_buf: usize, slot: usize) -> Vec<f64> {
        let n = self.natom;
        let (sh, sl, origin) = self.snap_x_slices(snap_buf);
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
        let sb = self.resident.snap_buf_idx;
        let (snap_hi, snap_lo) = match (&self.resident.snap_x_hi[sb], &self.resident.snap_x_lo[sb])
        {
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
        // Dispatch longest-running buckets first (`other` / `star3`) so the 6-warp
        // star-3 clusters overlap with `settle`, `star2`, and `single` instead of trailing.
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
        dispatch_bucket(
            &self.resident.lincs_star3_pipe,
            self.resident.lincs_star3_width,
            self.resident.n_lincs_star3,
        );
        dispatch_bucket(
            &self.resident.lincs_star2_pipe,
            self.resident.lincs_star2_width,
            self.resident.n_lincs_star2,
        );
        dispatch_bucket(
            &self.resident.lincs_single_pipe,
            self.resident.lincs_single_width,
            self.resident.n_lincs_single,
        );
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
    fn encode_shake(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        if self.resident.n_shake_small > 0 {
            encoder.setComputePipelineState(&self.resident.shake_small_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
                &self.resident.x_old_hi.buf,
                &self.resident.x_old_lo.buf,
                &self.resident.shake_comps.buf,
                &self.resident.shake_atoms.buf,
                &self.resident.shake_constrs.buf,
                &self.resident.batch_error_flag.buf,
                &self.resident.shake_iters.buf,
                &self.resident.shake_uniforms.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: bindings 0..9 of `shake_small_components`, offset 0, buffers owned
                // by `self`. Components have mutually disjoint atom sets validated in
                // `sync_integrator`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(self.resident.n_shake_small),
                size(self.resident.shake_small_width),
            );
        }
        if self.resident.n_shake_general > 0 {
            encoder.setComputePipelineState(&self.resident.shake_general_pipe);
            for (index, buffer) in [
                &self.atoms.buf,
                &self.resident.x_old_hi.buf,
                &self.resident.x_old_lo.buf,
                &self.resident.shake_comps.buf,
                &self.resident.shake_constrs.buf,
                &self.resident.shake_ready.buf,
                &self.resident.batch_error_flag.buf,
                &self.resident.shake_iters.buf,
                &self.resident.shake_uniforms.buf,
                &self.resident.shake_mols.buf,
            ]
            .into_iter()
            .enumerate()
            {
                // SAFETY: bindings 0..10 of `shake_general_components`, offset 0, buffers owned
                // by `self`. General clusters have disjoint atoms and disjoint constraint
                // slices in `shake_ready`.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(self.resident.n_shake_general),
                size(self.resident.shake_general_width),
            );
        }
    }

    #[allow(unsafe_code)]
    fn encode_inject_batch_error(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let one = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.resident.inject_batch_error_pipe);
        // SAFETY: binding 0 of `inject_batch_error` is `batch_error_flag` (1 u32), owned by `self`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&self.resident.batch_error_flag.buf), 0, 0)
        };
        encoder.dispatchThreads_threadsPerThreadgroup(one, one);
    }

    #[allow(unsafe_code)]
    fn encode_init_ekin(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.resident.init_ekin_pipe);
        for (index, buffer) in [
            &self.atoms.buf,
            &self.resident.v_hi.buf,
            &self.resident.v_lo.buf,
            &self.resident.atom_meta.buf,
            &self.resident.ke_tg.buf,
            &self.resident.batch_error_flag.buf,
            &self.resident.int_uniforms.buf,
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: bindings 0..7 of `init_ekin`, offset 0, buffers owned by
            // `self`. Reads `atoms[0..natom]`, `v_hi/v_lo[0..natom]`, and
            // `atom_meta[0..natom]`, and writes `ke_tg[0..combine_num_tg]`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        encoder
            .dispatchThreadgroups_threadsPerThreadgroup(size(self.full.combine_num_tg), size(256));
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
        let sb = self.resident.snap_buf_idx;
        let (snap_hi, snap_lo) = match (&self.resident.snap_x_hi[sb], &self.resident.snap_x_lo[sb])
        {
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
        // binding 12 (`atoms_f4`), compact 16-byte `(hi, q)` mirror for fast pair/LRF kernels;
        // bindings 13..14 (`atom_to_packed`, `p_a4`) maintain packed solute coordinates inline.
        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(&self.resident.step_int_unis.buf),
                step_offset,
                11,
            );
            encoder.setBuffer_offset_atIndex(Some(&self.atoms_f4.buf), 0, 12);
            encoder.setBuffer_offset_atIndex(Some(&self.tile.atom_to_packed.buf), 0, 13);
            encoder.setBuffer_offset_atIndex(Some(&self.tile.p_a4.buf), 0, 14);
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
        morse: &MorseState,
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
        let run_q = with_q && self.q.batch_kind != QKind::None;
        let (n_bonded_atoms, run_bonded, bonded_num_tg) =
            match self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) {
                Some(gb) if gb.uni.acc_total_tids > 0 && gb.uni.n_bonded_atoms > 0 => {
                    (gb.uni.n_bonded_atoms, true, gb.acc_num_tg)
                }
                _ => (0, false, 0),
            };
        let run_aux = self.full.aux.uni.total_tids > 0;
        let any_aux = self.has_any_aux_batch();
        let run_qb_rest = self.full.aux.qb_uni.rest_total_tids > 0;
        let with_qbonds = self.full.aux.qb_uni.n_qbonds > 0;
        let nsh = restraints.shells.len();
        let run_wpol = restraints.wpol_restr && nwat > 0 && nsh > 0 && nsh <= 16;

        // Allocate snapshot ring buffers lazily if any step needs a snapshot.
        let mut next_snap = 0usize;
        let mut step_slots: Vec<(i32, i32, bool, bool)> = Vec::with_capacity(requests.len());
        let mut any_neq = false;
        for req in requests {
            if req.neq_step.is_some() {
                any_neq = true;
            }
            let obs_slot = if req.observed || req.want_snap_x {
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
            step_slots.push((obs_slot, trj_slot, req.want_grms, req.observed));
        }
        assert!(
            next_snap <= MAX_BATCH_SNAPS,
            "Metal: batch requested {next_snap} snapshots > MAX_BATCH_SNAPS ({MAX_BATCH_SNAPS})"
        );
        let snap_buf = self.resident.snap_buf_idx;
        if next_snap > 0 {
            self.ensure_snap_buffers(snap_buf)?;
        }
        if any_neq {
            let dst = self.resident.step_neq_unis.as_mut_slice();
            for (s, req) in requests.iter().enumerate() {
                let p = req.neq_step.unwrap_or_default();
                dst[s] = NeqStepSlot {
                    lam: p.lam,
                    lj_scale: p.lj_scale,
                    q_factor: p.q_factor,
                    lam_lo: p.lam_lo,
                    pad: [0; 56],
                };
            }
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
        if with_qbonds && (!xv_resident || !self.resident.morse_resident) {
            self.upload_morse_state(morse);
        }
        let thermo_resident = self.resident.state_resident
            && self.resident.last_downloaded_thermo == Some(thermo_key);
        if !thermo_resident {
            // Upload the host's current `tscale` before `init_ekin + temp_update(u32::MAX)`.
            // For every normal nonzero-KE group `temp_update` overwrites `tscale` from `ke_tg`
            // (preserving exact GPU `Ds` bits). For a zero-KE group, `temp_update`'s init path
            // keeps the uploaded `tscale` instead of re-applying `sqrt(1 + ratio * 1.0)`, so a
            // mid-run residency break or overflow retry stays bit-identical to an uninterrupted
            // run (issue #65).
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
            for (s, &(obs_slot, trj_slot, want_grms, _)) in step_slots.iter().enumerate() {
                dst[s] = StepIntUniform {
                    step_idx: s as u32,
                    obs_slot,
                    trj_slot,
                    want_grms: u32::from(want_grms),
                    pad: [0; 60],
                };
            }
            if !thermo_resident {
                dst[MAX_BATCH_STEPS] = StepIntUniform {
                    step_idx: u32::MAX,
                    obs_slot: -1,
                    trj_slot: -1,
                    want_grms: 0,
                    pad: [0; 60],
                };
            }
        }
        let use_tile = self.use_tile_pairs_for_rebuild()
            && (requests[0].rebuild_lists || self.tile.lists_valid);
        self.resident.int_uni.bonded_active = u32::from(run_bonded);
        self.resident.int_uni.bonded_num_tg = bonded_num_tg as u32;
        self.resident.int_uni.combine_num_tg = self.full.combine_num_tg as u32;
        self.resident.int_uni.wpol_active = u32::from(run_wpol);
        self.resident.int_uni.nsh = nsh as u32;
        self.resident.int_uni.pack_solute = u32::from(use_tile);
        self.resident.int_uniforms.as_mut_slice()[0] = self.resident.int_uni;

        self.full.combine_uniforms.as_mut_slice()[0] = CombineUniforms {
            natom: n as u32,
            nat_solute: self.nat_solute as u32,
            n_bonded_atoms,
            pairs_active: 1,
            bonded_active: u32::from(run_bonded),
            q_active: if run_q { 2 } else { 0 },
            aux_active: u32::from(any_aux),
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
        let has_lincs_settle = self.resident.n_lincs_comps > 0 || self.resident.n_settle_waters > 0;
        let has_shake = self.resident.n_shake_small > 0 || self.resident.n_shake_general > 0;
        let n_steps = requests.len();

        if !thermo_resident {
            self.encode_init_ekin(&encoder);
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            self.encode_temp_update(&encoder, MAX_BATCH_STEPS * size_of::<StepIntUniform>());
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }

        for (s, req) in requests.iter().enumerate() {
            let obs = req.observed;
            let is_neq = req.neq_step.is_some();
            let step_off = s * size_of::<StepIntUniform>();
            let wpol_off = s * size_of::<WpolUniformSlot>();
            let neq_off = s * size_of::<NeqStepSlot>();

            // Overlap previous step's `temp_update` with this step's rebuild/Phase 1:
            // `temp_update(s-1)` only reads `ke_tg`/`grms_tg` and updates `thermo[0]`,
            // which is not read until Phase 3 (`combine_and_leap_grad`/`combine_forces`),
            // strictly after Barrier 1 (and all rebuild barriers). Eliminates Barrier 7.
            if s > 0 {
                let prev_off = (s - 1) * size_of::<StepIntUniform>();
                self.encode_temp_update(&encoder, prev_off);
            }

            if req.rebuild_lists {
                if use_tile {
                    self.encode_gpu_rebuild_tile(&encoder);
                } else {
                    self.encode_gpu_rebuild(&encoder);
                }
            }

            // Phase 1: concurrent force terms. Dispatch narrow 3-TG `watpol_shells` first so
            // its 3 TGs overlap with wide `pair_forces` at t=0 instead of trailing after Phase 1.
            if run_wpol {
                self.encode_wpol_shells_at(
                    &encoder,
                    nsh,
                    &self.resident.step_wpol_unis.buf,
                    wpol_off,
                );
            }
            if use_tile {
                self.encode_pair_forces_tile(&encoder, obs);
            } else {
                self.encode_pair_forces(&encoder, obs, true);
            }
            if run_q {
                if is_neq {
                    self.encode_q_phase1_batch_neq(&encoder, neq_off);
                } else {
                    self.encode_q_phase1_batch(&encoder);
                }
            }
            if run_bonded {
                self.encode_bonded_phase1_full(&encoder, obs);
            }
            if any_aux {
                if is_neq {
                    self.encode_aux_phase1_batch_neq(&encoder, neq_off);
                } else {
                    self.encode_aux_phase1_batch(&encoder);
                }
            }
            // Barrier 1: Phase 1 (and overlapped `temp_update(s-1)`) -> Phase 2 / Phase 3.
            // 1-pass Q accumulates Q-atom forces directly into `f_acc` for all `nstates`,
            // so Phase 2 + Barrier 2 run only for Q-bonded rest terms.
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

            if run_qb_rest {
                if is_neq {
                    self.encode_q_bonded_rest_phase2_neq(&encoder, neq_off);
                } else {
                    self.encode_q_bonded_rest_phase2(&encoder);
                }
                // Barrier 2: Phase 2 -> Phase 3.
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            if !obs && !req.want_grms {
                if req.want_snap_x {
                    // Fused Phase 3 + Phase 4 + pre-integration coordinate snapshot (NEQ).
                    self.encode_combine_and_leap_grad_snap(&encoder, step_off);
                } else {
                    // Fused Phase 3 + Phase 4: total force reduction + `Ds` leap-frog in registers
                    // (eliminates `f_tot` write/read, redundant `atoms` load, and Barrier 3).
                    self.encode_combine_and_leap_grad(&encoder);
                }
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

            // Phase 5: constraints (LINCS/SETTLE, then SHAKE — matches `System::apply_constraints`).
            if has_lincs_settle {
                self.encode_lincs(&encoder);
                self.encode_settle(&encoder);
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            if has_shake {
                self.encode_shake(&encoder);
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }

            // Phase 6: water/packed-solute coordinate mirror, optional trajectory snapshot,
            // `v = (x - x_old)/dt`, hot-atom check, kinetic-energy TG reduction.
            self.encode_vel_and_ekin(&encoder, step_off);
            if req.inject_error {
                self.encode_inject_batch_error(&encoder);
            }

            // Barrier 6: Phase 6 -> next step's overlapped `temp_update` + Phase 1 (or final `temp_update`).
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        // Final step's `temp_update` so `thermo_state` and `step_temps[n_steps - 1]` are ready on finish.
        self.encode_temp_update(&encoder, (n_steps - 1) * size_of::<StepIntUniform>());

        encoder.endEncoding();
        command.commit();
        if use_tile && gpu_rebuilds > 0 {
            self.tile.lists_valid = true;
        }
        self.resident.pending_batch = Some(PendingBatch {
            command,
            committed: Instant::now(),
            steps: step_slots,
            snap_buf,
            defer_obs_x: any_neq,
            with_bonded: run_bonded,
            with_q: run_q,
            with_wpol: run_wpol,
            with_qbonds,
            nsh,
            rwat_bits: restraints.rwat.to_bits(),
            fk_wsphere_bits: restraints.fk_wsphere.to_bits(),
            gpu_rebuilds,
        });
        self.stats.submit += t.elapsed().as_secs_f64();
        Ok(())
    }

    /// Waits for and discards a previously submitted GPU batch (used only if an
    /// earlier overlapped batch fails during CPU snapshot evaluation or I/O).
    pub fn discard_pending_gpu_batch(&mut self) {
        if let Some(p) = self.resident.pending_batch.take() {
            p.command.waitUntilCompleted();
            self.full.nonfinite_flag.as_mut_slice()[0] = 0;
            self.resident.batch_error_flag.as_mut_slice()[0] = 0;
            self.full.f_acc.as_mut_slice().fill([0; 6]);
            self.full.f_acc32.as_mut_slice().fill([0; 3]);
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
            self.q.q_f_acc.as_mut_slice().fill([0; 6]);
            if p.gpu_rebuilds > 0 {
                self.tile.lists_valid = false;
            }
            self.full.wpol.last_shells.clear();
            self.resident.state_resident = false;
            self.resident.morse_resident = false;
            self.resident.last_downloaded_thermo = None;
        }
    }

    /// Waits for [`Self::submit_gpu_batch`], checks GPU error/nonfinite/overflow
    /// flags, downloads final `(x, v, thermo_state, shells, morse)` and per-step
    /// temperatures / snapshots. Returns [`BatchFinish::CapacityOverflow`] when
    /// `neigh` capacity was exceeded during a GPU list rebuild (caller grows
    /// `neigh` and retries), or [`BatchFinish::Error`] on any physics error
    /// (leaving caller's `(x, v, shells, morse)` untouched for single-step rollback).
    pub fn finish_gpu_batch(
        &mut self,
        x: &mut [f64],
        v: &mut [f64],
        shells: &mut [Shell],
        morse: &mut MorseState,
    ) -> BatchFinish {
        let PendingBatch {
            command,
            committed,
            steps,
            snap_buf,
            defer_obs_x,
            with_bonded,
            with_q,
            with_wpol,
            with_qbonds,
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
            self.full.f_acc.as_mut_slice().fill([0; 6]);
            self.full.f_acc32.as_mut_slice().fill([0; 3]);
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
            self.q.q_f_acc.as_mut_slice().fill([0; 6]);
            self.tile.lists_valid = false;
            self.full.wpol.last_shells.clear();
            self.resident.state_resident = false;
            self.resident.morse_resident = false;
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
            for (s, &(obs_slot, trj_slot, want_grms, want_energies)) in steps.iter().enumerate() {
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
                    let sx_opt = if defer_obs_x {
                        None
                    } else {
                        let sx = self.download_snap_x_from(snap_buf, slot);
                        if !sx.iter().all(|u| u.is_finite()) {
                            ok = false;
                            break;
                        }
                        Some(sx)
                    };
                    if want_energies {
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
                        let all_fin = fe.pairs.iter().all(|u| u.is_finite())
                            && fe.bonded.iter().all(|u| u.is_finite())
                            && fe.lrf.is_finite()
                            && fe.fix.is_finite()
                            && fe.shell.is_finite()
                            && fe.radial.is_finite()
                            && fe.water_pol.is_finite();
                        if !all_fin {
                            ok = false;
                            break;
                        }
                        (Some(fe), sx_opt)
                    } else {
                        (None, sx_opt)
                    }
                } else {
                    (None, None)
                };
                let trj_x = if trj_slot >= 0 {
                    let tx = self.download_snap_x_from(snap_buf, trj_slot as usize);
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
                    obs_slot,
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
                self.resident.morse_resident = with_qbonds;
            } else {
                ok = false;
            }
        }

        if !ok {
            self.full.nonfinite_flag.as_mut_slice()[0] = 0;
            self.resident.batch_error_flag.as_mut_slice()[0] = 0;
            self.full.f_acc.as_mut_slice().fill([0; 6]);
            self.full.f_acc32.as_mut_slice().fill([0; 3]);
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
            self.q.q_f_acc.as_mut_slice().fill([0; 6]);
            if gpu_rebuilds > 0 {
                self.tile.lists_valid = false;
            }
            self.full.wpol.last_shells.clear();
            self.resident.state_resident = false;
            self.resident.morse_resident = false;
            self.resident.last_downloaded_thermo = None;
            self.stats.resident_rollbacks += 1;
            self.stats.wait += wait_s;
            self.stats.turnaround += turnaround_s;
            self.stats.gpu += gpu_s;
            self.stats.read += t_read.elapsed().as_secs_f64();
            return BatchFinish::Error;
        }

        if with_qbonds {
            self.download_morse_state(morse);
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

        let n_obs = steps.iter().filter(|&&(_, _, _, want_e)| want_e).count();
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

        if defer_obs_x {
            self.resident.snap_buf_idx = snap_buf ^ 1;
        }
        BatchFinish::Ok(BatchOutcome {
            steps: step_outs,
            snap_buf,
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
        let has_lincs_settle = self.resident.n_lincs_comps > 0 || self.resident.n_settle_waters > 0;
        let has_shake = self.resident.n_shake_small > 0 || self.resident.n_shake_general > 0;
        self.encode_leap_frog_save(&encoder, 0);
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        if has_lincs_settle {
            self.encode_lincs(&encoder);
            self.encode_settle(&encoder);
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        if has_shake {
            self.encode_shake(&encoder);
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
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        self.full.f_acc32.as_mut_slice().fill([0; 3]);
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

    /// C1 diagnostic hook: evaluates the GPU Q-pair kernels for the active
    /// batch Q method (Gapsys, Beutler, or linear) without touching `self.stats`.
    pub fn check_q_batch(&mut self, x: &[f64], d_q: &mut [f64]) -> bool {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a GPU pass"
        );
        self.resident.state_resident = false;
        assert_eq!(
            d_q.len(),
            3 * self.natom,
            "Metal: Q-pair gradient of the wrong length"
        );
        if self.q.batch_kind == QKind::None {
            d_q.fill(0.0);
            return false;
        }
        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        self.q.q_f_acc.as_mut_slice().fill([0; 6]);
        self.upload_positions(x);
        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        self.encode_q_phase1_batch(&encoder);
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: the C1 Q-pair kernel failed: {why}");
        }
        let nf = self.full.nonfinite_flag.as_slice()[0];
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
        const INV_F_ACC: f64 = 1.0 / 268_435_456.0;
        const INV_Q35: f64 = 1.0 / 34_359_738_368.0;
        let unpack = |lo: u32, hi: u32, inv: f64| -> f64 {
            let v = ((u64::from(hi) << 32) | u64::from(lo)) as i64;
            (v as f64) * inv
        };
        let q_out = self.q.q_out.as_slice();
        let f_acc = self.full.f_acc.as_slice();
        let q_f_acc = self.q.q_f_acc.as_slice();
        let q_idx = self.q.q_atom_reduce_idx.as_slice();
        for (i, g) in d_q.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let qi = q_idx[i];
            if qi == u16::MAX {
                let r = q_out[i];
                let a = f_acc[i];
                *g = [
                    two(r[0], r[3]) + unpack(a[0], a[1], INV_F_ACC),
                    two(r[1], r[4]) + unpack(a[2], a[3], INV_F_ACC),
                    two(r[2], r[5]) + unpack(a[4], a[5], INV_F_ACC),
                ];
            } else if nf != 0 {
                *g = [f64::NAN; 3];
            } else {
                let a = f_acc[i];
                let q = q_f_acc[qi as usize];
                *g = [
                    unpack(q[0], q[1], INV_Q35) + unpack(a[0], a[1], INV_F_ACC),
                    unpack(q[2], q[3], INV_Q35) + unpack(a[2], a[3], INV_F_ACC),
                    unpack(q[4], q[5], INV_Q35) + unpack(a[4], a[5], INV_F_ACC),
                ];
            }
        }
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        self.q.q_f_acc.as_mut_slice().fill([0; 6]);
        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        if !d_q.iter().all(|v| v.is_finite()) {
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
        }
        true
    }

    /// C1 diagnostic hook: runs one isolated full-force term (`Lrf`,
    /// `Restraints`, `Watpol`, or `Qq`) using the C1 batch aux kernels
    /// (`aux_qq_beutler` / `aux_qq_linear` / `aux_terms`) without touching `self.stats`.
    #[allow(clippy::too_many_arguments)]
    pub fn check_c1_isolated(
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
            "Metal: check during a GPU pass"
        );
        self.resident.state_resident = false;
        assert_eq!(d_out.len(), 3 * self.natom);
        let n = self.natom;
        let nwat = (self.natom - self.nat_solute) / 3;
        let nsh = shells_out.len();
        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        self.full.f_acc32.as_mut_slice().fill([0; 3]);
        self.upload_positions(x);

        let run_aux_restraints = term == FullTerm::Restraints && self.full.aux.uni.total_tids > 0;
        let run_aux_seq = term == FullTerm::Restraints && self.full.aux.n_seq_groups > 0;
        let run_aux_qq_gapsys =
            term == FullTerm::Qq && self.full.aux.c1_n_qq == 0 && self.full.aux.uni.total_tids > 0;
        let run_aux_qq_c1 = term == FullTerm::Qq && self.full.aux.c1_n_qq > 0;
        let run_aux_qq_exp = term == FullTerm::Qq && self.full.aux.n_qq_exp > 0;
        let any_aux = run_aux_restraints
            || run_aux_seq
            || run_aux_qq_gapsys
            || run_aux_qq_c1
            || run_aux_qq_exp;
        let run_wpol =
            term == FullTerm::Watpol && restraints.wpol_restr && nwat > 0 && nsh > 0 && nsh <= 16;
        if run_aux_restraints || run_aux_qq_gapsys {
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
            aux_active: u32::from(any_aux),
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
        if run_aux_restraints || run_aux_qq_gapsys {
            self.encode_aux_phase1(&encoder);
        }
        if run_aux_seq {
            self.encode_aux_seq_center_phase1(&encoder);
        }
        if run_aux_qq_c1 {
            self.encode_aux_qq_c1_phase1(&encoder);
        }
        if run_aux_qq_exp {
            self.encode_aux_qq_exp_phase1(&encoder);
        }
        if run_wpol {
            self.encode_wpol_shells(&encoder, nsh);
        }
        if any_aux || run_wpol {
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
            panic!("Metal: C1 isolated check failed: {why}");
        }
        if run_aux_restraints || run_aux_qq_gapsys {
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

    /// C2 diagnostic hook: evaluates one C2 term (`QBonded`, `WaterBonded`,
    /// `QqExp`, or `SeqCenter`) in isolation through `f_acc` + `combine_forces`
    /// without touching `self.stats`. Returns `false` if GPU flagged nonfinite.
    pub fn check_c2_isolated(
        &mut self,
        term: C2Term,
        x: &[f64],
        morse: &MorseState,
        d_out: &mut [f64],
    ) -> bool {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a GPU pass"
        );
        self.resident.state_resident = false;
        self.resident.morse_resident = false;
        assert_eq!(d_out.len(), 3 * self.natom);
        let n = self.natom;
        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        self.full.f_acc32.as_mut_slice().fill([0; 3]);
        self.upload_positions(x);
        if term == C2Term::QBonded && self.full.aux.qb_uni.n_qbonds > 0 {
            self.upload_morse_state(morse);
        }
        self.full.combine_uniforms.as_mut_slice()[0] = CombineUniforms {
            natom: n as u32,
            nat_solute: self.nat_solute as u32,
            n_bonded_atoms: 0,
            pairs_active: 0,
            bonded_active: 0,
            q_active: 0,
            aux_active: 1,
            has_lrf: 0,
            fix_active: 0,
            wpol_active: 0,
            r_eff_hi: 0.0,
            r_eff_lo: 0.0,
            fk_wsphere: 0.0,
            dwmz: 0.0,
            awmz: 0.0,
            use_thermo_reff: 0,
            xwcent_hi: [0.0; 3],
            pad1: 0.0,
            xwcent_lo: [0.0; 3],
            pad2: 0.0,
        };
        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        match term {
            C2Term::QBonded => {
                self.encode_q_bonded_bonds_phase1(&encoder);
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                self.encode_q_bonded_rest_phase2(&encoder);
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            C2Term::WaterBonded => {
                self.encode_water_bonded_phase1(&encoder);
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            C2Term::QqExp => {
                self.encode_aux_qq_c1_phase1(&encoder);
                self.encode_aux_qq_exp_phase1(&encoder);
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            C2Term::SeqCenter => {
                self.encode_aux_seq_center_phase1(&encoder);
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
        }
        self.encode_combine(&encoder, false);
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: C2 isolated check failed: {why}");
        }
        if self.full.nonfinite_flag.as_slice()[0] != 0 {
            self.full.nonfinite_flag.as_mut_slice()[0] = 0;
            self.full.f_acc.as_mut_slice().fill([0; 6]);
            self.full.f_acc32.as_mut_slice().fill([0; 3]);
            return false;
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
        true
    }

    /// C1 diagnostic hook: runs one full-GPU force + energy pass (ordinary pairs,
    /// Beutler/linear/Gapsys Q-pairs + Q-Q, solute bonded, LRF, restraints,
    /// watpol) into `(d_out, FullGpuEnergies)` without touching `self.stats`.
    #[allow(clippy::too_many_arguments)]
    pub fn check_c1_full_force(
        &mut self,
        x: &[f64],
        istep: usize,
        last_tfree: f64,
        restraints: &SphereRestraints,
        morse: &MorseState,
        with_bonded: bool,
        with_q: bool,
        neq_step: Option<NeqStepParams>,
        d_out: &mut [f64],
        shells_out: &mut [Shell],
    ) -> Option<FullGpuEnergies> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a GPU pass"
        );
        self.resident.state_resident = false;
        self.resident.morse_resident = false;
        assert_eq!(d_out.len(), 3 * self.natom);
        let n = self.natom;
        let nwat = (self.natom - self.nat_solute) / 3;
        let run_q = with_q && self.q.batch_kind != QKind::None;
        let (n_bonded_atoms, run_bonded) = if with_bonded {
            match self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) {
                Some(gb) if gb.uni.total_tids > 0 && gb.uni.n_bonded_atoms > 0 => {
                    (gb.uni.n_bonded_atoms, true)
                }
                _ => (0, false),
            }
        } else {
            (0, false)
        };
        let run_aux = self.full.aux.uni.total_tids > 0;
        let any_aux = self.has_any_aux_batch();
        let run_qb_rest = self.full.aux.qb_uni.rest_total_tids > 0;
        let nsh = shells_out.len();
        let run_wpol = restraints.wpol_restr && nwat > 0 && nsh > 0 && nsh <= 16;

        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        self.full.f_acc32.as_mut_slice().fill([0; 3]);
        self.upload_positions(x);
        if self.full.aux.qb_uni.n_qbonds > 0 {
            self.upload_morse_state(morse);
        }
        if run_aux && self.full.aux.uni.term_mask != 3 {
            self.full.aux.uni.term_mask = 3;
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
        let is_neq = neq_step.is_some();
        self.full.combine_uniforms.as_mut_slice()[0] = CombineUniforms {
            natom: n as u32,
            nat_solute: self.nat_solute as u32,
            n_bonded_atoms,
            pairs_active: 1,
            bonded_active: u32::from(run_bonded),
            q_active: if run_q { 2 } else { 0 },
            aux_active: u32::from(any_aux),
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

        if let Some(p) = neq_step {
            self.resident.step_neq_unis.as_mut_slice()[0] = NeqStepSlot {
                lam: p.lam,
                lj_scale: p.lj_scale,
                q_factor: p.q_factor,
                lam_lo: p.lam_lo,
                pad: [0; 56],
            };
        }
        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        if self.use_tile_pairs() {
            self.encode_pair_forces_tile(&encoder, true);
        } else {
            self.encode_pair_forces(&encoder, true, true);
        }
        if run_q {
            if is_neq {
                self.encode_q_phase1_batch_neq(&encoder, 0);
            } else {
                self.encode_q_phase1_batch(&encoder);
            }
        }
        if run_bonded {
            self.encode_bonded_phase1_full(&encoder, true);
        }
        if any_aux {
            if is_neq {
                self.encode_aux_phase1_batch_neq(&encoder, 0);
            } else {
                self.encode_aux_phase1_batch(&encoder);
            }
        }
        if run_wpol {
            self.encode_wpol_shells(&encoder, nsh);
        }
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        if run_qb_rest {
            if is_neq {
                self.encode_q_bonded_rest_phase2_neq(&encoder, 0);
            } else {
                self.encode_q_bonded_rest_phase2(&encoder);
            }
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
            panic!("Metal: C1 full-force check failed: {why}");
        }
        if self.full.nonfinite_flag.as_slice()[0] != 0 {
            self.full.nonfinite_flag.as_mut_slice()[0] = 0;
            self.full.f_acc.as_mut_slice().fill([0; 6]);
            self.full.f_acc32.as_mut_slice().fill([0; 3]);
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
            self.q.q_f_acc.as_mut_slice().fill([0; 6]);
            self.full.wpol.last_shells.clear();
            return None;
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
        let mut bonded = [0.0f64; 4];
        if run_bonded {
            let gb = self
                .bonded
                .as_ref()
                .and_then(|mb| mb.gpu.as_ref())
                .expect("GPU bonded");
            for r in &gb.tg_energies.as_slice()[..gb.acc_num_tg] {
                for c in 0..4 {
                    bonded[c] += two(r[c], r[4 + c]);
                }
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
        Some(FullGpuEnergies {
            pairs: [
                0.5 * acc[0],
                0.5 * acc[1],
                0.5 * acc[2],
                0.5 * acc[3],
                0.5 * acc[4],
                0.5 * acc[5],
            ],
            bonded,
            lrf: acc[6],
            fix: acc[7],
            shell: acc[8],
            radial: acc[9],
            water_pol: e_wpol,
        })
    }

    /// C1 diagnostic hook: runs ONLY the GPU SHAKE kernels on `(x_old, x_unconstrained)`
    /// with per-component iteration recording enabled, returning `(x_constrained, iters)`.
    pub fn check_shake_step(
        &mut self,
        x_old: &[f64],
        x_unconstrained: &[f64],
    ) -> Result<(Vec<f64>, Vec<u32>), String> {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a GPU pass"
        );
        assert_eq!(x_old.len(), 3 * self.natom);
        assert_eq!(x_unconstrained.len(), 3 * self.natom);
        assert!(
            self.resident.active,
            "Metal: sync_integrator must succeed first"
        );
        self.resident.state_resident = false;
        self.resident.last_downloaded_thermo = None;

        self.upload_positions(x_unconstrained);
        let origin = self.origin;
        {
            let xoh = self.resident.x_old_hi.as_mut_slice();
            let xol = self.resident.x_old_lo.as_mut_slice();
            for (i, xi) in x_old.as_chunks::<3>().0.iter().enumerate() {
                let (h, l) = split_vec3(*xi, origin);
                xoh[i] = [h[0], h[1], h[2], 0.0];
                xol[i] = [l[0], l[1], l[2], 0.0];
            }
        }
        let n_comps = self.resident.n_shake_small + self.resident.n_shake_general;
        self.resident.shake_iters.as_mut_slice()[..n_comps].fill(0);
        self.resident.batch_error_flag.as_mut_slice()[0] = 0;
        let saved_uni = self.resident.shake_uni;
        let mut diag_uni = saved_uni;
        diag_uni.record_iters = 1;
        self.resident.shake_uniforms.as_mut_slice()[0] = diag_uni;

        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        self.encode_shake(&encoder);
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        self.resident.shake_uniforms.as_mut_slice()[0] = saved_uni;
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: SHAKE check command buffer failed: {why}");
        }
        let err_flag = self.resident.batch_error_flag.as_slice()[0];
        if err_flag != 0 {
            return Err(format!("GPU SHAKE flagged error bitmask {err_flag:#x}"));
        }
        let mut x_out = vec![0.0; 3 * self.natom];
        self.download_positions_from_atoms(&mut x_out);
        let iters = self.resident.shake_iters.as_slice()[..n_comps].to_vec();
        Ok((x_out, iters))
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
        let use_tile = self.use_tile_pairs();
        self.resident.int_uni.pack_solute = u32::from(use_tile);
        self.resident.int_uniforms.as_mut_slice()[0] = self.resident.int_uni;
        let t_pair = run_timed(
            &self.queue,
            Box::new(|enc| {
                if use_tile {
                    self.encode_pair_forces_tile(enc, false);
                } else {
                    self.encode_pair_forces(enc, false, true);
                }
            }),
        );
        let (t_tile_sol, t_tile_wat) = if use_tile {
            let size = |w| MTLSize {
                width: w,
                height: 1,
                depth: 1,
            };
            let sol_w = self.tile.sol_grad_width;
            let wat_w = self.tile.wat_grad_width;
            let sol_tg = sol_w.max(64).min(
                self.tile
                    .sol_grad_pipe
                    .maxTotalThreadsPerThreadgroup()
                    .max(1),
            );
            let wat_tg = wat_w.max(64).min(
                self.tile
                    .wat_grad_pipe
                    .maxTotalThreadsPerThreadgroup()
                    .max(1),
            );
            let t_sol = run_timed(
                &self.queue,
                Box::new(|enc| {
                    let n_act = self.tile.uni.n_act as usize;
                    let sol_threads = (n_act * PACKED_SOL_LANES).div_ceil(sol_w) * sol_w;
                    enc.setComputePipelineState(&self.tile.sol_grad_pipe);
                    for (index, buf) in [
                        &self.tile.p_a4.buf,
                        &self.tile.p_lj.buf,
                        &self.tile.p_pwo.buf,
                        &self.tile.p_typ.buf,
                        &self.tile.packed_to_atom.buf,
                        &self.tile.packed_to_group.buf,
                        &self.tile.group_prange.buf,
                        &self.lists.pp_near.buf,
                        &self.tile.pp_special_bits.buf,
                        &self.tile.p_excl_near.buf,
                        &self.tile.p_excl_long_off.buf,
                        &self.tile.p_excl_long_par.buf,
                        &self.tile.p_p14_near.buf,
                        &self.tile.p_p14_long_off.buf,
                        &self.tile.p_p14_long_par.buf,
                        &self.tile.p_lj2_near.buf,
                        &self.tile.p_lj2_long_off.buf,
                        &self.tile.p_lj2_long_par.buf,
                        &self.lj.buf,
                        &self.atoms_f4.buf,
                        &self.tile.group_wrange.buf,
                        &self.tile.pw_waters.buf,
                        &self.out_grad.buf,
                        &self.tile.uniforms.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: diagnostic timing of `pair_solute_packed`.
                        unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(size(sol_threads), size(sol_tg));
                }),
            );
            let t_wat = run_timed(
                &self.queue,
                Box::new(|enc| {
                    let nwat = self.tile.uni.nwat as usize;
                    let wat_threads = (nwat * PACKED_WAT_LANES).div_ceil(wat_w) * wat_w;
                    enc.setComputePipelineState(&self.tile.wat_grad_pipe);
                    for (index, buf) in [
                        &self.atoms_f4.buf,
                        &self.tile.p_a4.buf,
                        &self.tile.p_pwo.buf,
                        &self.tile.group_prange.buf,
                        &self.lists.wp_near.buf,
                        &self.tile.ww_offsets.buf,
                        &self.tile.ww_partners.buf,
                        &self.out_grad.buf,
                        &self.tile.uniforms.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: diagnostic timing of `pair_water_packed`.
                        unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(size(wat_threads), size(wat_tg));
                }),
            );
            (t_sol, t_wat)
        } else {
            (0.0, 0.0)
        };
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
        let is_neq = self.q.neq_active;
        let t_q1 = run_timed(
            &self.queue,
            Box::new(|enc| {
                if is_neq {
                    self.encode_q_phase1_batch_neq(enc, 0);
                } else {
                    self.encode_q_phase1_batch(enc);
                }
            }),
        );
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        self.q.q_f_acc.as_mut_slice().fill([0; 6]);
        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        let t_q2 = 0.0;
        let t_bonded = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_bonded_phase1_full(enc, false);
            }),
        );
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        self.full.f_acc32.as_mut_slice().fill([0; 3]);
        let t_aux = run_timed(
            &self.queue,
            Box::new(|enc| {
                if is_neq {
                    self.encode_aux_phase1_batch_neq(enc, 0);
                } else {
                    self.encode_aux_phase1_batch(enc);
                }
            }),
        );
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        let t_wpol = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_wpol_shells_at(enc, nsh, &self.resident.step_wpol_unis.buf, 0);
            }),
        );
        let saved_atoms = self.atoms.as_slice().to_vec();
        let saved_atoms_f4 = self.atoms_f4.as_slice().to_vec();
        let saved_p_a4 = self.tile.p_a4.as_slice().to_vec();
        let saved_x_old_hi = self.resident.x_old_hi.as_slice().to_vec();
        let saved_x_old_lo = self.resident.x_old_lo.as_slice().to_vec();
        let saved_vh = self.resident.v_hi.as_slice().to_vec();
        let saved_vl = self.resident.v_lo.as_slice().to_vec();
        let saved_thermo = self.resident.thermo_state.as_slice().to_vec();
        let saved_shells = self.full.wpol.shells.as_slice().to_vec();
        let saved_morse = self.full.aux.qb_morse_persist.as_slice().to_vec();
        let restore = |this: &mut Self| {
            this.atoms.as_mut_slice().copy_from_slice(&saved_atoms);
            this.atoms_f4
                .as_mut_slice()
                .copy_from_slice(&saved_atoms_f4);
            this.tile.p_a4.as_mut_slice().copy_from_slice(&saved_p_a4);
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
            this.full
                .aux
                .qb_morse_persist
                .as_mut_slice()
                .copy_from_slice(&saved_morse);
            this.full.f_acc.as_mut_slice().fill([0; 6]);
            this.q.q_f_acc.as_mut_slice().fill([0; 6]);
            this.full.f_acc32.as_mut_slice().fill([0; 3]);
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
                self.encode_wpol_shells_at(enc, nsh, &self.resident.step_wpol_unis.buf, 0);
                if use_tile {
                    self.encode_pair_forces_tile(enc, false);
                } else {
                    self.encode_pair_forces(enc, false, true);
                }
                if is_neq {
                    self.encode_q_phase1_batch_neq(enc, 0);
                } else {
                    self.encode_q_phase1_batch(enc);
                }
                self.encode_bonded_phase1_full(enc, false);
                if is_neq {
                    self.encode_aux_phase1_batch_neq(enc, 0);
                } else {
                    self.encode_aux_phase1_batch(enc);
                }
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
                    if use_tile {
                        self.encode_gpu_rebuild_tile(enc);
                    } else {
                        self.encode_gpu_rebuild(enc);
                    }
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
                    if use_tile {
                        self.encode_tile_builders(enc);
                    }
                }),
            );
            let t_s4 = if use_tile {
                run_timed(
                    &self.queue,
                    Box::new(|enc| {
                        self.encode_tile_builders(enc);
                    }),
                )
            } else {
                run_timed(
                    &self.queue,
                    Box::new(|enc| {
                        self.encode_rebuild_count(enc);
                    }),
                )
            };
            let t_s5 = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_lrf(enc);
                    if use_tile {
                        self.encode_tile_finalize(enc);
                    } else {
                        self.encode_rebuild_fill(enc);
                    }
                }),
            );
            let t_lrf = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_rebuild_lrf(enc);
                }),
            );
            let t_s6 = if use_tile {
                run_timed(
                    &self.queue,
                    Box::new(|enc| {
                        self.encode_tile_finalize(enc);
                    }),
                )
            } else {
                run_timed(
                    &self.queue,
                    Box::new(|enc| {
                        self.encode_rebuild_fill(enc);
                    }),
                )
            };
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
        let t_shake = if self.resident.n_shake_small + self.resident.n_shake_general > 0 {
            let cmd = self.queue.commandBuffer().unwrap();
            let enc = cmd
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .unwrap();
            self.encode_combine_and_leap_grad(&enc);
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            let ts = run_timed(
                &self.queue,
                Box::new(|enc| {
                    self.encode_shake(enc);
                }),
            );
            restore(self);
            ts
        } else {
            0.0
        };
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

        // --- Stage 0 extended diagnostics: counts, sub-kernels, full-step gap, and silicon floors ---
        let nwat = (self.natom - self.nat_solute) / 3;
        let off_sl = self.offsets.as_slice();
        let (mut pp_ent, mut pw_ent, mut wp_o_ent, mut wp_h_ent, mut ww_ent) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for off in &off_sl[..self.nat_solute] {
            pp_ent += (off[1] - off[0]) as usize;
            pw_ent += (off[3] - off[2]) as usize;
        }
        for w in 0..nwat {
            let o = self.nat_solute + 3 * w;
            wp_o_ent += (off_sl[o][1] - off_sl[o][0]) as usize;
            ww_ent += (off_sl[o][3] - off_sl[o][2]) as usize;
            wp_h_ent += (off_sl[o + 1][1] - off_sl[o + 1][0]) as usize;
            wp_h_ent += (off_sl[o + 2][1] - off_sl[o + 2][0]) as usize;
        }
        let qu = self.q.uni;
        let (qp_soft_states, qp_plain_states, qw_soft_states) = if is_neq {
            match self.q.batch_kind {
                QKind::Gapsys => {
                    let qp_qs = &self.q.qp_qstates_gapsys_neq.as_slice()[..qu.n_qp_q as usize];
                    let qp_soft = qp_qs.iter().filter(|qs| qs.enabled != 0).count();
                    let qp_plain = qp_qs.len() - qp_soft;
                    let qw_qs = &self.q.qw_qstates_gapsys_neq.as_slice()[..qu.n_qw_q as usize];
                    let qw_soft = qw_qs.iter().filter(|qs| qs.enabled != 0).count();
                    (qp_soft, qp_plain, qw_soft)
                }
                QKind::Linear => {
                    let qp_qs = &self.q.qp_qstates_linear_neq.as_slice()[..qu.n_qp_q as usize];
                    let qp_lj_sl = self.q.qp_lj_linear.as_slice();
                    let mut qp_soft = 0usize;
                    let mut qp_plain = 0usize;
                    for qs in qp_qs {
                        let row = (qs.lj_row as usize) * (qu.n_qp_types as usize);
                        let any_sc = qp_lj_sl[row..row + qu.n_qp_types as usize]
                            .iter()
                            .any(|l| l.sc > 0.0);
                        if any_sc {
                            qp_soft += 1;
                        } else {
                            qp_plain += 1;
                        }
                    }
                    let qw_qs = &self.q.qw_qstates_linear_neq.as_slice()[..qu.n_qw_q as usize];
                    let qw_soft = qw_qs.iter().filter(|qs| qs.o_sc > 0.0).count();
                    (qp_soft, qp_plain, qw_soft)
                }
                QKind::Beutler | QKind::None => (0, 0, 0),
            }
        } else {
            match self.q.batch_kind {
                QKind::Gapsys => {
                    let qp_qs = &self.q.qp_qstates.as_slice()[..qu.n_qp_q as usize];
                    let qp_lj_sl = self.q.qp_lj.as_slice();
                    let mut qp_soft = 0usize;
                    let mut qp_plain = 0usize;
                    for qs in qp_qs {
                        let row = (qs.lj_row as usize) * (qu.n_qp_types as usize);
                        let any_rlj = qp_lj_sl[row..row + qu.n_qp_types as usize]
                            .iter()
                            .any(|l| l.rlj2 > 0.0);
                        if qs.qf > 0.0 || any_rlj {
                            qp_soft += 1;
                        } else {
                            qp_plain += 1;
                        }
                    }
                    let qw_qs = &self.q.qw_qstates.as_slice()[..qu.n_qw_q as usize];
                    let qw_soft = qw_qs
                        .iter()
                        .filter(|qs| qs.o_rlj2 > 0.0 || qs.o_rq2 > 0.0 || qs.h_rq2 > 0.0)
                        .count();
                    (qp_soft, qp_plain, qw_soft)
                }
                QKind::Beutler => {
                    let qp_qs = &self.q.qp_qstates_beutler.as_slice()[..qu.n_qp_q as usize];
                    let qp_lj_sl = self.q.qp_lj_beutler.as_slice();
                    let mut qp_soft = 0usize;
                    let mut qp_plain = 0usize;
                    for qs in qp_qs {
                        let row = (qs.lj_row as usize) * (qu.n_qp_types as usize);
                        let any_rlj = qp_lj_sl[row..row + qu.n_qp_types as usize]
                            .iter()
                            .any(|l| l.rlj6 > 0.0);
                        if qs.rq2 > 0.0 || any_rlj {
                            qp_soft += 1;
                        } else {
                            qp_plain += 1;
                        }
                    }
                    let qw_qs = &self.q.qw_qstates_beutler.as_slice()[..qu.n_qw_q as usize];
                    let qw_soft = qw_qs
                        .iter()
                        .filter(|qs| qs.o_rlj6 > 0.0 || qs.o_rq2 > 0.0 || qs.h_rq2 > 0.0)
                        .count();
                    (qp_soft, qp_plain, qw_soft)
                }
                QKind::Linear => {
                    let qp_qs = &self.q.qp_qstates_linear.as_slice()[..qu.n_qp_q as usize];
                    let qp_lj_sl = self.q.qp_lj_linear.as_slice();
                    let mut qp_soft = 0usize;
                    let mut qp_plain = 0usize;
                    for qs in qp_qs {
                        let row = (qs.lj_row as usize) * (qu.n_qp_types as usize);
                        let any_sc = qp_lj_sl[row..row + qu.n_qp_types as usize]
                            .iter()
                            .any(|l| l.sc > 0.0);
                        if any_sc {
                            qp_soft += 1;
                        } else {
                            qp_plain += 1;
                        }
                    }
                    let qw_qs = &self.q.qw_qstates_linear.as_slice()[..qu.n_qw_q as usize];
                    let qw_soft = qw_qs.iter().filter(|qs| qs.o_sc > 0.0).count();
                    (qp_soft, qp_plain, qw_soft)
                }
                QKind::None => (0, 0, 0),
            }
        };
        let wpol_counts: Vec<u32> = self.full.wpol.shells.as_slice()[..nsh]
            .iter()
            .map(|s| s.n_insh)
            .collect();
        let (avg_lrf_sol, avg_lrf_wat) = if self.lists.active {
            let ng = (self.lists.uni.ncgp_solute + self.lists.uni.nwat) as usize;
            let ppw = self.lists.uni.pp_words as usize;
            let pww = self.lists.uni.pw_words as usize;
            let ncgp = self.lists.uni.ncgp_solute as usize;
            let ppf = self.lists.pp_field.as_slice();
            let pwf = self.lists.pw_field.as_slice();
            let wpf = self.lists.wp_field.as_slice();
            let wwf = self.lists.ww_field.as_slice();
            let mut s_cnt = 0usize;
            let mut w_cnt = 0usize;
            for g in 0..ncgp {
                s_cnt += ppf[g * ppw..(g + 1) * ppw]
                    .iter()
                    .map(|x| x.count_ones() as usize)
                    .sum::<usize>();
                w_cnt += pwf[g * pww..(g + 1) * pww]
                    .iter()
                    .map(|x| x.count_ones() as usize)
                    .sum::<usize>();
            }
            for w in 0..nwat {
                s_cnt += wpf[w * ppw..(w + 1) * ppw]
                    .iter()
                    .map(|x| x.count_ones() as usize)
                    .sum::<usize>();
                w_cnt += wwf[w * pww..(w + 1) * pww]
                    .iter()
                    .map(|x| x.count_ones() as usize)
                    .sum::<usize>();
            }
            (
                s_cnt as f64 / ng.max(1) as f64,
                w_cnt as f64 / ng.max(1) as f64,
            )
        } else {
            (0.0, 0.0)
        };

        // Observed-step & sub-kernel breakdown
        let t_pair_en = run_timed(
            &self.queue,
            Box::new(|enc| {
                if use_tile {
                    self.encode_pair_forces_tile(enc, true);
                } else {
                    self.encode_pair_forces(enc, true, true);
                }
            }),
        );
        restore(self);
        let t_combine_en = run_timed(
            &self.queue,
            Box::new(|enc| {
                self.encode_combine(enc, true);
            }),
        );
        restore(self);
        let (t_qp_p, t_qw_p) = if is_neq {
            match self.q.batch_kind {
                QKind::Gapsys => {
                    let qp_p = run_timed(
                        &self.queue,
                        Box::new(|enc| {
                            let sz = |w| MTLSize {
                                width: w,
                                height: 1,
                                depth: 1,
                            };
                            enc.setComputePipelineState(&self.q.qp_gapsys_neq_1pass_pipe);
                            for (index, buf) in [
                                &self.atoms.buf,
                                &self.q.qp_qstates_gapsys_neq.buf,
                                &self.q.qp_lj2_gapsys_neq.buf,
                                &self.q.qp_lj_gapsys_neq.buf,
                                &self.q.qp_partners.buf,
                                &self.q.q_out.buf,
                                &self.full.f_acc.buf,
                                &self.full.nonfinite_flag.buf,
                                &self.q.uniforms.buf,
                                &self.q.q_atom_reduce_idx.buf,
                                &self.q.q_f_acc.buf,
                                &self.resident.step_neq_unis.buf,
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                // SAFETY: diagnostic timing of `qp_forces_gapsys_neq_1pass`.
                                unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                sz((qu.n_qp_partners as usize).div_ceil(64)),
                                sz(128),
                            );
                        }),
                    );
                    restore(self);
                    let qw_p = run_timed(
                        &self.queue,
                        Box::new(|enc| {
                            let sz = |w| MTLSize {
                                width: w,
                                height: 1,
                                depth: 1,
                            };
                            enc.setComputePipelineState(&self.q.qw_gapsys_neq_1pass_pipe);
                            for (index, buf) in [
                                &self.atoms.buf,
                                &self.q.qw_qstates_gapsys_neq.buf,
                                &self.q.qw_h_lj_gapsys_neq.buf,
                                &self.q.qw_atoms.buf,
                                &self.q.q_out.buf,
                                &self.full.f_acc.buf,
                                &self.full.nonfinite_flag.buf,
                                &self.q.uniforms.buf,
                                &self.q.q_atom_reduce_idx.buf,
                                &self.q.q_f_acc.buf,
                                &self.resident.step_neq_unis.buf,
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                // SAFETY: diagnostic timing of `qw_forces_gapsys_neq_1pass`.
                                unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                sz((qu.n_qw_waters as usize).div_ceil(32)),
                                sz(128),
                            );
                        }),
                    );
                    restore(self);
                    (qp_p, qw_p)
                }
                QKind::Linear => {
                    let qp_p = run_timed(
                        &self.queue,
                        Box::new(|enc| {
                            let sz = |w| MTLSize {
                                width: w,
                                height: 1,
                                depth: 1,
                            };
                            enc.setComputePipelineState(&self.q.qp_linear_neq_1pass_pipe);
                            for (index, buf) in [
                                &self.atoms_f4.buf,
                                &self.atoms.buf,
                                &self.q.qp_qstates_linear_neq.buf,
                                &self.q.qp_lj_linear.buf,
                                &self.q.qp_partners.buf,
                                &self.q.q_out.buf,
                                &self.full.f_acc.buf,
                                &self.full.nonfinite_flag.buf,
                                &self.q.uniforms.buf,
                                &self.q.q_atom_reduce_idx.buf,
                                &self.q.q_f_acc.buf,
                                &self.resident.step_neq_unis.buf,
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                // SAFETY: diagnostic timing of `qp_forces_linear_neq_1pass`.
                                unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                sz((qu.n_qp_partners as usize).div_ceil(64)),
                                sz(128),
                            );
                        }),
                    );
                    restore(self);
                    let qw_p = run_timed(
                        &self.queue,
                        Box::new(|enc| {
                            let sz = |w| MTLSize {
                                width: w,
                                height: 1,
                                depth: 1,
                            };
                            enc.setComputePipelineState(&self.q.qw_linear_neq_1pass_pipe);
                            for (index, buf) in [
                                &self.atoms_f4.buf,
                                &self.atoms.buf,
                                &self.q.qw_qstates_linear_neq.buf,
                                &self.q.qw_h_lj_linear.buf,
                                &self.q.qw_atoms.buf,
                                &self.q.q_out.buf,
                                &self.full.f_acc.buf,
                                &self.full.nonfinite_flag.buf,
                                &self.q.uniforms.buf,
                                &self.q.q_atom_reduce_idx.buf,
                                &self.q.q_f_acc.buf,
                                &self.resident.step_neq_unis.buf,
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                // SAFETY: diagnostic timing of `qw_forces_linear_neq_1pass`.
                                unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                sz((qu.n_qw_waters as usize).div_ceil(32)),
                                sz(128),
                            );
                        }),
                    );
                    restore(self);
                    (qp_p, qw_p)
                }
                _ => (0.0, 0.0),
            }
        } else {
            match self.q.batch_kind {
                QKind::Gapsys => {
                    let qp_p = run_timed(
                        &self.queue,
                        Box::new(|enc| {
                            let sz = |w| MTLSize {
                                width: w,
                                height: 1,
                                depth: 1,
                            };
                            enc.setComputePipelineState(&self.q.qp_1pass_pipe);
                            for (index, buf) in [
                                &self.atoms.buf,
                                &self.q.qp_qstates.buf,
                                &self.q.qp_lj2.buf,
                                &self.q.qp_rsoft2.buf,
                                &self.q.qp_lj.buf,
                                &self.q.qp_soft.buf,
                                &self.q.qp_partners.buf,
                                &self.q.q_out.buf,
                                &self.full.f_acc.buf,
                                &self.full.nonfinite_flag.buf,
                                &self.q.uniforms.buf,
                                &self.q.q_atom_reduce_idx.buf,
                                &self.q.q_f_acc.buf,
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                // SAFETY: diagnostic timing of `qp_forces_gapsys_1pass`.
                                unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                sz((qu.n_qp_partners as usize).div_ceil(64)),
                                sz(128),
                            );
                        }),
                    );
                    restore(self);
                    let qw_p = run_timed(
                        &self.queue,
                        Box::new(|enc| {
                            let sz = |w| MTLSize {
                                width: w,
                                height: 1,
                                depth: 1,
                            };
                            enc.setComputePipelineState(&self.q.qw_1pass_pipe);
                            for (index, buf) in [
                                &self.atoms.buf,
                                &self.q.qw_qstates.buf,
                                &self.q.qw_h_lj.buf,
                                &self.q.qw_h_soft.buf,
                                &self.q.qw_atoms.buf,
                                &self.q.q_out.buf,
                                &self.full.f_acc.buf,
                                &self.full.nonfinite_flag.buf,
                                &self.q.uniforms.buf,
                                &self.q.q_atom_reduce_idx.buf,
                                &self.q.q_f_acc.buf,
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                // SAFETY: diagnostic timing of `qw_forces_gapsys_1pass`.
                                unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                sz((qu.n_qw_waters as usize).div_ceil(32)),
                                sz(128),
                            );
                        }),
                    );
                    restore(self);
                    (qp_p, qw_p)
                }
                QKind::Beutler | QKind::Linear => {
                    let is_b = self.q.batch_kind == QKind::Beutler;
                    let qp_p = run_timed(
                        &self.queue,
                        Box::new(|enc| {
                            let (qp_pipe, qp_qs, qp_lj) = if is_b {
                                (
                                    &self.q.qp_beutler_1pass_pipe,
                                    &self.q.qp_qstates_beutler.buf,
                                    &self.q.qp_lj_beutler.buf,
                                )
                            } else {
                                (
                                    &self.q.qp_linear_1pass_pipe,
                                    &self.q.qp_qstates_linear.buf,
                                    &self.q.qp_lj_linear.buf,
                                )
                            };
                            let sz = |w| MTLSize {
                                width: w,
                                height: 1,
                                depth: 1,
                            };
                            enc.setComputePipelineState(qp_pipe);
                            for (index, buf) in [
                                &self.atoms_f4.buf,
                                &self.atoms.buf,
                                qp_qs,
                                qp_lj,
                                &self.q.qp_partners.buf,
                                &self.q.q_out.buf,
                                &self.full.f_acc.buf,
                                &self.full.nonfinite_flag.buf,
                                &self.q.uniforms.buf,
                                &self.q.q_atom_reduce_idx.buf,
                                &self.q.q_f_acc.buf,
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                // SAFETY: diagnostic timing of Beutler/linear 1-pass `qp`.
                                unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                sz((qu.n_qp_partners as usize).div_ceil(64)),
                                sz(128),
                            );
                        }),
                    );
                    restore(self);
                    let qw_p = run_timed(
                        &self.queue,
                        Box::new(|enc| {
                            let (qw_pipe, qw_qs, qw_h_lj) = if is_b {
                                (
                                    &self.q.qw_beutler_1pass_pipe,
                                    &self.q.qw_qstates_beutler.buf,
                                    &self.q.qw_h_lj_beutler.buf,
                                )
                            } else {
                                (
                                    &self.q.qw_linear_1pass_pipe,
                                    &self.q.qw_qstates_linear.buf,
                                    &self.q.qw_h_lj_linear.buf,
                                )
                            };
                            let sz = |w| MTLSize {
                                width: w,
                                height: 1,
                                depth: 1,
                            };
                            enc.setComputePipelineState(qw_pipe);
                            for (index, buf) in [
                                &self.atoms_f4.buf,
                                &self.atoms.buf,
                                qw_qs,
                                qw_h_lj,
                                &self.q.qw_atoms.buf,
                                &self.q.q_out.buf,
                                &self.full.f_acc.buf,
                                &self.full.nonfinite_flag.buf,
                                &self.q.uniforms.buf,
                                &self.q.q_atom_reduce_idx.buf,
                                &self.q.q_f_acc.buf,
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                // SAFETY: diagnostic timing of Beutler/linear 1-pass `qw`.
                                unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                            }
                            enc.dispatchThreadgroups_threadsPerThreadgroup(
                                sz((qu.n_qw_waters as usize).div_ceil(32)),
                                sz(128),
                            );
                        }),
                    );
                    restore(self);
                    (qp_p, qw_p)
                }
                QKind::None => (0.0, 0.0),
            }
        };
        let time_lincs_one = |this: &Self, pipe: &Pipeline, tg_w: usize, count: usize| -> f64 {
            run_timed(
                &this.queue,
                Box::new(|enc| {
                    let sz = |w| MTLSize {
                        width: w,
                        height: 1,
                        depth: 1,
                    };
                    enc.setComputePipelineState(pipe);
                    for (index, buf) in [
                        &this.atoms.buf,
                        &this.resident.x_old_hi.buf,
                        &this.resident.x_old_lo.buf,
                        &this.resident.lincs_comps.buf,
                        &this.resident.lincs_atoms.buf,
                        &this.resident.lincs_constrs.buf,
                        &this.resident.lincs_coups.buf,
                        &this.resident.batch_error_flag.buf,
                        &this.resident.lincs_uniforms.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: diagnostic timing of single LINCS bucket.
                        unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) };
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(sz(count), sz(tg_w));
                }),
            )
        };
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
        let t_lincs_s1 = time_lincs_one(
            self,
            &self.resident.lincs_single_pipe,
            self.resident.lincs_single_width,
            self.resident.n_lincs_single,
        );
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
        let t_lincs_s2 = time_lincs_one(
            self,
            &self.resident.lincs_star2_pipe,
            self.resident.lincs_star2_width,
            self.resident.n_lincs_star2,
        );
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
        let t_lincs_s3 = time_lincs_one(
            self,
            &self.resident.lincs_star3_pipe,
            self.resident.lincs_star3_width,
            self.resident.n_lincs_star3,
        );
        restore(self);

        // Isolate `combine_and_leap_grad` terms via CombineUniforms feature toggles.
        let saved_cu = self.full.combine_uniforms.as_slice()[0];
        let time_comb_with = |this: &mut Self, f: &dyn Fn(&mut CombineUniforms)| -> f64 {
            let mut cu = saved_cu;
            f(&mut cu);
            this.full.combine_uniforms.as_mut_slice()[0] = cu;
            let t = run_timed(
                &this.queue,
                Box::new(|enc| {
                    this.encode_combine_and_leap_grad(enc);
                }),
            );
            this.full.combine_uniforms.as_mut_slice()[0] = saved_cu;
            restore(this);
            t
        };
        let t_cl_nolrf = time_comb_with(self, &|cu| cu.has_lrf = 0);
        let t_cl_nobond = time_comb_with(self, &|cu| cu.bonded_active = 0);
        let t_cl_nofix = time_comb_with(self, &|cu| cu.fix_active = 0);
        let t_cl_noq = time_comb_with(self, &|cu| cu.q_active = 0);
        let t_cl_bare = time_comb_with(self, &|cu| {
            cu.pairs_active = 0;
            cu.bonded_active = 0;
            cu.q_active = 0;
            cu.aux_active = 0;
            cu.has_lrf = 0;
            cu.fix_active = 0;
            cu.wpol_active = 0;
        });

        if is_neq {
            let sb = self.resident.snap_buf_idx;
            let _ = self.ensure_snap_buffers(sb);
        }
        // Full-step warm timing (100 real steps in 1 CB) matching `submit_gpu_batch`.
        let run_full_steps = |this: &mut Self, with_reb: bool, with_obs: bool| -> f64 {
            let encode_100 = |s_ref: &Self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>| {
                for s in 0..100usize {
                    let obs = with_obs && (s == 0 || s % 10 == 0 || s % 25 == 0);
                    if s > 0 {
                        s_ref.encode_temp_update(enc, 0);
                    }
                    if with_reb && s % 25 == 0 {
                        if use_tile {
                            s_ref.encode_gpu_rebuild_tile(enc);
                        } else {
                            s_ref.encode_gpu_rebuild(enc);
                        }
                    }
                    s_ref.encode_wpol_shells_at(enc, nsh, &s_ref.resident.step_wpol_unis.buf, 0);
                    if use_tile {
                        s_ref.encode_pair_forces_tile(enc, obs);
                    } else {
                        s_ref.encode_pair_forces(enc, obs, true);
                    }
                    if is_neq {
                        s_ref.encode_q_phase1_batch_neq(enc, 0);
                    } else {
                        s_ref.encode_q_phase1_batch(enc);
                    }
                    s_ref.encode_bonded_phase1_full(enc, obs);
                    if is_neq {
                        s_ref.encode_aux_phase1_batch_neq(enc, 0);
                    } else {
                        s_ref.encode_aux_phase1_batch(enc);
                    }
                    enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    let run_qb_p2 = s_ref.full.aux.qb_uni.rest_total_tids > 0;
                    if run_qb_p2 {
                        if is_neq {
                            s_ref.encode_q_bonded_rest_phase2_neq(enc, 0);
                        } else {
                            s_ref.encode_q_bonded_rest_phase2(enc);
                        }
                        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    }
                    if !obs {
                        if is_neq {
                            s_ref.encode_combine_and_leap_grad_snap(enc, 0);
                        } else {
                            s_ref.encode_combine_and_leap_grad(enc);
                        }
                    } else {
                        s_ref.encode_combine(enc, obs);
                        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                        s_ref.encode_leap_frog_save(enc, 0);
                        if obs {
                            s_ref.encode_reduce_obs_energies(enc, 0);
                        }
                    }
                    enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    if s_ref.resident.n_lincs_comps > 0 || s_ref.resident.n_settle_waters > 0 {
                        s_ref.encode_lincs(enc);
                        s_ref.encode_settle(enc);
                        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    }
                    if s_ref.resident.n_shake_small > 0 || s_ref.resident.n_shake_general > 0 {
                        s_ref.encode_shake(enc);
                        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    }
                    s_ref.encode_vel_and_ekin(enc, 0);
                    enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                }
                s_ref.encode_temp_update(enc, 0);
            };
            // Warmup CB
            {
                let cmd = this.queue.commandBuffer().unwrap();
                let enc = cmd
                    .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                    .unwrap();
                encode_100(this, &enc);
                enc.endEncoding();
                cmd.commit();
                cmd.waitUntilCompleted();
            }
            restore(this);
            // Timed CB
            let cmd = this.queue.commandBuffer().unwrap();
            let enc = cmd
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .unwrap();
            encode_100(this, &enc);
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            let ms = 1000.0 * (cmd.GPUEndTime() - cmd.GPUStartTime()) / 100.0;
            restore(this);
            ms
        };
        let t_full_unobs = run_full_steps(self, false, false);
        let t_full_reb = run_full_steps(self, true, false);
        let t_full_prod = run_full_steps(self, true, true);

        let tc = self.tile.tile_counts.as_slice();
        let sum_no_reb = t_p1_with_wpol + t_combine_leap + t_lincs_settle + t_shake + t_vel;
        format!(
            "GPU kernel breakdown ({n_rep} reps, ms/call):\n  \
             pair_forces(grad): {t_pair:.4} (packed={use_tile}: sol={t_tile_sol:.4}, wat={t_tile_wat:.4}; leg_sol={t_pair_sol:.4}, leg_wat={t_pair_wat:.4}, std={t_pair_std:.4}, en={t_pair_en:.4}, fast={}, spc_zero_h={})\n  \
             q_phase1:          {t_q1:.4} (qp_1p={t_qp_p:.4}, qw_1p={t_qw_p:.4})\n  \
             q_phase2(unused):  {t_q2:.4}\n  \
             bonded_terms_acc:  {t_bonded:.4}\n  \
             aux_terms_acc:     {t_aux:.4}\n  \
             watpol_shells:     {t_wpol:.4} (nsh={nsh}, pop={wpol_counts:?})\n  \
             phase1_conc(+wpol):{t_p1_with_wpol:.4}\n  \
             combine_leap(fusd):{t_combine_leap:.4} (unfused={:.4}: comb={t_combine:.4} + leap={t_leap:.4}; comb_en={t_combine_en:.4})\n    \
               comb_leap abl:   nolrf={t_cl_nolrf:.4}, nobond={t_cl_nobond:.4}, nofix={t_cl_nofix:.4}, noq={t_cl_noq:.4}, bare={t_cl_bare:.4}\n  \
             lincs:             {t_lincs:.4} (s1={}={t_lincs_s1:.4}, s2={}={t_lincs_s2:.4}, s3={}={t_lincs_s3:.4}, oth={}, err={lincs_err_flag}, conc+settle={t_lincs_settle:.4})\n  \
             settle:            {t_settle:.4}\n  \
             shake:             {t_shake:.4} (small={}, gen={})\n  \
             vel_and_ekin:      {t_vel:.4}\n  \
             temp_update(ovlp): {t_temp:.4}\n  \
             gpu_list_lrf_reb:  {t_rebuild:.4} ({:.4} ms/step @ 25)\n    \
               s1(bounds+ww):   {t_reb_s1:.4}\n    \
               s2(pp+pw):       {t_reb_s2:.4} (pp={t_reb_pp:.4}, pw={t_reb_pw:.4})\n    \
               s3(trans+build): {t_reb_s3:.4} (builders={t_reb_s4:.4})\n    \
               s4(lrf+fin):     {t_reb_s5:.4} (lrf={t_reb_lrf:.4}, fin/fill={t_reb_s6:.4})\n  \
             sum_phases:        {:.4}\n\
             Full-step 100-step warm CB (ms/step):\n  \
               unobs(no reb):   {t_full_unobs:.4}  (vs sum_phases-reb={sum_no_reb:.4})\n  \
               unobs(+reb/25):  {t_full_reb:.4}\n  \
               prod(obs+reb):   {t_full_prod:.4}\n\
             System counts:\n  \
               natom={}, nat_solute={}, nwat={}, ncgp_solute={}, n_act={}\n  \
               packed counts:   pw_waters={}, ww_partners={}, total_compact={}\n  \
               neigh entries:   pp={pp_ent}, pw={pw_ent} ({} wat), wp_o={wp_o_ent}, wp_h_DEAD={wp_h_ent}, ww={ww_ent}, total={}\n  \
               unique pairs:    pp={}, pw={}, ww={} (9x atom pairs={})\n  \
               Q states:        qp={} (plain={qp_plain_states}, soft={qp_soft_states}, partners={}, types={}), qw={} (soft={qw_soft_states}, waters={})\n  \
               LRF avg sources: sol_groups={avg_lrf_sol:.1}, waters={avg_lrf_wat:.1}\n",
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
            self.resident.n_shake_small,
            self.resident.n_shake_general,
            t_rebuild / 25.0,
            sum_no_reb + t_rebuild / 25.0,
            self.natom,
            self.nat_solute,
            nwat,
            self.lists.uni.ncgp_solute,
            self.tile.uni.n_act,
            tc[0],
            tc[1],
            tc[4],
            pw_ent / 3,
            pp_ent + pw_ent + wp_o_ent + wp_h_ent + ww_ent,
            pp_ent / 2,
            pw_ent / 3,
            ww_ent / 2,
            (ww_ent / 2) * 9,
            qu.n_qp_q,
            qu.n_qp_partners,
            qu.n_qp_types,
            qu.n_qw_q,
            qu.n_qw_waters,
        )
    }

    /// P0 diagnostic hook: evaluates the three ordinary pair classes (`pp`,
    /// `pw`, `ww`) one at a time using the exact production `pair_solute_packed`
    /// and `pair_water_packed` kernels with zeroed mask/offset buffers for the
    /// inactive classes, without touching `self.stats` or production lists.
    #[allow(unsafe_code)]
    pub fn check_pair_classes_isolated(
        &mut self,
        x: &[f64],
        d_pp: &mut [f64],
        d_pw: &mut [f64],
        d_ww: &mut [f64],
    ) -> bool {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a GPU pass"
        );
        assert!(
            self.use_tile_pairs(),
            "Metal: P0 pair-class diagnostic requires active tile pair lists"
        );
        let n = self.natom;
        assert_eq!(d_pp.len(), 3 * n);
        assert_eq!(d_pw.len(), 3 * n);
        assert_eq!(d_ww.len(), 3 * n);
        self.resident.state_resident = false;
        self.upload_positions(x);

        let mut zero_pp_near: Shared<u32> =
            Shared::new(&self.device, self.lists.pp_near.len).unwrap_or_else(|e| panic!("{e}"));
        zero_pp_near.as_mut_slice().fill(0);
        let mut zero_group_wrange: Shared<[u32; 2]> =
            Shared::new(&self.device, self.tile.group_wrange.len).unwrap_or_else(|e| panic!("{e}"));
        zero_group_wrange.as_mut_slice().fill([0, 0]);
        let mut zero_wp_near: Shared<u32> =
            Shared::new(&self.device, self.lists.wp_near.len).unwrap_or_else(|e| panic!("{e}"));
        zero_wp_near.as_mut_slice().fill(0);
        let mut zero_ww_offsets: Shared<u32> =
            Shared::new(&self.device, self.tile.ww_offsets.len).unwrap_or_else(|e| panic!("{e}"));
        zero_ww_offsets.as_mut_slice().fill(0);

        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let sol_pipe = &self.tile.sol_en_pipe;
        let wat_pipe = &self.tile.wat_en_pipe;
        let sol_w = self.tile.sol_en_width;
        let wat_w = self.tile.wat_en_width;
        let sol_tg = sol_w
            .max(64)
            .min(sol_pipe.maxTotalThreadsPerThreadgroup().max(1));
        let wat_tg = wat_w
            .max(64)
            .min(wat_pipe.maxTotalThreadsPerThreadgroup().max(1));
        let n_act = self.tile.uni.n_act as usize;
        let nwat = self.tile.uni.nwat as usize;
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);

        let mut run_pass = |run_sol: bool,
                            use_pp: bool,
                            use_sol_pw: bool,
                            run_wat: bool,
                            use_wp: bool,
                            use_ww: bool,
                            dst: &mut [f64]| {
            self.out.as_mut_slice().fill([0.0; 16]);
            let command = self
                .queue
                .commandBuffer()
                .expect("Metal: no command buffer");
            let encoder = command
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .expect("Metal: no compute encoder");
            if run_sol && n_act > 0 {
                let sol_threads = (n_act * PACKED_SOL_LANES).div_ceil(sol_w) * sol_w;
                let pp_buf = if use_pp {
                    &self.lists.pp_near.buf
                } else {
                    &zero_pp_near.buf
                };
                let wr_buf = if use_sol_pw {
                    &self.tile.group_wrange.buf
                } else {
                    &zero_group_wrange.buf
                };
                encoder.setComputePipelineState(sol_pipe);
                for (index, buffer) in [
                    &self.tile.p_a4.buf,
                    &self.tile.p_lj.buf,
                    &self.tile.p_pwo.buf,
                    &self.tile.p_typ.buf,
                    &self.tile.packed_to_atom.buf,
                    &self.tile.packed_to_group.buf,
                    &self.tile.group_prange.buf,
                    pp_buf,
                    &self.tile.pp_special_bits.buf,
                    &self.tile.p_excl_near.buf,
                    &self.tile.p_excl_long_off.buf,
                    &self.tile.p_excl_long_par.buf,
                    &self.tile.p_p14_near.buf,
                    &self.tile.p_p14_long_off.buf,
                    &self.tile.p_p14_long_par.buf,
                    &self.tile.p_lj2_near.buf,
                    &self.tile.p_lj2_long_off.buf,
                    &self.tile.p_lj2_long_par.buf,
                    &self.lj.buf,
                    &self.atoms_f4.buf,
                    wr_buf,
                    &self.tile.pw_waters.buf,
                    &self.out.buf,
                    &self.tile.uniforms.buf,
                ]
                .into_iter()
                .enumerate()
                {
                    // SAFETY: bindings 0..24 of production `pair_solute_packed`, offset 0,
                    // buffers sized to match `self.lists` / `self.tile`.
                    unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                }
                encoder.dispatchThreads_threadsPerThreadgroup(size(sol_threads), size(sol_tg));
            }
            if run_wat && nwat > 0 {
                let wat_threads = (nwat * PACKED_WAT_LANES).div_ceil(wat_w) * wat_w;
                let wp_buf = if use_wp {
                    &self.lists.wp_near.buf
                } else {
                    &zero_wp_near.buf
                };
                let ww_buf = if use_ww {
                    &self.tile.ww_offsets.buf
                } else {
                    &zero_ww_offsets.buf
                };
                encoder.setComputePipelineState(wat_pipe);
                for (index, buffer) in [
                    &self.atoms_f4.buf,
                    &self.tile.p_a4.buf,
                    &self.tile.p_pwo.buf,
                    &self.tile.group_prange.buf,
                    wp_buf,
                    ww_buf,
                    &self.tile.ww_partners.buf,
                    &self.out.buf,
                    &self.tile.uniforms.buf,
                ]
                .into_iter()
                .enumerate()
                {
                    // SAFETY: bindings 0..9 of production `pair_water_packed`, offset 0,
                    // buffers sized to match `self.lists` / `self.tile`.
                    unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                }
                encoder.dispatchThreads_threadsPerThreadgroup(size(wat_threads), size(wat_tg));
            }
            encoder.endEncoding();
            command.commit();
            command.waitUntilCompleted();
            if command.status() != MTLCommandBufferStatus::Completed {
                let why = command
                    .error()
                    .map_or_else(String::new, |e| e.localizedDescription().to_string());
                panic!("Metal: P0 isolated pair-class check failed: {why}");
            }
            for (r, g) in self.out.as_slice().iter().zip(dst.as_chunks_mut::<3>().0) {
                *g = [two(r[0], r[3]), two(r[1], r[4]), two(r[2], r[5])];
            }
        };

        run_pass(true, true, false, false, false, false, d_pp);
        run_pass(true, false, true, true, true, false, d_pw);
        run_pass(false, false, false, true, false, true, d_ww);

        d_pp.iter()
            .chain(d_pw.iter())
            .chain(d_ww.iter())
            .all(|v| v.is_finite())
    }

    /// P0 diagnostic hook: evaluates one solute bonded class (`Bonds`,
    /// `Angles`, `Torsions`, or `Impropers`) in isolation using the exact
    /// production `bonded_terms_acc` + `combine_forces` kernels without
    /// touching `self.stats` or mutating production uniforms permanently.
    #[allow(unsafe_code)]
    pub fn check_bonded_class_isolated(
        &mut self,
        class: BondedClass,
        x: &[f64],
        d_out: &mut [f64],
    ) -> bool {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a GPU pass"
        );
        let n = self.natom;
        assert_eq!(d_out.len(), 3 * n);
        self.resident.state_resident = false;
        let orig_uni = match self.bonded.as_ref().and_then(|mb| mb.gpu.as_ref()) {
            Some(gb) if gb.uni.acc_total_tids > 0 && gb.uni.n_bonded_atoms > 0 => gb.uni,
            _ => {
                d_out.fill(0.0);
                return false;
            }
        };

        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        self.full.f_acc32.as_mut_slice().fill([0; 3]);
        self.upload_positions(x);

        let mut uni = orig_uni;
        match class {
            BondedClass::Bonds => {
                uni.nbonds = orig_uni.nbonds_true;
                uni.nangles = 0;
                uni.ntors_groups = 0;
                uni.nimps = 0;
            }
            BondedClass::Angles => {
                uni.nbonds = 0;
                uni.ntors_groups = 0;
                uni.nimps = 0;
            }
            BondedClass::Torsions => {
                uni.nbonds = 0;
                uni.nangles = 0;
                uni.nimps = 0;
            }
            BondedClass::Impropers => {
                uni.nbonds = 0;
                uni.nangles = 0;
                uni.ntors_groups = 0;
            }
        }
        let has_ub = class == BondedClass::Angles && orig_uni.nbonds > orig_uni.nbonds_true;
        let ub_uni_buf = if has_ub {
            let n_ub = orig_uni.nbonds - orig_uni.nbonds_true;
            let mut ub_uni = orig_uni;
            ub_uni.nbonds = n_ub;
            ub_uni.nbonds_true = 0;
            ub_uni.nangles = 0;
            ub_uni.ntors_groups = 0;
            ub_uni.nimps = 0;
            ub_uni.acc_total_tids = n_ub;
            let mut b: Shared<BondedUniforms> =
                Shared::new(&self.device, 1).unwrap_or_else(|e| panic!("{e}"));
            b.as_mut_slice()[0] = ub_uni;
            Some((b, n_ub as usize))
        } else {
            None
        };

        self.bonded
            .as_mut()
            .and_then(|mb| mb.gpu.as_mut())
            .expect("GPU bonded")
            .uniforms
            .as_mut_slice()[0] = uni;

        self.full.combine_uniforms.as_mut_slice()[0] = CombineUniforms {
            natom: n as u32,
            nat_solute: self.nat_solute as u32,
            n_bonded_atoms: orig_uni.n_bonded_atoms,
            pairs_active: 0,
            bonded_active: 1,
            q_active: 0,
            aux_active: 0,
            has_lrf: 0,
            fix_active: 0,
            wpol_active: 0,
            r_eff_hi: 0.0,
            r_eff_lo: 0.0,
            fk_wsphere: 0.0,
            dwmz: 0.0,
            awmz: 0.0,
            use_thermo_reff: 0,
            xwcent_hi: [0.0; 3],
            pad1: 0.0,
            xwcent_lo: [0.0; 3],
            pad2: 0.0,
        };

        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        self.encode_bonded_phase1_full(&encoder, true);
        if let Some((ref ub_buf, n_ub)) = ub_uni_buf {
            let gb = self
                .bonded
                .as_ref()
                .and_then(|mb| mb.gpu.as_ref())
                .expect("GPU bonded");
            let size = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            encoder.setComputePipelineState(&self.bonded_pipeline_acc);
            let ub_offset = (orig_uni.nbonds_true as usize) * size_of::<GpuBond>();
            let term_buffers: [(&ProtocolObject<dyn MTLBuffer>, usize); 10] = [
                (&self.atoms.buf, 0),
                (&gb.bonds.buf, ub_offset),
                (&gb.angles.buf, 0),
                (&gb.tors_groups.buf, 0),
                (&gb.impropers.buf, 0),
                (&self.full.f_acc.buf, 0),
                (&self.full.nonfinite_flag.buf, 0),
                (&ub_buf.buf, 0),
                (&self.full.f_acc32.buf, 0),
                (&gb.tors_terms.buf, 0),
            ];
            for (index, (buffer, off)) in term_buffers.into_iter().enumerate() {
                // SAFETY: bindings 0..10 of production `bonded_terms_acc`, `bonds` offset
                // points to `bonds[nbonds_true..nbonds]` (`n_ub` Urey-Bradley entries).
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), off, index) };
            }
            encoder.dispatchThreads_threadsPerThreadgroup(size(n_ub), size(self.bonded_acc_width));
        }
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        self.encode_combine(&encoder, true);
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();

        self.bonded
            .as_mut()
            .and_then(|mb| mb.gpu.as_mut())
            .expect("GPU bonded")
            .uniforms
            .as_mut_slice()[0] = orig_uni;

        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: P0 isolated bonded check failed: {why}");
        }
        if self.full.nonfinite_flag.as_slice()[0] != 0 {
            self.full.nonfinite_flag.as_mut_slice()[0] = 0;
            self.full.f_acc.as_mut_slice().fill([0; 6]);
            self.full.f_acc32.as_mut_slice().fill([0; 3]);
            return false;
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
        true
    }

    /// P0 diagnostic hook: evaluates the 1-pass GPU Q-pair kernels (`Qp`, `Qw`,
    /// or `All`) through production `combine_forces` (`q_active = 2`) without
    /// touching `self.stats`.
    #[allow(unsafe_code)]
    pub fn check_q_batch_part(&mut self, part: QPairPart, x: &[f64], d_q: &mut [f64]) -> bool {
        assert!(
            self.pending.is_none() && self.resident.pending_batch.is_none(),
            "Metal: check during a GPU pass"
        );
        let n = self.natom;
        assert_eq!(d_q.len(), 3 * n);
        self.resident.state_resident = false;
        if self.q.batch_kind == QKind::None {
            d_q.fill(0.0);
            return false;
        }
        self.full.nonfinite_flag.as_mut_slice()[0] = 0;
        self.full.f_acc.as_mut_slice().fill([0; 6]);
        self.q.q_f_acc.as_mut_slice().fill([0; 6]);
        self.q.q_out.as_mut_slice().fill([0.0; 8]);
        self.upload_positions(x);

        self.full.combine_uniforms.as_mut_slice()[0] = CombineUniforms {
            natom: n as u32,
            nat_solute: self.nat_solute as u32,
            n_bonded_atoms: 0,
            pairs_active: 0,
            bonded_active: 0,
            q_active: 2,
            aux_active: 0,
            has_lrf: 0,
            fix_active: 0,
            wpol_active: 0,
            r_eff_hi: 0.0,
            r_eff_lo: 0.0,
            fk_wsphere: 0.0,
            dwmz: 0.0,
            awmz: 0.0,
            use_thermo_reff: 0,
            xwcent_hi: [0.0; 3],
            pad1: 0.0,
            xwcent_lo: [0.0; 3],
            pad2: 0.0,
        };

        let run_qp = part != QPairPart::Qw;
        let run_qw = part != QPairPart::Qp;
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let qu = self.q.uni;
        let command = self
            .queue
            .commandBuffer()
            .expect("Metal: no command buffer");
        let encoder = command
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("Metal: no compute encoder");
        match self.q.batch_kind {
            QKind::None => {}
            QKind::Gapsys => {
                if run_qp && qu.n_qp_q > 0 && qu.n_qp_partners > 0 {
                    encoder.setComputePipelineState(&self.q.qp_1pass_pipe);
                    for (index, buffer) in [
                        &self.atoms.buf,
                        &self.q.qp_qstates.buf,
                        &self.q.qp_lj2.buf,
                        &self.q.qp_rsoft2.buf,
                        &self.q.qp_lj.buf,
                        &self.q.qp_soft.buf,
                        &self.q.qp_partners.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..13 of production `qp_forces_gapsys_1pass`, offset 0.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qp_partners as usize).div_ceil(64)),
                        size(128),
                    );
                }
                if run_qw && qu.n_qw_q > 0 && qu.n_qw_waters > 0 {
                    encoder.setComputePipelineState(&self.q.qw_1pass_pipe);
                    for (index, buffer) in [
                        &self.atoms.buf,
                        &self.q.qw_qstates.buf,
                        &self.q.qw_h_lj.buf,
                        &self.q.qw_h_soft.buf,
                        &self.q.qw_atoms.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..11 of production `qw_forces_gapsys_1pass`, offset 0.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qw_waters as usize).div_ceil(32)),
                        size(128),
                    );
                }
            }
            QKind::Beutler | QKind::Linear => {
                let is_beutler = self.q.batch_kind == QKind::Beutler;
                if run_qp && qu.n_qp_q > 0 && qu.n_qp_partners > 0 {
                    let (qp_pipe, qs_buf, lj_buf) = if is_beutler {
                        (
                            &self.q.qp_beutler_1pass_pipe,
                            &self.q.qp_qstates_beutler.buf,
                            &self.q.qp_lj_beutler.buf,
                        )
                    } else {
                        (
                            &self.q.qp_linear_1pass_pipe,
                            &self.q.qp_qstates_linear.buf,
                            &self.q.qp_lj_linear.buf,
                        )
                    };
                    encoder.setComputePipelineState(qp_pipe);
                    for (index, buffer) in [
                        &self.atoms_f4.buf,
                        &self.atoms.buf,
                        qs_buf,
                        lj_buf,
                        &self.q.qp_partners.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..11 of production 1-pass Beutler/Linear Q-P kernel.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qp_partners as usize).div_ceil(64)),
                        size(128),
                    );
                }
                if run_qw && qu.n_qw_q > 0 && qu.n_qw_waters > 0 {
                    let (qw_pipe, qs_buf, h_lj_buf) = if is_beutler {
                        (
                            &self.q.qw_beutler_1pass_pipe,
                            &self.q.qw_qstates_beutler.buf,
                            &self.q.qw_h_lj_beutler.buf,
                        )
                    } else {
                        (
                            &self.q.qw_linear_1pass_pipe,
                            &self.q.qw_qstates_linear.buf,
                            &self.q.qw_h_lj_linear.buf,
                        )
                    };
                    encoder.setComputePipelineState(qw_pipe);
                    for (index, buffer) in [
                        &self.atoms_f4.buf,
                        &self.atoms.buf,
                        qs_buf,
                        h_lj_buf,
                        &self.q.qw_atoms.buf,
                        &self.q.q_out.buf,
                        &self.full.f_acc.buf,
                        &self.full.nonfinite_flag.buf,
                        &self.q.uniforms.buf,
                        &self.q.q_atom_reduce_idx.buf,
                        &self.q.q_f_acc.buf,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        // SAFETY: bindings 0..11 of production 1-pass Beutler/Linear Q-W kernel.
                        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
                    }
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        size((qu.n_qw_waters as usize).div_ceil(32)),
                        size(128),
                    );
                }
            }
        }
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        self.encode_combine(&encoder, true);
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            panic!("Metal: P0 isolated Q-pair check failed: {why}");
        }
        if self.full.nonfinite_flag.as_slice()[0] != 0 {
            self.full.nonfinite_flag.as_mut_slice()[0] = 0;
            self.full.f_acc.as_mut_slice().fill([0; 6]);
            self.q.q_f_acc.as_mut_slice().fill([0; 6]);
            self.q.q_out.as_mut_slice().fill([0.0; 8]);
            return false;
        }
        let two = |h: f32, l: f32| f64::from(h) + f64::from(l);
        for (r, g) in self
            .full
            .f_tot
            .as_slice()
            .iter()
            .zip(d_q.as_chunks_mut::<3>().0)
        {
            *g = [two(r[0], r[3]), two(r[1], r[4]), two(r[2], r[5])];
        }
        self.q.q_out.as_mut_slice().fill([0.0; 8]);
        true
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

    /// Test-only inspection of the GPU-resident double-single (`hi + lo`) state
    /// lost across an `f64` `.re` file round-trip (`download_*` -> `upload_*`).
    #[cfg(test)]
    pub(crate) fn inspect_restart_ds_loss(
        &self,
        cpu_tscale: (f64, f64),
        cpu_tscale_excl: f64,
        cpu_last_tfree: f64,
        rwat: f64,
        fk_wsphere: f64,
    ) -> String {
        let n = self.natom;
        let origin = self.origin;
        let atoms = &self.atoms.as_slice()[..n];
        let mut pos_bits = 0usize;
        let mut pos_hi = 0usize;
        let mut pos_nz = 0usize;
        let mut pos_max = 0.0f64;
        let mut pos_sq = 0.0f64;
        let mut pos_worst = (0usize, 'x', 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f64);
        for (i, a) in atoms.iter().enumerate() {
            for c in 0..3 {
                let (hi, lo) = (a.hi[c], a.lo[c]);
                let x_re = f64::from(hi) + f64::from(lo) + origin[c];
                let rel = x_re - origin[c];
                let hi_r = rel as f32;
                let lo_r = (rel - f64::from(hi_r)) as f32;
                let delta = (f64::from(hi_r) - f64::from(hi)) + (f64::from(lo_r) - f64::from(lo));
                if hi_r.to_bits() != hi.to_bits() || lo_r.to_bits() != lo.to_bits() {
                    pos_bits += 1;
                }
                if hi_r.to_bits() != hi.to_bits() {
                    pos_hi += 1;
                }
                if delta != 0.0 {
                    pos_nz += 1;
                }
                pos_sq += delta * delta;
                if delta.abs() > pos_max {
                    pos_max = delta.abs();
                    pos_worst = (i + 1, ['x', 'y', 'z'][c], hi, lo, hi_r, lo_r, delta);
                }
            }
        }
        let pos_rms = (pos_sq / (3 * n) as f64).sqrt();

        let vh_slice = &self.resident.v_hi.as_slice()[..n];
        let vl_slice = &self.resident.v_lo.as_slice()[..n];
        let mut vel_bits = 0usize;
        let mut vel_hi = 0usize;
        let mut vel_nz = 0usize;
        let mut vel_max = 0.0f64;
        let mut vel_sq = 0.0f64;
        for (h, l) in vh_slice.iter().zip(vl_slice) {
            for c in 0..3 {
                let (vh, vl) = (h[c], l[c]);
                let v_re = f64::from(vh) + f64::from(vl);
                let (vh_r, vl_r) = split_hi_lo(v_re);
                let dv = (f64::from(vh_r) - f64::from(vh)) + (f64::from(vl_r) - f64::from(vl));
                if vh_r.to_bits() != vh.to_bits() || vl_r.to_bits() != vl.to_bits() {
                    vel_bits += 1;
                }
                if vh_r.to_bits() != vh.to_bits() {
                    vel_hi += 1;
                }
                if dv != 0.0 {
                    vel_nz += 1;
                }
                vel_sq += dv * dv;
                vel_max = vel_max.max(dv.abs());
            }
        }
        let vel_rms = (vel_sq / (3 * n) as f64).sqrt();

        let th = self.resident.thermo_state.as_slice()[0];
        let shift = if fk_wsphere != 0.0 {
            (f64::from(BOLTZ) * cpu_last_tfree / fk_wsphere).sqrt()
        } else {
            0.0
        };
        let th_cmp = [
            (
                "tscale_solute",
                (th.tscale_solute_hi, th.tscale_solute_lo),
                split_hi_lo(cpu_tscale.0),
            ),
            (
                "tscale_solvent",
                (th.tscale_solvent_hi, th.tscale_solvent_lo),
                split_hi_lo(cpu_tscale.1),
            ),
            (
                "tscale_excl",
                (th.tscale_excl_hi, th.tscale_excl_lo),
                split_hi_lo(cpu_tscale_excl),
            ),
            (
                "last_tfree",
                (th.last_tfree_hi, th.last_tfree_lo),
                split_hi_lo(cpu_last_tfree),
            ),
            (
                "r_eff",
                (th.r_eff_hi, th.r_eff_lo),
                split_hi_lo(rwat - shift),
            ),
        ];
        let mut th_lines = Vec::new();
        for (name, (gh, gl), (ch, cl)) in th_cmp {
            let d = (f64::from(ch) - f64::from(gh)) + (f64::from(cl) - f64::from(gl));
            let bits_diff = ch.to_bits() != gh.to_bits() || cl.to_bits() != gl.to_bits();
            th_lines.push(format!(
                "{name}: bits_diff={bits_diff}, delta={d:+.3e} (gpu=({gh:.8e},{gl:+.3e}), cpu_rst=({ch:.8e},{cl:+.3e}))"
            ));
        }

        format!(
            "pos (3*n={}): bits_changed={pos_bits} (hi_changed={pos_hi}, nonzero={pos_nz}), max|delta_x|={pos_max:.3e} A, rms={pos_rms:.3e} A, worst=atom {} '{}' (gpu=({:.8e},{:+.3e}) -> rst=({:.8e},{:+.3e}), delta={:+.3e} A)\n\
             vel (3*n={}): bits_changed={vel_bits} (hi_changed={vel_hi}, nonzero={vel_nz}), max|delta_v|={vel_max:.3e}, rms={vel_rms:.3e}\n\
             thermo: {}",
            3 * n,
            pos_worst.0,
            pos_worst.1,
            pos_worst.2,
            pos_worst.3,
            pos_worst.4,
            pos_worst.5,
            pos_worst.6,
            3 * n,
            th_lines.join("; "),
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::input;
    use crate::md::{CompletedGpuBatch, GpuBatchStepSpec, System};
    use crate::topology::{
        AtomType, Bond, BondType, Boundary, ChargeGroup, MAX_NBR_RANGE, NLJTYP, Residue, Topology,
    };

    /// Minimal 4-atom sphere (1 solute atom + 1 uncharged zero-LJ SPC water):
    /// forces are identically zero, so any group initialized with zero velocity
    /// keeps zero kinetic energy across every step.
    fn zero_force_solvated_sphere() -> Topology {
        // SPC water geometry: O-H = 1.0 A, H-H = 1.632993161855452 A (109.4712 deg).
        let oh = 1.0_f64;
        let half_hh = 0.816_496_580_927_726_f64;
        let dz = (oh * oh - half_hh * half_hh).sqrt();
        Topology {
            version: 5.06,
            title: "zero_ke_sphere".into(),
            date: String::new(),
            pdb_file: String::new(),
            lib_files: String::new(),
            forcefield: String::new(),
            prm_file: String::new(),
            ff_type: 2,
            nat_pro: 4,
            nat_solute: 1,
            xtop: vec![
                0.0,
                0.0,
                0.0, // solute atom 1
                5.0,
                0.0,
                0.0, // water O
                5.0 + half_hh,
                0.0,
                dz, // water H1
                5.0 - half_hh,
                0.0,
                dz, // water H2
            ],
            iac: vec![1, 2, 3, 3],
            bonds: vec![
                Bond { i: 2, j: 3, cod: 1 },
                Bond { i: 2, j: 4, cod: 1 },
                Bond { i: 3, j: 4, cod: 2 },
            ],
            nbonds_solute: 0,
            bond_types: vec![
                BondType {
                    fk: 500.0,
                    bnd0: oh,
                    sybyl: String::new(),
                },
                BondType {
                    fk: 500.0,
                    bnd0: 2.0 * half_hh,
                    sybyl: String::new(),
                },
            ],
            angles: Vec::new(),
            nangles_solute: 0,
            angle_types: Vec::new(),
            torsions: Vec::new(),
            ntors_solute: 0,
            torsion_types: Vec::new(),
            impropers: Vec::new(),
            nimps_solute: 0,
            imp_type: 1,
            improper_types: Vec::new(),
            crg: vec![0.0; 4],
            charge_groups: vec![
                ChargeGroup {
                    iswitch: 1,
                    first: 1,
                    last: 1,
                },
                ChargeGroup {
                    iswitch: 2,
                    first: 2,
                    last: 4,
                },
            ],
            ncgp_solute: 1,
            iuse_switch_atom: 1,
            cgpatom: vec![1, 2, 3, 4],
            ivdw_rule: 2,
            el14_scale: 0.8333,
            coulomb_constant: 332.0,
            atom_types: vec![
                AtomType {
                    mass: 22.99,
                    avdw: [0.0; NLJTYP],
                    bvdw: [0.0; NLJTYP],
                    name: "NA".into(),
                    sybyl: String::new(),
                },
                AtomType {
                    mass: 15.9994,
                    avdw: [0.0; NLJTYP],
                    bvdw: [0.0; NLJTYP],
                    name: "OW".into(),
                    sybyl: String::new(),
                },
                AtomType {
                    mass: 1.008,
                    avdw: [0.0; NLJTYP],
                    bvdw: [0.0; NLJTYP],
                    name: "HW".into(),
                    sybyl: String::new(),
                },
            ],
            lj2: Vec::new(),
            heavy: vec![true, true, false, false],
            n14nbrs: 0,
            list14: vec![[false; MAX_NBR_RANGE]; 4],
            list14long: Vec::new(),
            nexnbrs: 3,
            listex: vec![
                [false; MAX_NBR_RANGE],
                {
                    let mut r = [false; MAX_NBR_RANGE];
                    r[0] = true;
                    r[1] = true;
                    r
                },
                {
                    let mut r = [false; MAX_NBR_RANGE];
                    r[0] = true;
                    r
                },
                [false; MAX_NBR_RANGE],
            ],
            listexlong: Vec::new(),
            residues: vec![
                Residue {
                    start: 1,
                    name: "NA".into(),
                },
                Residue {
                    start: 2,
                    name: "HOH".into(),
                },
            ],
            nres_solute: 1,
            istart_mol: vec![1, 2],
            solvent_type: 0,
            boundary: Boundary::Sphere {
                rexcl_o: 20.0,
                rexcl_i: None,
                rwat: 20.0,
                xpcent: [0.0; 3],
                xwcent: [0.0; 3],
                nexats: 0,
                nexwat: 0,
                excl: vec![false; 4],
            },
        }
    }

    /// Issue #65 (item 2): a mid-run residency break with a zero-KE thermostat
    /// group must produce bit-identical `tscale` (and state) to an uninterrupted
    /// GPU-resident run, for both `separate_scaling on` (zero solvent KE or zero
    /// solute KE) and `separate_scaling off` (zero total KE).
    #[test]
    fn zero_ke_thermostat_init_preserves_tscale_across_residency_break() {
        let top = zero_force_solvated_sphere();
        let make_spec = |rebuild: bool| GpuBatchStepSpec {
            observed: true,
            foreign: false,
            want_trj: false,
            want_grms: false,
            rebuild_lists: rebuild,
        };

        let cases: &[(&str, bool, [f64; 12])] = &[
            (
                "sep_zero_solvent",
                true,
                [
                    0.25, -0.1, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
            ),
            (
                "sep_zero_solute",
                true,
                [
                    0.0, 0.0, 0.0, 0.15, -0.05, 0.08, 0.15, -0.05, 0.08, 0.15, -0.05, 0.08,
                ],
            ),
            ("coupled_zero_all", false, [0.0; 12]),
        ];

        for &(label, separate_scaling, v0) in cases {
            let text = format!(
                "\
[MD]
steps                     3
stepsize                  1.0
temperature               298.0
bath_coupling             10.0
random_seed               1
initial_temperature       298.0
constrain_solvent         on
separate_scaling          {}
lrf                       off

[cut-offs]
solute_solvent            10.0
solute_solute             10.0
solvent_solvent           10.0

[sphere]
shell_force               0.0
shell_radius              20.0

[solvent]
radial_force              0.0
polarization              off

[intervals]
output                    1
non_bond                  25
energy                    0
trajectory                0

[files]
topology                  system.top
final                     final.re
",
                if separate_scaling { "on" } else { "off" }
            );
            let inp = input::parse(&text).unwrap();

            // Run A: uninterrupted 3-step GPU-resident batch.
            let mut sys_a = System::try_new(&top, None, &inp).unwrap();
            sys_a.set_metal(true).unwrap();
            let mut xa = top.xtop.clone();
            let mut va = v0.to_vec();
            sys_a.begin_md_run(&mut va);
            let _ = sys_a.temperature(&mut va);
            sys_a.make_pair_lists(&xa);
            assert!(sys_a.can_gpu_batch(), "{label}: expected GPU batch path");
            let specs_a = vec![make_spec(false), make_spec(false), make_spec(false)];
            let pa = sys_a
                .begin_gpu_batch(0, specs_a, &xa, &va)
                .unwrap()
                .unwrap();
            let CompletedGpuBatch::Raw { outcome: out_a, .. } =
                sys_a.complete_gpu_batch(pa, &mut xa, &mut va).unwrap()
            else {
                panic!("{label}: uninterrupted batch rolled back");
            };

            // Run B: 1-step batch, then force residency break (`!thermo_resident`),
            // then 2-step batch. Before the #65 fix, `init_ekin + temp_update`
            // clobbered the zero-KE group's `tscale` back to `sqrt(1 + ratio)`.
            let mut sys_b = System::try_new(&top, None, &inp).unwrap();
            sys_b.set_metal(true).unwrap();
            let mut xb = top.xtop.clone();
            let mut vb = v0.to_vec();
            sys_b.begin_md_run(&mut vb);
            let _ = sys_b.temperature(&mut vb);
            sys_b.make_pair_lists(&xb);
            let pb1 = sys_b
                .begin_gpu_batch(0, vec![make_spec(false)], &xb, &vb)
                .unwrap()
                .unwrap();
            let CompletedGpuBatch::Raw {
                outcome: out_b1, ..
            } = sys_b.complete_gpu_batch(pb1, &mut xb, &mut vb).unwrap()
            else {
                panic!("{label}: batch 1 rolled back");
            };

            sys_b.invalidate_metal_resident_state();

            let pb2 = sys_b
                .begin_gpu_batch(1, vec![make_spec(false), make_spec(false)], &xb, &vb)
                .unwrap()
                .unwrap();
            let CompletedGpuBatch::Raw {
                outcome: out_b2, ..
            } = sys_b.complete_gpu_batch(pb2, &mut xb, &mut vb).unwrap()
            else {
                panic!("{label}: batch 2 rolled back");
            };

            let ta_last = &out_a.steps[2].temperatures;
            let tb_last = &out_b2.steps[1].temperatures;
            // Confirm the zero-KE group's tscale actually evolved past step 0's value
            // so a clobber back to `sqrt(1 + ratio)` would be caught.
            if label == "sep_zero_solute" {
                assert_ne!(
                    ta_last.tscale_solute.to_bits(),
                    out_b1.steps[0].temperatures.tscale_solute.to_bits(),
                    "{label}: expected zero-KE tscale_solute to evolve across steps"
                );
            } else {
                assert_ne!(
                    ta_last.tscale_solvent.to_bits(),
                    out_b1.steps[0].temperatures.tscale_solvent.to_bits(),
                    "{label}: expected zero-KE tscale_solvent to evolve across steps"
                );
            }
            assert_eq!(
                ta_last.tscale_solute.to_bits(),
                tb_last.tscale_solute.to_bits(),
                "{label}: tscale_solute diverged across residency break ({} vs {})",
                ta_last.tscale_solute,
                tb_last.tscale_solute
            );
            assert_eq!(
                ta_last.tscale_solvent.to_bits(),
                tb_last.tscale_solvent.to_bits(),
                "{label}: tscale_solvent diverged across residency break ({} vs {})",
                ta_last.tscale_solvent,
                tb_last.tscale_solvent
            );
            assert_eq!(
                out_a.tscale.0.to_bits(),
                out_b2.tscale.0.to_bits(),
                "{label}: final thermo tscale_solute diverged"
            );
            assert_eq!(
                out_a.tscale.1.to_bits(),
                out_b2.tscale.1.to_bits(),
                "{label}: final thermo tscale_solvent diverged"
            );
            assert_eq!(xa, xb, "{label}: positions diverged across residency break");
            assert_eq!(
                va, vb,
                "{label}: velocities diverged across residency break"
            );
        }
    }
}
