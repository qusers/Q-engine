//! The run log in QGPU's format (QGPU `src/core` at Q `7ba77fd5`,
//! `feature/qgpu_support_python_api`:
//! `StdOutput`, `CpuTemperature::calc`, `WaterBoundaryForce`,
//! `Handler::run`), filled with rustFEP's Q-exact values.
//!
//! Lines, labels, order and C `printf` formatting follow QGPU's CPU path:
//! water-sphere set-up (`Dwmz`/`awmz`, `n_shells`, one line per shell) when
//! the system has water; a `Tscale` line per temperature evaluation (once
//! before the loop, then after every step), preceded by any hot-atom
//! warnings; an energy block after step 0 (`INITIAL ENERGIES`) and after
//! every step that is a multiple of the output interval; the MD-loop timing;
//! and a `FINAL ENERGIES summary` block from the final force evaluation with
//! the last temperature. As in QGPU, a state with λ = 0 prints zeros in
//! `[q-energies]`.
//!
//! Temperatures are shown as QGPU computes them for display (binary64
//! `Boltz` = 0.001986, where Q's `boltz` is a default `REAL`); the
//! dynamics still use Q's. The energies are Q's (`E`, `EQ`), so they agree with
//! QGPU's to its own precision but not digit for digit: QGPU's dynamics
//! are not bit-compatible with qdyn's (its fresh starts round the Maxwell
//! velocities to six decimals). Input semantics are Q's too: when the
//! `[intervals]` `output` key is missing, Q's default (10) applies where
//! QGPU would use 5. Hot atoms follow Q main, which zeroes a hot atom's
//! velocity (one warning; QGPU warns every step), and excluded atoms follow
//! Q main's `excluded_thermostat` (QGPU always behaves as `legacy`). QGPU's
//! LRF pair-count diagnostic
//! (`[Non Bonded Force] there are ... exact atom pairs`) is not printed.

use crate::energy_file::QStateEnergies;
use crate::md::{Energies, System, Temperatures};
use std::io::{self, Write};

/// C `printf("%.*f")`: as Rust's correctly rounded fixed notation, with
/// C's spelling of non-finite values.
pub fn c_fixed(x: f64, decimals: usize) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x > 0.0 { "inf".into() } else { "-inf".into() }
    } else {
        format!("{x:.decimals$}")
    }
}

fn f(x: f64) -> String {
    c_fixed(x, 6)
}

/// Startup lines: HMR summary (only when HMR is on) and water-sphere set-up
/// lines (`build_water_sphere`, `build_wshells`).
pub fn startup(out: &mut impl Write, sys: &System) -> io::Result<()> {
    if let Some(hmr) = sys.hmr_report() {
        for k in &hmr.kept_heavier {
            writeln!(
                out,
                "HMR: atom {} carries hydrogens of one FEP state only; mass {} instead of {}",
                k.atom,
                c_fixed(k.mass, 3),
                c_fixed(k.naive_mass, 3)
            )?;
        }
        writeln!(
            out,
            "HMR enabled! Target hydrogen mass: {} amu. Repartitioned solute hydrogens: {}. Heavy atoms kept heavier: {}",
            c_fixed(hmr.target_mass, 3),
            hmr.repartitioned_hydrogens,
            hmr.kept_heavier.len()
        )?;
    }
    if sys.sv.nwat == 0 || sys.pbc.is_some() {
        return Ok(());
    }
    let r = &sys.restraints;
    writeln!(out, "Dwmz = {}, awmz = {}", f(r.dwmz), f(r.awmz))?;
    writeln!(out, "n_shells = {}", r.shells.len())?;
    for (i, s) in r.shells.iter().enumerate() {
        let (rout, dr) = (f64::from(s.rout), f64::from(s.dr));
        writeln!(out, "shell {i}: ({}, {})", f(rout), f(rout - dr))?;
    }
    Ok(())
}

/// One temperature evaluation: QGPU's hot-atom warnings (for the atoms
/// Q's `temperature` found hot, before it zeroed them; QGPU's wording and
/// 0-based index) and its `Tscale` line.
pub fn temperature(
    out: &mut impl Write,
    sys: &System,
    _v: &[f64],
    t: &Temperatures,
) -> io::Result<()> {
    for &(i, ener) in &sys.hot_atoms {
        writeln!(
            out,
            ">>> WARNING: hot atom {i}: {}",
            f(ener / QGPU_BOLTZ / 3.0)
        )?;
    }
    writeln!(
        out,
        "Tscale = {}, tau_T = {}, Temp = {}, Tfree = {}",
        f(t.tscale_solvent),
        f(sys.tau_t),
        f(shown_temp(sys, t)),
        f(2.0 * t.kinetic_free / QGPU_BOLTZ / sys.shake.ndegfree as f64)
    )
}

/// QGPU's `Boltz` (binary64).
const QGPU_BOLTZ: f64 = 0.001986;

/// QGPU's `Temp`: all atoms over `Ndegf`.
fn shown_temp(sys: &System, t: &Temperatures) -> f64 {
    2.0 * t.kinetic / QGPU_BOLTZ / sys.shake.ndegf as f64
}

/// Which energy block (`StdOutput::output_energy`).
#[derive(Debug, Clone, Copy)]
pub enum Block {
    Initial,
    Step(usize),
    Final,
}

/// Whether QGPU prints a block after step `istep` with output interval
/// `output`.
pub fn wants_block(istep: usize, output: i32) -> bool {
    istep == 0 || (output > 0 && istep.is_multiple_of(output as usize))
}

/// One energy block.
pub fn energies(
    out: &mut impl Write,
    block: Block,
    e: &Energies,
    eq: &[QStateEnergies],
    lambdas: &[f64],
    sys: &System,
    t: &Temperatures,
) -> io::Result<()> {
    let rule = "================================================";
    writeln!(out, "{rule}")?;
    match block {
        Block::Initial => writeln!(out, "== INITIAL ENERGIES")?,
        Block::Step(i) => writeln!(out, "== STEP {i}")?,
        Block::Final => writeln!(out, "== FINAL ENERGIES summary")?,
    }
    writeln!(out, "{rule}")?;
    let tot = e.totals(lambdas);
    writeln!(out, "[temperature]\nTemp\t{}\n", f(shown_temp(sys, t)))?;
    writeln!(out, "[bonded]\ntype\tUbond\tUangle\tUtor\tUimp")?;
    for (label, b) in [
        ("p", [e.bond, e.angle, e.torsion, e.improper]),
        ("w", [e.w_bond, e.w_angle, e.w_torsion, e.w_improper]),
        ("qp", tot.q),
    ] {
        writeln!(
            out,
            "{label}\t{}\t{}\t{}\t{}",
            f(b[0]),
            f(b[1]),
            f(b[2]),
            f(b[3])
        )?;
    }
    writeln!(out, "\n[nonbonded]\ntype\tUcoul\tUvdw")?;
    for (label, (el, vdw)) in [
        ("pp", (e.pp_el, e.pp_vdw)),
        ("pw", (e.pw_el, e.pw_vdw)),
        ("ww", (e.ww_el, e.ww_vdw)),
        ("qx", tot.qx),
    ] {
        writeln!(out, "{label}\t{}\t{}", f(el), f(vdw))?;
    }
    writeln!(out, "LRF\t{}\n", f(e.lrf))?;
    writeln!(out, "[restraint]")?;
    for (label, x) in [
        ("Uradx", e.radial),
        ("Upolx", e.water_pol),
        ("Ushell", e.shell),
        ("Ufix", e.fix),
        ("Upres", tot.protein),
        ("Total", tot.restraint),
    ] {
        writeln!(out, "{label}\t{}", f(x))?;
    }
    writeln!(
        out,
        "\n[q-energies]\nlambda\tSUM\tUbond\tUangle\tUtor\tUimp\tUcoul\tUvdw\tUrestr"
    )?;
    for (s, &l) in eq.iter().zip(lambdas) {
        let s = if l == 0.0 {
            QStateEnergies::default()
        } else {
            *s
        };
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            f(l),
            f(s.total),
            f(s.q[0]),
            f(s.q[1]),
            f(s.q[2]),
            f(s.q[3]),
            f(s.qx.0),
            f(s.qx.1),
            f(s.restraint)
        )?;
    }
    writeln!(
        out,
        "\n[total]\nUkin\t{}\nUpot\t{}\nUtot\t{}\n",
        f(t.kinetic),
        f(tot.potential),
        f(tot.potential + t.kinetic)
    )
}

/// `Handler::run`'s timing line.
pub fn md_loop(out: &mut impl Write, ms: f64, steps: usize) -> io::Result<()> {
    writeln!(
        out,
        "MD loop: {} ms total, {} ms/step ({steps} steps)",
        c_fixed(ms, 3),
        c_fixed(ms / steps as f64, 4)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_formatting() {
        assert_eq!(c_fixed(-0.0, 6), "-0.000000");
        assert_eq!(c_fixed(f64::NAN, 6), "nan");
        assert_eq!(c_fixed(f64::NEG_INFINITY, 4), "-inf");
        assert_eq!(c_fixed(2.0462, 6), "2.046200");
        assert!(wants_block(0, -999_999_999) && !wants_block(5, -999_999_999));
        assert!(wants_block(10, 5) && !wants_block(7, 5));
    }
}
