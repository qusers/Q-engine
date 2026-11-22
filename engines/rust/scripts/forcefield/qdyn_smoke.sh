#!/usr/bin/env bash
# Criterion F4c/F4d (docs/forcefield-import.md): topologies lowered from
# OpenMM/OpenFF systems run for a few vacuum MD steps in rustFEP's qdyn and,
# if a Fortran qdyn path is given, in Q's qdyn; prints both energy summaries.
# Usage: scripts/forcefield/qdyn_smoke.sh <out_dir> [fortran_qdyn]
set -euo pipefail
out=$1
fq=${2:-}
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)
RUSTFEP_FF_OUT=$out cargo test -q -p rustfep --release --test ff_lowering_oracle \
    write_smoke_topologies -- --ignored >/dev/null
cargo build -q --release -p rustfep-cli
for case in sage_openff-2.2.1_00 a2a_fixed; do
  d=$out/$case
  mkdir -p "$d/rust" "$d/fortran"
  for sub in rust fortran; do
    cp "$out/$case.top" "$d/$sub/system.top"
    cat > "$d/$sub/md.inp" <<INP
[MD]
steps                     20
stepsize                  1.0
temperature               300.0
bath_coupling             100.0
random_seed               112
initial_temperature       300.0
shake_solvent             off
shake_hydrogens           off
shake_solute              off
lrf                       off

[cut-offs]
solute_solvent            99.0
solute_solute             99.0
solvent_solvent           99.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_force               10.0
shell_radius              20

[solvent]
radial_force              60.0
polarisation              on
polarisation_force        20.0
charge_correction         off

[intervals]
output                    1
non_bond                  1
energy                    0
trajectory                0

[files]
topology                  system.top
final                     final.re
INP
  done
  (cd "$d/rust" && "$root/target/release/rustfep" qdyn md.inp > md.log)
  echo "== $case rustFEP: initial and final energies"
  sed -n '/== INITIAL ENERGIES/,/^Utot/p' "$d/rust/md.log" | grep -E "^(p|pp)\s|^Upot|^Utot"
  tail -3 "$d/rust/md.log"
  if [ -n "$fq" ]; then
    (cd "$d/fortran" && "$fq" md.inp > md.log 2>&1) || true
    echo "== $case Fortran qdyn: step 0 and final (SUM: total, potential, kinetic)"
    grep -A7 "Energy summary at step      0 " "$d/fortran/md.log" | grep -E "^solute |^SUM"
    grep -E "^SUM" "$d/fortran/md.log" | tail -1
    grep "terminated normally" "$d/fortran/md.log" || echo "Fortran qdyn did not terminate normally"
  fi
done
