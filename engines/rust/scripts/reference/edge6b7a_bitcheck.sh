#!/bin/bash
# T14 protein leg of edge 6b->7a, eq1-eq5 and the first window (md_0500_0500)
# serially, for a bit-for-bit comparison of rustFEP exact mode against serial
# Q dev + FIRE patch (docs/t14-edge-6b7a.md, E5).
# usage: edge6b7a_bitcheck.sh INPUT_TGZ OUTDIR SEED ENGINE
#   ENGINE  qfix      build/fire-fix/qfix/src/q6/qdyn (Q dev 74f4739c + FIRE patch)
#           rx_sing   rustFEP exact, 1 thread, with the 1ba96fe8 port switched on
#                     (target-diag build with the DIAG_SING switch; not committed)
#           rx        rustFEP exact, 1 thread (target/release)
set -euo pipefail
tgz=$1 out=$2 seed=$3 engine=$4
here=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
cd "$out"
tar xzf "$tgz" eq1.inp eq2.inp eq3.inp eq4.inp eq5.inp md_0500_0500.inp FEP1.fep dualtop.top
sed -i '' "s/SEED_VAR/$seed/" eq1.inp
sed -i '' -e "s/T_VAR/298/" -e "s/FEP_VAR/FEP1.fep/" ./*.inp
for s in ${STAGES:-eq1 eq2 eq3 eq4 eq5 md_0500_0500}; do
  case $engine in
    qfix) "$here/build/fire-fix/qfix/src/q6/qdyn" "$s.inp" > "$s.log" ;;
    rx_sing) DIAG_SING=1 RUSTFEP_FAST=0 RUSTFEP_THREADS=1 "$here/target-diag/release/rustfep" qdyn "$s.inp" > "$s.log" ;;
    rx) RUSTFEP_FAST=0 RUSTFEP_THREADS=1 "$here/target/release/rustfep" qdyn "$s.inp" > "$s.log" ;;
  esac
  # Q prints "terminated normally"; the bare rustFEP binary does not (its
  # exit status is checked by set -e instead).
  if [ "$engine" = qfix ]; then grep -q "terminated normally" "$s.log" || { echo "$s failed"; exit 1; }; fi
done
