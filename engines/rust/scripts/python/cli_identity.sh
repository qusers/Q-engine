#!/bin/bash
# Criterion P1 (docs/python-api.md): `rustfep qdyn` after the qdyn refactor
# writes byte-identical energy, trajectory and restart files, and the same
# log apart from the timing line, as the CLI built from the base revision.
# Both sides build from `git archive` (committed sources only).
#   scripts/python/cli_identity.sh [base-revision [revision]]   (82738c6 HEAD)
set -euo pipefail
[ -d /opt/homebrew/opt/rustup/bin ] && export PATH=/opt/homebrew/opt/rustup/bin:$PATH
root=$(cd "$(dirname "$0")/../.." && pwd)
base=${1:-82738c6}
rev=$(git -C "$root" rev-parse "${2:-HEAD}")
sys=$root/reference/system
out=$root/build/cli-identity
mkdir -p "$out"
for side in base rev; do
  r=$base; [ $side = rev ] && r=$rev
  src=$out/$side-src
  if [ "$(cat "$src/.rev" 2>/dev/null)" != "$r" ]; then
    rm -rf "$src" && mkdir -p "$src"
    git -C "$root" archive "$r" | tar -x -C "$src"
    echo "$r" > "$src/.rev"
  fi
  python3 "$root/scripts/bench/locked.py" cargo build -q --release --manifest-path "$src/Cargo.toml" -p rustfep-cli
done
echo "base $(cat "$out/base-src/.rev"), revision $rev"
old=$out/base-src/target/release/rustfep
new=$out/rev-src/target/release/rustfep

# case name | input | topology | fep | restart (or -)
cases=(
  "vacuum_seed|qdyn/vacuum_seed/run.inp|benzene_arithmetic_synthetic.top|fep/benzene_fep_arithmetic_synthetic.fep|-"
  "vacuum_restart|qdyn/vacuum_restart/run.inp|benzene_arithmetic_synthetic.top|fep/benzene_fep_arithmetic_synthetic.fep|qdyn/vacuum_seed/final.re"
  "thrombin_seed|qdyn/thrombin_seed/run.inp|solvated/thrombin.top|solvated/thrombin_mid.fep|-"
  "pbc_npt|pbc/lig_box_npt_arithmetic_driver.inp|pbc/lig_box_npt_arithmetic.top|pbc/lig_box_npt_arithmetic.fep|-"
)
status=0
for c in "${cases[@]}"; do
  IFS='|' read -r name inp top fep rst <<<"$c"
  for which in old new; do
    d=$out/$name/$which; rm -rf "$d"; mkdir -p "$d"
    cp "$sys/$inp" "$d/run.inp"; cp "$sys/$top" "$d/system.top"; cp "$sys/$fep" "$d/system.fep"
    [ "$rst" != - ] && cp "$sys/$rst" "$d/restart.re"
    bin=$old; [ $which = new ] && bin=$new
    (cd "$d" && RUSTFEP_THREADS=${RUSTFEP_THREADS:-1} "$bin" qdyn run.inp | grep -v '^MD loop:' > log.txt)
  done
  for f in $(cd "$out/$name/old" && ls); do
    if cmp -s "$out/$name/old/$f" "$out/$name/new/$f"; then echo "$name/$f identical"; else echo "$name/$f DIFFERS"; status=1; fi
  done
done
exit $status
