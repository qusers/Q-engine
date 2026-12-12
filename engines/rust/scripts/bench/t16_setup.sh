#!/bin/bash
# Criterion T16 (docs/fe-new-features.md): regenerate the T15 thrombin
# inputs on this machine, by T15's recipe. Nothing outside build/t15 is
# written; the Q checkout, the benchmark repository and the qligfep_new
# environment are only read.
#
#   scripts/bench/t16_setup.sh
#
# Needs: gfortran, ~/projects/Q (commit 998f7498), 
# ~/projects/qligfepv2-BenchmarkExperiments (commit 01fe546) and the
# micromamba environment qligfep_new. That environment has no MDAnalysis,
# which this QligFEP imports: 2.9.0 is installed into build/t15/pydeps.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
T="$ROOT/build/t15"
PY="$HOME/micromamba/envs/qligfep_new/bin/python"
mkdir -p "$T"
[ -d "$T/q_998f7498" ] || git -C "$HOME/projects/Q" archive --prefix=q_998f7498/ 998f7498 | tar -x -C "$T"
[ -d "$T/bench_01fe546" ] || git -C "$HOME/projects/qligfepv2-BenchmarkExperiments" archive --prefix=bench_01fe546/ 01fe546 perturbations/thrombin | tar -x -C "$T"
if [ ! -x "$T/q_998f7498/src/q6/bin/q6/qprep" ]; then
    (cd "$T/q_998f7498/src/q6" && make qprep COMP=gcc > "$T/qprep_build.log" 2>&1 && mkdir -p bin/q6 && mv qprep bin/q6/)
fi
[ -d "$T/pydeps" ] || "$PY" -m pip install --quiet --target "$T/pydeps" --no-deps MDAnalysis==2.9.0 mmtf-python GridDataFormats fasteners mrcfile msgpack
if [ -e "$T/setup_sc2" ]; then echo "$T/setup_sc2 exists; move it aside to regenerate" >&2; exit 1; fi
mkdir "$T/setup_sc2" "$T/libs_int"
cp "$T"/bench_01fe546/perturbations/thrombin/* "$T/setup_sc2/"
python3 "$ROOT/scripts/hpc/thrombin_integral_charges.py" "$T/bench_01fe546/perturbations/thrombin" "$T/libs_int"
cp "$T"/libs_int/*.lib "$T/setup_sc2/"
cd "$T/setup_sc2"
export PYTHONPATH="$T/q_998f7498/src:$T/pydeps"
export PATH="$HOME/micromamba/envs/qligfep_new/bin:$PATH"
"$PY" -c "from QligFEP.chemIO import MoleculeIO;molio = MoleculeIO('ligands.sdf');molio.write_sdf_separate('.')"
"$PY" -m QligFEP.CLI.setupFEP -FF AMBER14sb -c HABROK -r 25 -b auto --start 0.5 -R 5 -S sigmoidal -ts 2fs \
    -clean dcd inp -j mapping.json -log info -rest hybridization_p -rs 42 -sc gapsys --minimize > "$T/setupFEP.log" 2>&1
ls -d 1.water/FEP_* 2.protein/FEP_* | wc -l
# The Python module the campaign runs through, built with the Metal
# feature into its own environment (needs uv). Not rebuilt if present:
# the campaign table refuses rows of another build.
if [ ! -d "$T/venv" ]; then
    uv venv --python 3.13 "$T/venv"
    uv pip install --python "$T/venv/bin/python" maturin
    (cd "$ROOT/crates/rustfep-py" && VIRTUAL_ENV="$T/venv" "$T/venv/bin/maturin" develop --release --features metal > "$T/maturin.log" 2>&1)
fi
"$T/venv/bin/python" -c "import rustfep; assert rustfep.METAL_AVAILABLE; print('rustfep module with Metal: ok')"
