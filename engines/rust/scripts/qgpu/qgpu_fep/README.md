# Vendored QGPU `fep` package (unmodified)

## Provenance

- Upstream repository: `Q` (`qusers/Q`)
- Branch: `feature/qgpu_fep_workflow`
- Commit: `cd32f09f44a5c4b46cf3ad323c1325e2adc4f685`
- Source path: `src/core/python/src/fep/`
- Files copied verbatim (unmodified):
  - `fep/__init__.py`
  - `fep/async_engine.py`
  - `fep/equilibration.py`
  - `fep/log.py`
  - `fep/metrics.py`
  - `fep/parser.py`
  - `fep/replicate_exchange.py`
  - `fep/restraints.py`
  - `fep/run_hrex.py`
  - `fep/windows.py`

## Purpose

Used by `scripts/qgpu/run_qgpu_hrex_t15.py` and
`crates/rustfep-py/tests/test_qgpu_surface.py` to validate G7 criteria I2 and I3
of `docs/qgpu-features.md`: running QGPU's unmodified replica-exchange FEP
workflow on rustFEP via the one-line compatibility switch:

```python
import rustfep.qgpu_compat; rustfep.qgpu_compat.install()
```

Do not edit files under `fep/`; any compatibility adaptation belongs in
`rustfep` or `rustfep.qgpu_compat`.

## License

These files are part of Q and are distributed under the GNU Lesser General
Public License, version 2.1 or later (LGPL-2.1-or-later; see
`engines/rust/LICENSE`).
