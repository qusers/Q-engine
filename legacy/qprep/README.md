# `legacy/qprep` — Temporary Minimal Fortran `qprep`

This directory contains a temporary, minimal extraction of the legacy Fortran 90
`qprep` topology-building utility (15 `.f90` source files), licensed under
**`LGPL-2.1-or-later`** (see [LICENSE](LICENSE)).

> **Deprecation Notice:** `legacy/qprep` is temporary scaffolding kept solely for
> building Q topology (`.top`) files while the native replacement is completed, and
> will be removed; see [issue #1](https://github.com/qusers/Q-engine/issues/1). Do not add new features here.

## Building

Requires GNU Fortran (`gfortran`, e.g., via Homebrew on macOS or system packages on
Linux):

```bash
make -C legacy/qprep
```

This compiles the 15 Fortran sources into `legacy/qprep/obj/` and links the
standalone binary at `legacy/qprep/bin/qprep`.

Override the compiler or flags if needed:

```bash
make -C legacy/qprep FC=gfortran
```

## Cleaning

```bash
make -C legacy/qprep clean
```
