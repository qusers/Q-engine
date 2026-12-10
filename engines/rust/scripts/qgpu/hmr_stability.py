"""Criterion H3 of docs/qgpu-features.md (with G2 Amendment 1 diagnostics):
HMR stability at 4 fs and diagnostic arms from a shared equilibrated state.

Supports a QligFEP T14 edge directory (e.g. $QGPU_T14_CASES/2.protein/FEP_1d_1c
containing eq1..eq5.inp, md_0500_0500.inp, dualtop.top, FEP1.fep), a T14 root
directory ($QGPU_T14_CASES, auto-selecting a protein-leg edge with a linear
group if detectable from the FEP file), or a standalone .inp file.

In edge-directory mode:
  1. Replaces literal SEED_VAR in the .inp files with an integer seed (--seed).
  2. Runs eq1..eq5 in memory with rustfep.Engine (chaining state between stages,
     all output files off) starting from the topology.
  3. Prints the HMR report (repartitioned hydrogen count, every kept-heavier
     atom, lightest heavy solute atoms, Q-atom audit and constraint counts).
  4. Branches from the exact same equilibrated eq5 state and runs diagnostic
     arms (each for --duration-ps or until crash, all output files off):
       (a) 4 fs, HMR on,  LINCS SETTLE (existing input constraint keys)
       (b) 4 fs, HMR on,  constraint_algorithm SHAKE SETTLE
       (c) 4 fs, HMR on,  LINCS with higher order/iterations (reported as N/A:
           rustFEP has no [MD] keys for LINCS order/rotations)
       (d) 3 fs, HMR on,  LINCS SETTLE
       (e) 4 fs, HMR off, LINCS SETTLE (early-crash control)
       (ctrl) 2 fs, HMR off, LINCS SETTLE (baseline control; --skip-2fs-control)
  5. On any crash, identifies the failing step, constraint number and atoms
     (types, residues, raw/HMR masses, Q-atom vs protein, bonded neighbours).

Exits 0 iff Arm (a) (the H3 target) and the 2 fs control (unless skipped) pass.

Usage (on Habrok via scripts/hpc/qgpu_check_job.sh):
    sbatch scripts/hpc/qgpu_check_job.sh <commit> py \\
        scripts/qgpu/hmr_stability.py "$QGPU_T14_CASES/2.protein/FEP_1d_1c"
    # or with QGPU_T14_CASES exported and no positional argument:
    sbatch scripts/hpc/qgpu_check_job.sh <commit> py scripts/qgpu/hmr_stability.py
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

import rustfep
from rustfep import _inp

_TSCALE_RE = re.compile(
    r"Tscale\s*=\s*([-+0-9.eEnaif]+),\s*"
    r"tau_T\s*=\s*([-+0-9.eEnaif]+),\s*"
    r"Temp\s*=\s*([-+0-9.eEnaif]+),\s*"
    r"Tfree\s*=\s*([-+0-9.eEnaif]+)"
)
_EQ_RE = re.compile(r"^eq(\d+)\.inp$", re.IGNORECASE)
_STEP_RE = re.compile(r"\bstep\s+(\d+)\b")
_LINCS_RE = re.compile(r"LINCS (?:failed for|projection failed at) constraint\s+(\d+)")
_ATOMS_RE = re.compile(r"\(atoms\s+(\d+)\s+(\d+)\)")
_SETTLE_RE = re.compile(r"SETTLE failed for HOH oxygen atom\s+(\d+)")


def _strip_comment(line: str) -> str:
    for ch in ("!", "#"):
        if ch in line:
            line = line.split(ch, 1)[0]
    return line.strip()


def _fep_linear_score(edge_dir: Path) -> tuple[int, int, str]:
    """Scores an edge directory for having a linear group (e.g. C#N / alkyne)
    and asymmetric [softcore] flags, from its .fep file."""
    fep_files = sorted(edge_dir.glob("*.fep"))
    if not fep_files:
        return (0, 0, "no .fep file")
    text = fep_files[0].read_text(errors="replace")
    section = ""
    linear_angles = 0
    asym_softcore = 0
    for raw in text.splitlines():
        line = _strip_comment(raw)
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        fields = line.split()
        if section == "angle_types" and len(fields) >= 3:
            try:
                ang = float(fields[2])
            except ValueError:
                continue
            if 175.0 <= ang <= 185.0:
                linear_angles += 1
        elif section == "softcore" and len(fields) >= 3:
            try:
                a1, a2 = abs(float(fields[1])), abs(float(fields[2]))
            except ValueError:
                continue
            if (a1 > 1e-6) != (a2 > 1e-6):
                asym_softcore += 1
    reason = f"linear_angles={linear_angles}, asym_softcore={asym_softcore}"
    return (1 if linear_angles > 0 else 0, asym_softcore, reason)


def _resolve_target(raw_path: Path | None) -> tuple[str, Path]:
    """Returns ('file', inp_path) or ('edge', edge_dir)."""
    if raw_path is None:
        env = os.environ.get("QGPU_T14_CASES", "").strip()
        if not env:
            raise FileNotFoundError(
                "No input path given and QGPU_T14_CASES is not set."
            )
        raw_path = Path(env)
    path = raw_path.expanduser().resolve()
    if path.is_file():
        return ("file", path)
    if not path.is_dir():
        raise FileNotFoundError(f"Path does not exist: {path}")

    if (path / "md_0500_0500.inp").is_file() or (path / "eq1.inp").is_file():
        return ("edge", path)

    search_root = path / "2.protein" if (path / "2.protein").is_dir() else path
    candidates = sorted(
        d
        for d in search_root.iterdir()
        if d.is_dir() and d.name.startswith("FEP_") and (d / "md_0500_0500.inp").is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            f"No FEP_* edge directory with md_0500_0500.inp found under {search_root}"
        )
    scored = []
    for cand in candidates:
        has_lin, asym, reason = _fep_linear_score(cand)
        scored.append((has_lin, asym, cand.name, cand, reason))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    best = scored[0]
    print(f"Auto-selected edge {best[3]} ({best[4]}) from {len(candidates)} candidates")
    return ("edge", best[3])


def _read_inp(path: Path, seed: int) -> str:
    return path.read_text().replace("SEED_VAR", str(seed))


def _eq_stages(edge_dir: Path) -> list[Path]:
    found: list[tuple[int, Path]] = []
    for p in edge_dir.iterdir():
        if p.is_file():
            m = _EQ_RE.match(p.name)
            if m:
                found.append((int(m.group(1)), p))
    found.sort(key=lambda t: t[0])
    return [p for _, p in found]


def _has_any_constraint_key(engine: rustfep.Engine) -> bool:
    return any(
        engine.get_setting("MD", key) is not None
        for key in (
            "constrain_solvent",
            "constrain_solute",
            "constrain_hydrogens",
            "shake_solvent",
            "shake_solute",
            "shake_hydrogens",
        )
    )


def _switch_stage(engine: rustfep.Engine, stage_text: str, workdir: Path) -> rustfep.Engine:
    """Switches an Engine to a new stage's input text while carrying its state in memory."""
    try:
        engine.set_input(stage_text)
        return engine
    except ValueError:
        state = engine.get_state()
        init_text = _inp.set_key(stage_text, "files", "restart", None)
        init_text = _inp.set_key(init_text, "MD", "initial_temperature", "298.0")
        init_text = _inp.set_key(init_text, "MD", "random_seed", "1")
        new_eng = rustfep.Engine(init_text, workdir=workdir)
        new_eng.set_state(state)
        new_eng.set_input(stage_text)
        return new_eng


def _configure_md_run(
    engine: rustfep.Engine,
    *,
    hmr: bool,
    hmr_target_mass: float,
    stepsize_fs: float,
    n_steps: int,
    sample_steps: int,
    output_steps: int,
    constraint_algorithm: str | None = None,
) -> None:
    """Applies production settings in memory, keeping existing constraint keys
    unless constraint_algorithm is explicitly overridden."""
    if constraint_algorithm is not None:
        text = _inp.set_key(engine.input_text, "MD", "constraint_algorithm", constraint_algorithm)
        engine.set_input(text)

    if not _has_any_constraint_key(engine):
        engine.update_config(shake_solvent=True, shake_hydrogens=True)

    extra: dict[str, object] = {}
    bc_raw = engine.get_setting("MD", "bath_coupling")
    if bc_raw is not None:
        try:
            if float(bc_raw) < stepsize_fs:
                extra["bath_coupling"] = stepsize_fs
        except ValueError:
            pass

    orig_dt_raw = engine.get_setting("MD", "stepsize")
    orig_nb_raw = engine.get_setting("intervals", "non_bond")
    if orig_dt_raw is not None and orig_nb_raw is not None:
        try:
            orig_dt = float(orig_dt_raw)
            orig_nb = int(orig_nb_raw)
            if orig_dt > 0 and orig_nb > 0 and abs(stepsize_fs - orig_dt) > 1e-9:
                extra["non_bond"] = max(1, int(round(orig_nb * orig_dt / stepsize_fs)))
        except ValueError:
            pass

    common = dict(
        hmr=hmr,
        hmr_target_mass=hmr_target_mass,
        stepsize=stepsize_fs,
        steps=n_steps,
        output=output_steps,
        trajectory=0,
        energy_file="",
        trajectory_file="",
        final_file="",
        **extra,
    )
    try:
        engine.update_config(energy=sample_steps, **common)
    except ValueError as exc:
        if "foreign_lambdas" in str(exc):
            engine.update_config(energy=0, **common)
        else:
            raise


# ---- System & constraint diagnostics

class _SystemInspector:
    """Fast lookup helpers over Engine.inspect_system() output."""

    def __init__(self, info: dict[str, object]) -> None:
        self.info = info
        self.n_atoms: int = int(info["n_atoms"])
        self.n_solute: int = int(info["n_solute"])
        self.raw_masses: np.ndarray = info["raw_masses"]
        self.hmr_masses: np.ndarray = info["masses"]
        self.heavy: list[bool] = info["heavy"]
        self.excluded: list[bool] = info["excluded"]
        self.shell: list[bool] = info["shell"]
        self.atom_type_codes: list[int] = info["atom_type_codes"]
        self.atom_types: list[tuple[str, str, float]] = info["atom_types"]
        self.residues: list[tuple[int, str]] = info["residues"]
        self._res_starts: list[int] = [r[0] for r in self.residues]
        self.solute_bonds: list[tuple[int, int, int]] = info["solute_bonds"]
        self.q_atoms: list[int] = info["q_atoms"]
        self.q_map: dict[int, int] = {a: q for q, a in enumerate(self.q_atoms)}
        self.q_softcore: list[list[float]] | None = info["q_softcore"]
        self.q_state_types: list[list[str]] = info["q_state_types"]
        self.fep_bonds: list[tuple[int, int, list[int]]] = info["fep_bonds"]
        self.hmr_report: dict[str, object] | None = info["hmr_report"]
        self.lincs: list[tuple[int, int, float]] = info["lincs_constraints"]
        self.shake: list[tuple[int, int, float]] = info["shake_constraints"]
        self.settle_count: int = int(info["settle_constraints"])

        self.adj: dict[int, list[tuple[int, int]]] = {}
        for i, j, cod in self.solute_bonds:
            self.adj.setdefault(i, []).append((j, cod))
            self.adj.setdefault(j, []).append((i, cod))

        self.lincs_by_atom: dict[int, list[int]] = {}
        for idx, (i, j, _) in enumerate(self.lincs, start=1):
            self.lincs_by_atom.setdefault(i, []).append(idx)
            self.lincs_by_atom.setdefault(j, []).append(idx)

    def residue_of(self, atom: int) -> tuple[int, str]:
        idx = bisect_right(self._res_starts, atom) - 1
        if 0 <= idx < len(self.residues):
            return (idx + 1, self.residues[idx][1])
        return (0, "?")

    def role_of(self, atom: int) -> str:
        if atom in self.q_map:
            return f"Q-atom #{self.q_map[atom] + 1} (ligand)"
        if atom <= self.n_solute:
            return "protein/solute"
        return "solvent"

    def type_of(self, atom: int) -> tuple[str, str]:
        iac = self.atom_type_codes[atom - 1]
        if 1 <= iac <= len(self.atom_types):
            name, sybyl, _ = self.atom_types[iac - 1]
            return name, sybyl
        return ("?", "?")

    def describe_atom(self, atom: int) -> str:
        idx = atom - 1
        res_num, res_name = self.residue_of(atom)
        tname, sybyl = self.type_of(atom)
        role = self.role_of(atom)
        raw_m = float(self.raw_masses[idx])
        hmr_m = float(self.hmr_masses[idx])
        flags = []
        flags.append("heavy" if self.heavy[idx] else "H")
        if idx < len(self.excluded) and self.excluded[idx]:
            flags.append("EXCL")
        if idx < len(self.shell) and self.shell[idx]:
            flags.append("SHELL")
        q_extra = ""
        if atom in self.q_map:
            q = self.q_map[atom]
            parts = []
            if self.q_state_types and q < len(self.q_state_types):
                parts.append(f"qtypes={self.q_state_types[q]}")
            if self.q_softcore is not None and q < len(self.q_softcore):
                parts.append(f"softcore={self.q_softcore[q]}")
            if parts:
                q_extra = " [" + ", ".join(parts) + "]"
        return (
            f"atom {atom} (res {res_num}:{res_name}, {role}, type={tname}/{sybyl}, "
            f"{','.join(flags)}, mass_raw={raw_m:.4f}, mass_hmr={hmr_m:.4f}{q_extra})"
        )

    def describe_neighbours(self, atom: int) -> str:
        nbrs = self.adj.get(atom, [])
        if not nbrs:
            return "none"
        out = []
        for nb, cod in nbrs:
            tname, _ = self.type_of(nb)
            raw_m = float(self.raw_masses[nb - 1])
            hmr_m = float(self.hmr_masses[nb - 1])
            qtag = f"Q{self.q_map[nb] + 1}" if nb in self.q_map else "sol"
            out.append(f"{nb}({tname},{qtag},{raw_m:.3f}->{hmr_m:.3f},cod={cod})")
        return ", ".join(out)

    def describe_lincs_constraint(self, c_1based: int) -> None:
        if not (1 <= c_1based <= len(self.lincs)):
            print(f"    LINCS constraint {c_1based}: out of range (total {len(self.lincs)})")
            return
        i, j, target = self.lincs[c_1based - 1]
        print(f"    LINCS constraint {c_1based}: atoms ({i}, {j}), target={target:.6f} A")
        for a in (i, j):
            print(f"      - {self.describe_atom(a)}")
            print(f"        solute bonds: {self.describe_neighbours(a)}")
            shared = self.lincs_by_atom.get(a, [])
            print(f"        LINCS constraints on atom {a}: {shared} (degree={len(shared)})")

    def print_hmr_report(self) -> None:
        print("\n=== HMR & Constraint Diagnostic Report (before 4 fs runs) ===")
        print(
            f"  System: n_atoms={self.n_atoms}, n_solute={self.n_solute}, "
            f"n_solvent={self.n_atoms - self.n_solute}, n_q_atoms={len(self.q_atoms)}"
        )
        print(
            f"  Active constraints (default input): LINCS={len(self.lincs)}, "
            f"SETTLE={self.settle_count}, SHAKE={len(self.shake)}"
        )
        if self.hmr_report is None:
            print("  HMR report: NONE (hmr is off)")
        else:
            kept = self.hmr_report["kept_heavier"]
            print(
                f"  HMR enabled: target_mass={self.hmr_report['target_mass']:.4f} amu, "
                f"repartitioned_hydrogens={self.hmr_report['repartitioned_hydrogens']}, "
                f"kept_heavier={len(kept)}"
            )
            if kept:
                print("  Every kept-heavier atom:")
                for atom, mass, naive_mass in kept:
                    print(
                        f"    * {self.describe_atom(atom)} | "
                        f"hmr_mass={mass:.4f} (naive={naive_mass:.4f}) | "
                        f"bonds: {self.describe_neighbours(atom)}"
                    )
            else:
                print("  Kept-heavier atoms: none")

        # Lightest heavy solute atoms under HMR (sanity check for over-depleted parents).
        heavy_sol = [
            (float(self.hmr_masses[a - 1]), a)
            for a in range(1, self.n_solute + 1)
            if self.heavy[a - 1]
        ]
        heavy_sol.sort()
        print("  10 lightest heavy solute atoms under HMR:")
        for m, a in heavy_sol[:10]:
            print(f"    - {self.describe_atom(a)} | bonds: {self.describe_neighbours(a)}")

        # Q-atom audit: check softcore flags, dummy state types, masses, and FEP-only bonds.
        if self.q_atoms:
            top_pairs = {(min(i, j), max(i, j)) for i, j, _ in self.solute_bonds}
            fep_only = [
                (i, j, cod) for i, j, cod in self.fep_bonds if (min(i, j), max(i, j)) not in top_pairs
            ]
            dum_mismatch = []
            print(f"  Q-atom table ({len(self.q_atoms)} atoms):")
            for q, atom in enumerate(self.q_atoms):
                print(f"    Q{q + 1:02d}: {self.describe_atom(atom)}")
                if self.q_state_types and self.q_softcore is not None and q < len(self.q_state_types):
                    st = self.q_state_types[q]
                    sc = self.q_softcore[q]
                    if len(st) == 2 and len(sc) == 2:
                        d0 = st[0].upper().startswith("DUM")
                        d1 = st[1].upper().startswith("DUM")
                        f0 = abs(sc[0]) > 1e-6
                        f1 = abs(sc[1]) > 1e-6
                        if (d0 != d1) and (f0 == f1):
                            dum_mismatch.append((q + 1, atom, st, sc))
            if dum_mismatch:
                print(
                    f"  WARNING: {len(dum_mismatch)} Q-atoms have one-state DUM type but "
                    f"symmetric [softcore] flags: {dum_mismatch}"
                )
            else:
                print("  Q-atom DUM vs [softcore] consistency: OK (no mismatches)")
            if fep_only:
                print(f"  WARNING: {len(fep_only)} [change_bonds] absent from top.bonds: {fep_only}")
            else:
                print("  FEP [change_bonds] all present in top.bonds: OK")

        if len(self.lincs) >= 1064:
            print("  Reference lookup for LINCS constraint 1064:")
            self.describe_lincs_constraint(1064)
        print("", flush=True)


def _diagnose_crash(error: str, insp: _SystemInspector, arm_lincs: list[tuple[int, int, float]]) -> dict[str, object]:
    """Parses crash step, constraint and atoms and prints full atom details."""
    m_step = _STEP_RE.search(error)
    step = int(m_step.group(1)) if m_step else None
    m_lincs = _LINCS_RE.search(error)
    constraint = int(m_lincs.group(1)) if m_lincs else None
    m_atoms = _ATOMS_RE.search(error)
    atoms: tuple[int, int] | None = None
    if m_atoms:
        atoms = (int(m_atoms.group(1)), int(m_atoms.group(2)))
    elif constraint is not None and 1 <= constraint <= len(arm_lincs):
        i, j, _ = arm_lincs[constraint - 1]
        atoms = (i, j)
    m_settle = _SETTLE_RE.search(error)
    settle_o = int(m_settle.group(1)) if m_settle else None

    print("  Crash diagnosis:")
    print(f"    step={step}, lincs_constraint={constraint}, atoms={atoms}, settle_oxygen={settle_o}")
    if constraint is not None and 1 <= constraint <= len(arm_lincs):
        i, j, target = arm_lincs[constraint - 1]
        print(f"    arm LINCS[{constraint}] = atoms ({i}, {j}), target={target:.6f} A")
    if atoms is not None:
        for a in atoms:
            print(f"      - {insp.describe_atom(a)}")
            print(f"        solute bonds: {insp.describe_neighbours(a)}")
            shared = insp.lincs_by_atom.get(a, [])
            print(f"        default-LINCS constraints on atom {a}: {shared} (degree={len(shared)})")
    elif settle_o is not None:
        print(f"      - {insp.describe_atom(settle_o)}")
    sys.stdout.flush()
    return {"step": step, "constraint": constraint, "atoms": atoms, "settle_o": settle_o}


def _parse_log(log: str, stepsize_fs: float, equil_ps: float) -> dict[str, object]:
    """Extracts HMR lines, hot-atom warning counts and per-step temperatures from log."""
    hmr_lines: list[str] = []
    hot_total = 0
    hot_after_equil = 0
    step_idx = 0
    step_times: list[float] = []
    log_temp: list[float] = []
    log_tfree: list[float] = []

    for line in log.splitlines():
        if line.startswith("HMR"):
            hmr_lines.append(line)
        elif line.startswith(">>> WARNING: hot atom"):
            hot_total += 1
            t_ps = step_idx * stepsize_fs / 1000.0
            if step_idx > 0 and t_ps >= equil_ps:
                hot_after_equil += 1
        elif line.startswith("Tscale ="):
            m = _TSCALE_RE.search(line)
            if m and step_idx > 0:
                step_times.append(step_idx * stepsize_fs / 1000.0)
                log_temp.append(float(m.group(3)))
                log_tfree.append(float(m.group(4)))
            step_idx += 1

    return {
        "hmr_lines": hmr_lines,
        "hot_total": hot_total,
        "hot_after_equil": hot_after_equil,
        "step_times": np.asarray(step_times, dtype=np.float64),
        "log_temp": np.asarray(log_temp, dtype=np.float64),
        "log_tfree": np.asarray(log_tfree, dtype=np.float64),
    }


def _run_equilibration(
    edge_dir: Path, seed: int
) -> tuple[rustfep.Engine, dict[str, object]]:
    """Runs eq1..eqN in memory with all output files off; returns (engine, state)."""
    stages = _eq_stages(edge_dir)
    if not stages:
        raise FileNotFoundError(f"No eq*.inp files found in {edge_dir}")

    print(f"\n=== Equilibration ({len(stages)} stages in {edge_dir}, seed={seed}) ===")
    engine: rustfep.Engine | None = None
    total_wall = 0.0
    for idx, stage_path in enumerate(stages):
        text = _read_inp(stage_path, seed)
        t0 = time.perf_counter()
        if idx == 0:
            engine = rustfep.Engine(text, workdir=edge_dir)
        else:
            assert engine is not None
            engine = _switch_stage(engine, text, edge_dir)
        engine.update_config(
            trajectory=0,
            energy_file="",
            trajectory_file="",
            final_file="",
        )
        res = engine.run()
        elapsed = time.perf_counter() - t0
        total_wall += elapsed
        parsed = _parse_log(res.log, engine.stepsize, 0.0)
        print(
            f"  {stage_path.name}: steps={res.n_steps}, dt={engine.stepsize:g} fs, "
            f"final_Tfree={res.final_tfree:.2f} K, hot={parsed['hot_total']}, "
            f"wall={elapsed:.2f} s",
            flush=True,
        )
        if not np.isfinite(res.final_tfree) or not np.isfinite(res.final_upot):
            raise RuntimeError(f"Non-finite state after {stage_path.name}")

    assert engine is not None
    print(f"Equilibration complete in {total_wall:.2f} s", flush=True)
    return engine, engine.get_state()


def _run_production(
    label: str,
    engine: rustfep.Engine,
    base_state: dict[str, object] | None,
    md_text: str,
    workdir: Path,
    inspector: _SystemInspector,
    *,
    hmr: bool,
    hmr_target_mass: float,
    stepsize_fs: float,
    duration_ps: float,
    equil_ps: float,
    sample_ps: float,
    target_temp: float | None,
    temp_tol: float,
    max_hot_warnings: int,
    constraint_algorithm: str | None = None,
) -> tuple[bool, dict[str, object], rustfep.Engine]:
    n_steps = max(1, int(round(duration_ps * 1000.0 / stepsize_fs)))
    sample_steps = max(1, int(round(sample_ps * 1000.0 / stepsize_fs)))
    output_steps = max(1, int(round(1.0 * 1000.0 / stepsize_fs)))

    print(f"\n=== {label} ===")
    print(
        f"hmr={'on' if hmr else 'off'} target_mass={hmr_target_mass:.3f} amu "
        f"stepsize={stepsize_fs} fs steps={n_steps} ({n_steps * stepsize_fs / 1000.0:.2f} ps)"
    )

    t0 = time.perf_counter()
    arm_lincs: list[tuple[int, int, float]] = []
    try:
        if base_state is not None:
            engine.set_state(base_state)
        engine = _switch_stage(engine, md_text, workdir)
        if target_temp is None:
            t_raw = engine.get_setting("MD", "temperature")
            if t_raw is None:
                raise ValueError("[MD] temperature not found in input")
            target_k = float(t_raw)
        else:
            target_k = float(target_temp)

        _configure_md_run(
            engine,
            hmr=hmr,
            hmr_target_mass=hmr_target_mass,
            stepsize_fs=stepsize_fs,
            n_steps=n_steps,
            sample_steps=sample_steps,
            output_steps=output_steps,
            constraint_algorithm=constraint_algorithm,
        )
        arm_info = engine.inspect_system()
        arm_lincs = arm_info["lincs_constraints"]
        print(
            f"  constraints: algorithm={engine.get_setting('MD', 'constraint_algorithm')!r}, "
            f"constrain_hydrogens={engine.get_setting('MD', 'constrain_hydrogens')!r}, "
            f"constrain_solute={engine.get_setting('MD', 'constrain_solute')!r}, "
            f"non_bond={engine.get_setting('intervals', 'non_bond')!r} | "
            f"LINCS={len(arm_lincs)}, SETTLE={arm_info['settle_constraints']}, "
            f"SHAKE={len(arm_info['shake_constraints'])}",
            flush=True,
        )
        res = engine.run()
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        err_str = str(exc)
        print(f"FAIL [{label}]: crashed after {elapsed:.2f} s: {err_str}", flush=True)
        diag = _diagnose_crash(err_str, inspector, arm_lincs)
        return (
            False,
            {
                "label": label,
                "crashed": True,
                "wall_s": elapsed,
                "error": err_str,
                **diag,
            },
            engine,
        )

    elapsed = time.perf_counter() - t0
    ns_per_day = (n_steps * stepsize_fs * 1e-6) / (elapsed / 86400.0) if elapsed > 0 else 0.0
    parsed = _parse_log(res.log, stepsize_fs, equil_ps)

    for hline in parsed["hmr_lines"]:
        print(f"  log: {hline}")

    if res.n_frames > 0:
        times = res.time_ps
        tfree = res.tfree
        temp = res.temperature
        tfree_sol = res.tfree_solute
        tfree_slv = res.tfree_solvent
    else:
        times = parsed["step_times"]
        tfree = parsed["log_tfree"]
        temp = parsed["log_temp"]
        tfree_sol = None
        tfree_slv = None

    mask = times >= equil_ps
    if not np.any(mask):
        mask = np.ones_like(times, dtype=bool)
        print(f"  note: run shorter than equil_ps={equil_ps}; checking all {len(times)} samples")

    tfree_eq = tfree[mask]
    temp_eq = temp[mask]
    lo, hi = target_k - temp_tol, target_k + temp_tol

    failures: list[str] = []
    if hmr and not any(line.startswith("HMR enabled!") for line in parsed["hmr_lines"]):
        failures.append("expected 'HMR enabled!' line in log")
    if not hmr and parsed["hmr_lines"]:
        failures.append(f"unexpected HMR log lines with hmr=off: {parsed['hmr_lines']}")
    if len(tfree_eq) == 0:
        failures.append("no temperature samples recorded")
    elif not (np.all(np.isfinite(tfree_eq)) and np.all(np.isfinite(temp_eq))):
        failures.append("non-finite temperature encountered")
    else:
        tmin, tmax = float(np.min(tfree_eq)), float(np.max(tfree_eq))
        if tmin < lo or tmax > hi:
            failures.append(
                f"Tfree after {equil_ps:.1f} ps left [{lo:.1f}, {hi:.1f}] K: "
                f"min={tmin:.2f} K, max={tmax:.2f} K"
            )
    if parsed["hot_after_equil"] > max_hot_warnings:
        failures.append(
            f"hot-atom warnings after {equil_ps:.1f} ps = {parsed['hot_after_equil']} "
            f"> limit {max_hot_warnings}"
        )

    print(f"  wall={elapsed:.2f} s ({ns_per_day:.2f} ns/day), threads={rustfep.threads()}")
    if len(tfree_eq) > 0 and np.all(np.isfinite(tfree_eq)):
        print(
            f"  Tfree (>={equil_ps:.1f} ps, n={len(tfree_eq)}): "
            f"mean={np.mean(tfree_eq):.2f} K, std={np.std(tfree_eq):.2f} K, "
            f"min={np.min(tfree_eq):.2f} K, max={np.max(tfree_eq):.2f} K "
            f"(target {target_k:.1f} +/- {temp_tol:.1f} K)"
        )
        print(
            f"  Temp  (>={equil_ps:.1f} ps): "
            f"mean={np.mean(temp_eq):.2f} K, std={np.std(temp_eq):.2f} K, "
            f"min={np.min(temp_eq):.2f} K, max={np.max(temp_eq):.2f} K"
        )
        if tfree_sol is not None and tfree_slv is not None:
            print(
                f"  Tfree_solute={np.mean(tfree_sol[mask]):.2f} +/- {np.std(tfree_sol[mask]):.2f} K, "
                f"Tfree_solvent={np.mean(tfree_slv[mask]):.2f} +/- {np.std(tfree_slv[mask]):.2f} K"
            )
    print(
        f"  hot-atom warnings: total={parsed['hot_total']}, "
        f"after {equil_ps:.1f} ps={parsed['hot_after_equil']} (limit {max_hot_warnings})"
    )

    ok = not failures
    if ok:
        print(f"PASS [{label}]", flush=True)
    else:
        for msg in failures:
            print(f"FAIL [{label}]: {msg}", flush=True)
    return (
        ok,
        {
            "label": label,
            "crashed": False,
            "wall_s": elapsed,
            "ns_per_day": ns_per_day,
            "hot_total": parsed["hot_total"],
            "hot_after_equil": parsed["hot_after_equil"],
            "tfree_mean": float(np.mean(tfree_eq)) if len(tfree_eq) else float("nan"),
            "tfree_min": float(np.min(tfree_eq)) if len(tfree_eq) else float("nan"),
            "tfree_max": float(np.max(tfree_eq)) if len(tfree_eq) else float("nan"),
            "ok": ok,
        },
        engine,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=None,
        help="Edge dir (e.g. $QGPU_T14_CASES/2.protein/FEP_1d_1c), T14 root dir, or .inp file "
        "(default: $QGPU_T14_CASES)",
    )
    parser.add_argument("--seed", type=int, default=2924, help="Integer replacing SEED_VAR (default 2924)")
    parser.add_argument("--md-inp", type=str, default="md_0500_0500.inp", help="Production .inp name in edge dir")
    parser.add_argument("--duration-ps", type=float, default=100.0, help="Production length in ps (default 100)")
    parser.add_argument("--equil-ps", type=float, default=5.0, help="Discard initial ps for T bound (default 5)")
    parser.add_argument("--hmr-stepsize", type=float, default=4.0, help="HMR stepsize in fs (default 4.0)")
    parser.add_argument("--ctrl-stepsize", type=float, default=2.0, help="Control stepsize in fs (default 2.0)")
    parser.add_argument("--hmr-target-mass", type=float, default=3.024, help="HMR target H mass in amu (default 3.024)")
    parser.add_argument("--sample-ps", type=float, default=0.2, help="Energy sampling interval in ps (default 0.2)")
    parser.add_argument("--target-temp", type=float, default=None, help="Target T in K (default: from [MD])")
    parser.add_argument("--temp-tol", type=float, default=30.0, help="Allowed |T - target| in K (default 30)")
    parser.add_argument(
        "--max-hot-warnings",
        type=int,
        default=20,
        help="Max hot-atom warnings allowed after --equil-ps (default 20)",
    )
    parser.add_argument(
        "--skip-2fs-control",
        action="store_true",
        help="Skip the 2 fs no-HMR baseline control arm",
    )
    args = parser.parse_args(argv)

    try:
        kind, path = _resolve_target(args.target)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    t_start = time.perf_counter()
    if kind == "edge":
        md_path = path / args.md_inp
        if not md_path.is_file():
            print(f"error: production input not found: {md_path}", file=sys.stderr)
            return 2
        try:
            engine, eq_state = _run_equilibration(path, args.seed)
        except Exception as exc:
            print(f"FAIL [equilibration]: {exc}", flush=True)
            return 1
        md_text = _read_inp(md_path, args.seed)
        workdir = path
    else:
        md_text = _read_inp(path, args.seed)
        workdir = path.parent
        engine = rustfep.Engine(md_text, workdir=workdir)
        eq_state = engine.get_state()

    # Build HMR inspector on the production input before running any arm.
    engine = _switch_stage(engine, md_text, workdir)
    _configure_md_run(
        engine,
        hmr=True,
        hmr_target_mass=args.hmr_target_mass,
        stepsize_fs=args.hmr_stepsize,
        n_steps=1,
        sample_steps=1,
        output_steps=1,
    )
    inspector = _SystemInspector(engine.inspect_system())
    inspector.print_hmr_report()

    # Diagnostic arms from the exact same equilibrated state.
    arms: list[tuple[str, str, bool, float, str | None]] = [
        ("a", f"(a) {args.hmr_stepsize:g} fs, HMR on, LINCS SETTLE (default)", True, args.hmr_stepsize, None),
        ("b", f"(b) {args.hmr_stepsize:g} fs, HMR on, SHAKE SETTLE", True, args.hmr_stepsize, "SHAKE SETTLE"),
        ("d", "(d) 3 fs, HMR on, LINCS SETTLE", True, 3.0, None),
        ("e", f"(e) {args.hmr_stepsize:g} fs, HMR off, LINCS SETTLE (control)", False, args.hmr_stepsize, None),
    ]
    if not args.skip_2fs_control:
        arms.append(
            ("ctrl", f"(ctrl) {args.ctrl_stepsize:g} fs, HMR off, LINCS SETTLE", False, args.ctrl_stepsize, None)
        )

    results: dict[str, tuple[bool, dict[str, object]]] = {}
    for arm_id, label, hmr_flag, dt_fs, alg in arms:
        if arm_id == "d":
            print(
                "\n=== (c) 4 fs, HMR on, LINCS higher order / rotations ===\n"
                "SKIPPED: rustFEP has no [MD] input keys for LINCS expansion order or rotation count "
                "(hardcoded in crates/rustfep/src/lincs.rs: EXPANSION_ORDER=8, ROTATIONS=2, "
                "MAX_ROTATIONS=8).",
                flush=True,
            )
        ok, info, engine = _run_production(
            label,
            engine,
            eq_state,
            md_text,
            workdir,
            inspector,
            hmr=hmr_flag,
            hmr_target_mass=args.hmr_target_mass,
            stepsize_fs=dt_fs,
            duration_ps=args.duration_ps,
            equil_ps=args.equil_ps,
            sample_ps=args.sample_ps,
            target_temp=args.target_temp,
            temp_tol=args.temp_tol,
            max_hot_warnings=args.max_hot_warnings,
            constraint_algorithm=alg,
        )
        results[arm_id] = (ok, info)

    total_s = time.perf_counter() - t_start
    print(f"\n=== Diagnostic Summary (total wall {total_s:.2f} s) ===")
    for arm_id, _, _, _, _ in arms:
        if arm_id == "d":
            print(
                "  (c) 4 fs, HMR on, LINCS higher order/iter: SKIPPED "
                "(no input keys; hardcoded order=8, rot=2, max_rot=8)"
            )
        _, info = results[arm_id]
        if info.get("crashed"):
            print(
                f"  {info['label']}: CRASHED at step={info.get('step')}, "
                f"constraint={info.get('constraint')}, atoms={info.get('atoms')} "
                f"({info['wall_s']:.1f} s) | {info['error']}"
            )
        else:
            status = "PASS" if info["ok"] else "FAIL"
            print(
                f"  {info['label']}: {status} | "
                f"Tfree={info['tfree_mean']:.2f} K [{info['tfree_min']:.2f}, {info['tfree_max']:.2f}] | "
                f"hot_after_equil={info['hot_after_equil']} (total {info['hot_total']}) | "
                f"{info['ns_per_day']:.2f} ns/day ({info['wall_s']:.1f} s)"
            )

    arm_a_ok = results["a"][0]
    ctrl_ok = True if args.skip_2fs_control else results["ctrl"][0]
    return 0 if (arm_a_ok and ctrl_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
