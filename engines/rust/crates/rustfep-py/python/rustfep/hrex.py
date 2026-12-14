"""Hamiltonian replica exchange (HREX) with optional REST2 scaling (QGPU PR #144).

All dynamics and neighbour foreign-work collection stay in memory; no per-window
`.en` or `.fhe` sidecar files are written. Use `write_summary_tsv()` when a single
summary table on disk is desired.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import warnings

import numpy as np

# Gas constant in kcal / (mol K), matching QGPU's hrex.py.
K_B = 0.0019872041

_WINDOW_NAME = re.compile(r"(\d{4})_(\d{4})")


def swap_energy(work_a_to_b: float, work_b_to_a: float) -> float:
    """Metropolis swap energy difference ΔU_swap = W(A->B; x_A) + W(B->A; x_B).

    Because W(A->B; x_A) = H_B(x_A) - H_A(x_A) and W(B->A; x_B) = H_A(x_B) - H_B(x_B),
    their sum equals [H_B(x_A) + H_A(x_B)] - [H_A(x_A) + H_B(x_B)].
    """
    return float(work_a_to_b) + float(work_b_to_a)


def swap_probability(du: float, beta: float) -> float:
    """Metropolis acceptance probability min(1, exp(-beta * du))."""
    du = float(du)
    if du <= 0.0:
        return 1.0
    return float(np.exp(-float(beta) * du))


def rest_ladder(n: int, rest_min: float) -> list[float]:
    """Symmetric geometric REST2 scale ladder of length `n`.

    Endpoints (k = 0 and k = n - 1) have scale 1.0 (unscaled physical states);
    the middle window(s) reach `rest_min`. Matches QGPU PR #144's `rest_ladder`.
    """
    if not np.isfinite(rest_min) or not (0.0 < float(rest_min) <= 1.0):
        raise ValueError(f"rest_min must be finite and in (0, 1], got {rest_min}")
    if int(n) < 2:
        raise ValueError(f"need at least two windows, got {n}")
    n = int(n)
    rest_min = float(rest_min)
    steps = max((n - 1) // 2, 1)
    return [round(rest_min ** (min(k, n - 1 - k) / steps), 4) for k in range(n)]


def even_windows(n: int) -> list[tuple[float, float]]:
    """`n` evenly spaced two-state windows from (1, 0) to (0, 1)."""
    if int(n) < 2:
        raise ValueError(f"need at least two windows, got {n}")
    n = int(n)
    return [(float(1.0 - x), float(x)) for x in np.linspace(0.0, 1.0, n)]


def window_pairs(paths: Sequence) -> list[tuple[float, float]]:
    """Extract (lambda_1, lambda_2) from Q-named paths like `md_0500_0500.inp`,
    ordered from lambda_2 = 0 to lambda_2 = 1.
    """
    out = []
    for p in paths:
        m = _WINDOW_NAME.search(Path(p).name)
        if not m:
            raise ValueError(f"cannot parse lambda pair from {p}")
        out.append((int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0))
    out.sort(key=lambda pair: pair[1])
    return out


def select_windows(
    pairs: Sequence[tuple[float, float]],
    n: int,
) -> list[tuple[float, float]]:
    """Subsample `n` windows spanning `pairs` (sorted by lambda_2 ascending).

    Picks indices `round(k * (len(pairs) - 1) / (n - 1))` for `k = 0 .. n - 1`,
    preserving non-uniform (e.g. sigmoidal) spacing from an equilibrium campaign.
    """
    n = int(n)
    if n < 2:
        raise ValueError(f"need at least two windows, got {n}")
    ordered = sorted(((float(a), float(b)) for a, b in pairs), key=lambda pair: pair[1])
    if len(ordered) < n:
        raise ValueError(f"cannot pick {n} windows from only {len(ordered)} pairs")
    last = len(ordered) - 1
    return [ordered[round(k * last / (n - 1))] for k in range(n)]


def _logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    if not np.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(a - m))))


def bar(work_fwd, work_rev, beta: float, tol: float = 1e-10, max_iter: int = 200) -> float:
    """Count-corrected Bennett acceptance ratio (BAR) free energy ΔF in kcal/mol.

    `work_fwd`: samples of H_B(x) - H_A(x) drawn from A.
    `work_rev`: samples of H_A(x) - H_B(x) drawn from B.
    `beta`: 1 / (k_B * T) in mol / kcal.
    """
    wf = np.asarray(work_fwd, dtype=np.float64).ravel()
    wr = np.asarray(work_rev, dtype=np.float64).ravel()
    if wf.size == 0 or wr.size == 0:
        raise ValueError("BAR requires non-empty forward and reverse work arrays")
    if not (np.all(np.isfinite(wf)) and np.all(np.isfinite(wr))):
        raise ValueError("BAR work arrays must be finite")
    beta = float(beta)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be positive and finite, got {beta}")

    bwf = beta * wf
    bwr = beta * wr
    log_ratio = float(np.log(wr.size / wf.size))

    # g(c) = log sum 1/(1 + exp(bwf - c)) - log sum 1/(1 + exp(bwr + c))
    # Strictly increasing in c; root c* satisfies beta * dF + log(N_r / N_f) = c*.
    def g(c: float) -> float:
        lhs = _logsumexp(-np.logaddexp(0.0, bwf - c))
        rhs = _logsumexp(-np.logaddexp(0.0, bwr + c))
        return lhs - rhs

    c0 = 0.5 * (float(np.mean(bwf)) - float(np.mean(bwr))) + log_ratio
    span = max(float(np.max(bwf) - np.min(bwf)), float(np.max(bwr) - np.min(bwr)), 1.0)
    lo = min(float(np.min(bwf)), -float(np.max(bwr)), c0) - span - abs(log_ratio) - 2.0
    hi = max(float(np.max(bwf)), -float(np.min(bwr)), c0) + span + abs(log_ratio) + 2.0
    for _ in range(60):
        if g(lo) <= 0.0 and g(hi) >= 0.0:
            break
        width = hi - lo
        if g(lo) > 0.0:
            lo -= width
        if g(hi) < 0.0:
            hi += width
    else:
        raise RuntimeError("BAR failed to bracket root")

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        val = g(mid)
        if abs(val) <= tol or (hi - lo) <= tol * max(1.0, abs(mid)):
            return (mid - log_ratio) / beta
        if val < 0.0:
            lo = mid
        else:
            hi = mid
    return (0.5 * (lo + hi) - log_ratio) / beta


def round_trips(replica: np.ndarray) -> np.ndarray:
    """How often each configuration went from one end window to the other and back.

    Matches QGPU PR #144's `round_trips`: returns a 1D integer array of length
    `n_windows` with `half_crossings // 2` per replica.
    """
    rep = np.asarray(replica)
    if rep.ndim != 2 or rep.shape[1] < 2:
        return np.zeros(0 if rep.ndim != 2 else rep.shape[1], dtype=int)
    n = rep.shape[1]
    last_end = np.full(n, -1, dtype=int)
    half = np.zeros(n, dtype=int)
    for row in rep:
        for end, window in ((0, 0), (1, n - 1)):
            r = int(row[window])
            if last_end[r] not in (-1, end):
                half[r] += 1
            last_end[r] = end
    return half // 2


@dataclass(frozen=True)
class Start:
    """Initial configuration for one HREX window."""

    lambdas: tuple[float, ...]
    state: dict
    scale: float = 1.0


@dataclass(frozen=True)
class HrexResult:
    """Collected HREX observables, neighbour works and replica trajectories."""

    lambdas: list[tuple[float, ...]]
    q_energy: list[np.ndarray]
    replica: np.ndarray          # (cycles + 1, n_windows) int32
    tried: np.ndarray            # (n_windows - 1,) int64
    accepted: np.ndarray         # (n_windows - 1,) int64
    coords: np.ndarray           # (cycles // save_every, n_windows, n_saved, 3) float32
    states: list[dict]
    targets: list[tuple[tuple[float, ...], ...]]
    foreign_work: list[np.ndarray]
    scales: list[float]
    target_scales: list[tuple[float, ...]]
    target_indices: list[tuple[int, ...]]
    frames_per_cycle: int

    @property
    def n_windows(self) -> int:
        return len(self.lambdas)

    @property
    def cycles(self) -> int:
        return int(self.replica.shape[0] - 1)

    @property
    def acceptance(self) -> np.ndarray:
        return np.divide(
            self.accepted,
            self.tried,
            out=np.zeros(len(self.tried), dtype=np.float64),
            where=self.tried > 0,
        )

    def round_trips(self) -> np.ndarray:
        return round_trips(self.replica)


def neighbour_work(result: HrexResult, pair: int, skip: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Forward (pair -> pair+1) and reverse (pair+1 -> pair) work samples after `skip` frames."""
    k = int(pair)
    if not (0 <= k < result.n_windows - 1):
        raise IndexError(f"pair {k} out of range for {result.n_windows} windows")
    col_fwd = result.target_indices[k].index(k + 1)
    col_rev = result.target_indices[k + 1].index(k)
    wf = np.asarray(result.foreign_work[k][skip:, col_fwd], dtype=np.float64)
    wr = np.asarray(result.foreign_work[k + 1][skip:, col_rev], dtype=np.float64)
    return wf, wr


def free_energy(
    result: HrexResult,
    temperature: float,
    skip: int = 0,
) -> tuple[float, np.ndarray]:
    """BAR ΔG from the first to last window, including any endpoint scaling."""
    if result.scales[0] != 1.0 or result.scales[-1] != 1.0:
        warnings.warn(
            "BAR uses scaled endpoints; this is not the physical state-to-state ΔG",
            RuntimeWarning,
            stacklevel=2,
        )
    beta = 1.0 / (K_B * float(temperature))
    pairs = np.array(
        [bar(*neighbour_work(result, k, skip=skip), beta=beta) for k in range(result.n_windows - 1)],
        dtype=np.float64,
    )
    return float(np.sum(pairs)), pairs


def block_free_energy(
    result: HrexResult,
    temperature: float,
    n_blocks: int = 5,
    skip_cycles: int = 0,
) -> tuple[float, float, np.ndarray]:
    """Total ΔG, cycle-blocked standard error (kcal/mol), and per-pair ΔG array."""
    skip_cycles = int(skip_cycles)
    if skip_cycles < 0 or skip_cycles >= result.cycles:
        raise ValueError(f"skip_cycles={skip_cycles} invalid for {result.cycles} cycles")
    fpc = result.frames_per_cycle
    skip_frames = skip_cycles * fpc
    dg, pairs = free_energy(result, temperature, skip=skip_frames)

    rem_cycles = result.cycles - skip_cycles
    nb = min(int(n_blocks), rem_cycles)
    if nb < 2:
        return dg, float("nan"), pairs

    beta = 1.0 / (K_B * float(temperature))
    edges = np.linspace(skip_cycles, result.cycles, nb + 1, dtype=int)
    block_dgs = []
    for b in range(nb):
        lo, hi = int(edges[b]) * fpc, int(edges[b + 1]) * fpc
        if hi <= lo:
            continue
        bdg = 0.0
        for k in range(result.n_windows - 1):
            col_fwd = result.target_indices[k].index(k + 1)
            col_rev = result.target_indices[k + 1].index(k)
            wf = result.foreign_work[k][lo:hi, col_fwd]
            wr = result.foreign_work[k + 1][lo:hi, col_rev]
            bdg += bar(wf, wr, beta=beta)
        block_dgs.append(bdg)
    if len(block_dgs) < 2:
        return dg, float("nan"), pairs
    se = float(np.std(block_dgs, ddof=1) / np.sqrt(len(block_dgs)))
    return dg, se, pairs


def _validate_windows(windows, scales):
    n = len(windows)
    if n < 2:
        raise ValueError("need at least two windows")
    if len(scales) != n or any(not (np.isfinite(s) and 0.0 < s <= 1.0) for s in scales):
        raise ValueError("need one REST2 scale in (0, 1] per window")
    for k, weights in enumerate(windows):
        if (len(weights) != 2
                or not all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in weights)
                or abs(sum(weights) - 1.0) > 1e-12):
            raise ValueError(f"window {k} needs two-state lambda weights in [0, 1] summing to one")
        if any(
            abs(other_w[1] - weights[1]) < 1e-12 and abs(other_s - scales[k]) < 1e-12
            for other_w, other_s in zip(windows[max(0, k - 2):k], scales[max(0, k - 2):k])
        ):
            raise ValueError("neighbour foreign targets require distinct (lambda, rest) pairs")
    if len(set(zip(windows, scales))) != n:
        raise ValueError("replica exchange needs distinct (lambdas, scale) windows")


def prepare(engine, windows, steps: int = 5000, scales=None) -> list[Start]:
    """Equilibrate each window briefly outward from the midpoint window.

    No output files are written. Returns one `Start` per window in the order of `windows`.
    """
    windows = [tuple(float(v) for v in w) for w in windows]
    n = len(windows)
    scales = [1.0] * n if scales is None else [float(s) for s in scales]
    _validate_windows(windows, scales)

    middle = min(range(n), key=lambda k: abs(windows[k][0] - windows[k][1]))
    engine.update_config(
        energy=0,
        energy_file="",
        trajectory_file="",
        final_file="",
        foreign_lambdas=(),
    )
    starts = {}
    for order in (range(middle, n), range(middle - 1, -1, -1)):
        if order and middle in starts:
            engine.set_state(starts[middle].state)
        for k in order:
            engine.update_config(steps=int(steps), lambdas=windows[k], rest_scale=scales[k])
            engine.run()
            starts[k] = Start(windows[k], engine.get_state(), scales[k])
    engine.update_config(rest_scale=1.0)
    return [starts[k] for k in range(n)]


def _engine_temperature(eng) -> float:
    if hasattr(eng, "temperature"):
        return float(eng.temperature)
    if hasattr(eng, "config") and hasattr(eng.config, "temperature"):
        return float(eng.config.temperature)
    raise ValueError("cannot determine temperature from engine; pass temperature=...")


def _block_samples(result, expected_frames: int, n_targets: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract (q_energy, foreign_work) of one block, appending the final frame when
    qdyn sampled steps 1..block-1 inside the loop and step `block` in final_*.
    """
    if result.final_foreign_work is None:
        raise RuntimeError(
            "HREX requires foreign_work / final_foreign_work from the engine; "
            "ensure [foreign_lambdas] is configured on each window"
        )
    fw = result.foreign_work
    ffw = np.asarray(result.final_foreign_work, dtype=np.float64)
    q = result.q_energy
    fq = np.asarray(result.final_q, dtype=np.float64)
    if ffw.shape != (n_targets,) or not np.isfinite(ffw).all():
        raise ValueError("invalid final foreign work for HREX")
    if fw is None or len(fw) == 0:
        fw, q = ffw[None, :], fq[None, :]
    else:
        fw = np.asarray(fw, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        if len(fw) == expected_frames - 1:
            fw = np.vstack([fw, ffw[None, :]])
            q = np.vstack([q, fq[None, :]])
    if fw.shape != (expected_frames, n_targets) or not np.isfinite(fw).all():
        raise ValueError("incomplete or nonfinite HREX foreign work")
    return q, fw


def hrex(
    engine,
    windows,
    cycles: int,
    block: int = 500,
    energy: int = 10,
    exchange: bool = True,
    temperature: float | None = None,
    save_atoms=None,
    seed: int = 0,
    save_every: int = 1,
) -> HrexResult:
    """Run `cycles` HREX cycles over `windows` entirely in memory.

    `engine`: a single `rustfep.Engine` (cloned once per window in memory via `.copy()`
    when available, or reused serially for lightweight mock engines), or a sequence of
    one engine per window.
    `windows`: sequence of objects with `.lambdas`, `.state`, and optional `.scale`
    (such as the output of `prepare()`).
    """
    cycles = int(cycles)
    block = int(block)
    energy = int(energy)
    save_every = int(save_every)
    if cycles < 1 or block < 1:
        raise ValueError("need cycles >= 1 and block >= 1")
    if energy < 1 or block % energy != 0:
        raise ValueError("block must be a positive multiple of energy")
    if save_every < 1:
        raise ValueError("need save_every >= 1")

    windows = list(windows)
    n = len(windows)
    lambdas = [tuple(float(v) for v in w.lambdas) for w in windows]
    scales = [float(getattr(w, "scale", 1.0)) for w in windows]
    _validate_windows(lambdas, scales)

    states = [w.state for w in windows]
    target_indices = [tuple(j for j in (k - 1, k, k + 1) if 0 <= j < n) for k in range(n)]
    targets = [tuple(lambdas[j] for j in idxs) for idxs in target_indices]
    target_scales = [tuple(scales[j] for j in idxs) for idxs in target_indices]

    if isinstance(engine, Sequence):
        if len(engine) != n:
            raise ValueError(f"expected {n} engines, got {len(engine)}")
        engines = list(engine)
        if len({id(e) for e in engines}) != n:
            raise ValueError("each HREX window needs a distinct engine")
        per_window = True
    elif hasattr(engine, "copy"):
        engines = [engine.copy() for _ in range(n)]
        per_window = True
    else:
        engines = [engine]
        per_window = False

    temp = float(temperature) if temperature is not None else _engine_temperature(engines[0])
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {temp}")
    beta = 1.0 / (K_B * temp)
    rng = np.random.default_rng(seed)

    if per_window:
        for k, eng in enumerate(engines):
            eng.update_config(
                steps=block,
                energy=energy,
                energy_file="",
                trajectory_file="",
                final_file="",
                lambdas=lambdas[k],
                rest_scale=scales[k],
                foreign_lambdas=[t[1] for t in targets[k]],
                foreign_rest=list(target_scales[k]),
            )

    expected_frames = block // energy
    holder = np.arange(n, dtype=np.int32)
    replica = np.empty((cycles + 1, n), dtype=np.int32)
    replica[0] = holder
    tried = np.zeros(n - 1, dtype=np.int64)
    accepted = np.zeros(n - 1, dtype=np.int64)
    parts = [[] for _ in range(n)]
    works = [[] for _ in range(n)]
    save_atoms_arr = None if save_atoms is None else np.asarray(save_atoms, dtype=int)
    n_saved = 0 if save_atoms_arr is None else len(save_atoms_arr)
    coords = np.empty((cycles // save_every, n, n_saved, 3), dtype=np.float32)

    for cycle in range(cycles):
        final_works = [None] * n
        for k in range(n):
            eng = engines[k] if per_window else engines[0]
            eng.set_state(states[k])
            if not per_window:
                eng.update_config(
                    steps=block,
                    energy=energy,
                    energy_file="",
                    trajectory_file="",
                    final_file="",
                    lambdas=lambdas[k],
                    rest_scale=scales[k],
                    foreign_lambdas=[t[1] for t in targets[k]],
                    foreign_rest=list(target_scales[k]),
                )
            res = eng.run()
            states[k] = eng.get_state()
            q_blk, fw_blk = _block_samples(res, expected_frames, len(target_indices[k]))
            parts[k].append(q_blk)
            works[k].append(fw_blk)
            final_works[k] = np.asarray(res.final_foreign_work, dtype=np.float64)
            if save_atoms_arr is not None and (cycle + 1) % save_every == 0:
                coords[cycle // save_every, k] = (
                    np.asarray(states[k]["coords"]).reshape(-1, 3)[save_atoms_arr]
                )

        if exchange:
            for k in range(cycle % 2, n - 1, 2):
                col_fwd = target_indices[k].index(k + 1)
                col_rev = target_indices[k + 1].index(k)
                du = swap_energy(final_works[k][col_fwd], final_works[k + 1][col_rev])
                if not np.isfinite(du):
                    raise RuntimeError(
                        f"non-finite HREX swap energy between windows {k} and {k + 1}: {du}"
                    )
                tried[k] += 1
                if du <= 0.0 or rng.random() < swap_probability(du, beta):
                    accepted[k] += 1
                    states[k], states[k + 1] = states[k + 1], states[k]
                    holder[[k, k + 1]] = holder[[k + 1, k]]
        replica[cycle + 1] = holder

    if not per_window:
        engines[0].update_config(
            energy=0,
            energy_file="",
            trajectory_file="",
            final_file="",
            foreign_lambdas=(),
            rest_scale=1.0,
        )

    fpc = len(works[0][0]) if works[0] else expected_frames
    return HrexResult(
        lambdas=lambdas,
        q_energy=[np.concatenate(p, axis=0) for p in parts],
        replica=replica,
        tried=tried,
        accepted=accepted,
        coords=coords,
        states=states,
        targets=targets,
        foreign_work=[np.concatenate(w, axis=0) for w in works],
        scales=scales,
        target_scales=target_scales,
        target_indices=target_indices,
        frames_per_cycle=fpc,
    )


def write_summary_tsv(
    path,
    result: HrexResult,
    temperature: float,
    skip_cycles: int = 0,
    n_blocks: int = 5,
) -> tuple[float, float, np.ndarray]:
    """Write a single summary TSV with per-pair acceptance and BAR ΔG, plus totals."""
    dg, se, pair_dg = block_free_energy(
        result, temperature=temperature, n_blocks=n_blocks, skip_cycles=skip_cycles
    )
    acc = result.acceptance
    trips = int(result.round_trips().sum())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# temperature_K={float(temperature):.4f}\tcycles={result.cycles}\t"
        f"frames_per_cycle={result.frames_per_cycle}\tskip_cycles={int(skip_cycles)}\t"
        f"round_trips={trips}\tdg_kcal={dg:.6f}\tse_kcal={se:.6f}",
        "pair\tlambda2_a\tlambda2_b\trest_a\trest_b\ttried\taccepted\tacceptance\tdg_kcal",
    ]
    for k in range(result.n_windows - 1):
        lines.append(
            f"{k}\t{result.lambdas[k][1]:.6f}\t{result.lambdas[k + 1][1]:.6f}\t"
            f"{result.scales[k]:.4f}\t{result.scales[k + 1]:.4f}\t"
            f"{int(result.tried[k])}\t{int(result.accepted[k])}\t"
            f"{acc[k]:.6f}\t{pair_dg[k]:.6f}"
        )
    path.write_text("\n".join(lines) + "\n")
    return dg, se, pair_dg
