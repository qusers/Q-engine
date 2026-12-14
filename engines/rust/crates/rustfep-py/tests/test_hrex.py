"""R3 of docs/qgpu-features.md: pure-Python unit tests for rustfep.hrex.

Runs with no compiled engine and no fixtures:
    pytest --noconftest -v crates/rustfep-py/tests/test_hrex.py
    python -B crates/rustfep-py/tests/test_hrex.py
"""

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import tempfile

import numpy as np


def _load_hrex():
    try:
        from rustfep import hrex as mod
        return mod
    except ImportError:
        path = Path(__file__).resolve().parents[1] / "python" / "rustfep" / "hrex.py"
        spec = importlib.util.spec_from_file_location("rustfep_hrex_standalone", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod


hrex = _load_hrex()


# ---------------------------------------------------------------------------
# Swap acceptance (QGPU PR #144 formula)


def test_swap_energy_and_probability():
    # W(A->B; x_A) = H_B(x_A) - H_A(x_A), W(B->A; x_B) = H_A(x_B) - H_B(x_B).
    h_a_xa, h_b_xa = -12.5, -10.0
    h_a_xb, h_b_xb = -9.2, -11.4
    w_ab = h_b_xa - h_a_xa
    w_ba = h_a_xb - h_b_xb
    du = hrex.swap_energy(w_ab, w_ba)
    expected_du = (h_b_xa + h_a_xb) - (h_a_xa + h_b_xb)
    assert np.isclose(du, expected_du, rtol=0, atol=1e-14)

    beta = 1.0 / (hrex.K_B * 300.0)
    assert hrex.swap_probability(0.0, beta) == 1.0
    assert hrex.swap_probability(-2.5, beta) == 1.0
    assert np.isclose(hrex.swap_probability(du, beta), np.exp(-beta * du), rtol=1e-14)


# ---------------------------------------------------------------------------
# REST2 ladder & window helpers


def test_rest_ladder_symmetry_and_values():
    # Endpoints are always 1.0, midpoint hits rest_min, geometric spacing per step.
    lad = hrex.rest_ladder(11, 0.5)
    assert len(lad) == 11
    assert lad[0] == 1.0 and lad[-1] == 1.0
    assert lad[5] == 0.5
    assert lad == list(reversed(lad))
    # Even window count: two middle windows both hit rest_min.
    lad12 = hrex.rest_ladder(12, 0.5)
    assert len(lad12) == 12
    assert lad12[0] == 1.0 and lad12[-1] == 1.0
    assert lad12[5] == 0.5 and lad12[6] == 0.5
    assert lad12 == list(reversed(lad12))
    # rest_min = 1 switches REST off.
    assert hrex.rest_ladder(6, 1.0) == [1.0] * 6
    # Invalid inputs raise ValueError.
    for bad_n, bad_s in ((1, 0.5), (4, 0.0), (4, -0.2), (4, 1.5), (4, float("nan"))):
        try:
            hrex.rest_ladder(bad_n, bad_s)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for ({bad_n}, {bad_s})")


def test_even_windows_and_window_pairs():
    wins = hrex.even_windows(5)
    assert len(wins) == 5
    assert wins[0] == (1.0, 0.0) and wins[-1] == (0.0, 1.0)
    for l1, l2 in wins:
        assert np.isclose(l1 + l2, 1.0, atol=1e-14)
    parsed = hrex.window_pairs(["md_0000_1000.inp", "md_1000_0000.inp", "md_0500_0500.inp"])
    assert parsed == [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]


def test_select_windows_campaign_sigmoidal_and_errors():
    # Synthetic 101-window sigmoidal campaign in execution order (midpoint outward),
    # mimicking QligFEP's manifest.json `order` (names without .inp).
    t = np.linspace(-1.0, 1.0, 101)
    lam2_sorted = 0.5 * (1.0 + np.tanh(2.5 * t) / np.tanh(2.5))
    lam2_sorted[0], lam2_sorted[-1] = 0.0, 1.0
    names_sorted = [
        f"md_{round((1.0 - x) * 1000):04d}_{round(x * 1000):04d}"
        for x in lam2_sorted
    ]
    order = [names_sorted[50]] + names_sorted[49::-1] + names_sorted[51:]
    assert len(order) == 101

    pairs = hrex.window_pairs(order)
    assert len(pairs) == 101
    assert pairs[0] == (1.0, 0.0) and pairs[-1] == (0.0, 1.0)

    wins = hrex.select_windows(pairs, 12)
    expected_idx = [round(k * 100 / 11) for k in range(12)]
    assert expected_idx == [0, 9, 18, 27, 36, 45, 55, 64, 73, 82, 91, 100]
    assert wins == [pairs[i] for i in expected_idx]
    assert wins[0] == (1.0, 0.0) and wins[-1] == (0.0, 1.0)
    # Sigmoidal campaign subsampling is denser at the ends than at the midpoint.
    gaps = [wins[k + 1][1] - wins[k][1] for k in range(11)]
    assert gaps[0] < gaps[5] and gaps[-1] < gaps[5]

    # Unsorted pair list gives the exact same result.
    assert hrex.select_windows(list(reversed(pairs)), 12) == wins

    # Invalid arguments raise ValueError.
    for bad_pairs, bad_n in ((pairs, 1), (pairs[:5], 6), ([], 2)):
        try:
            hrex.select_windows(bad_pairs, bad_n)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for ({len(bad_pairs)} pairs, n={bad_n})")


# ---------------------------------------------------------------------------
# BAR on analytic work distributions


def test_bar_analytic_constant_and_gaussian_and_unequal_counts():
    beta = 1.0 / (hrex.K_B * 300.0)
    # Constant works: W_f = a, W_r = -a -> exact dF = a even for unequal N_f != N_r.
    wf = np.full(40, 2.35)
    wr = np.full(15, -2.35)
    assert np.isclose(hrex.bar(wf, wr, beta), 2.35, atol=1e-10)

    # Shifted 1D harmonic oscillators:
    # U_A(x) = 0.5 * k_a * x^2, U_B(x) = 0.5 * k_b * (x - x0)^2 + dE0
    # Exact free energy: dF = dE0 - (1 / beta) * 0.5 * ln(k_a / k_b)
    rng = np.random.default_rng(7)
    k_a, k_b, x0, de0 = 2.0, 4.5, 0.6, 1.75
    xa = rng.normal(0.0, 1.0 / np.sqrt(beta * k_a), size=40000)
    xb = rng.normal(x0, 1.0 / np.sqrt(beta * k_b), size=25000)
    wf = (0.5 * k_b * (xa - x0) ** 2 + de0) - 0.5 * k_a * xa ** 2
    wr = 0.5 * k_a * xb ** 2 - (0.5 * k_b * (xb - x0) ** 2 + de0)
    exact_df = de0 - (0.5 / beta) * np.log(k_a / k_b)
    est = hrex.bar(wf, wr, beta)
    assert abs(est - exact_df) < 0.015, f"BAR {est} vs exact {exact_df}"


# ---------------------------------------------------------------------------
# Detailed balance & BAR on a two-window toy run through hrex.hrex()


@dataclass
class _ToyResult:
    q_energy: np.ndarray
    final_q: np.ndarray
    foreign_work: np.ndarray
    final_foreign_work: np.ndarray


class _HarmonicToyEngine:
    """Two-window 1D harmonic oscillator with Metropolis MC sampling and REST2 scaling.

    U(x; lam, s) = s * [lam_1 * U_1(x) + lam_2 * U_2(x)]
    where U_1(x) = 0.5 * k1 * x^2, U_2(x) = 0.5 * k2 * (x - x0)^2 + dE0.
    """

    def __init__(self, temperature=300.0, k1=1.8, k2=3.6, x0=0.7, de0=1.2, seed=42):
        self.temperature = float(temperature)
        self._beta = 1.0 / (hrex.K_B * self.temperature)
        self._k1, self._k2, self._x0, self._de0 = k1, k2, x0, de0
        self._rng = np.random.default_rng(seed)
        self._x = 0.0
        self._lambdas = (1.0, 0.0)
        self._rest = 1.0
        self._foreign_lambdas = ()
        self._foreign_rest = ()
        self._steps = 1
        self._energy = 1

    def _u_states(self, x):
        return 0.5 * self._k1 * x * x, 0.5 * self._k2 * (x - self._x0) ** 2 + self._de0

    def _energy_at(self, x, lam2, rest):
        u1, u2 = self._u_states(x)
        return rest * ((1.0 - lam2) * u1 + lam2 * u2)

    def get_state(self):
        return {"coords": np.array([[self._x, 0.0, 0.0]], dtype=np.float64)}

    def set_state(self, state):
        self._x = float(np.asarray(state["coords"]).reshape(-1)[0])

    def update_config(
        self,
        *,
        steps=None,
        energy=None,
        lambdas=None,
        rest_scale=None,
        foreign_lambdas=None,
        foreign_rest=None,
        **_ignored,
    ):
        if steps is not None:
            self._steps = int(steps)
        if energy is not None:
            self._energy = int(energy)
        if lambdas is not None:
            self._lambdas = tuple(float(v) for v in lambdas)
        if rest_scale is not None:
            self._rest = float(rest_scale)
        if foreign_lambdas is not None:
            self._foreign_lambdas = tuple(float(v) for v in foreign_lambdas)
            if foreign_rest is None:
                self._foreign_rest = (1.0,) * len(self._foreign_lambdas)
        if foreign_rest is not None:
            self._foreign_rest = tuple(float(v) for v in foreign_rest)

    def run(self):
        lam2 = self._lambdas[1]
        u = self._energy_at(self._x, lam2, self._rest)
        q_frames, fw_frames = [], []
        for step in range(1, self._steps + 1):
            prop = self._x + self._rng.normal(0.0, 0.65)
            u_prop = self._energy_at(prop, lam2, self._rest)
            du = u_prop - u
            if du <= 0.0 or self._rng.random() < np.exp(-self._beta * du):
                self._x, u = prop, u_prop
            if self._energy > 0 and step % self._energy == 0:
                q_frames.append(self._u_states(self._x))
                fw_frames.append([
                    self._energy_at(self._x, fl, fr) - u
                    for fl, fr in zip(self._foreign_lambdas, self._foreign_rest)
                ])
        final_q = np.array(self._u_states(self._x), dtype=np.float64)
        final_fw = np.array([
            self._energy_at(self._x, fl, fr) - u
            for fl, fr in zip(self._foreign_lambdas, self._foreign_rest)
        ], dtype=np.float64)
        return _ToyResult(
            q_energy=np.array(q_frames, dtype=np.float64) if q_frames else np.empty((0, 2)),
            final_q=final_q,
            foreign_work=np.array(fw_frames, dtype=np.float64) if fw_frames else None,
            final_foreign_work=final_fw,
        )


def test_detailed_balance_and_bar_two_window_toy():
    temp = 300.0
    beta = 1.0 / (hrex.K_B * temp)
    k1, k2, x0, de0 = 1.8, 3.6, 0.7, 1.2
    # Exact stationary mean & variance in each window (A: s=1, lam2=0; B: s=0.75, lam2=1).
    s_a, s_b = 1.0, 0.75
    k_eff_a, k_eff_b = s_a * k1, s_b * k2
    exact_var_a = 1.0 / (beta * k_eff_a)
    exact_var_b = 1.0 / (beta * k_eff_b)
    exact_df = s_b * de0 - (0.5 / beta) * np.log(k_eff_a / k_eff_b)

    eng = _HarmonicToyEngine(temperature=temp, k1=k1, k2=k2, x0=x0, de0=de0, seed=11)
    starts = [
        hrex.Start((1.0, 0.0), {"coords": np.zeros((1, 3))}, scale=s_a),
        hrex.Start((0.0, 1.0), {"coords": np.array([[x0, 0.0, 0.0]])}, scale=s_b),
    ]
    res = hrex.hrex(
        eng,
        starts,
        cycles=3500,
        block=8,
        energy=4,
        exchange=True,
        save_atoms=[0],
        seed=23,
    )
    # Detailed balance check: swaps occur frequently and leave BOTH window
    # marginals at their exact Boltzmann distributions.
    assert 0.35 < res.acceptance[0] < 0.90, f"unexpected acceptance {res.acceptance[0]}"
    trips = res.round_trips()
    assert trips.shape == (2,) and int(trips.sum()) > 100 and np.all(trips > 40)
    skip_c = 300
    xa = res.coords[skip_c:, 0, 0, 0].astype(np.float64)
    xb = res.coords[skip_c:, 1, 0, 0].astype(np.float64)
    assert abs(xa.mean() - 0.0) < 0.05, f"window A mean {xa.mean()} != 0"
    assert abs(xb.mean() - x0) < 0.05, f"window B mean {xb.mean()} != {x0}"
    assert abs(xa.var() - exact_var_a) / exact_var_a < 0.08, f"var A {xa.var()} vs {exact_var_a}"
    assert abs(xb.var() - exact_var_b) / exact_var_b < 0.08, f"var B {xb.var()} vs {exact_var_b}"

    # BAR on neighbour work recovers the exact free energy difference.
    dg, se, pair_dg = hrex.block_free_energy(res, temperature=temp, n_blocks=5, skip_cycles=skip_c)
    assert len(pair_dg) == 1 and np.isclose(dg, pair_dg[0])
    assert abs(dg - exact_df) < 0.03, f"BAR dG {dg} vs exact {exact_df} (se={se})"
    assert np.isfinite(se) and se > 0.0

    # Summary TSV writes cleanly and parses back.
    with tempfile.TemporaryDirectory() as td:
        tsv = Path(td) / "summary.tsv"
        dg2, se2, _ = hrex.write_summary_tsv(tsv, res, temperature=temp, skip_cycles=skip_c)
        assert np.isclose(dg2, dg) and np.isclose(se2, se)
        lines = tsv.read_text().splitlines()
        assert lines[0].startswith("# temperature_K=")
        assert lines[1].startswith("pair\tlambda2_a\t")
        assert len(lines) == 3


def test_nonlinear_foreign_work_and_neighbour_targets():
    """Swaps and BAR use foreign_work / final_foreign_work, never linear q_energy,
    and every window receives self + neighbour [foreign_lambdas] / [foreign_rest].
    """

    class _NonlinearToyEngine:
        def __init__(self, temperature=300.0, seed=31):
            self.temperature = float(temperature)
            self._beta = 1.0 / (hrex.K_B * self.temperature)
            self._rng = np.random.default_rng(seed)
            self._x = 0.0
            self._lambdas = (1.0, 0.0)
            self._rest = 1.0
            self._foreign_lambdas = ()
            self._foreign_rest = ()
            self._steps = 1
            self._energy = 1
            self.configured = []

        @staticmethod
        def _u(x, lam2, rest):
            # Explicitly nonlinear in lam2 (middle window is softer by 2*lam2*(1-lam2)).
            k = 2.0 + 2.0 * lam2 - 1.6 * lam2 * (1.0 - lam2)
            x0 = 0.5 * lam2
            de0 = 1.4 * lam2 + 0.6 * lam2 * (1.0 - lam2)
            return rest * (0.5 * k * (x - x0) ** 2 + de0)

        def get_state(self):
            return {"coords": np.array([[self._x, 0.0, 0.0]], dtype=np.float64)}

        def set_state(self, state):
            self._x = float(np.asarray(state["coords"]).reshape(-1)[0])

        def update_config(
            self,
            *,
            steps=None,
            energy=None,
            lambdas=None,
            rest_scale=None,
            foreign_lambdas=None,
            foreign_rest=None,
            **_ignored,
        ):
            if steps is not None:
                self._steps = int(steps)
            if energy is not None:
                self._energy = int(energy)
            if lambdas is not None:
                self._lambdas = tuple(float(v) for v in lambdas)
            if rest_scale is not None:
                self._rest = float(rest_scale)
            if foreign_lambdas is not None:
                self._foreign_lambdas = tuple(float(v) for v in foreign_lambdas)
            if foreign_rest is not None:
                self._foreign_rest = tuple(float(v) for v in foreign_rest)
            if foreign_lambdas is not None and len(self._foreign_lambdas) > 0:
                self.configured.append(
                    (self._lambdas, self._rest, self._foreign_lambdas, self._foreign_rest)
                )

        def run(self):
            lam2 = self._lambdas[1]
            u = self._u(self._x, lam2, self._rest)
            fw_frames = []
            for step in range(1, self._steps + 1):
                prop = self._x + self._rng.normal(0.0, 0.7)
                u_prop = self._u(prop, lam2, self._rest)
                du = u_prop - u
                if du <= 0.0 or self._rng.random() < np.exp(-self._beta * du):
                    self._x, u = prop, u_prop
                if self._energy > 0 and step % self._energy == 0:
                    fw_frames.append([
                        self._u(self._x, fl, fr) - u
                        for fl, fr in zip(self._foreign_lambdas, self._foreign_rest)
                    ])
            final_fw = np.array([
                self._u(self._x, fl, fr) - u
                for fl, fr in zip(self._foreign_lambdas, self._foreign_rest)
            ], dtype=np.float64)
            # Poison linear q_energy / final_q with NaNs to prove swaps and BAR ignore them.
            return _ToyResult(
                q_energy=np.full((len(fw_frames), 2), np.nan, dtype=np.float64),
                final_q=np.full(2, np.nan, dtype=np.float64),
                foreign_work=np.array(fw_frames, dtype=np.float64),
                final_foreign_work=final_fw,
            )

    temp = 300.0
    beta = 1.0 / (hrex.K_B * temp)
    wins = hrex.even_windows(3)  # (1,0), (0.5,0.5), (0,1)
    scales = hrex.rest_ladder(3, 0.6)  # [1.0, 0.6, 1.0]
    eng = _NonlinearToyEngine(temperature=temp, seed=31)
    starts = [
        hrex.Start(w, {"coords": np.zeros((1, 3))}, scale=s)
        for w, s in zip(wins, scales)
    ]
    res = hrex.hrex(
        eng,
        starts,
        cycles=1500,
        block=8,
        energy=4,
        exchange=True,
        seed=41,
    )
    # Check each window's configured [foreign_lambdas] / [foreign_rest] include self + neighbours.
    first_cycle = eng.configured[:3]
    assert first_cycle[0] == ((1.0, 0.0), 1.0, (0.0, 0.5), (1.0, 0.6))
    assert first_cycle[1] == ((0.5, 0.5), 0.6, (0.0, 0.5, 1.0), (1.0, 0.6, 1.0))
    assert first_cycle[2] == ((0.0, 1.0), 1.0, (0.5, 1.0), (0.6, 1.0))

    # Endpoint free energy difference (both endpoints have rest=1.0, k(0)=2.0, k(1)=4.0, de0(1)=1.4).
    exact_df = 1.4 - (0.5 / beta) * np.log(2.0 / 4.0)
    dg, se, _ = hrex.block_free_energy(res, temperature=temp, n_blocks=5, skip_cycles=150)
    assert np.all(res.acceptance > 0.3), f"low acceptance: {res.acceptance}"
    assert abs(dg - exact_df) < 0.05, f"nonlinear BAR dG {dg} vs exact {exact_df} (se={se})"


def test_round_trips_counting():
    # 3 windows, per-replica end-to-end crossings (QGPU `half // 2` semantics):
    # - replica 0: end 0 (row 0) -> end 2 (row 2) -> end 0 (row 5) -> end 2 (row 7) -> end 0 (row 8): 4 half-trips -> 2
    # - replica 1: end 0 (row 1) -> end 2 (row 4) -> end 0 (row 6) -> end 2 (row 8): 3 half-trips -> 1
    # - replica 2: end 2 (row 0) -> end 0 (row 3) -> end 2 (row 6): 2 half-trips -> 1
    traj = np.array([
        [0, 1, 2],
        [1, 0, 2],
        [1, 2, 0],
        [2, 1, 0],
        [2, 0, 1],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [0, 2, 1],
    ], dtype=np.int32)
    trips = hrex.round_trips(traj)
    assert trips.tolist() == [2, 1, 1]
    assert int(trips.sum()) == 4


def test_nonfinite_swap_energy_raises():
    class _NanEngine(_HarmonicToyEngine):
        def run(self):
            res = super().run()
            res.final_foreign_work = np.full_like(res.final_foreign_work, np.nan)
            return res

    eng = _NanEngine()
    starts = [
        hrex.Start((1.0, 0.0), eng.get_state(), 1.0),
        hrex.Start((0.0, 1.0), eng.get_state(), 1.0),
    ]
    try:
        hrex.hrex(eng, starts, cycles=1, block=1, energy=1, seed=0)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("expected error on non-finite foreign work")


def main():
    try:
        import pytest
        raise SystemExit(pytest.main(["--noconftest", "-v", __file__]))
    except ImportError:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print(f"PASS {name}")


if __name__ == "__main__":
    main()
