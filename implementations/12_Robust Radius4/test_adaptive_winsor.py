"""Unit tests for 12_Robust Radius4 (gated Winsorized & shrinkage radii)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

CORE_PATH = Path(__file__).resolve().with_name("wncrod_adaptive_winsor.py")
CORE_SPEC = importlib.util.spec_from_file_location("wncrod_adaptive_winsor", CORE_PATH)
assert CORE_SPEC is not None and CORE_SPEC.loader is not None
CORE_MOD = importlib.util.module_from_spec(CORE_SPEC)
sys.modules[CORE_SPEC.name] = CORE_MOD
CORE_SPEC.loader.exec_module(CORE_MOD)

RUNNER_PATH = Path(__file__).resolve().with_name("Run_adaptive_winsor.py")
RUNNER_SPEC = importlib.util.spec_from_file_location("Run_adaptive_winsor", RUNNER_PATH)
assert RUNNER_SPEC is not None and RUNNER_SPEC.loader is not None
RUNNER_MOD = importlib.util.module_from_spec(RUNNER_SPEC)
sys.modules[RUNNER_SPEC.name] = RUNNER_MOD
RUNNER_SPEC.loader.exec_module(RUNNER_MOD)


class TestAdaptiveWinsorRadius(unittest.TestCase):
    def test_gated_winsor_switches_only_inflated_columns(self) -> None:
        rng = np.random.default_rng(42)
        col_normal = rng.uniform(0.2, 0.8, size=100)
        col_inflated = np.concatenate([np.linspace(0.01, 0.03, 95), np.full(5, 0.99)])
        col_const = np.full(100, 0.4)
        col_nominal = np.array([1, 2, 3] * 33 + [1], dtype=float)
        data = np.column_stack([col_normal, col_inflated, col_const, col_nominal])

        res = CORE_MOD.compute_adaptive_winsor_scales(
            data, tau=3.0, alpha=0.05, gate_mode="gated_winsor"
        )
        self.assertEqual(res.sources[0], "std")
        self.assertAlmostEqual(res.scales[0], float(np.std(col_normal, ddof=0)), places=12)
        self.assertEqual(res.sources[1], "gated_winsor")
        self.assertLess(res.scales[1], float(np.std(col_inflated, ddof=0)))
        self.assertEqual(res.sources[2], "zero")
        self.assertEqual(res.scales[2], 0.0)
        self.assertFalse(bool(res.numeric_mask[3]))

    def test_shrinkage_modes_interpolate_between_std_and_target(self) -> None:
        col = np.concatenate([np.linspace(0.01, 0.03, 95), np.full(5, 0.99)])
        data = col[:, None]
        for mode in ("winsor_shrinkage", "mad_shrinkage"):
            res = CORE_MOD.compute_adaptive_winsor_scales(
                data, tau=100.0, alpha=0.05, gate_mode=mode
            )
            self.assertEqual(res.sources[0], mode)
            self.assertGreater(res.blend_weights[0], 0.0)
            self.assertLess(res.blend_weights[0], 1.0)

    def test_sorted_and_dense_kernels_match(self) -> None:
        rng = np.random.default_rng(7)
        data = rng.uniform(0.0, 1.0, size=(30, 5))
        X_tem = np.arange(0, 25)
        s_sorted = CORE_MOD.WNCROD_adaptive_winsor(data, X_tem, 1.0, sorted_kernel=True)
        s_dense = CORE_MOD.WNCROD_adaptive_winsor(data, X_tem, 1.0, sorted_kernel=False)
        np.testing.assert_allclose(s_sorted, s_dense, rtol=1e-12, atol=1e-12)

    def test_sweep_early_stop_when_both_reach_one(self) -> None:
        lambdas = [0.1, 0.2, 0.3, 0.4]
        calls: list[float] = []

        def score_fn(lam: float) -> np.ndarray:
            calls.append(lam)
            return np.array([lam])

        def metric_fn(scores: np.ndarray, elapsed: float) -> dict[str, float]:
            lam = float(scores[0])
            return {
                "ap": 1.0 if lam >= 0.2 else 0.5,
                "auroc": 1.0 if lam >= 0.2 else 0.6,
            }

        res = RUNNER_MOD.sweep_lambdas(lambdas, score_fn, metric_fn)
        self.assertEqual(calls, [0.1, 0.2])
        self.assertTrue(res["complete"]["ap"])
        self.assertTrue(res["complete"]["auroc"])
        self.assertEqual(res["evaluated_lambdas"], 2)


if __name__ == "__main__":
    unittest.main()
