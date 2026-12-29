"""Unit tests for 14_Robust Radius6 (ratio-capped inflation-gated MAD)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

CORE_PATH = Path(__file__).resolve().with_name("wncrod_capped_mad.py")
CORE_SPEC = importlib.util.spec_from_file_location("wncrod_capped_mad", CORE_PATH)
assert CORE_SPEC is not None and CORE_SPEC.loader is not None
CORE_MOD = importlib.util.module_from_spec(CORE_SPEC)
sys.modules[CORE_SPEC.name] = CORE_MOD
CORE_SPEC.loader.exec_module(CORE_MOD)

RUNNER_PATH = Path(__file__).resolve().with_name("Run_capped_mad.py")
RUNNER_SPEC = importlib.util.spec_from_file_location("Run_capped_mad", RUNNER_PATH)
assert RUNNER_SPEC is not None and RUNNER_SPEC.loader is not None
RUNNER_MOD = importlib.util.module_from_spec(RUNNER_SPEC)
sys.modules[RUNNER_SPEC.name] = RUNNER_MOD
RUNNER_SPEC.loader.exec_module(RUNNER_MOD)


class TestCappedMadRadius(unittest.TestCase):
    def test_c_max_caps_extreme_inflation_and_preserves_moderate_inflation(self) -> None:
        rng = np.random.default_rng(42)
        col_normal = rng.uniform(0.2, 0.8, size=100)
        # Moderate inflation (~7x: > tau=3 and < c_max=20)
        col_mod = np.concatenate([np.linspace(0.01, 0.03, 95), np.full(5, 0.25)])
        # Extreme inflation (>> c_max=20)
        col_ext = np.concatenate([np.full(90, 0.0001), np.linspace(0.0002, 0.0003, 5), np.full(5, 1.0)])
        col_const = np.full(100, 0.4)
        data = np.column_stack([col_normal, col_mod, col_ext, col_const])

        res = CORE_MOD.compute_capped_adaptive_scales(data, tau=3.0, c_max=20.0, alpha=0.05)
        self.assertEqual(res.sources[0], "std")
        self.assertEqual(res.sources[1], "gated_mad")
        self.assertFalse(bool(res.capped_mask[1]))
        self.assertEqual(res.sources[2], "capped_std_floor")
        self.assertTrue(bool(res.capped_mask[2]))
        self.assertAlmostEqual(
            res.scales[2],
            float(np.std(col_ext, ddof=0)) / 20.0,
            places=12,
        )
        self.assertEqual(res.sources[3], "zero")
        self.assertEqual(res.scales[3], 0.0)

    def test_sorted_and_dense_kernels_match(self) -> None:
        rng = np.random.default_rng(7)
        data = rng.uniform(0.0, 1.0, size=(30, 5))
        X_tem = np.arange(0, 25)
        s_sorted = CORE_MOD.WNCROD_capped_mad(data, X_tem, 1.0, sorted_kernel=True)
        s_dense = CORE_MOD.WNCROD_capped_mad(data, X_tem, 1.0, sorted_kernel=False)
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
