"""Unit tests for 14_RR_Opt (R3 Inflation-Gated MAD + Optimization3 Hybrid)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

CORE_PATH = Path(__file__).resolve().with_name("wncrod_rr_opt.py")
CORE_SPEC = importlib.util.spec_from_file_location("wncrod_rr_opt", CORE_PATH)
assert CORE_SPEC is not None and CORE_SPEC.loader is not None
CORE_MOD = importlib.util.module_from_spec(CORE_SPEC)
sys.modules[CORE_SPEC.name] = CORE_MOD
CORE_SPEC.loader.exec_module(CORE_MOD)

RUNNER_PATH = Path(__file__).resolve().with_name("Run_rr_opt.py")
RUNNER_SPEC = importlib.util.spec_from_file_location("Run_rr_opt", RUNNER_PATH)
assert RUNNER_SPEC is not None and RUNNER_SPEC.loader is not None
RUNNER_MOD = importlib.util.module_from_spec(RUNNER_SPEC)
sys.modules[RUNNER_SPEC.name] = RUNNER_MOD
RUNNER_SPEC.loader.exec_module(RUNNER_MOD)


class TestRROpt(unittest.TestCase):
    def test_featurewise_sorted_and_dense_match(self) -> None:
        rng = np.random.default_rng(12)
        data = rng.uniform(0.0, 1.0, size=(32, 5))
        X_tem = np.arange(0, 26)
        lam = np.array([0.5, 1.0, 1.5, 2.0, 0.8])
        s_sorted = CORE_MOD.WNCROD_rr_opt(data, X_tem, lam, sorted_kernel=True)
        s_dense = CORE_MOD.WNCROD_rr_opt(data, X_tem, lam, sorted_kernel=False)
        np.testing.assert_allclose(s_sorted, s_dense, rtol=1e-12, atol=1e-12)

    def test_early_stop_on_baseline_one(self) -> None:
        # Construct linearly separable synthetic outlier so baseline all-1s hits AP=1.0
        rng = np.random.default_rng(0)
        normal = rng.uniform(0.0, 0.1, size=(25, 3))
        outlier = np.array([[0.95, 0.95, 0.95]])
        data = np.vstack([normal, outlier])
        y = np.zeros(26, dtype=int)
        y[-1] = 1
        X_tem = np.arange(26)

        scales = CORE_MOD.compute_adaptive_scales(data).scales
        active = RUNNER_MOD.active_attributes_from_scales(
            np.all(data <= 1, axis=0), scales
        )
        vec, score, evals, stopped = RUNNER_MOD.hybrid_lambda_search(
            data, X_tem, y, scales, "ap", active, "SYN", "AP",
            global_evals=20, polish_passes=1, seed=42,
        )
        self.assertEqual(score, 1.0)
        self.assertTrue(stopped)
        self.assertEqual(evals, 1)
        np.testing.assert_allclose(vec, np.ones(3))


if __name__ == "__main__":
    unittest.main()
