"""Focused unit tests for the Winsorized-radius implementation.

These tests use synthetic arrays only.  They do not load or execute any
benchmark subset.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load_module(module_name: str, filename: str):
    path = HERE / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CORE = _load_module("wncrod_optimized_test", "wncrod_optimized.py")
RUNNER = _load_module("run_winsorized_test", "Run_winsorized.py")


class WinsorizedScaleTests(unittest.TestCase):
    def test_winsorized_scale_matches_explicit_formula(self):
        values = np.array([[0.10], [0.11], [0.12], [0.13], [0.99]])
        data = values.copy()
        ID = np.array([True])

        lower, upper = np.quantile(
            values[:, 0],
            [0.05, 0.95],
            method="linear",
        )
        expected = np.std(
            np.clip(values[:, 0], lower, upper),
            ddof=0,
        )

        actual = CORE._compute_attribute_scales(
            data,
            ID,
            scale_mode="winsorized_std",
            winsor_alpha=0.05,
        )

        self.assertAlmostEqual(float(actual[0]), float(expected), places=12)

    def test_zero_winsorized_scale_falls_back_to_ordinary_std(self):
        # With 20 zeros and one one, the 95th percentile is still zero.
        # Winsorization therefore collapses the column to zero, while the
        # ordinary standard deviation remains positive.
        values = np.array([[0.0]] * 20 + [[1.0]])
        data = values.copy()
        ID = np.array([True])

        actual = CORE._compute_attribute_scales(
            data,
            ID,
            scale_mode="winsorized_std",
            winsor_alpha=0.05,
        )
        expected = np.std(values[:, 0], ddof=0)

        self.assertGreater(float(expected), 0.0)
        self.assertAlmostEqual(float(actual[0]), float(expected), places=12)

    def test_std_mode_preserves_original_population_std(self):
        data = np.array(
            [[0.1, 2.0], [0.2, 3.0], [0.3, 4.0]],
            dtype=np.float32,
        )
        ID = np.array([True, False])

        actual = CORE._compute_attribute_scales(data, ID, scale_mode="std")
        expected = np.std(data[:, ID], axis=0)

        np.testing.assert_array_equal(actual, expected)

    def test_invalid_arguments_are_rejected(self):
        data = np.array([[0.1], [0.2]])
        ID = np.array([True])

        with self.assertRaises(ValueError):
            CORE._compute_attribute_scales(
                data,
                ID,
                scale_mode="unknown",
                winsor_alpha=0.05,
            )
        with self.assertRaises(ValueError):
            CORE._compute_attribute_scales(
                data,
                ID,
                scale_mode="winsorized_std",
                winsor_alpha=0.5,
            )


class EarlyStopTests(unittest.TestCase):
    def test_metrics_stop_independently(self):
        def score_fn(lam: float) -> np.ndarray:
            return np.array([lam], dtype=float)

        def metric_fn(scores: np.ndarray, elapsed: float):
            lam = float(scores[0])
            return {"ap": 1.0, "auroc": 1.0 if lam >= 0.2 else 0.8}

        result = RUNNER.sweep_lambdas(
            [0.1, 0.2, 0.3],
            score_fn,
            metric_fn,
        )

        self.assertEqual(result["evaluated_lambdas"], 2)
        self.assertTrue(result["complete"]["ap"])
        self.assertTrue(result["complete"]["auroc"])
        self.assertEqual(result["stop_lambda"]["ap"], 0.1)
        self.assertEqual(result["stop_lambda"]["auroc"], 0.2)
        self.assertLessEqual(
            result["logical_search_time"]["ap"],
            result["logical_search_time"]["auroc"],
        )

    def test_sweep_continues_for_metric_that_has_not_reached_one(self):
        def score_fn(lam: float) -> np.ndarray:
            return np.array([lam], dtype=float)

        def metric_fn(scores: np.ndarray, elapsed: float):
            lam = float(scores[0])
            return {"ap": 1.0, "auroc": lam}

        result = RUNNER.sweep_lambdas(
            [0.1, 0.2, 0.3],
            score_fn,
            metric_fn,
        )

        self.assertEqual(result["evaluated_lambdas"], 3)
        self.assertTrue(result["complete"]["ap"])
        self.assertFalse(result["complete"]["auroc"])
        self.assertEqual(result["best"]["auroc"]["value"], 0.3)

    def test_best_value_is_retained_when_metric_never_reaches_one(self):
        def score_fn(lam: float) -> np.ndarray:
            return np.array([lam], dtype=float)

        def metric_fn(scores: np.ndarray, elapsed: float):
            lam = float(scores[0])
            return {"ap": lam, "auroc": 1.0 - lam}

        result = RUNNER.sweep_lambdas(
            [0.1, 0.2, 0.3],
            score_fn,
            metric_fn,
        )

        self.assertEqual(result["best"]["ap"]["value"], 0.3)
        self.assertEqual(result["best"]["ap"]["lambda"], 0.3)
        self.assertEqual(result["best"]["auroc"]["value"], 0.9)
        self.assertEqual(result["best"]["auroc"]["lambda"], 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
