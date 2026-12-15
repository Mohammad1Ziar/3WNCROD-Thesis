"""Synthetic tests for the safe-MAD radius implementation and runner."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
REFERENCE_CORE_PATH = (
    PROJECT_ROOT / "implementations" / "2_Running Time Optimised" / "wncrod_optimized.py"
)

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import Run_safe_mad
import wncrod_safe_mad


def _load_reference_module() -> Any:
    """Load the read-only optimised reference module for parity testing."""
    spec = importlib.util.spec_from_file_location(
        "wncrod_optimized_reference_for_test",
        REFERENCE_CORE_PATH,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load reference core from {REFERENCE_CORE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SafeMadScaleTests(unittest.TestCase):
    """Validate the exact safe-MAD scale and its fallback chain."""

    def test_explicit_mad_formula(self) -> None:
        # Every value stays <= 1 so the column remains numerical under the
        # shared heuristic used by the optimised kernel and data loader.
        column = np.array([0.0, 0.25, 0.5, 1.0])
        result = wncrod_safe_mad.compute_safe_mad_scales(column[:, None])

        center = np.median(column)
        raw_mad = np.median(np.abs(column - center))
        expected = 1.482602218505602 * raw_mad

        self.assertEqual(result.sources, ("mad",))
        self.assertAlmostEqual(float(result.scales[0]), expected, places=15)

    def test_fallback_to_iqr_when_mad_is_zero(self) -> None:
        column = np.array([0.0, 0.0, 0.0, 1.0])
        result = wncrod_safe_mad.compute_safe_mad_scales(column[:, None])

        q25, q75 = np.quantile(column, [0.25, 0.75], method="linear")
        expected = 0.741303 * (q75 - q25)

        self.assertEqual(result.sources, ("iqr",))
        self.assertAlmostEqual(float(result.scales[0]), expected, places=15)

    def test_fallback_to_winsorized_std_when_mad_and_iqr_are_zero(self) -> None:
        column = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        result = wncrod_safe_mad.compute_safe_mad_scales(column[:, None], alpha=0.05)

        lower, upper = np.quantile(column, [0.05, 0.95], method="linear")
        winsorized = np.clip(column, lower, upper)
        expected = float(np.std(winsorized, ddof=0))

        self.assertEqual(result.sources, ("winsorized_std",))
        self.assertAlmostEqual(float(result.scales[0]), expected, places=15)
        self.assertGreater(expected, 0.0)

    def test_constant_feature_uses_zero_scale(self) -> None:
        column = np.full(7, 0.4)
        result = wncrod_safe_mad.compute_safe_mad_scales(column[:, None])

        self.assertEqual(result.sources, ("zero",))
        self.assertEqual(float(result.scales[0]), 0.0)

    def test_invalid_alpha_is_rejected(self) -> None:
        data = np.array([[0.0, 0.1], [1.0, 0.2]])

        for invalid_alpha in (-0.01, 0.0, 0.5, 1.0, np.nan, np.inf):
            with self.subTest(alpha=invalid_alpha):
                with self.assertRaises(ValueError):
                    wncrod_safe_mad.compute_safe_mad_scales(data, alpha=invalid_alpha)

    def test_precomputed_scales_match_internal_computation(self) -> None:
        data = np.array(
            [
                [0.0, 0.0, 0.2],
                [0.1, 0.0, 0.4],
                [0.2, 1.0, 0.8],
                [0.9, 0.0, 1.0],
            ]
        )
        X_tem = np.array([0, 2, 3])
        scales = wncrod_safe_mad.compute_safe_mad_scales(data, alpha=0.05).scales

        internally_computed = wncrod_safe_mad.WNCROD_safe_mad(
            data,
            X_tem,
            lammda=1.0,
            alpha=0.05,
        )
        with_precomputed = wncrod_safe_mad.WNCROD_safe_mad(
            data,
            X_tem,
            lammda=1.0,
            alpha=0.05,
            precomputed_scales=scales,
        )

        np.testing.assert_array_equal(internally_computed, with_precomputed)

    def test_kernel_matches_optimized_reference_when_standard_scales_are_injected(self) -> None:
        reference = _load_reference_module()
        data = np.array(
            [
                [0.0, 0.1, 0.2],
                [0.1, 0.3, 0.5],
                [0.4, 0.7, 0.1],
                [0.8, 0.9, 0.6],
                [1.0, 0.2, 0.4],
            ]
        )
        X_tem = np.array([0, 2, 4])
        standard_scales = np.std(data, axis=0)

        expected = reference.WNCROD_optimized(data, X_tem, lammda=1.0)
        actual = wncrod_safe_mad.WNCROD_safe_mad(
            data,
            X_tem,
            lammda=1.0,
            precomputed_scales=standard_scales,
        )

        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-15)

    def test_precomputed_scale_shape_is_validated(self) -> None:
        data = np.array([[0.0, 0.1], [0.2, 0.3]])

        with self.assertRaises(ValueError):
            wncrod_safe_mad.WNCROD_safe_mad(
                data,
                np.array([0]),
                lammda=1.0,
                precomputed_scales=np.array([1.0]),
            )


class RunnerSweepTests(unittest.TestCase):
    """Validate shared scoring and independent AP/ROC completion flags."""

    @staticmethod
    def _sweep_with_metric_thresholds(
        ap_threshold_lambda: float,
        roc_threshold_lambda: float,
    ) -> Dict[str, Any]:
        lambdas = [0.1, 0.2, 0.3]
        score_calls: list[float] = []

        def score_fn(lam: float) -> np.ndarray:
            score_calls.append(lam)
            return np.array([lam, 1.0 - lam])

        def metric_fn(scores: np.ndarray, elapsed: float) -> Mapping[str, float]:
            lam = float(scores[0])
            return {
                "ap": 1.0 if lam >= ap_threshold_lambda else 0.5,
                "auroc": 1.0 if lam >= roc_threshold_lambda else 0.5,
            }

        result = Run_safe_mad.sweep_lambdas(lambdas, score_fn, metric_fn)
        result["score_calls"] = score_calls
        return result

    def test_ap_and_roc_stop_independently(self) -> None:
        result = self._sweep_with_metric_thresholds(
            ap_threshold_lambda=0.1,
            roc_threshold_lambda=0.3,
        )

        self.assertEqual(result["score_calls"], [0.1, 0.2, 0.3])
        self.assertTrue(result["complete"]["ap"])
        self.assertTrue(result["complete"]["auroc"])
        self.assertEqual(result["stop_lambda"]["ap"], 0.1)
        self.assertEqual(result["stop_lambda"]["auroc"], 0.3)
        self.assertEqual(result["stop_reason"]["ap"], "reached_one")
        self.assertEqual(result["stop_reason"]["auroc"], "reached_one")
        self.assertEqual(result["evaluated_lambdas"], 3)
        self.assertLess(
            result["logical_search_time"]["ap"],
            result["logical_search_time"]["auroc"],
        )

    def test_roc_can_stop_before_ap(self) -> None:
        result = self._sweep_with_metric_thresholds(
            ap_threshold_lambda=0.3,
            roc_threshold_lambda=0.1,
        )

        self.assertEqual(result["stop_lambda"]["ap"], 0.3)
        self.assertEqual(result["stop_lambda"]["auroc"], 0.1)
        self.assertLess(
            result["logical_search_time"]["auroc"],
            result["logical_search_time"]["ap"],
        )


if __name__ == "__main__":
    unittest.main()
