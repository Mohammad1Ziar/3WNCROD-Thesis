"""Unit tests for 15_Robust Radius7 (asymmetric / Huber robust radii)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CORE_PATH = Path(__file__).resolve().with_name("wncrod_asymmetric_robust.py")
CORE_SPEC = importlib.util.spec_from_file_location("wncrod_asymmetric_robust", CORE_PATH)
assert CORE_SPEC is not None and CORE_SPEC.loader is not None
CORE_MOD = importlib.util.module_from_spec(CORE_SPEC)
sys.modules[CORE_SPEC.name] = CORE_MOD
CORE_SPEC.loader.exec_module(CORE_MOD)

MODES = ("upper_tail_winsorized_std", "huber_mscale")

RUNNER_PATH = Path(__file__).resolve().with_name("Run_asymmetric_robust.py")
RUNNER_SPEC = importlib.util.spec_from_file_location("Run_asymmetric_robust", RUNNER_PATH)
assert RUNNER_SPEC is not None and RUNNER_SPEC.loader is not None
RUNNER_MOD = importlib.util.module_from_spec(RUNNER_SPEC)
sys.modules[RUNNER_SPEC.name] = RUNNER_MOD
RUNNER_SPEC.loader.exec_module(RUNNER_MOD)


def _right_skewed_column() -> np.ndarray:
    """A deterministic zero-heavy, right-skewed column inside [0, 1]."""
    return np.concatenate(
        [
            np.zeros(120),
            np.linspace(0.01, 0.08, 60),
            np.array([0.15, 0.25, 0.4, 0.6, 0.85, 1.0]),
        ]
    )


class TestUpperTailWinsorized(unittest.TestCase):
    def test_scale_is_std_of_upper_clipped_column_only(self) -> None:
        column = _right_skewed_column()
        data = np.column_stack([column, np.linspace(0.1, 0.9, column.size)])
        result = CORE_MOD.compute_asymmetric_robust_scales(
            data, scale_mode="upper_tail_winsorized_std", alpha=0.05
        )
        upper = float(np.quantile(column, 0.95, method="linear"))
        expected = float(np.std(np.minimum(column, upper), ddof=0))
        self.assertEqual(result.sources[0], "upper_tail_winsorized_std")
        self.assertAlmostEqual(result.scales[0], expected, places=12)
        self.assertAlmostEqual(result.upper_cutoffs[0], upper, places=12)
        self.assertAlmostEqual(
            result.upper_cutoffs[0],
            float(np.quantile(column, 0.95, method="linear")),
            places=12,
        )
        # Values below the cutoff are untouched, so the zero mass is preserved.
        self.assertGreater(float(np.min(np.minimum(column, upper))), -1e-15)
        self.assertLess(result.scales[0], float(np.std(column, ddof=0)))

    def test_constant_column_has_zero_scale(self) -> None:
        data = np.column_stack([np.full(40, 0.4), np.linspace(0.0, 1.0, 40)])
        result = CORE_MOD.compute_asymmetric_robust_scales(
            data, scale_mode="upper_tail_winsorized_std"
        )
        self.assertEqual(result.sources[0], "zero")
        self.assertEqual(result.scales[0], 0.0)

    def test_zero_collapse_falls_back_to_ordinary_std(self) -> None:
        # With 96 of 100 values at zero the linear 0.95 quantile is exactly 0,
        # so upper-tail clipping would collapse the whole column to zero.
        column = np.concatenate([np.zeros(96), np.array([0.1, 0.2, 0.3, 0.4])])
        result = CORE_MOD.compute_asymmetric_robust_scales(
            column[:, None], scale_mode="upper_tail_winsorized_std", alpha=0.05
        )
        self.assertEqual(
            result.sources[0], "upper_tail_winsorized_std_fallback_std"
        )
        self.assertAlmostEqual(
            result.scales[0], float(np.std(column, ddof=0)), places=12
        )

    def test_nominal_columns_are_ignored(self) -> None:
        numeric = np.linspace(0.0, 1.0, 50)
        nominal = np.arange(50, dtype=float)  # values > 1 -> nominal in 3WNCROD
        data = np.column_stack([numeric, nominal])
        result = CORE_MOD.compute_asymmetric_robust_scales(
            data, scale_mode="upper_tail_winsorized_std"
        )
        np.testing.assert_array_equal(result.numeric_mask, [True, False])
        self.assertEqual(result.scales[1], 0.0)
        self.assertEqual(len(result.sources), 1)

    def test_shift_and_positive_scale_equivariance(self) -> None:
        column = _right_skewed_column() * 0.4
        base = CORE_MOD.compute_asymmetric_robust_scales(
            column[:, None], scale_mode="upper_tail_winsorized_std", alpha=0.05
        ).scales[0]
        shifted = CORE_MOD.compute_asymmetric_robust_scales(
            (column + 0.3)[:, None],
            scale_mode="upper_tail_winsorized_std",
            alpha=0.05,
        ).scales[0]
        scaled = CORE_MOD.compute_asymmetric_robust_scales(
            (column * 2.0)[:, None],
            scale_mode="upper_tail_winsorized_std",
            alpha=0.05,
        ).scales[0]
        self.assertAlmostEqual(base, shifted, places=12)
        self.assertAlmostEqual(scaled, 2.0 * base, places=12)

    def test_invalid_alpha_is_rejected(self) -> None:
        data = np.linspace(0.0, 1.0, 20)[:, None]
        for bad_alpha in (0.0, -0.1, 0.5, 1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                CORE_MOD.compute_asymmetric_robust_scales(data, alpha=bad_alpha)


class TestHuberMScale(unittest.TestCase):
    def test_gaussian_scale_is_close_to_std(self) -> None:
        rng = np.random.default_rng(0)
        column = np.clip(rng.normal(0.5, 0.08, size=4000), 0.0, 1.0)
        result = CORE_MOD.compute_asymmetric_robust_scales(
            column[:, None], scale_mode="huber_mscale", huber_c=1.345
        )
        ratio = result.scales[0] / float(np.std(column, ddof=0))
        self.assertEqual(result.sources[0], "huber_mscale")
        self.assertGreater(ratio, 0.85)
        self.assertLess(ratio, 1.15)
        self.assertAlmostEqual(result.huber_locations[0], 0.5, delta=0.02)
        self.assertGreaterEqual(int(result.huber_iterations[0]), 1)
        self.assertLessEqual(int(result.huber_iterations[0]), 100)

    def test_outliers_do_not_inflate_scale_like_std(self) -> None:
        rng = np.random.default_rng(1)
        base = rng.normal(0.25, 0.04, size=1000)
        column = np.clip(base, 0.0, 1.0)
        column[-20:] = 1.0  # 2% extreme upper outliers
        result = CORE_MOD.compute_asymmetric_robust_scales(
            column[:, None], scale_mode="huber_mscale"
        )
        std = float(np.std(column, ddof=0))
        self.assertLess(result.scales[0], 0.75 * std)

    def test_zero_inflated_column_has_finite_positive_scale(self) -> None:
        rng = np.random.default_rng(2)
        column = np.concatenate(
            [np.zeros(600), np.clip(rng.exponential(0.05, size=400), 0.0, 1.0)]
        )
        result = CORE_MOD.compute_asymmetric_robust_scales(
            column[:, None], scale_mode="huber_mscale"
        )
        self.assertTrue(np.isfinite(result.scales[0]))
        self.assertGreater(result.scales[0], 0.0)
        self.assertTrue(np.isfinite(result.huber_locations[0]))

    def test_constant_column_has_zero_scale(self) -> None:
        data = np.full((30, 1), 0.2)
        result = CORE_MOD.compute_asymmetric_robust_scales(
            data, scale_mode="huber_mscale"
        )
        self.assertEqual(result.sources[0], "zero")
        self.assertEqual(result.scales[0], 0.0)
        self.assertEqual(int(result.huber_iterations[0]), 0)

    def test_shift_and_positive_scale_equivariance(self) -> None:
        rng = np.random.default_rng(3)
        column = np.clip(rng.beta(2.0, 5.0, size=1500) * 0.4, 0.0, 0.4)
        base = CORE_MOD.compute_asymmetric_robust_scales(
            column[:, None], scale_mode="huber_mscale", huber_tol=1e-10
        ).scales[0]
        shifted = CORE_MOD.compute_asymmetric_robust_scales(
            (column + 0.3)[:, None], scale_mode="huber_mscale", huber_tol=1e-10
        ).scales[0]
        scaled = CORE_MOD.compute_asymmetric_robust_scales(
            (column * 2.0)[:, None], scale_mode="huber_mscale", huber_tol=1e-10
        ).scales[0]
        self.assertAlmostEqual(shifted, base, places=7)
        self.assertAlmostEqual(scaled, 2.0 * base, places=7)

    def test_invalid_huber_arguments_are_rejected(self) -> None:
        data = np.linspace(0.0, 1.0, 20)[:, None]
        for bad_c in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                CORE_MOD.compute_asymmetric_robust_scales(
                    data, scale_mode="huber_mscale", huber_c=bad_c
                )
        for bad_tol in (0.0, -1e-3, float("nan")):
            with self.assertRaises(ValueError):
                CORE_MOD.compute_asymmetric_robust_scales(
                    data, scale_mode="huber_mscale", huber_tol=bad_tol
                )
        with self.assertRaises(ValueError):
            CORE_MOD.compute_asymmetric_robust_scales(
                data, scale_mode="huber_mscale", huber_max_iter=0
            )


class TestWNCRODKernel(unittest.TestCase):
    def test_sorted_and_dense_kernels_match(self) -> None:
        rng = np.random.default_rng(7)
        data = rng.uniform(0.0, 1.0, size=(45, 6))
        X_tem = np.arange(0, 36)
        for mode in MODES:
            with self.subTest(scale_mode=mode):
                s_sorted = CORE_MOD.WNCROD_asymmetric_robust(
                    data, X_tem, 1.0, sorted_kernel=True, scale_mode=mode
                )
                s_dense = CORE_MOD.WNCROD_asymmetric_robust(
                    data, X_tem, 1.0, sorted_kernel=False, scale_mode=mode
                )
                np.testing.assert_allclose(s_sorted, s_dense, rtol=1e-12, atol=1e-12)

    def test_precomputed_scales_match_internal_scales(self) -> None:
        rng = np.random.default_rng(8)
        data = rng.uniform(0.0, 1.0, size=(40, 5))
        X_tem = np.arange(0, 30)
        for mode in MODES:
            with self.subTest(scale_mode=mode):
                scale_result = CORE_MOD.compute_asymmetric_robust_scales(
                    data, scale_mode=mode
                )
                internal = CORE_MOD.WNCROD_asymmetric_robust(
                    data, X_tem, 1.3, scale_mode=mode
                )
                precomputed = CORE_MOD.WNCROD_asymmetric_robust(
                    data,
                    X_tem,
                    1.3,
                    scale_mode=mode,
                    precomputed_scales=scale_result.scales,
                )
                np.testing.assert_allclose(internal, precomputed, rtol=1e-12, atol=1e-12)

    def test_nominal_columns_keep_zero_radius(self) -> None:
        rng = np.random.default_rng(9)
        numeric = rng.uniform(0.0, 1.0, size=(40, 3))
        nominal = rng.integers(0, 8, size=(40, 2)).astype(float)
        data = np.column_stack([numeric, nominal])
        X_tem = np.arange(0, 32)
        for mode in MODES:
            with self.subTest(scale_mode=mode):
                scales = CORE_MOD.compute_asymmetric_robust_scales(
                    data, scale_mode=mode
                ).scales
                self.assertTrue(np.all(scales[3:] == 0.0))
                scores = CORE_MOD.WNCROD_asymmetric_robust(
                    data, X_tem, 1.0, scale_mode=mode
                )
                self.assertEqual(scores.shape, (32,))
                self.assertTrue(np.all(np.isfinite(scores)))

    def test_input_validation(self) -> None:
        data = np.linspace(0.0, 1.0, 20).reshape(10, 2)
        with self.assertRaises(ValueError):
            CORE_MOD.compute_asymmetric_robust_scales(data[:, 0])
        with self.assertRaises(ValueError):
            CORE_MOD.compute_asymmetric_robust_scales(data[:, :0])
        with self.assertRaises(ValueError):
            CORE_MOD.compute_asymmetric_robust_scales(
                data, scale_mode="not_a_mode"
            )
        with self.assertRaises(ValueError):
            CORE_MOD.WNCROD_asymmetric_robust(
                data, np.array([1, 1, 2]), 1.0
            )
        with self.assertRaises(ValueError):
            CORE_MOD.WNCROD_asymmetric_robust(
                data,
                np.arange(5),
                1.0,
                precomputed_scales=np.array([1.0]),
            )
        empty = CORE_MOD.WNCROD_asymmetric_robust(
            data, np.array([], dtype=int), 1.0
        )
        self.assertEqual(empty.size, 0)


class TestBenchmarkRunner(unittest.TestCase):
    def test_metrics_stop_independently_at_one(self) -> None:
        lambdas = [0.1, 0.2, 0.3, 0.4, 0.5]
        calls: list[float] = []

        def score_fn(lam: float) -> np.ndarray:
            calls.append(lam)
            return np.array([lam])

        def metric_fn(scores: np.ndarray, elapsed: float) -> dict[str, float]:
            lam = float(scores[0])
            return {
                "ap": 1.0 if lam >= 0.2 else 0.5,
                "auroc": 1.0 if lam >= 0.4 else 0.6,
            }

        result = RUNNER_MOD.sweep_lambdas(lambdas, score_fn, metric_fn)
        self.assertEqual(calls, [0.1, 0.2, 0.3, 0.4])
        self.assertTrue(result["complete"]["ap"])
        self.assertTrue(result["complete"]["auroc"])
        self.assertEqual(result["stop_lambda"]["ap"], 0.2)
        self.assertEqual(result["stop_lambda"]["auroc"], 0.4)
        self.assertEqual(result["evaluated_lambdas"], 4)
        self.assertEqual(
            [record["ap_search_active"] for record in result["records"]],
            [True, True, False, False],
        )
        self.assertEqual(
            [record["roc_search_active"] for record in result["records"]],
            [True, True, True, True],
        )

    def test_grid_exhaustion_without_reaching_one(self) -> None:
        lambdas = [0.1, 0.2]

        def score_fn(lam: float) -> np.ndarray:
            return np.array([lam])

        def metric_fn(scores: np.ndarray, elapsed: float) -> dict[str, float]:
            lam = float(scores[0])
            return {
                "ap": 0.5 if lam == 0.1 else 0.7,
                "auroc": 0.6 if lam == 0.1 else 0.8,
            }

        result = RUNNER_MOD.sweep_lambdas(lambdas, score_fn, metric_fn)
        self.assertEqual(result["evaluated_lambdas"], 2)
        self.assertFalse(result["complete"]["ap"])
        self.assertFalse(result["complete"]["auroc"])
        self.assertIsNone(result["stop_lambda"]["ap"])
        self.assertIsNone(result["stop_lambda"]["auroc"])
        self.assertEqual(result["stop_reason"]["ap"], "grid_exhausted")
        self.assertEqual(result["best"]["ap"]["lambda"], 0.2)
        self.assertEqual(result["best"]["auroc"]["lambda"], 0.2)

    def test_default_output_directory_uses_scale_mode_subfolder(self) -> None:
        for mode in MODES:
            with self.subTest(scale_mode=mode):
                resolved = RUNNER_MOD._resolve_output_dir(None, mode)
                self.assertEqual(
                    resolved, RUNNER_MOD.DEFAULT_RESULTS_DIR / mode
                )

    def test_run_pipeline_writes_all_artifacts_with_stubbed_data(self) -> None:
        rng = np.random.default_rng(11)
        X = rng.uniform(0.0, 1.0, size=(30, 3))
        y = np.array([0] * 25 + [1] * 5)
        X_tem = np.arange(24)

        def fake_evaluate(
            y_true: np.ndarray,
            scores: np.ndarray,
            X_tem: np.ndarray | None = None,
            elapsed_time: float | None = None,
        ) -> dict[str, float]:
            return {"ap": 0.5, "auroc": 0.5}

        with tempfile.TemporaryDirectory() as temporary:
            for mode in MODES:
                with self.subTest(scale_mode=mode):
                    output_dir = Path(temporary) / mode
                    with (
                        mock.patch.object(
                            RUNNER_MOD,
                            "load_subset",
                            return_value=(X, y, X_tem),
                        ),
                        mock.patch.object(
                            RUNNER_MOD,
                            "evaluate_predictions",
                            side_effect=fake_evaluate,
                        ),
                        mock.patch.object(
                            RUNNER_MOD,
                            "_load_standard_baseline",
                            return_value={},
                        ),
                    ):
                        result = RUNNER_MOD.run_pipeline(
                            subset_names=["A1"],
                            scale_mode=mode,
                            alpha=0.05,
                            huber_c=1.345,
                            huber_tol=1e-9,
                            huber_max_iter=100,
                            output_dir=output_dir,
                            generate_charts=False,
                        )

                    for filename in (
                        "Table1_Performance_Comparison.csv",
                        "Table2_RunningTime_Comparison.csv",
                        "Lambda_Sweep.csv",
                        "Scale_Diagnostics.csv",
                        "Run_Config.json",
                    ):
                        self.assertTrue((output_dir / filename).is_file(), filename)
                    self.assertEqual(len(result["table1"]), 2)
                    self.assertEqual(len(result["sweep"]), 20)
                    self.assertEqual(
                        int(result["table1"].iloc[0]["Evaluated_Lambdas"]), 20
                    )
                    self.assertEqual(result["config"]["scale_mode"], mode)


if __name__ == "__main__":
    unittest.main()

