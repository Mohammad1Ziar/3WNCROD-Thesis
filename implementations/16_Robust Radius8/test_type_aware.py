"""Unit tests for the type-aware Gower 3WNCROD implementation.

These tests are provided for manual validation and are not run automatically
by the implementation task.
"""

from __future__ import annotations

import unittest

import numpy as np

from wncrod_type_aware import (
    WNCROD_type_aware,
    compute_type_aware_components,
)


class TestTypeAwareComponents(unittest.TestCase):
    def test_numeric_and_nominal_columns_are_distinguished(self) -> None:
        data = np.column_stack([
            np.linspace(0.0, 1.0, 20),
            np.tile([0.0, 1.0, 2.0], 7)[:20],
        ])
        result = compute_type_aware_components(data)
        np.testing.assert_array_equal(result.numeric_mask, [True, False])
        self.assertAlmostEqual(result.ranges[0], 1.0)

    def test_nominal_codes_are_not_treated_as_ordered_values(self) -> None:
        data = np.array([[0.0, 1.0], [1.0, 3.0], [0.5, 2.0]])
        result = compute_type_aware_components(data)
        self.assertFalse(bool(result.numeric_mask[1]))

    def test_constant_numeric_range_is_safe(self) -> None:
        result = compute_type_aware_components(np.full((10, 2), [0.4, 2.0]))
        self.assertEqual(result.ranges[0], 1.0)

    def test_kernel_returns_finite_scores_for_mixed_data(self) -> None:
        rng = np.random.default_rng(42)
        numeric = rng.uniform(0.0, 1.0, size=(40, 3))
        nominal = rng.integers(0, 4, size=(40, 2)).astype(float)
        data = np.column_stack([numeric, nominal])
        scores = WNCROD_type_aware(data, np.arange(30), 1.0)
        self.assertEqual(scores.shape, (30,))
        self.assertTrue(np.isfinite(scores).all())

    def test_boolean_subset_mask_matches_indices(self) -> None:
        data = np.random.default_rng(7).uniform(0.0, 1.0, size=(30, 4))
        mask = np.zeros(30, dtype=bool)
        mask[:20] = True
        by_mask = WNCROD_type_aware(data, mask, 1.0)
        by_index = WNCROD_type_aware(data, np.arange(20), 1.0)
        np.testing.assert_allclose(by_mask, by_index, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
