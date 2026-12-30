"""3WNCROD with a type-aware (Gower-style) pairwise distance.

The single-attribute neighbourhood construction remains the original 3WNCROD
construction.  Only ``dist_C`` used by the three characteristic regions is
changed: numerical attributes contribute a range-normalised absolute distance
and nominal attributes contribute an exact-match dissimilarity.  Thus integer
codes of nominal attributes are never interpreted as ordered numeric values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial.distance import cdist

__all__ = [
    "DistanceMode",
    "TypeAwareComponents",
    "compute_type_aware_components",
    "WNCROD_type_aware",
]

DistanceMode = Literal["gower"]


@dataclass(frozen=True)
class TypeAwareComponents:
    """Precomputed type information used by the type-aware kernel."""

    numeric_mask: np.ndarray
    ranges: np.ndarray
    numeric_weight: np.ndarray
    nominal_weight: np.ndarray


def compute_type_aware_components(data: np.ndarray) -> TypeAwareComponents:
    """Infer feature types using the repository's established heuristic.

    Columns whose values are all <= 1 are numerical.  Other columns are
    nominal and are compared by equality.  Numerical ranges are protected from
    zero division; constant columns contribute zero dissimilarity.
    """
    array = np.asarray(data)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError("data must be a non-empty 2-D array")
    if not np.isfinite(array).all():
        raise ValueError("type-aware distance requires finite data")

    numeric_mask = np.all(array <= 1.0, axis=0)
    ranges = np.ones(array.shape[1], dtype=np.float64)
    if numeric_mask.any():
        numeric = np.asarray(array[:, numeric_mask], dtype=np.float64)
        ranges[numeric_mask] = np.ptp(numeric, axis=0)
        ranges[numeric_mask & (ranges == 0.0)] = 1.0

    numeric_weight = numeric_mask.astype(np.float64)
    nominal_weight = (~numeric_mask).astype(np.float64)
    return TypeAwareComponents(numeric_mask, ranges, numeric_weight, nominal_weight)


def _normalise_indices(X_tem: np.ndarray, n: int) -> np.ndarray:
    indices = np.asarray(X_tem)
    if indices.dtype == np.bool_:
        if indices.size != n:
            raise ValueError("boolean X_tem must have one entry per data row")
        result = np.flatnonzero(indices)
    else:
        result = np.ascontiguousarray(indices, dtype=np.intp).ravel()
    if result.size and (result.min() < 0 or result.max() >= n):
        raise IndexError("X_tem contains an index outside data")
    if np.unique(result).size != result.size:
        raise ValueError("X_tem must hold unique object indices")
    return result


def _neighbour_interval(x: np.ndarray, sorted_x: np.ndarray, rank: np.ndarray, eps: float):
    """Return inclusive/exclusive sorted-value intervals for |x-y| <= eps."""
    k = x.size
    if not np.isfinite(eps) or eps < 0:
        z = np.zeros(k, dtype=np.intp)
        return z, z.copy()
    lo = np.zeros(k, dtype=np.intp)
    hi = rank.astype(np.intp, copy=True)
    while True:
        active = lo < hi
        if not active.any():
            break
        mid = (lo + hi) >> 1
        ok = np.abs(x - sorted_x[mid]) <= eps
        np.copyto(hi, mid, where=active & ok)
        np.copyto(lo, mid + 1, where=active & ~ok)
    left = lo
    lo = rank.astype(np.intp, copy=True)
    hi = np.full(k, k - 1, dtype=np.intp)
    while True:
        active = lo < hi
        if not active.any():
            break
        mid = (lo + hi + 1) >> 1
        ok = np.abs(x - sorted_x[mid]) <= eps
        np.copyto(lo, mid, where=active & ok)
        np.copyto(hi, mid - 1, where=active & ~ok)
    return left, lo + 1


def _outside_neighbour(x: np.ndarray, outside: np.ndarray, eps: float) -> np.ndarray:
    if outside.size == 0:
        return np.zeros(x.size, dtype=bool)
    sorted_outside = np.sort(outside)
    pos = np.searchsorted(sorted_outside, x, side="left")
    up = np.minimum(pos, sorted_outside.size - 1)
    down = np.maximum(pos - 1, 0)
    return ((pos < sorted_outside.size) & (np.abs(x - sorted_outside[up]) <= eps)) | (
        (pos > 0) & (np.abs(x - sorted_outside[down]) <= eps)
    )


def _gower_block(
    x_block: np.ndarray,
    X_values: np.ndarray,
    components: TypeAwareComponents,
) -> np.ndarray:
    """Compute a block of mean Gower dissimilarities to all X values.

    This deliberately uses SciPy's compiled ``cdist`` kernels.  The previous
    implementation formed one broadcasted ``(block, |X|)`` array per feature;
    on A1 that meant roughly 240 million Python-dispatched NumPy operations
    before the first subset could finish.  City-block distance on range-scaled
    numerical columns gives the sum of numerical Gower contributions, while
    Hamming distance gives the mean nominal mismatch and is converted back to
    a mismatch count before the two parts are combined.
    """
    numeric = np.flatnonzero(components.numeric_mask)
    nominal = np.flatnonzero(~components.numeric_mask)
    total = np.zeros((x_block.shape[0], X_values.shape[0]), dtype=np.float64)

    if numeric.size:
        x_num = x_block[:, numeric] / components.ranges[numeric]
        X_num = X_values[:, numeric] / components.ranges[numeric]
        total += cdist(x_num, X_num, metric="cityblock")

    if nominal.size:
        x_nom = x_block[:, nominal]
        X_nom = X_values[:, nominal]
        # Hamming is the fraction of unequal nominal coordinates.
        total += cdist(x_nom, X_nom, metric="hamming") * float(nominal.size)

    return total / float(X_values.shape[1])


def WNCROD_type_aware(
    data: np.ndarray,
    X_tem: np.ndarray,
    lammda: float,
    block_size: int | None = None,
    *,
    distance_mode: DistanceMode = "gower",
    precomputed_components: TypeAwareComponents | None = None,
) -> np.ndarray:
    """Return MNOF scores using Gower-style type-aware pairwise distance.

    ``lambda`` controls the original single-attribute neighbourhood radii
    ``delta_j = std_j / lambda``.  The Gower distance is used only for the
    characteristic-region thresholds, which are the normalised equivalents of
    the paper's ``m/3``, ``m/2`` and ``0.9m`` thresholds.
    """
    array = np.asarray(data)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError("data must be a non-empty 2-D array")
    lam = float(lammda)
    if not np.isfinite(lam) or lam <= 0.0:
        raise ValueError("lammda must be finite and > 0")
    if distance_mode != "gower":
        raise ValueError("distance_mode must be 'gower'")

    n, m = array.shape
    X_idx = _normalise_indices(X_tem, n)
    n_x = X_idx.size
    if n_x == 0:
        return np.zeros(0, dtype=np.float64)
    components = precomputed_components or compute_type_aware_components(array)
    if components.numeric_mask.size != m:
        raise ValueError("precomputed components do not match data attributes")

    work = np.asarray(array, dtype=np.float64)
    in_x = np.zeros(n, dtype=bool)
    in_x[X_idx] = True
    outside_idx = np.flatnonzero(~in_x)
    X_values = np.ascontiguousarray(work[X_idx])
    outside_values = np.ascontiguousarray(work[outside_idx])

    delta = np.zeros(m, dtype=np.float64)
    if components.numeric_mask.any():
        delta[components.numeric_mask] = (
            np.std(work[:, components.numeric_mask], axis=0, ddof=0) / lam
        )

    # Single-attribute regions and the per-attribute neighbourhood hit count.
    pos = np.empty((m, n_x), dtype=bool)
    hit = np.empty((n_x, m), dtype=np.float64)
    for j in range(m):
        values = X_values[:, j]
        if components.numeric_mask[j]:
            order = np.argsort(values, kind="stable")
            sorted_values = values[order]
            rank = np.empty(n_x, dtype=np.intp)
            rank[order] = np.arange(n_x, dtype=np.intp)
            lo, hi = _neighbour_interval(values, sorted_values, rank, delta[j])
            hit[:, j] = hi - lo
            outside_neighbour = _outside_neighbour(
                values, outside_values[:, j], delta[j]
            )
        else:
            equal_x = values[:, None] == values[None, :]
            hit[:, j] = np.count_nonzero(equal_x, axis=1)
            outside_neighbour = np.any(
                values[:, None] == outside_values[None, :, j], axis=1
            ) if outside_values.size else np.zeros(n_x, dtype=bool)
        pos[j] = ~outside_neighbour

    nib = ~pos
    neb = nib.all(axis=0)
    npb = nib & ~neb
    pos_f = np.ascontiguousarray(pos.T, dtype=np.float32)
    npb_f = np.ascontiguousarray(npb.T, dtype=np.float32)

    if block_size is None:
        block_size = min(n_x, max(32, (1 << 21) // max(1, n_x)))
    block_size = max(1, min(int(block_size), n_x))
    neb_count = np.zeros(n_x, dtype=np.float64)
    npb_count = np.zeros((n_x, m), dtype=np.float64)
    pos_count = np.zeros((n_x, m), dtype=np.float64)

    # Gower thresholds corresponding to m/3, m/2 and .9m in the original NOM.
    d1, d2, d3 = 1.0 / 3.0, 1.0 / 2.0, 0.9
    for start in range(0, n_x, block_size):
        stop = min(start + block_size, n_x)
        distances = _gower_block(X_values[start:stop], X_values, components)
        near_neb = (distances <= d1) & neb[None, :]
        far_npb = (distances >= d2)
        far_pos = (distances >= d3)
        neb_count[start:stop] = np.count_nonzero(near_neb, axis=1)
        npb_count[start:stop] = far_npb.astype(np.float32) @ npb_f
        pos_count[start:stop] = far_pos.astype(np.float32) @ pos_f

    weight = 1.0 - np.sqrt(hit / n_x)
    ndf = neb_count[:, None] + npb_count + pos_count
    return np.mean((ndf / n_x) * weight, axis=1)
