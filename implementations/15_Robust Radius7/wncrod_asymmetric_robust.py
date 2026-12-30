# ---------------------------------------------------------------------------
#  3WNCROD -- optimised multiple neighborhood outlier factor (MNOF)
#              with asymmetric / Huber robust neighborhood radii
#
#  X. Zhang, Z. Yuan, D. Miao, "Outlier Detection Using Three-Way
#  Neighborhood Characteristic Regions and Corresponding Fusion Measurement",
#  IEEE TKDE, 2023.  (Definitions 2-7, Eq. (3)-(11), Algorithm 1 and Algorithm 2)
#
#  Step 3 of 4.4_robust_radius_master_reference.md:
#  Right-skewed, zero-heavy attributes (e.g. Mammography and Thyroid) should not
#  have their left side clipped by a symmetric Winsorization.  Two robust scale
#  replacements for std are implemented here (selected with ``scale_mode``):
#
#    * "upper_tail_winsorized_std":
#        clip only the upper alpha tail at the (1-alpha) quantile and use the
#        population std of the clipped column.
#
#    * "huber_mscale":
#        Huber M-estimator of location and scale (equations below), which limits
#        the influence of the right tail without clipping the zero mass.
#
#  Both scales are computed once per numerical attribute on the selected subset
#  and are plugged into the original neighbourhood radius Eq. (8):
#      delta_j = scale_j / lambda_j
#  Nominal attributes keep eps = 0 exactly as in the baseline.
# ---------------------------------------------------------------------------
"""Vectorised 3WNCROD with asymmetric / Huber robust neighborhood radii."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

__all__ = [
    "HUBER_DEFAULT_C",
    "ScaleMode",
    "ScaleSource",
    "AsymmetricRobustScaleResult",
    "compute_asymmetric_robust_scales",
    "WNCROD_asymmetric_robust",
]

HUBER_DEFAULT_C: Final[float] = 1.345
ScaleMode = Literal["upper_tail_winsorized_std", "huber_mscale"]
ScaleSource = Literal[
    "upper_tail_winsorized_std",
    "upper_tail_winsorized_std_fallback_std",
    "huber_mscale",
    "zero",
]


@dataclass(frozen=True)
class AsymmetricRobustScaleResult:
    """Per-attribute asymmetric robust scales and diagnostics.

    ``scales`` and the diagnostic arrays have one entry per input attribute.
    ``sources`` has one entry per numerical attribute, in column order, using
    the same convention as the other robust-radius implementations.
    """

    scales: np.ndarray
    sources: tuple[ScaleSource, ...]
    numeric_mask: np.ndarray
    scale_mode: ScaleMode
    upper_cutoffs: np.ndarray
    huber_locations: np.ndarray
    huber_iterations: np.ndarray


def _validate_alpha(alpha: float) -> float:
    """Validate and return the upper-tail Winsor fraction."""
    value = float(alpha)
    if not np.isfinite(value) or not 0.0 < value < 0.5:
        raise ValueError(f"alpha must satisfy 0 < alpha < 0.5; got {alpha!r}")
    return value


def _validate_scale_mode(scale_mode: str) -> ScaleMode:
    """Validate and return the robust scale mode."""
    if scale_mode not in ("upper_tail_winsorized_std", "huber_mscale"):
        raise ValueError(
            "scale_mode must be 'upper_tail_winsorized_std' or 'huber_mscale'; "
            f"got {scale_mode!r}"
        )
    return scale_mode  # type: ignore[return-value]


def _validate_huber_c(huber_c: float) -> float:
    """Validate and return the Huber tuning constant c."""
    value = float(huber_c)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"huber_c must be finite and > 0; got {huber_c!r}")
    return value


def _validate_huber_tol(huber_tol: float) -> float:
    """Validate and return the convergence tolerance."""
    value = float(huber_tol)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"huber_tol must be finite and > 0; got {huber_tol!r}")
    return value


def _validate_huber_max_iter(huber_max_iter: int) -> int:
    """Validate and return the maximum number of Huber outer iterations."""
    value = int(huber_max_iter)
    if value < 1:
        raise ValueError(f"huber_max_iter must be >= 1; got {huber_max_iter!r}")
    return value


def _huber_rho_consistency(huber_c: float) -> float:
    """Return ``beta = E[rho_c(Z)]`` for ``Z ~ N(0, 1)``.

    With the Huber loss
        rho_c(u) = u^2 / 2                      if |u| <= c
                   c |u| - c^2 / 2              otherwise
    the closed form (using the standard normal CDF Phi and density phi) is
        beta = Phi(c) - 1/2 + c phi(c) - c^2 (1 - Phi(c)).
    """
    phi = math.exp(-0.5 * huber_c * huber_c) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + math.erf(huber_c / math.sqrt(2.0)))
    return Phi - 0.5 + huber_c * phi - huber_c * huber_c * (1.0 - Phi)


def _huber_location_column(
    column: np.ndarray,
    scale: float,
    huber_c: float,
    tol: float,
    max_iter: int = 200,
) -> float:
    """Solve ``mean(psi_c((x - mu) / s)) = 0`` for ``mu`` with fixed ``s``.

    ``psi_c(u) = clip(u, -c, c)``.  The fixed point
        mu = sum(w_i x_i) / sum(w_i),  w_i = min(1, c s / |x_i - mu|)
    is the standard IRLS iteration for the Huber location M-estimator.
    """
    x = column
    mu = float(np.median(x))
    if scale <= 0.0:
        return mu

    threshold = huber_c * scale
    for _ in range(max_iter):
        distance = np.abs(x - mu)
        safe_distance = np.where(distance == 0.0, 1.0, distance)
        weights = np.where(
            distance <= threshold,
            1.0,
            threshold / safe_distance,
        )
        weight_sum = float(np.sum(weights))
        if weight_sum <= 0.0:
            break
        mu_new = float(np.dot(weights, x) / weight_sum)
        if abs(mu_new - mu) <= tol * max(1.0, abs(mu_new), scale):
            mu = mu_new
            break
        mu = mu_new
    return mu


def _huber_scale_column(
    column: np.ndarray,
    location: float,
    huber_c: float,
    beta: float,
    tol: float,
) -> float:
    """Solve ``mean(rho_c(|x - mu| / s)) = beta`` for ``s > 0``.

    Residuals are sorted once and prefix sums are used, so each objective
    evaluation is O(log n) after an O(n log n) sort.
    """
    residuals = np.abs(column - location)
    n = residuals.size
    max_residual = float(np.max(residuals))
    if max_residual == 0.0 or not np.isfinite(max_residual):
        return 0.0 if max_residual == 0.0 else float("nan")

    ordered = np.sort(residuals)
    prefix = np.empty(n + 1, dtype=np.float64)
    prefix[0] = 0.0
    np.cumsum(ordered, out=prefix[1:])
    prefix_sq = np.empty(n + 1, dtype=np.float64)
    prefix_sq[0] = 0.0
    np.cumsum(ordered * ordered, out=prefix_sq[1:])

    def mean_rho(scale: float) -> float:
        threshold = huber_c * scale
        k = int(np.searchsorted(ordered, threshold, side="right"))
        sum_sq_inside = float(prefix_sq[k])
        sum_outside = float(prefix[n] - prefix[k])
        value = (
            0.5 * sum_sq_inside / (scale * scale)
            + huber_c * sum_outside / scale
            - 0.5 * huber_c * huber_c * (n - k)
        )
        return value / n

    # mean_rho is strictly decreasing in s: it diverges as s -> 0+ and tends to
    # 0 as s grows, so a bracket always exists when at least one residual > 0.
    lower = max(max_residual * 1e-12, np.finfo(np.float64).tiny)
    upper = max_residual * 2.0
    while mean_rho(upper) > beta:
        upper *= 2.0

    for _ in range(200):
        middle = math.sqrt(lower * upper)
        if mean_rho(middle) > beta:
            lower = middle
        else:
            upper = middle
        if upper <= lower * (1.0 + tol):
            break
    return math.sqrt(lower * upper)


def _huber_location_scale_column(
    column: np.ndarray,
    huber_c: float,
    tol: float,
    max_iter: int,
) -> tuple[float, float, int]:
    """Compute the Huber M-estimator of location and scale for one column.

    Solves jointly
        mean(psi_c((x_i - mu) / s)) = 0
        mean(rho_c((x_i - mu) / s)) = E[rho_c(Z)]
    with the consistency constant ``beta`` for a standard normal reference.
    Returns ``(location, scale, outer_iterations)``.
    """
    x = np.asarray(column, dtype=np.float64)
    beta = _huber_rho_consistency(huber_c)
    location = float(np.median(x))
    scale = float(np.std(x, ddof=0))
    if scale == 0.0:
        return location, 0.0, 0

    for iteration in range(1, max_iter + 1):
        location_new = _huber_location_column(x, scale, huber_c, tol)
        scale_new = _huber_scale_column(x, location_new, huber_c, beta, tol)
        if scale_new == 0.0:
            return location_new, 0.0, iteration
        converged_location = abs(location_new - location) <= tol * max(
            1.0, abs(location_new), scale
        )
        converged_scale = abs(scale_new - scale) <= tol * max(1.0, scale_new)
        location, scale = location_new, scale_new
        if converged_location and converged_scale:
            return location, scale, iteration
    return location, scale, max_iter


def compute_asymmetric_robust_scales(
    data: np.ndarray,
    scale_mode: ScaleMode = "upper_tail_winsorized_std",
    alpha: float = 0.05,
    huber_c: float = HUBER_DEFAULT_C,
    huber_tol: float = 1e-9,
    huber_max_iter: int = 100,
) -> AsymmetricRobustScaleResult:
    """Compute one asymmetric robust scale per numerical attribute.

    The numerical-attribute heuristic matches the baseline and optimised
    implementations: a column is numerical exactly when all its entries <= 1.

    ``scale_mode="upper_tail_winsorized_std"``:
        ``upper_j = quantile(x_j, 1 - alpha)`` (linear interpolation) and
        ``scale_j = std(min(x_j, upper_j), ddof=0)``.  Values below the cutoff
        are untouched, so zeros and the left side of right-skewed columns are
        not clipped.  If this guard collapses a non-constant column to an exact
        zero scale (for example when more than ``1 - alpha`` of the values are
        at the lower bound), the ordinary population std is used as a safe
        fallback instead of producing a zero radius.

    ``scale_mode="huber_mscale"``:
        Huber M-estimator of location and scale with tuning constant ``huber_c``
        (default 1.345) and normal-consistency constant
        ``beta = E[rho_c(Z)]``.  Its equations are documented in
        :func:`_huber_location_scale_column`.

    Columns with ``ptp == 0`` get scale 0 (``source="zero"``), as in the other
    robust-radius kernels.  Nominal columns get scale 0 and are not listed in
    ``sources``.
    """
    array = np.asarray(data)
    if array.ndim != 2:
        raise ValueError("data must be a 2-D (samples x attributes) array")
    if array.shape[1] == 0:
        raise ValueError("data must have at least one attribute")
    if array.shape[0] == 0:
        raise ValueError("data must have at least one sample")

    mode_value = _validate_scale_mode(scale_mode)
    alpha_value = _validate_alpha(alpha)
    huber_c_value = _validate_huber_c(huber_c)
    huber_tol_value = _validate_huber_tol(huber_tol)
    huber_max_iter_value = _validate_huber_max_iter(huber_max_iter)

    m = array.shape[1]
    scales = np.zeros(m, dtype=np.float64)
    upper_cutoffs = np.full(m, np.nan, dtype=np.float64)
    huber_locations = np.full(m, np.nan, dtype=np.float64)
    huber_iterations = np.zeros(m, dtype=np.int64)
    numeric_mask = np.all(array <= 1, axis=0)
    sources: list[ScaleSource] = []

    for col_idx in np.flatnonzero(numeric_mask):
        column = np.asarray(array[:, col_idx], dtype=np.float64)
        if float(np.ptp(column)) == 0.0:
            scales[col_idx] = 0.0
            if mode_value == "upper_tail_winsorized_std":
                upper_cutoffs[col_idx] = float(column[0]) if column.size else np.nan
            else:
                huber_locations[col_idx] = float(column[0]) if column.size else np.nan
            sources.append("zero")
            continue

        if mode_value == "upper_tail_winsorized_std":
            upper = float(np.quantile(column, 1.0 - alpha_value, method="linear"))
            upper_cutoffs[col_idx] = upper
            clipped = np.minimum(column, upper)
            scale = float(np.std(clipped, ddof=0))
            if scale == 0.0:
                # Defensive fallback: never emit a zero radius for a
                # non-constant numerical column just because the upper cutoff
                # collapsed onto the lower bound.
                fallback = float(np.std(column, ddof=0))
                scales[col_idx] = fallback
                sources.append(
                    "upper_tail_winsorized_std_fallback_std"
                    if fallback > 0.0
                    else "zero"
                )
            else:
                scales[col_idx] = scale
                sources.append("upper_tail_winsorized_std")
        else:
            location, scale, iterations = _huber_location_scale_column(
                column,
                huber_c=huber_c_value,
                tol=huber_tol_value,
                max_iter=huber_max_iter_value,
            )
            huber_locations[col_idx] = location
            huber_iterations[col_idx] = iterations
            scales[col_idx] = scale
            sources.append("huber_mscale" if scale > 0.0 else "zero")

    return AsymmetricRobustScaleResult(
        scales=scales,
        sources=tuple(sources),
        numeric_mask=numeric_mask,
        scale_mode=mode_value,
        upper_cutoffs=upper_cutoffs,
        huber_locations=huber_locations,
        huber_iterations=huber_iterations,
    )


# ---------------------------------------------------------------------------
#  single-attribute neighborhood characterisation
# ---------------------------------------------------------------------------
def _neighbour_interval(x, s, rank, eps):
    """Neighborhood ``n_{c_j}(x)`` as an interval of the sorted value order."""
    k = x.size
    if not eps >= 0:                       # NaN radius: empty relation
        z = np.zeros(k, dtype=np.intp)
        return z, z.copy()

    lo = np.zeros(k, dtype=np.intp)
    hi = rank.astype(np.intp, copy=True)
    while True:
        act = lo < hi
        if not act.any():
            break
        mid = (lo + hi) >> 1
        ok = np.abs(x - s[mid]) <= eps
        np.copyto(hi, mid, where=act & ok)
        np.copyto(lo, mid + 1, where=act & ~ok)
    left = lo

    lo = rank.astype(np.intp, copy=True)
    hi = np.full(k, k - 1, dtype=np.intp)
    while True:
        act = lo < hi
        if not act.any():
            break
        mid = (lo + hi + 1) >> 1
        ok = np.abs(x - s[mid]) <= eps
        np.copyto(lo, mid, where=act & ok)
        np.copyto(hi, mid - 1, where=act & ~ok)
    return left, lo + 1


def _has_outside_neighbour_sorted(x, out_vals, eps):
    """``n_{c_j}(x) ∩ ¬X != {}`` for every x in X, in O(k log |¬X|)."""
    res = np.zeros(x.size, dtype=bool)
    if out_vals.size == 0 or not eps >= 0:
        return res
    s = np.sort(out_vals)
    pos = np.searchsorted(s, x, side="left")
    up = np.minimum(pos, s.size - 1)
    dn = np.maximum(pos - 1, 0)
    np.logical_or(
        (pos < s.size) & (np.abs(x - s[up]) <= eps),
        (pos > 0) & (np.abs(x - s[dn]) <= eps),
        out=res,
    )
    return res


def _has_outside_neighbour_dense(x, out_vals, eps, block):
    """Literal ``any(|x - y| <= eps)`` over ``y`` in ``¬X``, in row blocks."""
    res = np.zeros(x.size, dtype=bool)
    if out_vals.size == 0:
        return res
    for start in range(0, x.size, block):
        stop = min(start + block, x.size)
        d = np.abs(x[start:stop, None] - out_vals[None, :])
        np.any(d <= eps, axis=1, out=res[start:stop])
    return res


# ---------------------------------------------------------------------------
#  3WNCROD (Algorithm 1 + Algorithm 2)
# ---------------------------------------------------------------------------
def WNCROD_asymmetric_robust(
    data: np.ndarray,
    X_tem: np.ndarray,
    lammda: float,
    block_size: int | None = None,
    sorted_kernel: bool = True,
    *,
    scale_mode: ScaleMode = "upper_tail_winsorized_std",
    alpha: float = 0.05,
    huber_c: float = HUBER_DEFAULT_C,
    huber_tol: float = 1e-9,
    huber_max_iter: int = 100,
    precomputed_scales: np.ndarray | None = None,
) -> np.ndarray:
    """Multiple neighborhood outlier factor with asymmetric robust radii.

    Parameters mirror the other robust-radius kernels: ``data`` is the
    condition table, ``X_tem`` the selected object indices (or a boolean mask),
    and ``lammda`` the radius adjustment lambda of Eq. (8).
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("data must be a 2-D (samples x attributes) array")
    n, m = data.shape
    if m == 0:
        raise ValueError("data must have at least one attribute")

    mode_value = _validate_scale_mode(scale_mode)
    alpha_value = _validate_alpha(alpha)
    huber_c_value = _validate_huber_c(huber_c)
    huber_tol_value = _validate_huber_tol(huber_tol)
    huber_max_iter_value = _validate_huber_max_iter(huber_max_iter)

    # -- 0. the concept X ---------------------------------------------------
    X_tem = np.asarray(X_tem)
    if X_tem.dtype == np.bool_:
        X_idx = np.flatnonzero(X_tem)
    else:
        X_idx = np.ascontiguousarray(X_tem, dtype=np.intp).ravel()
    n_X = X_idx.size
    if n_X == 0:
        return np.zeros(0, dtype=np.float64)

    in_X = np.zeros(n, dtype=bool)
    in_X[X_idx] = True
    if int(np.count_nonzero(in_X)) != n_X:
        raise ValueError("X_tem must hold unique object indices")
    C_idx = np.flatnonzero(~in_X)

    # -- 1. radii (Eq. 8) and the NOM cut-offs (Eq. 11) ---------------------
    D1, D2, D3 = m / 3, m / 2, 0.9 * m
    delta = np.zeros(m)
    ID = np.all(data <= 1, axis=0)
    if precomputed_scales is None:
        scales = compute_asymmetric_robust_scales(
            data,
            scale_mode=mode_value,
            alpha=alpha_value,
            huber_c=huber_c_value,
            huber_tol=huber_tol_value,
            huber_max_iter=huber_max_iter_value,
        ).scales
    else:
        scales = np.asarray(precomputed_scales, dtype=np.float64)
        if scales.ndim != 1 or scales.shape[0] != m:
            raise ValueError(
                "precomputed_scales must be a one-dimensional array with one "
                f"value per attribute ({m}); got shape {scales.shape}"
            )
        if not np.all(np.isfinite(scales)) or np.any(scales < 0.0):
            raise ValueError(
                "precomputed_scales must contain finite non-negative values"
            )
    if ID.any():
        delta[ID] = scales[ID] / lammda

    om = np.arange(m + 1)
    s1, s2, s3 = om <= D1, om >= D2, om >= D3
    k1 = m - int(om[s1].max()) if s1.any() else None
    k2 = m - int(om[s2].min()) if s2.any() else None
    k3 = m - int(om[s3].min()) if s3.any() else None

    # -- 2. attribute-major float64 working copies -------------------------
    work = np.ascontiguousarray(data, dtype=np.float64)
    if sorted_kernel and not np.isfinite(work).all():
        raise ValueError(
            "sorted_kernel=True requires finite data; use "
            "sorted_kernel=False for NaN/inf input"
        )
    VX = np.ascontiguousarray(work[X_idx].T)
    VC = np.ascontiguousarray(work[C_idx].T)
    del work

    if block_size is None:
        block_size = min(n_X, max(64, (1 << 21) // n_X))
    block_size = int(min(max(1, int(block_size)), n_X))

    # -- 3. one pass per attribute (Algorithm 1) ----------------------------
    POS = np.empty((m, n_X), dtype=bool)
    hit = np.empty((n_X, m), dtype=np.float64)
    if sorted_kernel:
        rank_all = np.empty((m, n_X), dtype=np.int32)
        lo_all = np.empty((m, n_X), dtype=np.int32)
        hi_all = np.empty((m, n_X), dtype=np.int32)
        iota = np.arange(n_X, dtype=np.intp)
    for j in range(m):
        v, eps = VX[j], delta[j]
        if sorted_kernel:
            order = np.argsort(v, kind="stable")
            s = v[order]
            rank = np.empty(n_X, dtype=np.intp)
            rank[order] = iota
            lo, hi = _neighbour_interval(v, s, rank, eps)
            rank_all[j] = rank
            lo_all[j] = lo
            hi_all[j] = hi
            hit[:, j] = hi - lo
            POS[j] = ~_has_outside_neighbour_sorted(v, VC[j], eps)
        else:
            POS[j] = ~_has_outside_neighbour_dense(v, VC[j], eps, block_size)

    # -- 4. three-way inner regions (Def. 2, 3, 4) --------------------------
    NIB = ~POS
    NEB = NIB.all(axis=0)
    NPB = NIB & ~NEB
    del NIB

    # -- 5. blocked X x X pass: NOM (Eq. 9) and the Eq. (3) cardinalities ---
    gemm_dt = np.float32 if n_X < (1 << 24) else np.float64
    NPB_f = np.ascontiguousarray(NPB.T, dtype=gemm_dt)
    POS_f = np.ascontiguousarray(POS.T, dtype=gemm_dt)

    cnt_dt = np.uint8 if m <= 255 else (np.uint16 if m <= 65535 else np.uint32)
    cnt = np.empty((block_size, n_X), dtype=cnt_dt)
    buf1 = np.empty((block_size, n_X), dtype=bool)
    buf2 = np.empty((block_size, n_X), dtype=bool)
    fbuf = np.empty((block_size, n_X), dtype=gemm_dt)
    dbuf = None if sorted_kernel else np.empty((block_size, n_X), np.float64)

    neb_cnt = np.zeros(n_X, dtype=np.float64)
    npb_cnt = np.zeros((n_X, m), dtype=np.float64)
    pos_cnt = np.zeros((n_X, m), dtype=np.float64)

    for start in range(0, n_X, block_size):
        stop = min(start + block_size, n_X)
        b = stop - start
        c, a, t = cnt[:b], buf1[:b], buf2[:b]
        c.fill(0)

        for j in range(m):
            if sorted_kernel:
                r = rank_all[j]
                np.greater_equal(r, lo_all[j][start:stop, None], out=a)
                np.less(r, hi_all[j][start:stop, None], out=t)
                np.logical_and(a, t, out=a)
            else:
                v, d = VX[j], dbuf[:b]
                np.subtract(v[start:stop, None], v[None, :], out=d)
                np.abs(d, out=d)
                np.less_equal(d, delta[j], out=a)
                hit[start:stop, j] = np.count_nonzero(a, axis=1)
            c += a

        if k1 is not None:
            np.greater_equal(c, k1, out=a)
            np.logical_and(a, NEB, out=a)
            neb_cnt[start:stop] = np.count_nonzero(a, axis=1)
        if k2 is not None:
            np.less_equal(c, k2, out=a)
            np.copyto(fbuf[:b], a)
            npb_cnt[start:stop] = fbuf[:b] @ NPB_f
        if k3 is not None:
            np.less_equal(c, k3, out=a)
            np.copyto(fbuf[:b], a)
            pos_cnt[start:stop] = fbuf[:b] @ POS_f

    # -- 6. weights (Eq. 10) and the fused factor (Eq. 4 -> Eq. 5) ----------
    weight = 1 - np.sqrt(hit / n_X)
    ndf = neb_cnt[:, None] + pos_cnt + npb_cnt
    return np.mean((ndf / n_X) * weight, axis=1)


if __name__ == "__main__":
    # Running this module directly starts the standard benchmark in the sibling
    # runner (same CLI defaults: all 30 subsets, upper_tail_winsorized_std).
    from Run_asymmetric_robust import main

    raise SystemExit(main())

