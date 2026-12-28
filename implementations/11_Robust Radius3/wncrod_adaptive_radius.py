# ---------------------------------------------------------------------------
#  3WNCROD -- optimised multiple neighborhood outlier factor (MNOF)
#              with inflation-gated adaptive neighbourhood radii
#
#  X. Zhang, Z. Yuan, D. Miao, "Outlier Detection Using Three-Way
#  Neighborhood Characteristic Regions and Corresponding Fusion Measurement",
#  IEEE TKDE, 2023.  (Definitions 2-7, Eq. (3)-(11), Algorithm 1 and Algorithm 2)
#
#  Adaptive radius idea (Route 1 of 4.2_robust_radius_evaluation_and_roadmap.md):
#  For each numerical attribute j, compute the std-to-robust-scale inflation
#  ratio r_j = std_j / robust_scale_j.  Only attributes whose inflation ratio
#  exceeds a threshold tau (or proportionally via log-shrinkage) switch to the
#  robust safe-MAD scale; non-inflated attributes retain ordinary std.
# ---------------------------------------------------------------------------
"""Vectorised 3WNCROD with inflation-gated adaptive neighbourhood radii."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

__all__ = [
    "MAD_NORMAL_CONSISTENCY_FACTOR",
    "IQR_NORMAL_CONSISTENCY_FACTOR",
    "GateMode",
    "ScaleSource",
    "AdaptiveScaleResult",
    "compute_adaptive_scales",
    "WNCROD_adaptive_radius",
]

MAD_NORMAL_CONSISTENCY_FACTOR: Final[float] = 1.482602218505602
IQR_NORMAL_CONSISTENCY_FACTOR: Final[float] = 0.741303
GateMode = Literal["gated", "shrinkage"]
ScaleSource = Literal[
    "std",
    "gated_mad",
    "gated_iqr",
    "gated_winsorized_std",
    "shrinkage",
    "zero",
]


@dataclass(frozen=True)
class AdaptiveScaleResult:
    """Per-attribute adaptive scales and gating diagnostics."""

    scales: np.ndarray
    sources: tuple[ScaleSource, ...]
    inflation_ratios: np.ndarray
    blend_weights: np.ndarray
    numeric_mask: np.ndarray


def _validate_alpha(alpha: float) -> float:
    """Validate and return the symmetric Winsor tail fraction."""
    value = float(alpha)
    if not np.isfinite(value) or not 0.0 < value < 0.5:
        raise ValueError(f"alpha must satisfy 0 < alpha < 0.5; got {alpha!r}")
    return value


def _validate_tau(tau: float) -> float:
    """Validate and return the inflation-gating threshold tau."""
    value = float(tau)
    if not np.isfinite(value) or value <= 1.0:
        raise ValueError(f"tau must be finite and > 1.0; got {tau!r}")
    return value


def _validate_gate_mode(gate_mode: str) -> GateMode:
    """Validate and return the adaptive gating mode."""
    if gate_mode not in ("gated", "shrinkage"):
        raise ValueError(
            f"gate_mode must be 'gated' or 'shrinkage'; got {gate_mode!r}"
        )
    return gate_mode  # type: ignore[return-value]


def _safe_mad_column_scale(column: np.ndarray, alpha: float) -> tuple[float, str]:
    """Compute the safe-MAD scale (MAD -> IQR -> Winsorized std -> zero) for 1-D data."""
    center = float(np.median(column))
    raw_mad = float(np.median(np.abs(column - center)))
    mad_scale = MAD_NORMAL_CONSISTENCY_FACTOR * raw_mad
    if mad_scale != 0.0:
        return mad_scale, "mad"

    q25, q75 = np.quantile(column, [0.25, 0.75], method="linear")
    iqr_scale = IQR_NORMAL_CONSISTENCY_FACTOR * float(q75 - q25)
    if iqr_scale != 0.0:
        return iqr_scale, "iqr"

    lower, upper = np.quantile(column, [alpha, 1.0 - alpha], method="linear")
    winsorized = np.clip(column, lower, upper)
    if float(np.ptp(winsorized)) != 0.0:
        winsor_scale = float(np.std(winsorized, ddof=0))
        if winsor_scale != 0.0:
            return winsor_scale, "winsorized_std"

    return 0.0, "zero"


def compute_adaptive_scales(
    data: np.ndarray,
    tau: float = 3.0,
    alpha: float = 0.05,
    gate_mode: GateMode = "gated",
) -> AdaptiveScaleResult:
    """Compute inflation-gated adaptive scales for every numerical attribute.

    The numerical-attribute heuristic matches the baseline and optimised
    implementations: a column is numerical iff all its entries are <= 1.

    For each numerical column ``j``:
    1. Compute ordinary population standard deviation ``std_j``.
    2. Compute the robust safe-MAD scale ``robust_j`` (MAD -> IQR -> Winsorized std).
    3. Compute the inflation ratio ``r_j = std_j / robust_j`` (when both > 0).
    4. In ``"gated"`` mode: use ``robust_j`` iff ``r_j > tau``, otherwise keep ``std_j``.
       In ``"shrinkage"`` mode: blend ``(1 - w_j) * std_j + w_j * robust_j`` with
       ``w_j = clip(log(r_j) / log(tau), 0, 1)`` for ``r_j > 1``.
    """
    array = np.asarray(data)
    if array.ndim != 2:
        raise ValueError("data must be a 2-D (samples x attributes) array")
    if array.shape[1] == 0:
        raise ValueError("data must have at least one attribute")

    tau_value = _validate_tau(tau)
    alpha_value = _validate_alpha(alpha)
    mode_value = _validate_gate_mode(gate_mode)

    m = array.shape[1]
    scales = np.zeros(m, dtype=np.float64)
    inflation_ratios = np.ones(m, dtype=np.float64)
    blend_weights = np.zeros(m, dtype=np.float64)
    numeric_mask = np.all(array <= 1, axis=0)
    sources: list[ScaleSource] = []

    log_tau = float(np.log(tau_value))

    for col_idx in np.flatnonzero(numeric_mask):
        column = np.asarray(array[:, col_idx], dtype=np.float64)
        if float(np.ptp(column)) == 0.0:
            scales[col_idx] = 0.0
            inflation_ratios[col_idx] = 1.0
            blend_weights[col_idx] = 0.0
            sources.append("zero")
            continue

        std_scale = float(np.std(column, ddof=0))
        if std_scale == 0.0:
            scales[col_idx] = 0.0
            inflation_ratios[col_idx] = 1.0
            blend_weights[col_idx] = 0.0
            sources.append("zero")
            continue

        robust_scale, robust_source = _safe_mad_column_scale(column, alpha_value)
        if robust_scale == 0.0:
            scales[col_idx] = std_scale
            inflation_ratios[col_idx] = 1.0
            blend_weights[col_idx] = 0.0
            sources.append("std")
            continue

        ratio = std_scale / robust_scale
        inflation_ratios[col_idx] = ratio

        if mode_value == "gated":
            if ratio > tau_value:
                scales[col_idx] = robust_scale
                blend_weights[col_idx] = 1.0
                sources.append(f"gated_{robust_source}")  # type: ignore[arg-type]
            else:
                scales[col_idx] = std_scale
                blend_weights[col_idx] = 0.0
                sources.append("std")
        else:
            if ratio <= 1.0:
                weight = 0.0
            else:
                weight = float(np.clip(np.log(ratio) / log_tau, 0.0, 1.0))
            scales[col_idx] = (1.0 - weight) * std_scale + weight * robust_scale
            blend_weights[col_idx] = weight
            sources.append("shrinkage" if weight > 0.0 else "std")

    return AdaptiveScaleResult(
        scales=scales,
        sources=tuple(sources),
        inflation_ratios=inflation_ratios,
        blend_weights=blend_weights,
        numeric_mask=numeric_mask,
    )


# ---------------------------------------------------------------------------
#  single-attribute neighborhood characterisation
# ---------------------------------------------------------------------------
def _neighbour_interval(x, s, rank, eps):
    """Neighborhood ``n_{c_j}(x)`` as an interval of the sorted value order."""
    k = x.size
    if not eps >= 0:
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
def WNCROD_adaptive_radius(
    data: np.ndarray,
    X_tem: np.ndarray,
    lammda: float,
    block_size: int | None = None,
    sorted_kernel: bool = True,
    *,
    tau: float = 3.0,
    alpha: float = 0.05,
    gate_mode: GateMode = "gated",
    precomputed_scales: np.ndarray | None = None,
) -> np.ndarray:
    """Multiple neighborhood outlier factor with inflation-gated adaptive radii."""
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("data must be a 2-D (samples x attributes) array")
    n, m = data.shape
    if m == 0:
        raise ValueError("data must have at least one attribute")

    tau_value = _validate_tau(tau)
    alpha_value = _validate_alpha(alpha)
    mode_value = _validate_gate_mode(gate_mode)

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
        scales = compute_adaptive_scales(
            data,
            tau=tau_value,
            alpha=alpha_value,
            gate_mode=mode_value,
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
