"""
implementations/9_Fuzzy1/fuzzy_wncrod.py

Idea A -- Fuzzy 3WNCROD: fuzzification of the single-attribute neighborhood
relation ``RM_tem`` used by 3WNCROD.

Paper reference
---------------
X. Zhang, Z. Yuan, D. Miao, "Outlier Detection Using Three-Way Neighborhood
Characteristic Regions and Corresponding Fusion Measurement", IEEE TKDE, 2023.
Definitions 2-7 and Eq. (3)-(11) are followed exactly as in
``implementations/2_Running Time Optimised/wncrod_optimized.py``; the only
difference is that the crisp 0/1 neighborhood relation is replaced by a
graded (fuzzy) membership function.

What is fuzzified (Idea A)
--------------------------
The crisp paper relation for attribute ``j`` is

    (x, y) in nr_{c_j}   <=>   |x_j - y_j| <= eps_j ,   eps_j = std_j / lambda

for numerical attributes (``eps_j = 0`` for nominal / constant attributes,
i.e. plain equality).  Idea A replaces that indicator by a membership value

    mu_j(x, y) = K( |x_j - y_j| / eps_j )   in [0, 1]

with a trapezoidal kernel

    K(t) = 1                    , t <= a
    K(t) = (b - t) / (b - a)    , a < t < b
    K(t) = 0                    , t >= b

where ``t`` is the distance measured in units of the crisp radius ``eps_j``.
Equivalently, with the absolute radii ``r_flat = a * eps_j`` and
``r_zero = b * eps_j``:

    K(t) = 1                    , d <= r_flat
    K(t) = (r_zero - d) / (r_zero - r_flat) , r_flat < d < r_zero
    K(t) = 0                    , d >= r_zero

Special cases
-------------
* ``a == b``  ->  hard threshold ``K(t) = 1[t <= a]``.  With the default
  ``a = b = 1`` the membership is exactly the crisp paper relation, hence the
  fuzzy algorithm is a bit-for-bit drop-in replacement of
  ``WNCROD_optimized`` (see the module docstring of that file for the exactness
  argument; the same argument applies here because every comparison is made on
  the *float64* distance with the *float64* radius).
* ``eps_j = 0`` (nominal attribute, or numerical attribute with zero variance)
  -> equality membership ``mu_j(x, y) = 1[x_j == y_j]``.  A graded similarity
  for nominal attributes is Idea C and is deliberately **not** implemented here.

Fuzzy counterparts of the paper quantities
-------------------------------------------
===================================  ==========================================
paper (crisp)                        fuzzy counterpart used here
===================================  ==========================================
nr_{c_j}  (0/1 relation)             ``mu_j(x, y) = K(|x_j - y_j| / eps_j)``
POS_{nr_{c_j}}(X)                    ``POS_j(x) = 1 - beta_j(x)``
NIB_{nr_{c_j}}(X)                    ``NIB_j(x) = beta_j(x)``
NEB(X)                               ``NEB(x) = min_j beta_j(x)``
NPB_{nr_{c_j}}(X)                    ``NPB_j(x) = beta_j(x) - NEB(x)``
NOM(x, y) = m - |{j : (x,y) in r_j}|  ``NOM(x, y) = m - sum_j mu_j(x, y)``
|n_{c_j}(x) ∩ X|   (Eq. 10)          ``hit_j(x) = sum_{y in X} mu_j(x, y)``
===================================  ==========================================

with

    beta_j(x) = max_{y not in X} mu_j(x, y)

the fuzzy membership of "x has an outside neighbour in attribute j".  Because
``K`` is non-increasing in the distance, ``beta_j(x) = K(d_min / eps_j)`` where
``d_min`` is the distance from ``x_j`` to the nearest object outside ``X``; it is
computed in O(n log n) per attribute from the sorted outside values.

At the crisp limit (``a = b = 1``) every ``mu_j`` is 0/1, so ``beta_j`` is
0/1, ``POS_j`` is 0/1, ``NEB`` is 0/1 and ``NPB_j`` is 0/1 -- exactly the
crisp paper definitions.

Thresholds (Idea B is NOT implemented here)
--------------------------------------------
The paper thresholds ``d1 = m/3``, ``d2 = m/2``, ``d3 = 0.9 m`` on ``NOM``
are kept as **hard** comparisons on the continuous ``NOM`` of this module:

    NEB contribution : NOM(x, y) <= d1  and  y in NEB(X)
    NPB contribution : NOM(x, y) >= d2  and  y in NPB_j(X)
    POS contribution : NOM(x, y) >= d3  and  y in POS_j(X)

Softening those thresholds is Idea B and is out of scope for this stage.

Complexity
----------
``O(m |X|^2)`` for the graded pair pass plus ``O(m n log n)`` for the outside
neighbourhoods -- the same asymptotic cost as the crisp optimised baseline.
The implementation is fully vectorised (NumPy/BLAS), blocked over the rows of
``X`` so that peak memory stays at ``O(block * |X|)``.

Author: thesis implementation (Idea A).
"""

from __future__ import annotations

import numpy as np

__all__ = ["fuzzy_wncrod", "fuzzy_membership"]


# ---------------------------------------------------------------------------
#  kernel
# ---------------------------------------------------------------------------
def fuzzy_membership(distance, r_flat, r_zero, dtype=np.float32):
    """Trapezoidal membership of a distance.

    Parameters
    ----------
    distance : array_like
        Non-negative distances (any shape).
    r_flat : float
        Distance up to which the membership is exactly 1 (``a * eps``).
    r_zero : float
        Distance from which the membership is exactly 0 (``b * eps``).
    dtype : numpy dtype, optional
        dtype of the returned membership values.

    Returns
    -------
    mu : ndarray
        Membership values in ``[0, 1]`` with the shape of ``distance``.

    Notes
    -----
    ``r_flat == r_zero`` degenerates to the hard indicator ``1[d <= r_flat]``
    (the crisp paper relation when ``r_flat = r_zero = eps``).  The comparisons
    are performed on the float64 distance against the float64 radius, so the
    crisp limit is exact (no floating point boundary flips).
    """
    d = np.asarray(distance, dtype=np.float64)
    if r_zero <= r_flat:
        return np.less_equal(d, r_flat).astype(dtype)
    mu = (r_zero - d) / (r_zero - r_flat)
    np.clip(mu, 0.0, 1.0, out=mu)
    return mu.astype(dtype, copy=False)


# ---------------------------------------------------------------------------
#  outside-neighbourhood distance
# ---------------------------------------------------------------------------
def _nearest_outside_distance(v, out_vals):
    """Distance from every value in ``v`` to the nearest value in ``out_vals``.

    ``out_vals`` is sorted internally.  Only the two bracketing values of the
    sorted outside array can be the nearest ones, so the cost is
    ``O(n log n)`` per attribute.

    Returns
    -------
    dmin : ndarray, shape (len(v),)
        ``inf`` when ``out_vals`` is empty.
    """
    v = np.asarray(v, dtype=np.float64)
    if out_vals.size == 0:
        return np.full(v.shape, np.inf, dtype=np.float64)

    s = np.sort(np.asarray(out_vals, dtype=np.float64))
    pos = np.searchsorted(s, v, side="left")
    up = np.minimum(pos, s.size - 1)
    dn = np.maximum(pos - 1, 0)
    dmin = np.abs(v - s[up])
    np.minimum(dmin, np.abs(v - s[dn]), out=dmin)
    return dmin


# ---------------------------------------------------------------------------
#  main routine
# ---------------------------------------------------------------------------
def fuzzy_wncrod(
    data,
    X_tem,
    lammda,
    a: float = 1.0,
    b: float = 1.0,
    block_size: int | None = None,
    dtype=np.float32,
):
    """Fuzzy multiple neighborhood outlier factor ``MNOF^X(x)`` for every x in X.

    Parameters
    ----------
    data : (n, m) array_like
        Condition data without decisions.  Numerical attributes are normalised
        into ``[0, 1]`` (Eq. 6) by ``data_loaders``; nominal attributes are
        integer codes kept unchanged.  Exactly as in the crisp baseline, a
        column counts as numerical iff ``np.all(data <= 1.0, axis=0)``.
    X_tem : (|X|,) integer array, or (n,) bool mask
        Indices of the selected condition subdata ``X`` (as returned by
        ``data_loaders.load_subset``).  Integer indices must be unique.
    lammda : float
        Radius adjustment ``lambda`` of Eq. (8); ``eps_j = std_j / lammda``.
    a : float, optional
        Lower break point of the trapezoidal kernel, in units of ``eps_j``.
        ``a = 1`` keeps the crisp plateau up to the paper radius.
    b : float, optional
        Upper break point of the trapezoidal kernel, in units of ``eps_j``.
        Must satisfy ``b >= a``.  ``b = a`` gives a hard threshold.
    block_size : int, optional
        Number of ``X`` rows handled per block in the ``O(m |X|^2)`` pass.
        Default: about 2M entries per block (cache friendly).
    dtype : numpy dtype, optional
        Precision of the Eq. (3) cardinalities (BLAS products).  ``np.float32``
        (default) mirrors the crisp optimised baseline; both precisions are
        exact at the crisp limit because the masks and the region vectors are
        0/1 there.

    Returns
    -------
    MNOF : (|X|,) float64
        The fuzzy multiple neighborhood outlier factor of every object of
        ``X``, in the order of ``X_tem``.

    Notes
    -----
    With ``a = b = 1`` the result is bit-for-bit identical to
    ``WNCROD_optimized(data, X_tem, lammda)``; see ``run_fuzzy1.py
    --verify-crisp`` for a runtime check.
    """
    # -- 0. validation ------------------------------------------------------
    lammda = float(lammda)
    a = float(a)
    b = float(b)
    if not lammda > 0:
        raise ValueError("lammda must be positive")
    if not (a > 0 and b >= a):
        raise ValueError(f"require 0 < a <= b (got a={a}, b={b})")
    if dtype not in (np.float32, np.float64):
        raise ValueError("dtype must be np.float32 or np.float64")

    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("data must be a 2-D (samples x attributes) array")
    n, m = data.shape
    if m == 0:
        raise ValueError("data must have at least one attribute")

    # -- 1. the concept X ---------------------------------------------------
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
    C_idx = np.flatnonzero(~in_X)                 # complement of X

    # -- 2. radii (Eq. 8) and the NOM thresholds (Eq. 11) -------------------
    D1, D2, D3 = m / 3, m / 2, 0.9 * m
    delta = np.zeros(m)
    ID = np.all(data <= 1.0, axis=0)              # numerical attributes
    if ID.any():
        delta[ID] = np.std(data[:, ID], axis=0) / lammda

    r_flat = a * delta                            # plateau radius  (K = 1)
    r_zero = b * delta                            # cut-off radius   (K = 0)
    zero_radius = (r_flat <= 0.0) & (r_zero <= 0.0)   # nominal / zero variance
    hard_radius = (~zero_radius) & (r_zero <= r_flat)  # a == b  ->  indicator

    # -- 3. attribute-major float64 working copies ---------------------------
    work = np.ascontiguousarray(data, dtype=np.float64)
    VX = np.ascontiguousarray(work[X_idx].T)     # (m, |X|)
    VC = np.ascontiguousarray(work[C_idx].T)     # (m, |¬X|)
    del work

    # -- 4. outside neighbourhoods -> beta, POS, NEB, NPB --------------------
    beta = np.empty((n_X, m), dtype=np.float64)
    for j in range(m):
        dmin = _nearest_outside_distance(VX[j], VC[j])
        if zero_radius[j]:
            # equality membership: 1 iff an outside object shares the value
            beta[:, j] = np.less_equal(dmin, 0.0).astype(np.float64)
        else:
            beta[:, j] = fuzzy_membership(dmin, r_flat[j], r_zero[j], np.float64)

    POS = 1.0 - beta                              # POS_{nr_{c_j}}(X), fuzzy
    NEB = beta.min(axis=1)                       # NEB(X), fuzzy
    NPB = beta - NEB[:, None]                    # NPB_{nr_{c_j}}(X), fuzzy

    # -- 5. blocked X x X pass: NOM and the Eq. (3) cardinalities -------------
    if block_size is None:
        block_size = min(n_X, max(64, (1 << 21) // n_X))
    block_size = int(min(max(1, int(block_size)), n_X))

    POS_f = np.ascontiguousarray(POS, dtype=dtype)   # (|X|, m)
    NPB_f = np.ascontiguousarray(NPB, dtype=dtype)   # (|X|, m)
    NEB_f = np.ascontiguousarray(NEB, dtype=dtype)   # (|X|,)

    cnt = np.empty((block_size, n_X), dtype=np.float64)
    dbuf = np.empty((block_size, n_X), dtype=np.float64)
    mbuf = np.empty((block_size, n_X), dtype=np.float64)
    ebuf = np.empty((block_size, n_X), dtype=bool)
    hit = np.empty((n_X, m), dtype=np.float64)

    neb_cnt = np.zeros(n_X, dtype=np.float64)       # |NEB^X(x)|
    npb_cnt = np.zeros((n_X, m), dtype=np.float64)  # |NPB^X_{nr_{c_j}}(x)|
    pos_cnt = np.zeros((n_X, m), dtype=np.float64)  # |POS^X_{nr_{c_j}}(x)|

    for start in range(0, n_X, block_size):
        stop = min(start + block_size, n_X)
        bsz = stop - start
        c = cnt[:bsz]
        d = dbuf[:bsz]
        mu = mbuf[:bsz]
        eq = ebuf[:bsz]
        c.fill(0.0)

        for j in range(m):
            vx = VX[j]
            if zero_radius[j]:
                # nominal / zero variance: exact equality membership
                np.equal(vx[start:stop, None], vx[None, :], out=eq)
                np.copyto(mu, eq)
            else:
                np.subtract(vx[start:stop, None], vx[None, :], out=d)
                np.abs(d, out=d)
                if hard_radius[j]:
                    np.less_equal(d, r_flat[j], out=eq)
                    np.copyto(mu, eq)
                else:
                    # K(t) = clip((r_zero - d) / (r_zero - r_flat), 0, 1)
                    np.subtract(r_zero[j], d, out=mu)
                    mu /= (r_zero[j] - r_flat[j])
                    np.clip(mu, 0.0, 1.0, out=mu)
            c += mu
            hit[start:stop, j] = mu.sum(axis=1, dtype=np.float64)

        # NOM = m - sum_j mu_j   (continuous here, thresholds stay hard)
        nom = m - c

        # Eq. (3): three-way neighborhood characteristic regions of x
        mask1 = np.less_equal(nom, D1)              # NOM <= d1
        mask2 = np.greater_equal(nom, D2)           # NOM >= d2
        mask3 = np.greater_equal(nom, D3)           # NOM >= d3

        f1 = mask1.astype(dtype, copy=False)
        f2 = mask2.astype(dtype, copy=False)
        f3 = mask3.astype(dtype, copy=False)

        neb_cnt[start:stop] = f1 @ NEB_f
        npb_cnt[start:stop] = f2 @ NPB_f
        pos_cnt[start:stop] = f3 @ POS_f

    # -- 6. weights (Eq. 10) and the fused factor (Eq. 4 -> Eq. 5) ----------
    weight = 1 - np.sqrt(hit / n_X)                 # m * omega^X_{nr_{c_j}}(x)
    ndf = neb_cnt[:, None] + pos_cnt + npb_cnt      # numerator of Eq. (4)
    return np.mean((ndf / n_X) * weight, axis=1)    # Eq. (5), the 1/m of Eq. 10)
