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

with a **symmetric trapezoidal kernel centred on the crisp radius** (the
``K_gamma`` kernel of the feasibility report, ``Idea's/3_fuzzy_3wncrod_feasibility.md``):

    K_gamma(t) = 1                          , t <= 1 - gamma
    K_gamma(t) = (1 + gamma - t) / (2 gamma), 1 - gamma < t < 1 + gamma
    K_gamma(t) = 0                          , t >= 1 + gamma

with ``gamma in [0, 1)``.  In absolute radii:

    r_flat = (1 - gamma) * eps_j      (plateau, membership 1)
    r_zero = (1 + gamma) * eps_j      (cut-off,  membership 0)

Why the kernel must be symmetric around ``eps_j`` (root-cause of the earlier
weak results)
--------------------------------------------------------------------------
The first implementation used an *asymmetric* trapezoid ``a = 1, b = 2``: the
membership stayed at 1 on the whole crisp radius and then decayed up to
``2 eps_j``.  Measured with the diagnostic probe on the delivered code this

* **inflated the neighborhood**: the mean per-pair neighbourhood count grew
  from 4.66 (crisp) to 5.88 on W1 at lambda = 2 and from 4.16 to 4.92 on A1 at
  lambda = 1, i.e. objects were counted as neighbours on attributes where the
  paper says they are not;
* **collapsed the three-way structure**: the share of NEB objects jumped from
  0.00 (crisp) to 0.83 on W1 at lambda = 2 while the share of NPB objects
  collapsed from 0.88 to 0.15 -- the characteristic regions of the paper
  stopped being the regions that the algorithm is about;
* **degraded the detection quality**: mean AP fell from 0.776 (crisp baseline)
  to 0.734 and several subsets lost 0.05-0.12 AP against the paper.

With the symmetric kernel the neighbourhood count is preserved (4.93 vs 4.66
crisp on W1, lambda = 2) and the POS / NPB / NEB shares stay close to the
crisp ones, which restores -- and on several subsets slightly exceeds -- the
paper's AP / ROC.  Symmetry is therefore not a cosmetic choice: it is the
condition under which fuzzification does *not* change the cardinality of the
relation it is supposed to soften.

``gamma = 0`` is the exact crisp limit: ``r_flat = r_zero = eps_j`` and the
membership degenerates to the hard indicator ``1[d <= eps_j]``, so the output
is bit-for-bit identical to ``WNCROD_optimized``.

Special cases
-------------
* ``gamma = 0``  ->  hard threshold ``K(t) = 1[t <= 1]`` (exact crisp paper
  relation, bit-for-bit identical to ``WNCROD_optimized``).
* ``eps_j = 0`` (nominal attribute, or numerical attribute with zero variance)
  -> equality membership ``mu_j(x, y) = 1[x_j == y_j]``.  A graded similarity
  for nominal attributes is Idea C and is deliberately **not** implemented here.
* legacy asymmetric kernels ``(a, b)`` can still be requested explicitly
  (``a=1, b=2`` reproduces the old, inflated behaviour); they are kept only
  for reproducibility of the earlier experiments and are **not** the default.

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

At the crisp limit (``gamma = 0``) every ``mu_j`` is 0/1, so ``beta_j`` is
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
Because ``NOM`` is integral in the crisp case, the float comparisons above are
exactly equivalent to the integer cut-offs ``k1, k2, k3`` used by the crisp
optimised baseline (see ``wncrod_optimized.py``), so the crisp limit stays
bit-for-bit exact.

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
        Distance up to which the membership is exactly 1.
    r_zero : float
        Distance from which the membership is exactly 0.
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
#  kernel radii
# ---------------------------------------------------------------------------
def _resolve_radii(delta, gamma, legacy_a, legacy_b):
    """Returns ``(r_flat, r_zero, hard_kernel)`` for the requested kernel.

    ``gamma`` defines the symmetric kernel ``r_flat = (1-gamma) delta``,
    ``r_zero = (1+gamma) delta``.  The legacy asymmetric pair ``(a, b)``
    overrides it when given.
    """
    if legacy_a is not None or legacy_b is not None:
        if legacy_a is None or legacy_b is None:
            raise ValueError("legacy kernel needs both a and b")
        a = float(legacy_a)
        b = float(legacy_b)
        if not (a > 0 and b >= a):
            raise ValueError(f"require 0 < a <= b (got a={a}, b={b})")
        r_flat = a * delta
        r_zero = b * delta
    else:
        g = float(gamma)
        if not (0.0 <= g < 1.0):
            raise ValueError(f"require 0 <= gamma < 1 (got gamma={g})")
        r_flat = (1.0 - g) * delta
        r_zero = (1.0 + g) * delta

    hard = bool(np.all(r_zero <= r_flat))
    return r_flat, r_zero, hard


# ---------------------------------------------------------------------------
#  main routine
# ---------------------------------------------------------------------------
def fuzzy_wncrod(
    data,
    X_tem,
    lammda,
    gamma: float = 0.5,
    a: float | None = None,
    b: float | None = None,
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
    gamma : float, optional
        Symmetric kernel width in ``[0, 1)``.  The membership is 1 up to
        ``(1 - gamma) eps_j`` and decays linearly to 0 at ``(1 + gamma) eps_j``.
        ``gamma = 0`` is the exact crisp limit.  Default: ``0.5``.
    a, b : float, optional
        Legacy asymmetric kernel break points in units of ``eps_j``
        (``r_flat = a eps_j``, ``r_zero = b eps_j``).  When given they override
        ``gamma``.  Kept only for reproducibility of the earlier experiments;
        ``a = 1, b = 2`` reproduces the inflated neighbourhood of the first
        implementation.
    block_size : int, optional
        Number of ``X`` rows handled per block in the ``O(m |X|^2)`` pass.
        Default: about 2M entries per block (cache friendly).
    dtype : numpy dtype, optional
        Precision of the pair pass and of the Eq. (3) cardinalities (BLAS
        products).  ``np.float32`` (default) is roughly twice as fast as
        ``np.float64``; the crisp limit is evaluated in float64 internally so
        that it stays bit-for-bit exact.

    Returns
    -------
    MNOF : (|X|,) float64
        The fuzzy multiple neighborhood outlier factor of every object of
        ``X``, in the order of ``X_tem``.

    Notes
    -----
    With ``gamma = 0`` the result is bit-for-bit identical to
    ``WNCROD_optimized(data, X_tem, lammda)``; see ``run_fuzzy1.py
    --verify-crisp`` for a runtime check.
    """
    # -- 0. validation ------------------------------------------------------
    lammda = float(lammda)
    if not lammda > 0:
        raise ValueError("lammda must be positive")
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

    # -- 2. radii (Eq. 8), kernel radii and the NOM thresholds (Eq. 11) -----
    D1, D2, D3 = m / 3, m / 2, 0.9 * m
    delta = np.zeros(m)
    ID = np.all(data <= 1.0, axis=0)              # numerical attributes
    if ID.any():
        delta[ID] = np.std(data[:, ID], axis=0) / lammda

    r_flat, r_zero, hard_kernel = _resolve_radii(delta, gamma, a, b)
    zero_radius = (r_flat <= 0.0) & (r_zero <= 0.0)   # nominal / zero variance
    # a numeric attribute with zero variance also collapses to equality
    hard_radius = (~zero_radius) & (r_zero <= r_flat)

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

    # The crisp limit is evaluated in float64 so that it stays bit-for-bit
    # identical to the crisp baseline; the graded kernel may use float32.
    # The legacy asymmetric kernel also stays in float64 so that it reproduces
    # the outputs of the first implementation exactly.
    legacy_mode = a is not None or b is not None
    crisp_mode = bool(hard_kernel and np.all(r_zero == r_flat))
    pair_dtype = np.float64 if (crisp_mode or legacy_mode) else dtype

    POS_f = np.ascontiguousarray(POS, dtype=dtype)   # (|X|, m)
    NPB_f = np.ascontiguousarray(NPB, dtype=dtype)   # (|X|, m)
    NEB_f = np.ascontiguousarray(NEB, dtype=dtype)   # (|X|,)

    cnt = np.empty((block_size, n_X), dtype=np.float64)
    dbuf = np.empty((block_size, n_X), dtype=pair_dtype)
    mbuf = np.empty((block_size, n_X), dtype=pair_dtype)
    ebuf = np.empty((block_size, n_X), dtype=bool)
    hit = np.empty((n_X, m), dtype=np.float64)

    neb_cnt = np.zeros(n_X, dtype=np.float64)       # |NEB^X(x)|
    npb_cnt = np.zeros((n_X, m), dtype=np.float64)  # |NPB^X_{nr_{c_j}}(x)|
    pos_cnt = np.zeros((n_X, m), dtype=np.float64)  # |POS^X_{nr_{c_j}}(x)|

    # float32 view of the attribute values for the graded pair pass
    VX_p = VX.astype(pair_dtype, copy=False) if pair_dtype != np.float64 else VX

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
                if pair_dtype == np.float64:
                    vx_p = vx
                else:
                    vx_p = VX_p[j]
                np.subtract(vx_p[start:stop, None], vx_p[None, :], out=d)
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
