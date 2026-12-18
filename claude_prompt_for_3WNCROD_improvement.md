# Task: Fix the subspace-outlier weakness of 3WNCROD

## Context
3WNCROD (Zhang, Yuan, Miao, IEEE TKDE, doi:10.1109/TKDE.2023.3312108) is a three-way neighborhood-based outlier detector: per-attribute 1-D neighborhoods (radius δ_j, Eq. 8) → POS/NIB per attribute → NEB/NPB → fusion into a single MNOF score via NOM.

**Known weakness:** neighborhoods are computed independently for each single attribute, so the algorithm cannot detect **subspace outliers** — points that look normal on every single feature but are anomalous in a *combination* of features.

## Step 1 — Read the code
- `implementations/9_Robust Radius1/wncrod_optimized.py` — current vectorized core (its docstring maps paper symbols → code names)
- `implementations/10_Robust Radius2/wncrod_safe_mad.py` — latest robust-radius variant
- `baseline/Code/WNCROD.py` — original paper implementation
- `README.md` — benchmark pipeline (30 subsets, AP / ROC-AUC, runtimes)

## Step 2 — Propose and assess ideas
Propose **5–8 concrete ideas** for adding subspace-outlier detection. For each idea:
1. **Plain-language explanation** — what it is and how it catches subspace outliers (write this part in simple Persian).
2. **Integration** — how it plugs into the existing POS/NIB/NEB/NPB/NOM/MNOF machinery (cite equations / variable names).
3. **Feasibility verdict** — can it really catch subspace outliers? Evidence, strengths, weaknesses, and how to validate it (datasets, metrics).
4. **Complexity impact** — estimated runtime/memory overhead, plus concrete mitigations if it grows (sampling, caching, approximate neighborhoods, candidate pre-filtering, vectorization, early stopping).

### Hard constraints (apply to every idea)
- **No regression:** everything the current algorithm detects must still be detected; the new capability must be purely additive (score extension/fusion, never a replacement).
- **Runtime:** current average is ≈150 s per dataset on my machine. Keep total overhead modest (target ≤2×). If an idea improves accuracy but blows up runtime, you must also show how to bring the cost back down without losing the gained performance.
- **Mutual Information:** separately analyze my raw idea — how could MI (feature–feature or subspace relevance) be used to discover or weight anomalous feature subsets, and is it feasible under the constraints above?
- One idea alone may not be enough: close with a recommended **combination** of ideas that together solve the weakness within budget, plus an implementation priority order.

## Deliverable
One Markdown report written in **simple Persian (Farsi)** with technical terms kept in English, containing:
- one section per idea,
- a comparison table (subspace capability | no-regression safety | runtime overhead | implementation effort),
- the MI feasibility analysis,
- the final recommended combination + implementation order.

This is an analysis task: do not modify the code; deliver only the report. If available, follow the scientific-brainstorming → scientific-critical-thinking → literature-review → scientific-writing workflow.