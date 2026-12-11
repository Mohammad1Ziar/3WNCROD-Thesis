"""
implementations/9_Fuzzy1/run_fuzzy1.py

Runner for Idea A (fuzzy 3WNCROD) -- fuzzification of the single-attribute
neighborhood relation ``RM_tem``.

The script uses the repository modules

* ``data_loaders.load_subset``      (subset construction + normalisation)
* ``evaluators.evaluate_predictions`` (ROC AUC / AP / running time)

and writes every artefact to ``result/9_Fuzzy1`` by default.

Typical manual usage (PowerShell, from the repository root)
-----------------------------------------------------------
    # one dataset family, default kernel a=1, b=2, full lambda grid
    .\\.venv\\Scripts\\python.exe implementations\\9_Fuzzy1\\run_fuzzy1.py --datasets MA

    # several families at once
    .\\.venv\\Scripts\\python.exe implementations\\9_Fuzzy1\\run_fuzzy1.py --datasets A MA TH W

    # explicit subsets and a coarse lambda grid
    .\\.venv\\Scripts\\python.exe implementations\\9_Fuzzy1\\run_fuzzy1.py --datasets A1 MA2 TH3 --lambdas 0.5:0.5:2.0

    # kernel sensitivity sweep (cross product of a-grid and b-grid)
    .\\.venv\\Scripts\\python.exe implementations\\9_Fuzzy1\\run_fuzzy1.py --datasets A --a-grid 0.5 1.0 --b-grid 1.0 2.0

    # crisp limit (a = b = 1) and equality check against the crisp baseline
    .\\.venv\\Scripts\\python.exe implementations\\9_Fuzzy1\\run_fuzzy1.py --datasets A --a 1 --b 1 --verify-crisp

    # show the dataset -> subset mapping without running anything
    .\\.venv\\Scripts\\python.exe implementations\\9_Fuzzy1\\run_fuzzy1.py --list-datasets

Outputs (in ``result/9_Fuzzy1``)
--------------------------------
* ``Table1_Performance_Comparison.csv``  -- best AP / ROC per subset vs. paper
* ``Table2_RunningTime_Comparison.csv``  -- running times per subset
* ``fuzzy1_curves.csv``                  -- every (subset, a, b, lambda) run
* ``fuzzy1_config.json``                 -- configuration of the run
* ``Scores/``                            -- optional raw scores (--save-scores)

Author: thesis implementation (Idea A).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
#  project layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loaders import load_subset, SUBSET_REGISTRY  # noqa: E402
from evaluators import evaluate_predictions  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuzzy_wncrod import fuzzy_wncrod  # noqa: E402

DEFAULT_RESULT_DIR = PROJECT_ROOT / "result" / "9_Fuzzy1"

# ---------------------------------------------------------------------------
#  dataset families -> registry subsets
# ---------------------------------------------------------------------------
FAMILY_BY_CODE: Dict[str, str] = {
    "A": "Annthyroid",
    "C": "CreditA",
    "G": "German",
    "H": "Heart",
    "L": "Lymphography",
    "MA": "Mammography",
    "M": "Mushroom",
    "MU": "Musk",
    "TH": "Thyroid",
    "W": "Wdbc",
}
CODE_BY_FAMILY: Dict[str, str] = {v: k for k, v in FAMILY_BY_CODE.items()}

DEFAULT_LAMBDAS: List[float] = [round(0.1 * i, 1) for i in range(1, 21)]


# ---------------------------------------------------------------------------
#  helpers
# ---------------------------------------------------------------------------
def _load_paper_reference() -> Dict[str, Dict[str, float]]:
    """Loads the paper reference table (ROC / AP / time) if it is available."""
    ref_path = PROJECT_ROOT / "implementations" / "1_reproduction" / "paper_reference.py"
    if not ref_path.exists():
        return {}
    spec = importlib.util.spec_from_file_location("fuzzy1_paper_reference", ref_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return dict(getattr(module, "PAPER_3WNCROD_RESULTS", {}))


def _load_crisp_baseline():
    """Loads ``WNCROD_optimized`` from the optimised baseline implementation."""
    path = PROJECT_ROOT / "implementations" / "2_Running Time Optimised" / "wncrod_optimized.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("fuzzy1_wncrod_optimized", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return getattr(module, "WNCROD_optimized", None)


def resolve_subsets(tokens: Sequence[str]) -> List[str]:
    """Maps CLI tokens (family codes and/or explicit subset names) to subsets.

    Family codes: A, C, G, H, L, MA, M, MU, TH, W.
    Explicit subsets: A1, A2, ..., W3.
    The token ``all`` selects every subset of the registry.
    """
    resolved: List[str] = []
    unknown: List[str] = []

    for raw in tokens:
        token = raw.strip().upper()
        if not token:
            continue
        if token == "ALL":
            resolved.extend(SUBSET_REGISTRY.keys())
            continue
        if token in FAMILY_BY_CODE:
            family = FAMILY_BY_CODE[token]
            resolved.extend(
                name for name, spec in SUBSET_REGISTRY.items() if spec.get("family") == family
            )
            continue
        if token in SUBSET_REGISTRY:
            resolved.append(token)
            continue
        unknown.append(raw)

    if unknown:
        raise SystemExit(
            f"Unknown dataset token(s): {', '.join(unknown)}. "
            f"Use family codes {sorted(FAMILY_BY_CODE)} or subset names "
            f"{sorted(SUBSET_REGISTRY)} (or 'all')."
        )

    # keep registry order, drop duplicates
    ordered = [name for name in SUBSET_REGISTRY if name in set(resolved)]
    if not ordered:
        raise SystemExit("No dataset selected.")
    return ordered


def parse_lambdas(spec: str) -> List[float]:
    """Parses ``start:step:stop`` or a comma separated list of lambdas."""
    spec = spec.strip()
    if not spec:
        return list(DEFAULT_LAMBDAS)

    if ":" in spec:
        parts = spec.split(":")
        if len(parts) != 3:
            raise SystemExit(f"Invalid --lambdas '{spec}'. Expected 'start:step:stop'.")
        try:
            start, step, stop = (float(p) for p in parts)
        except ValueError:
            raise SystemExit(f"Invalid --lambdas '{spec}'. All three values must be numeric.")
        if step <= 0 or stop < start:
            raise SystemExit(f"Invalid --lambdas '{spec}'. Need step > 0 and stop >= start.")
        count = int(np.floor((stop - start) / step + 1e-9)) + 1
        return [round(start + step * i, 10) for i in range(count)]

    try:
        values = [float(p) for p in spec.replace(";", ",").split(",") if p.strip()]
    except ValueError:
        raise SystemExit(f"Invalid --lambdas '{spec}'. Expected numbers.")
    if not values:
        raise SystemExit(f"Invalid --lambdas '{spec}'. Empty list.")
    return values


def parse_grid(values: Sequence[float], label: str) -> List[float]:
    """Normalises a grid of kernel parameters (sorted, unique)."""
    out = sorted({round(float(v), 10) for v in values})
    if not out:
        raise SystemExit(f"Empty {label} grid.")
    return out


# ---------------------------------------------------------------------------
#  configuration
# ---------------------------------------------------------------------------
@dataclass
class RunConfig:
    datasets: List[str]
    subsets: List[str]
    lambdas: List[float]
    a_values: List[float]
    b_values: List[float]
    out_dir: str
    block_size: int | None
    dtype: str
    save_scores: bool
    verify_crisp: bool
    jobs: int
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
#  one subset
# ---------------------------------------------------------------------------
def run_subset(
    subset_name: str,
    config: RunConfig,
    paper_ref: Dict[str, Dict[str, float]],
    crisp_fn=None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Runs every (a, b, lambda) combination for one subset.

    Returns
    -------
    curve_rows : list of dict
        One row per (a, b, lambda) with ROC AUC, AP and running time.
    best_rows : list of dict
        Best AP / best ROC configuration of the subset (Table 1).
    extra : dict
        Per-subset diagnostics (paper reference, crisp verification, ...).
    """
    X, y, X_tem = load_subset(subset_name)

    curve_rows: List[Dict[str, Any]] = []
    best_rows: List[Dict[str, Any]] = []
    score_store: Dict[str, np.ndarray] = {}

    all_runs: List[Dict[str, Any]] = []
    for a in config.a_values:
        for b in config.b_values:
            if b < a:
                continue
            for lam in config.lambdas:
                t0 = time.perf_counter()
                scores = fuzzy_wncrod(
                    X,
                    X_tem,
                    lam,
                    a=a,
                    b=b,
                    block_size=config.block_size,
                    dtype=np.float32 if config.dtype == "float32" else np.float64,
                )
                elapsed = time.perf_counter() - t0

                metrics = evaluate_predictions(y, scores, X_tem=X_tem, elapsed_time=elapsed)
                run = {
                    "Subset": subset_name,
                    "A": a,
                    "B": b,
                    "Lambda": lam,
                    "ROC_AUC": metrics["auroc"],
                    "AP": metrics["ap"],
                    "Time_Sec": metrics["time_sec"],
                }
                all_runs.append(run)
                curve_rows.append(run)
                score_store[f"a{a}_b{b}_lam{lam}"] = scores

    if not all_runs:
        raise SystemExit(f"[{subset_name}] no valid (a, b) combination (need b >= a).")

    best_ap = max(all_runs, key=lambda r: r["AP"])
    best_roc = max(all_runs, key=lambda r: r["ROC_AUC"])
    paper = paper_ref.get(subset_name, {})

    best_rows.append(
        {
            "Subset": subset_name,
            "Family": CODE_BY_FAMILY.get(SUBSET_REGISTRY[subset_name].get("family", ""), ""),
            "Best_AP_A": best_ap["A"],
            "Best_AP_B": best_ap["B"],
            "Best_Lambda_AP": best_ap["Lambda"],
            "Best_AP_Ours": best_ap["AP"],
            "Best_AP_Paper": paper.get("ap", np.nan),
            "Best_ROC_A": best_roc["A"],
            "Best_ROC_B": best_roc["B"],
            "Best_Lambda_ROC": best_roc["Lambda"],
            "Best_ROC_Ours": best_roc["ROC_AUC"],
            "Best_ROC_Paper": paper.get("roc", np.nan),
        }
    )

    extra: Dict[str, Any] = {
        "paper": paper,
        "total_search_time_sec": round(sum(r["Time_Sec"] for r in all_runs), 4),
        "scores": score_store,
    }

    # -- optional crisp-limit verification -----------------------------------
    if config.verify_crisp:
        if crisp_fn is None:
            extra["crisp_check"] = {"status": "skipped", "reason": "crisp baseline not found"}
        else:
            max_abs_diff = 0.0
            all_equal = True
            for lam in config.lambdas:
                fuzzy_scores = fuzzy_wncrod(
                    X, X_tem, lam, a=1.0, b=1.0, block_size=config.block_size
                )
                crisp_scores = crisp_fn(X, X_tem, lam)
                diff = float(np.max(np.abs(fuzzy_scores - crisp_scores))) if len(crisp_scores) else 0.0
                max_abs_diff = max(max_abs_diff, diff)
                if not np.array_equal(fuzzy_scores, crisp_scores):
                    all_equal = False
            extra["crisp_check"] = {
                "status": "ok" if all_equal else "mismatch",
                "bitwise_equal": bool(all_equal),
                "max_abs_diff": max_abs_diff,
            }

    return curve_rows, best_rows, extra


# ---------------------------------------------------------------------------
#  main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Idea A (fuzzy 3WNCROD) on the selected dataset families.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        metavar="NAME",
        help=(
            "Dataset families (A, C, G, H, L, MA, M, MU, TH, W), explicit subsets "
            "(A1, MA2, ...) or 'all'. Several values may be given."
        ),
    )
    parser.add_argument(
        "--lambdas",
        default="0.1:0.1:2.0",
        help="Lambda grid as 'start:step:stop' or a comma separated list.",
    )
    parser.add_argument("--a", type=float, default=1.0, help="Kernel lower break point a (single value).")
    parser.add_argument("--b", type=float, default=2.0, help="Kernel upper break point b (single value).")
    parser.add_argument(
        "--a-grid", nargs="+", type=float, default=None, metavar="A",
        help="Several values of a; combined with --b-grid as a cross product.",
    )
    parser.add_argument(
        "--b-grid", nargs="+", type=float, default=None, metavar="B",
        help="Several values of b; combined with --a-grid as a cross product.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_RESULT_DIR),
        help="Directory for all output files.",
    )
    parser.add_argument("--block-size", type=int, default=None, help="Rows of X per block (memory/throughput trade-off).")
    parser.add_argument(
        "--dtype", choices=["float32", "float64"], default="float32",
        help="Precision of the Eq. (3) cardinalities.",
    )
    parser.add_argument("--save-scores", action="store_true", help="Store the raw MNOF scores under <out-dir>/Scores.")
    parser.add_argument(
        "--verify-crisp", action="store_true",
        help="Also run the crisp baseline at a=b=1 and check bit-wise equality.",
    )
    parser.add_argument("--jobs", type=int, default=1, help="Number of parallel worker processes (subsets are independent).")
    parser.add_argument(
        "--list-datasets", action="store_true",
        help="Print the family -> subset mapping and exit without running.",
    )
    return parser


def _print_dataset_map() -> None:
    print("Dataset families available for --datasets:\n")
    for code, family in FAMILY_BY_CODE.items():
        members = [n for n, s in SUBSET_REGISTRY.items() if s.get("family") == family]
        print(f"  {code:<3} -> {family:<12} ({', '.join(members)})")
    print("\nExplicit subset names:")
    print("  " + ", ".join(SUBSET_REGISTRY.keys()))
    print("\nUse 'all' to select every subset.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_datasets:
        _print_dataset_map()
        return 0

    subsets = resolve_subsets(args.datasets)
    lambdas = parse_lambdas(args.lambdas)
    a_values = parse_grid(args.a_grid if args.a_grid is not None else [args.a], "--a-grid")
    b_values = parse_grid(args.b_grid if args.b_grid is not None else [args.b], "--b-grid")

    if any(b < a for a in a_values for b in b_values):
        parser.error("Invalid kernel grid: every b must be >= the corresponding a.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = RunConfig(
        datasets=list(args.datasets),
        subsets=subsets,
        lambdas=lambdas,
        a_values=a_values,
        b_values=b_values,
        out_dir=str(out_dir),
        block_size=args.block_size,
        dtype=args.dtype,
        save_scores=bool(args.save_scores),
        verify_crisp=bool(args.verify_crisp),
        jobs=max(1, int(args.jobs)),
    )

    paper_ref = _load_paper_reference()
    crisp_fn = _load_crisp_baseline() if config.verify_crisp else None

    print("=" * 78)
    print("Fuzzy 3WNCROD -- Idea A (fuzzy neighborhood relation RM_tem)")
    print("=" * 78)
    print(f"subsets      : {', '.join(subsets)}")
    print(f"lambdas      : {len(lambdas)} value(s) -> {lambdas if len(lambdas) <= 8 else lambdas[:4] + ['...'] + lambdas[-2:]}")
    print(f"kernel a     : {a_values}")
    print(f"kernel b     : {b_values}")
    print(f"dtype        : {config.dtype}")
    print(f"output dir   : {out_dir}")
    print("=" * 78)

    curve_rows: List[Dict[str, Any]] = []
    best_rows: List[Dict[str, Any]] = []
    time_rows: List[Dict[str, Any]] = []
    score_dir = out_dir / "Scores"
    if config.save_scores:
        score_dir.mkdir(parents=True, exist_ok=True)

    wall_start = time.perf_counter()
    for idx, subset_name in enumerate(subsets, start=1):
        print(f"[{idx}/{len(subsets)}] {subset_name} ...", flush=True)
        subset_curves, subset_best, extra = run_subset(subset_name, config, paper_ref, crisp_fn)
        curve_rows.extend(subset_curves)
        best_rows.extend(subset_best)

        paper = extra.get("paper", {})
        time_rows.append(
            {
                "Subset": subset_name,
                "Total_Search_Time_Sec": extra.get("total_search_time_sec", np.nan),
                "Runs": len(subset_curves),
                "Paper_Time_Table8_Sec": paper.get("time_sec", np.nan),
                "Crisp_Check": extra.get("crisp_check", {}).get("status", "not-run"),
                "Crisp_Max_Abs_Diff": extra.get("crisp_check", {}).get("max_abs_diff", np.nan),
            }
        )

        if config.save_scores:
            np.savez_compressed(score_dir / f"{subset_name}_scores.npz", **extra["scores"])

        best = subset_best[0]
        print(
            f"    best AP  {best['Best_AP_Ours']:.4f} (a={best['Best_AP_A']}, b={best['Best_AP_B']}, "
            f"lambda={best['Best_Lambda_AP']}) | best ROC {best['Best_ROC_Ours']:.4f} "
            f"(a={best['Best_ROC_A']}, b={best['Best_ROC_B']}, lambda={best['Best_Lambda_ROC']}) | "
            f"{extra.get('total_search_time_sec', 0.0):.2f}s"
        )
        if "crisp_check" in extra:
            print(f"    crisp check: {extra['crisp_check']}")

    wall = time.perf_counter() - wall_start

    df_curves = pd.DataFrame(curve_rows)
    df_best = pd.DataFrame(best_rows)
    df_time = pd.DataFrame(time_rows)

    curves_path = out_dir / "fuzzy1_curves.csv"
    table1_path = out_dir / "Table1_Performance_Comparison.csv"
    table2_path = out_dir / "Table2_RunningTime_Comparison.csv"
    config_path = out_dir / "fuzzy1_config.json"

    df_curves.to_csv(curves_path, index=False)
    df_best.to_csv(table1_path, index=False)
    df_time.to_csv(table2_path, index=False)

    config_payload = config.to_dict()
    config_payload.update(
        {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "wall_clock_sec": round(wall, 3),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "note": (
                "Idea A only: the neighborhood relation is fuzzified; the NOM thresholds "
                "d1/d2/d3 remain hard comparisons (Idea B is not implemented)."
            ),
        }
    )
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    print("-" * 78)
    print(f"wall clock   : {wall:.2f}s")
    print(f"saved curves : {curves_path}")
    print(f"saved Table 1: {table1_path}")
    print(f"saved Table 2: {table2_path}")
    print(f"saved config : {config_path}")
    if config.save_scores:
        print(f"saved scores : {score_dir}")
    print("-" * 78)
    print(df_best.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
