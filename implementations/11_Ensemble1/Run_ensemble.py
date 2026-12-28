"""
11_Ensemble1 -- label-free feature-wise lambda ensemble for 3WNCROD.

Labels (y) are used ONLY to evaluate the final scores, never to choose lambda.

Protocol (fixed before looking at any result -- do not tune it on AP/AUC):
  * K = 50 random lambda vectors, lambda_j ~ uniform on the grid 0.1 ... 3.0
  * PRIMARY result  : ensemble of normalised ranks  (RankEns)
  * secondary result: ensemble of raw MNOF scores   (MeanEns)
  * repeated for seeds 0..4 and reported as mean / std
Controls:
  * Ones      : lambda_j = 1 (no tuning)
  * GlobalEns : rank ensemble over global lambda 0.1 ... 2.0 (ablation)
  * MemberMed : median AP/AUC of the single random members

Usage (from the project root):
  python implementations/11_Ensemble1/Run_ensemble.py A H MA
  python implementations/11_Ensemble1/Run_ensemble.py ALL
"""

import argparse
import importlib.util
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from data_loaders import load_subset          # noqa: E402
from evaluators import evaluate_predictions   # noqa: E402

CORE_PATH = PROJECT_ROOT / "implementations" / "3_FeatureWise" / "wncrod_featurewise.py"
_spec = importlib.util.spec_from_file_location("wncrod_featurewise", CORE_PATH)
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)
WNCROD_featurewise = _core.WNCROD_featurewise

RESULT_DIR = PROJECT_ROOT / "result" / "11_Ensemble1"

LAMBDA_GRID = np.round(np.arange(1, 31) / 10, 1)      # 0.1 ... 3.0
GLOBAL_GRID = np.round(np.arange(1, 21) / 10, 1)      # 0.1 ... 2.0 (paper)

FAMILIES = {f: tuple(f"{f}{i}" for i in (1, 2, 3))
            for f in ("A", "C", "G", "H", "L", "MA", "M", "MU", "TH", "W")}
ALL_SUBSETS = [s for group in FAMILIES.values() for s in group]

# paper (AP, ROC-AUC), in the order of ALL_SUBSETS
_PAPER_AP = """.437 .427 .278 .800 .993 .978 .561 .543 .501 .931 .973 .817 1 1 1
               .355 .073 .187 .920 .898 .753 1 1 1 .716 .761 .852 1 1 .921"""
_PAPER_ROC = """.732 .692 .775 .990 .999 .997 .987 .986 .996 .989 .998 .988 1 1 1
                .893 .775 .788 .985 .939 .978 1 1 1 .985 .985 .992 1 1 .995"""
PAPER = {s: (float(a), float(r)) for s, a, r in
         zip(ALL_SUBSETS, _PAPER_AP.split(), _PAPER_ROC.split())}

METHODS = ("Ones", "GlobalEns", "MeanEns", "RankEns")


def expand(names):
    out = []
    for name in names:
        group = ALL_SUBSETS if name == "ALL" else FAMILIES.get(name, (name,))
        out += [s for s in group if s not in out]
    return out


def normalised_rank(scores):
    return rankdata(scores, method="average") / scores.size


def run_subset(name, n_members, seeds):
    X, y, X_tem = load_subset(name, validate=False)
    m = X.shape[1]
    # attributes whose radius depends on lambda
    numeric = np.all(X <= 1.0, axis=0)
    active = np.flatnonzero(numeric & (np.std(X, axis=0) > 0))

    def score(lam):
        return WNCROD_featurewise(X, X_tem, lam)

    def evaluate(s):
        res = evaluate_predictions(y_true=y, scores=s, X_tem=X_tem)
        return res["ap"], res["auroc"]

    metrics, seconds, per_seed, saved = {}, {}, [], {}

    t0 = time.perf_counter()
    ones = score(np.ones(m))
    seconds["Ones"] = time.perf_counter() - t0
    metrics["Ones"] = evaluate(ones)
    saved["Ones"] = ones

    if active.size == 0:                       # lambda has no effect
        for method in METHODS[1:]:
            metrics[method] = metrics["Ones"]
            seconds[method] = seconds["Ones"]
            saved[method] = ones
        for seed in seeds:
            per_seed.append({"Subset": name, "Seed": seed,
                             "MeanEns_AP": metrics["Ones"][0],
                             "MeanEns_ROC": metrics["Ones"][1],
                             "RankEns_AP": metrics["Ones"][0],
                             "RankEns_ROC": metrics["Ones"][1],
                             "MemberMed_AP": metrics["Ones"][0],
                             "MemberMed_ROC": metrics["Ones"][1]})
    else:
        t0 = time.perf_counter()
        total = sum(normalised_rank(score(np.full(m, lam))) for lam in GLOBAL_GRID)
        saved["GlobalEns"] = total / len(GLOBAL_GRID)
        seconds["GlobalEns"] = time.perf_counter() - t0
        metrics["GlobalEns"] = evaluate(saved["GlobalEns"])

        ens_times = []
        for seed in seeds:
            # independent, reproducible stream per (seed, subset)
            rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
            score_sum = np.zeros(len(X_tem))
            rank_sum = np.zeros(len(X_tem))
            members, run_time = [], 0.0
            for _ in range(n_members):
                lam = np.ones(m)
                lam[active] = rng.choice(LAMBDA_GRID, size=active.size)
                t0 = time.perf_counter()
                s = score(lam)
                score_sum += s
                rank_sum += normalised_rank(s)
                run_time += time.perf_counter() - t0
                members.append(evaluate(s))    # diagnostic only
            mean_s, rank_s = score_sum / n_members, rank_sum / n_members
            (ap_m, roc_m), (ap_r, roc_r) = evaluate(mean_s), evaluate(rank_s)
            med_ap, med_roc = np.median(np.array(members), axis=0)
            per_seed.append({"Subset": name, "Seed": seed,
                             "MeanEns_AP": ap_m, "MeanEns_ROC": roc_m,
                             "RankEns_AP": ap_r, "RankEns_ROC": roc_r,
                             "MemberMed_AP": med_ap, "MemberMed_ROC": med_roc})
            ens_times.append(run_time)
            saved[f"MeanEns_seed{seed}"] = mean_s
            saved[f"RankEns_seed{seed}"] = rank_s
        seconds["MeanEns"] = seconds["RankEns"] = float(np.mean(ens_times))

    seed_df = pd.DataFrame(per_seed)
    perf = {"Subset": name, "Active_Attributes": int(active.size)}
    for method in METHODS:
        for i, metric in enumerate(("AP", "ROC")):
            if method in ("MeanEns", "RankEns"):
                col = seed_df[f"{method}_{metric}"]
                perf[f"{method}_{metric}"] = col.mean()
                perf[f"{method}_{metric}_std"] = col.std(ddof=0)
            else:
                perf[f"{method}_{metric}"] = metrics[method][i]
    perf["MemberMed_AP"] = seed_df["MemberMed_AP"].mean()
    perf["MemberMed_ROC"] = seed_df["MemberMed_ROC"].mean()
    perf["Paper_AP"], perf["Paper_ROC"] = PAPER[name]

    times = {"Subset": name}
    times.update({f"{k}_sec": seconds[k] for k in METHODS})

    np.savez_compressed(RESULT_DIR / "scores" / f"{name}.npz", X_tem=X_tem, **saved)
    return perf, times, per_seed


def with_average(rows):
    df = pd.DataFrame(rows)
    avg = df.mean(numeric_only=True).to_dict()
    avg["Subset"] = "Average"
    return pd.concat([df, pd.DataFrame([avg])], ignore_index=True)


def statistics(rows):
    """Each method against the paper; p-value on dataset-family means."""
    df = pd.DataFrame(rows)
    family = df["Subset"].str.rstrip("123")
    out = []
    for method in METHODS:
        for metric in ("AP", "ROC"):
            # 3-decimal comparison, because the paper reports 3 decimals
            diff = df[f"{method}_{metric}"].round(3) - df[f"Paper_{metric}"]
            fam = diff.groupby(family).mean()
            fam = fam[fam.abs() > 1e-9]
            p = wilcoxon(fam).pvalue if len(fam) >= 6 else np.nan
            out.append({"Method": method, "Metric": metric,
                        "Mean": df[f"{method}_{metric}"].mean(),
                        "Paper_Mean": df[f"Paper_{metric}"].mean(),
                        "Win": int((diff > 0.001 + 1e-9).sum()),
                        "Tie": int((diff.abs() <= 0.001 + 1e-9).sum()),
                        "Loss": int((diff < -0.001 - 1e-9).sum()),
                        "Wilcoxon_p_family": p})
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description="Label-free lambda ensemble for 3WNCROD")
    parser.add_argument("datasets", nargs="+", type=str.upper,
                        choices=["ALL", *FAMILIES, *ALL_SUBSETS], metavar="DATASET",
                        help="families (A C G H L MA M MU TH W), subsets (A1) or ALL")
    parser.add_argument("--members", type=int, default=50)
    parser.add_argument("--seeds", type=int, default=5, help="number of seeds (0..N-1)")
    args = parser.parse_args()
    if args.members < 1 or args.seeds < 1:
        parser.error("--members and --seeds must be at least 1")

    names = expand(args.datasets)
    seeds = list(range(args.seeds))
    (RESULT_DIR / "scores").mkdir(parents=True, exist_ok=True)
    tag = "_".join(args.datasets) + f"_K{args.members}_S{args.seeds}"
    (RESULT_DIR / f"config_{tag}.json").write_text(json.dumps(
        {"subsets": names, "members": args.members, "seeds": seeds,
         "lambda_grid": LAMBDA_GRID.tolist(), "primary": "RankEns"}, indent=2))

    perf_rows, time_rows, seed_rows, failed = [], [], [], []
    for i, name in enumerate(names, 1):
        print(f"[{i}/{len(names)}] {name} ...", flush=True)
        t0 = time.perf_counter()
        try:
            perf, times, per_seed = run_subset(name, args.members, seeds)
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}", flush=True)
            failed.append(name)
            continue
        perf_rows.append(perf)
        time_rows.append(times)
        seed_rows += per_seed
        print(f"    AP: ones={perf['Ones_AP']:.3f} rankEns={perf['RankEns_AP']:.3f} "
              f"paper={perf['Paper_AP']:.3f} | ROC: ones={perf['Ones_ROC']:.3f} "
              f"rankEns={perf['RankEns_ROC']:.3f} paper={perf['Paper_ROC']:.3f} "
              f"| {time.perf_counter() - t0:.1f}s", flush=True)
        # written after every subset, so an interrupted run keeps its results
        with_average(perf_rows).to_csv(
            RESULT_DIR / f"Table1_Performance_{tag}.csv", index=False, float_format="%.4f")
        with_average(time_rows).to_csv(
            RESULT_DIR / f"Table2_RunningTime_{tag}.csv", index=False, float_format="%.4f")
        pd.DataFrame(seed_rows).to_csv(
            RESULT_DIR / f"PerSeed_{tag}.csv", index=False, float_format="%.4f")

    if perf_rows:
        stats = statistics(perf_rows)
        stats.to_csv(RESULT_DIR / f"Table3_Statistics_{tag}.csv",
                     index=False, float_format="%.4f")
        print("\n" + stats.to_string(index=False))
    if failed:
        print(f"\nWARNING - failed subsets (not in the averages): {failed}")
    print(f"\nResults saved in: {RESULT_DIR}")


if __name__ == "__main__":
    main()
