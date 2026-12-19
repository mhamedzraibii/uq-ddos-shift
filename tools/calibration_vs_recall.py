#!/usr/bin/env python3
"""
Cross-dataset check: does post-hoc calibration help or hurt under unseen-family shift,
and does that depend on whether the unseen family is detected?

Reads the all_runs_long.csv files written by src/uq_ddos_eval.py, keeps the shifted
runs (LOAO folds and the day split), and relates unseen-family recall at the
F1 threshold to the test NLL of each calibrator relative to the raw forest.

Usage (from the repository root, with the shipped results):
  python tools/calibration_vs_recall.py
or with your own runs:
  python tools/calibration_vs_recall.py --runs NAME=DIR [NAME=DIR ...] --out table.csv
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEFAULT = [
    "cic2017_original=results/cic2017_original/split42_seeds0-4",
    "cic2017_original=results/cic2017_original/varied_splits_seeds10-14",
    "cic2017_corrected=results/cic2017_corrected/runs",
    "cse2018_original=results/cse2018_original/runs",
    "cse2018_corrected=results/cse2018_corrected/runs",
]
CALS = ["raw", "platt_logit", "isotonic", "beta"]


def load(spec):
    name, d = spec.split("=", 1)
    L = pd.read_csv(f"{d}/all_runs_long.csv")
    L = L[L.run != "p0"]
    nll = L[L.metric == "nll|test_all"].pivot_table(index=["run", "seed"], columns="score", values="value")
    nll["recall"] = L[L.metric == "unseen_recall"].set_index(["run", "seed"]).value
    nll["dataset"] = name
    return nll.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT)
    ap.add_argument("--out", default="calibration_vs_recall.csv")
    a = ap.parse_args()
    D = pd.concat([load(s) for s in a.runs], ignore_index=True)
    D["raw_best"] = D[CALS].idxmin(axis=1) == "raw"
    D["iso_ratio"] = D.isotonic / D.raw
    D["platt_ratio"] = D.platt_logit / D.raw
    print(f"{len(D)} shifted runs")
    for c in ["iso_ratio", "platt_ratio"]:
        r = spearmanr(D.recall, np.log(D[c]))
        print(f"Spearman(recall, log {c}) = {r.statistic:.3f}  p = {r.pvalue:.2g}")
    D["recall_bin"] = pd.cut(D.recall, [-0.01, 0.1, 0.5, 0.9, 1.0],
                             labels=["<=10%", "10-50%", "50-90%", ">90%"])
    T = D.groupby("recall_bin", observed=True).agg(
        runs=("raw_best", "size"), raw_best=("raw_best", "sum"),
        median_iso_over_raw=("iso_ratio", "median"), median_platt_over_raw=("platt_ratio", "median"))
    print(T.round(2).to_string())
    print(D.groupby(["dataset", "run"]).agg(recall=("recall", "mean"), raw_best=("raw_best", "sum"),
                                            runs=("raw_best", "size")).round(3).to_string())
    # Recall effect controlled for dataset version and held-out family, and within
    # condition (same version and family, only the seed changes). Cluster bootstrap
    # over conditions, 2,000 resamples.
    D["cond"] = D.dataset + "|" + D.run

    def design(df, fe):
        X = [np.ones(len(df)), df.recall.values]
        for c in fe:
            d = pd.get_dummies(df[c], drop_first=True, dtype=float)
            X += [d[k].values for k in d]
        return np.column_stack(X)

    rng = np.random.default_rng(0)
    conds = D.cond.unique()
    for ratio in ["iso_ratio", "platt_ratio"]:
        for fe, label in [([], "no controls"), (["dataset", "run"], "version + family"), (["cond"], "within condition")]:
            b = np.linalg.lstsq(design(D, fe), np.log(D[ratio].values), rcond=None)[0][1]
            bs = []
            for _ in range(2000):
                S = pd.concat([D[D.cond == c] for c in rng.choice(conds, len(conds))])
                bs.append(np.linalg.lstsq(design(S, fe), np.log(S[ratio].values), rcond=None)[0][1])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"log {ratio} ~ recall [{label}]: slope {b:.2f}  95% CI [{lo:.2f}, {hi:.2f}]")
    D.to_csv(a.out, index=False)
    print(f"Per-run table written to {a.out}")


if __name__ == "__main__":
    main()
