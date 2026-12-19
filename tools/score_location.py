#!/usr/bin/env python3
"""
Recall against score location as predictors of the isotonic/raw test NLL ratio.

Builds a per-run ledger of all shifted runs (four versions plus the random-sampling
replication): recall, test NLL per calibrator, and the share of unseen-family flows
whose raw score falls in [0.01, 0.5) ("mid") or [0.5, 1] ("high"), from the post-hoc
histograms. Then fits log(NLL_iso / NLL_raw) on recall and/or mid share, without and
with one fixed effect per condition (version x held-out family), with intervals from
resampling whole conditions.

Usage (repository root): python tools/score_location.py --out results/run_ledger_shifted.csv
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = "results/"
HIST = ["cic2017_original/posthoc", "cic2017_corrected/posthoc", "cse2018_corrected/posthoc",
        "cse2018_corrected_random/posthoc"]
SETS = {"cic2017_split42": ("cic2017_original", "cic2017_original/split42_seeds0-4"),
        "cic2017_newsplits": ("cic2017_original", "cic2017_original/varied_splits_seeds10-14"),
        "cse2018": ("cse2018_original", "cse2018_original/runs"),
        "cns2017": ("cic2017_corrected", "cic2017_corrected/runs"),
        "cns2018": ("cse2018_corrected", "cse2018_corrected/runs"),
        "cse2018_corrected_random": ("cse2018_corrected_random", "cse2018_corrected_random/runs")}


def design(df, cols, fe):
    X = [np.ones(len(df))] + [df[c].values for c in cols]
    for c in fe:
        d = pd.get_dummies(df[c], drop_first=True, dtype=float)
        X += [d[k].values for k in d]
    return np.column_stack(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/run_ledger_shifted.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    H = pd.concat([pd.read_csv(R + h + "/posthoc_histograms.csv") for h in HIST])
    U = H[(H.group == "unseen_attack") & (H.run != "p0")]
    mid = U[(U.bin_lo >= 0.01) & (U.bin_lo < 0.5)].groupby(["set", "run", "seed"]).share.sum().rename("mid_share")
    high = U[U.bin_lo >= 0.5].groupby(["set", "run", "seed"]).share.sum().rename("high_share")
    rows = []
    for st, (ds, d) in SETS.items():
        L = pd.read_csv(R + d + "/all_runs_long.csv")
        L = L[L.run != "p0"]
        n = L[L.metric == "nll|test_all"].pivot_table(index=["run", "seed"], columns="score", values="value")
        n["recall"] = L[L.metric == "unseen_recall"].set_index(["run", "seed"]).value
        n = n.reset_index()
        n["set"], n["dataset"] = st, ds
        rows.append(n)
    D = pd.concat(rows).merge(mid.reset_index(), on=["set", "run", "seed"]).merge(high.reset_index(), on=["set", "run", "seed"])
    D["log_iso_over_raw"] = np.log(D.isotonic / D.raw)
    D["cond"] = D.dataset + "|" + D.run
    D.to_csv(a.out, index=False)
    y = D.log_iso_over_raw
    print(f"{len(D)} shifted runs; Spearman with log ratio: recall {spearmanr(D.recall, y).statistic:.3f}, "
          f"mid share {spearmanr(D.mid_share, y).statistic:.3f}")
    rng = np.random.default_rng(0)
    conds = D.cond.unique()
    for cols in [["recall"], ["mid_share"], ["recall", "mid_share"]]:
        for fe in [[], ["cond"]]:
            b = np.linalg.lstsq(design(D, cols, fe), y.values, rcond=None)[0][1:1 + len(cols)]
            bs = []
            for _ in range(a.n_boot):
                S = pd.concat([D[D.cond == c] for c in rng.choice(conds, len(conds))])
                bs.append(np.linalg.lstsq(design(S, cols, fe), S.log_iso_over_raw.values, rcond=None)[0][1:1 + len(cols)])
            lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
            txt = ", ".join(f"{c} {bb:.2f} [{l:.2f}, {h:.2f}]" for c, bb, l, h in zip(cols, b, lo, hi))
            print(f"{'within condition' if fe else 'no controls':17s} {txt}")
    print(f"Ledger written to {a.out}")


if __name__ == "__main__":
    main()
