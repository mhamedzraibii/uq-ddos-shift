#!/usr/bin/env python3
"""
Calibration at the original BENIGN prevalence, for runs on BENIGN-subsampled data.

When only 1 in W BENIGN flows was kept (--benign-keep-every W), every BENIGN record
stands for W records of the full capture. This script re-weights BENIGN records by W
and, for each run with saved scores (val_scores.npz, test_scores.npz):

  * refits Platt (logit), isotonic and beta calibrators on validation with those weights;
  * reports weighted test NLL and Brier score for the raw RF and the three refitted
    calibrators, plus unseen-family recall at the run's threshold.

The textbook prior correction p' = p / (p + W (1 - p)) is also reported, as
"raw_prior_corrected", but it is not a fair baseline here: with balanced class
weights the forest's probabilities do not follow the sampled class ratio, so the
comparisons below use the uncorrected raw RF.

It answers whether the calibration findings survive at the real class ratio.

Usage:
  python tools/prior_reweight.py --runs RUN_ROOT [RUN_ROOT ...] --weight 20 --out prior_reweight.csv
RUN_ROOT is a folder written by src/uq_ddos_eval.py (e.g. .../cw_balanced_subsample).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def wmetrics(p, y, w):
    pc = np.clip(p, EPS, 1 - EPS)
    nll = -(y * np.log(pc) + (1 - y) * np.log(1 - pc))
    return float(np.average(nll, weights=w)), float(np.average((p - y) ** 2, weights=w))


def feats(kind, p):
    p = np.clip(p, EPS, 1 - EPS)
    if kind == "platt_logit":
        return np.log(p / (1 - p))[:, None]
    return np.column_stack([np.log(p), -np.log(1 - p)])  # beta


def fit_predict(kind, pv, yv, wv, pt):
    if kind == "isotonic":
        m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, yv, sample_weight=wv)
        return m.predict(pt)
    m = LogisticRegression(C=1e6, max_iter=2000).fit(feats(kind, pv), yv, sample_weight=wv)
    return m.predict_proba(feats(kind, pt))[:, 1]


def one_run(d, W):
    v, t = np.load(os.path.join(d, "val_scores.npz")), np.load(os.path.join(d, "test_scores.npz"))
    pv, yv, pt, yt = v["p"].astype(float), v["y"].astype(int), t["p"].astype(float), t["y"].astype(int)
    wv, wt = np.where(yv == 0, W, 1.0), np.where(yt == 0, W, 1.0)
    unseen = t["unseen"].astype(bool)
    row = {"recall": float(t["pred"][unseen].mean()) if unseen.any() else np.nan,
           "test_fpr": float(t["pred"][yt == 0].mean())}
    preds = {"raw": pt, "raw_prior_corrected": pt / (pt + W * (1 - pt))}
    for k in ["platt_logit", "isotonic", "beta"]:
        preds[k] = fit_predict(k, pv, yv, wv, pt)
    for k, p in preds.items():
        row[f"nll_{k}"], row[f"brier_{k}"] = wmetrics(p, yt, wt)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--weight", type=float, default=20.0)
    ap.add_argument("--out", default="prior_reweight.csv")
    a = ap.parse_args()
    rows = []
    for root in a.runs:
        for d in sorted(glob.glob(os.path.join(root, "*", "seed_*"))):
            if not os.path.exists(os.path.join(d, "test_scores.npz")):
                continue
            r = one_run(d, a.weight)
            r["run"], r["seed"] = d.rstrip("/").split(os.sep)[-2], int(d.split("seed_")[-1])
            rows.append(r)
            print(r["run"], r["seed"], f"recall={r['recall']:.3f}",
                  f"raw={r['nll_raw']:.4f} iso={r['nll_isotonic']:.4f}", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(a.out, index=False)
    S = D[D.run != "p0"].copy()
    cals = ["raw", "raw_prior_corrected", "platt_logit", "isotonic", "beta"]
    S["best"] = S[[f"nll_{c}" for c in cals]].idxmin(axis=1).str[4:]
    S["iso_ratio"] = S.nll_isotonic / S.nll_raw
    S["platt_ratio"] = S.nll_platt_logit / S.nll_raw
    print("\nShifted runs at the reweighted prevalence (ratios against the uncorrected raw RF):")
    print(S.groupby("run").agg(recall=("recall", "mean"), iso_over_raw=("iso_ratio", "median"),
                              platt_over_raw=("platt_ratio", "median"),
                              best=("best", lambda x: x.value_counts().to_dict())).to_string())
    S["band"] = pd.cut(S.recall, [-0.01, 0.1, 0.9, 1.0], labels=["<=10%", "10-90%", ">90%"])
    print(S.groupby("band", observed=True).agg(runs=("iso_ratio", "size"),
          isotonic_worse=("iso_ratio", lambda x: int((x > 1).sum())),
          platt_worse=("platt_ratio", lambda x: int((x > 1).sum())),
          median_iso_over_raw=("iso_ratio", "median")).round(2).to_string())
    if S.recall.nunique() > 1:
        r = spearmanr(S.recall, np.log(S.iso_ratio))
        print(f"Spearman(recall, log isotonic/raw) = {r.statistic:.3f} (n={len(S)})")
    print(f"Written to {a.out}")


if __name__ == "__main__":
    main()
