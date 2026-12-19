#!/usr/bin/env python3
"""
Calibration of raw and post-hoc calibrated RF probabilities, per test population.

For every run with saved scores (val_scores.npz, test_scores.npz), the four options
(raw, Platt on the logit, isotonic, beta) are refitted on validation exactly as in
src/uq_ddos_eval.py and evaluated on four test populations:

  all            the whole test set
  known_benign   BENIGN test flows
  known_attack   test flows of attack families seen in training
  unseen_attack  test flows of the held-out family

Metrics: NLL, Brier score, ECE (15 equal-width bins) and adaptive ECE (15 equal-mass
bins) for each population; mean predicted attack probability for the one-class
populations; calibration slope and intercept (logistic recalibration of the label on
logit p) for the mixed populations.

Output: one row per run x calibrator x population, then a summary of how often
isotonic regression is worse than the raw RF, split by unseen-family recall.

Usage:
  python tools/subgroup_calibration.py --runs RUN_ROOT [RUN_ROOT ...] --out subgroup_calibration.csv
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from uq_ddos_eval import CALIBRATORS, Calibrator  # noqa: E402

EPS = 1e-6


def ece(p, y, n_bins=15, adaptive=False):
    if len(p) == 0:
        return np.nan
    if adaptive:
        chunks = np.array_split(np.argsort(p, kind="stable"), n_bins)
    else:
        b = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1], right=True), 0, n_bins - 1)
        chunks = [np.where(b == k)[0] for k in range(n_bins)]
    return float(sum(len(c) * abs(p[c].mean() - y[c].mean()) for c in chunks if len(c)) / len(p))


def slope_intercept(p, y):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    z = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def metrics(p, y):
    pc = np.clip(p, EPS, 1 - EPS)
    s, i = slope_intercept(p, y)
    return {"n": int(len(p)),
            "nll": float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()),
            "brier": float(((p - y) ** 2).mean()),
            "ece": ece(p, y), "adaptive_ece": ece(p, y, adaptive=True),
            "mean_p_attack": float(p.mean()), "cal_slope": s, "cal_intercept": i}


def one_run(d):
    v, t = np.load(os.path.join(d, "val_scores.npz")), np.load(os.path.join(d, "test_scores.npz"))
    pv, yv, pt, yt = v["p"].astype(float), v["y"].astype(int), t["p"].astype(float), t["y"].astype(int)
    unseen = t["unseen"].astype(bool)
    pops = {"all": np.ones(len(yt), bool), "known_benign": (yt == 0) & ~unseen,
            "known_attack": (yt == 1) & ~unseen, "unseen_attack": unseen}
    recall = float(t["pred"][unseen].mean()) if unseen.any() else np.nan
    rows = []
    for kind in CALIBRATORS:
        q = Calibrator(kind).fit(pv, yv).predict(pt)
        for pop, m in pops.items():
            if m.sum() == 0:
                continue
            rows.append({"calibrator": kind, "population": pop, "recall": recall, **metrics(q[m], yt[m])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="subgroup_calibration.csv")
    a = ap.parse_args()
    rows = []
    for root in a.runs:
        for d in sorted(glob.glob(os.path.join(root, "*", "seed_*"))):
            if not os.path.exists(os.path.join(d, "test_scores.npz")):
                continue
            run, seed = d.rstrip("/").split(os.sep)[-2], int(d.split("seed_")[-1])
            for r in one_run(d):
                rows.append({"root": root, "run": run, "seed": seed, **r})
            print(run, seed, flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(a.out, index=False)
    S = D[D.run != "p0"]
    W = S.pivot_table(index=["root", "run", "seed", "population", "recall"], columns="calibrator",
                      values=["nll", "brier", "ece", "adaptive_ece"]).reset_index()
    W["band"] = pd.cut(W["recall"], [-0.01, 0.1, 0.9, 1.0], labels=["<=10%", "10-90%", ">90%"])
    out = []
    for (pop, band), g in W.groupby(["population", "band"], observed=True):
        row = {"population": pop, "recall_band": band, "runs": len(g)}
        for m in ["nll", "brier", "ece", "adaptive_ece"]:
            row[f"{m}_isotonic_worse"] = int((g[(m, "isotonic")] > g[(m, "raw")]).sum())
        out.append(row)
    print("\nRuns where isotonic is worse than the raw RF, by population and recall band:")
    print(pd.DataFrame(out).to_string(index=False))
    m = S[(S.population == "unseen_attack")].groupby(["calibrator"]).mean_p_attack.median()
    print("\nMedian mean attack probability on unseen-family flows:")
    print(m.round(4).to_string())
    print(f"Written to {a.out}")


if __name__ == "__main__":
    main()
