#!/usr/bin/env python3
"""
Post-hoc analyses on the per-record outputs saved by uq_ddos_eval.py (v4 or later,
--save-scores). No retraining. Answers the reviewer's audit points:

  1. exact F1-optimal threshold (all unique validation probabilities) vs the 0.1..0.9 grid
  2. 2,000-resample grouped bootstrap (paired: same resample for both scores) for
     H1/H2 AUROC differences and H4 budget differences, with Holm correction
  3. AUROC of every score, and of the positive-class probability itself, for the
     unseen-family records (answers "which score gave 0.24")
  4. probability histograms for BENIGN / known attack / unseen records and the
     calibrator maps refitted on the saved validation scores (calibration mechanism)

Usage
  python posthoc.py --runs DIR [DIR ...] --labels NAME [NAME ...] --out posthoc --n-boot 2000
  e.g. --runs ~/uq_full/cw_balanced_subsample ~/uq_splits/cw_balanced_subsample ~/uq_2018/cw_balanced_subsample
       --labels cic2017_split42 cic2017_newsplits cse2018
"""
import argparse, glob, json, os, sys, warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uq_ddos_eval import Calibrator  # same calibrators as the main script

SCORES = ["confidence", "mutual_info", "variance", "disagreement", "exp_entropy", "thr_dist_norm"]
COMPARE = ["mutual_info", "variance", "disagreement"]
BUDGETS = [500, 1000]
HIST_EDGES = np.array([0, 1e-4, 1e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0 + 1e-9])


# ---------- tie-aware weighted AUROC and top-K on precomputed unique values ----------
class Ranked:
    def __init__(self, s):
        self.u, self.inv = np.unique(s, return_inverse=True)  # ascending

    def auc(self, t, w):
        pos = np.bincount(self.inv, w * t, len(self.u))
        neg = np.bincount(self.inv, w * (1 - t), len(self.u))
        P, N = pos.sum(), neg.sum()
        if P == 0 or N == 0:
            return np.nan
        below = np.cumsum(neg) - neg
        return float((pos * (below + 0.5 * neg)).sum() / (P * N))

    def topk(self, t, w, K):
        cnt = np.bincount(self.inv, w, len(self.u))[::-1]          # descending
        tgt = np.bincount(self.inv, w * t, len(self.u))[::-1]
        c = np.cumsum(cnt)
        if c[-1] < K:
            return np.nan
        j = int(np.searchsorted(c, K))                             # cutoff value index
        above = c[j] - cnt[j]
        return float(tgt[:j].sum() + (K - above) * (tgt[j] / cnt[j] if cnt[j] else 0))


def exact_f1_threshold(p, y):
    """Threshold t (predict p >= t) that maximises F1, over all unique values of p."""
    u, inv = np.unique(p, return_inverse=True)
    pos = np.bincount(inv, y, len(u))[::-1]
    tot = np.bincount(inv, None, len(u))[::-1]
    tp = np.cumsum(pos); pp = np.cumsum(tot); P = y.sum()
    f1 = 2 * tp / (pp + P)
    j = int(np.argmax(f1))
    return float(u[::-1][j]), float(f1[j])


def grid_f1_threshold(p, y):
    best = (None, -1)
    for t in np.round(np.arange(0.1, 0.91, 0.1), 2):
        pr = p >= t; tp = (pr & (y == 1)).sum()
        f1 = 2 * tp / (pr.sum() + y.sum()) if (pr.sum() + y.sum()) else 0
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


def one_run(path, label, n_boot):
    d = os.path.dirname(path)
    run = os.path.basename(os.path.dirname(d)); seed = int(os.path.basename(d).split("_")[1])
    z = np.load(path); v = np.load(os.path.join(d, "val_scores.npz"))
    m = json.load(open(os.path.join(d, "metrics.json")))
    y, unseen, p, g = z["y"].astype(int), z["unseen"].astype(int), z["p"].astype(float), z["group"]
    yv, pv = v["y"].astype(int), v["p"].astype(float)
    base = {"set": label, "run": run, "seed": seed, "split_seed": m.get("split_seed")}

    # 1) thresholds
    tg, f1g = grid_f1_threshold(pv, yv); te, f1e = exact_f1_threshold(pv, yv)
    idm = unseen == 0
    def det(t):
        pr = (p >= t).astype(int)
        tp = ((pr == 1) & (y == 1) & idm).sum(); fp = ((pr == 1) & (y == 0) & idm).sum(); fn = ((pr == 0) & (y == 1) & idm).sum()
        return {"id_f1": 2 * tp / max(1, 2 * tp + fp + fn), "id_fpr": fp / max(1, ((y == 0) & idm).sum()),
                "unseen_recall": pr[unseen == 1].mean() if unseen.any() else np.nan}
    row = {**base, "thr_grid": tg, "val_f1_grid": f1g, "thr_exact": te, "val_f1_exact": f1e,
           **{f"{k}_grid": x for k, x in det(tg).items()}, **{f"{k}_exact": x for k, x in det(te).items()}}

    # 3) AUROC of every score and of p itself (unseen vs known traffic)
    w1 = np.ones(len(p))
    rk = {s: Ranked(z[s].astype(float)) for s in SCORES}
    rk["p_attack"] = Ranked(p)
    if unseen.any():
        for s, r in rk.items():
            row[f"ood_auroc_{s}"] = r.auc(unseen, w1)
    miss = ((unseen == 1) & (z["pred"] == 0)).astype(int)
    ok_ben = (unseen == 0) & (y == 0) & (z["pred"] == 0)
    m2 = (miss == 1) | ok_ben
    rk2 = {s: Ranked(z[s].astype(float)[m2]) for s in ["confidence"] + COMPARE}
    fn = ((z["pred"] == 0) & (y == 1)).astype(int)
    h4t = miss if unseen.any() else fn

    # 2) paired grouped bootstrap
    boots = []
    if n_boot > 0:
        rng = np.random.default_rng(seed + 7)
        G = int(g.max()) + 1; g2 = g[m2]
        for b in range(n_boot):
            c = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
            w = c[g]; rec = {"b": b}
            if unseen.any():  # confidence is computed once per resample (paired comparison)
                w2 = c[g2]
                c_ood = rk["confidence"].auc(unseen, w); c_miss = rk2["confidence"].auc(miss[m2], w2)
            c_top = {K: rk["confidence"].topk(h4t, w, K) for K in BUDGETS}
            for s in COMPARE:
                if unseen.any():
                    rec[f"ood|{s}"] = rk[s].auc(unseen, w) - c_ood
                    rec[f"miss|{s}"] = rk2[s].auc(miss[m2], w2) - c_miss
                for K in BUDGETS:
                    rec[f"top{K}|{s}"] = rk[s].topk(h4t, w, K) - c_top[K]
            boots.append(rec)
    # point estimates
    for s in COMPARE:
        if unseen.any():
            row[f"miss_auroc_diff_{s}"] = rk2[s].auc(miss[m2], np.ones(m2.sum())) - rk2["confidence"].auc(miss[m2], np.ones(m2.sum()))
            row[f"ood_auroc_diff_{s}"] = row[f"ood_auroc_{s}"] - row["ood_auroc_confidence"]
        for K in BUDGETS:
            row[f"top{K}_diff_{s}"] = rk[s].topk(h4t, w1, K) - rk["confidence"].topk(h4t, w1, K)
    if boots:
        bd = pd.DataFrame(boots)
        for col in bd.columns[1:]:
            lo, hi = np.nanpercentile(bd[col], [2.5, 97.5])
            row[f"ci_lo|{col}"], row[f"ci_hi|{col}"] = lo, hi

    # 4) histograms and calibrator maps
    hist = []
    cals = {k: Calibrator(k).fit(pv, yv) for k in ["platt_logit", "isotonic", "beta"]}
    groups = {"benign": (unseen == 0) & (y == 0), "known_attack": (unseen == 0) & (y == 1), "unseen_attack": unseen == 1}
    for gname, msk in groups.items():
        if not msk.any():
            continue
        cnt, _ = np.histogram(p[msk], HIST_EDGES)
        for i, n in enumerate(cnt):
            lo, hi = HIST_EDGES[i], HIST_EDGES[i + 1]
            sel = msk & (p >= lo) & (p < hi)
            r = {**base, "group": gname, "bin_lo": lo, "bin_hi": min(hi, 1.0), "n": int(n), "share": n / msk.sum()}
            for k, c in cals.items():
                r[f"mean_{k}"] = float(c.predict(p[sel]).mean()) if sel.any() else np.nan
            r["mean_raw"] = float(p[sel].mean()) if sel.any() else np.nan
            hist.append(r)
    vb, _ = np.histogram(pv[yv == 0], HIST_EDGES); va, _ = np.histogram(pv[yv == 1], HIST_EDGES)
    for i in range(len(vb)):
        hist.append({**base, "group": "val_benign", "bin_lo": HIST_EDGES[i], "bin_hi": min(HIST_EDGES[i + 1], 1.0), "n": int(vb[i]), "share": vb[i] / max(1, vb.sum())})
        hist.append({**base, "group": "val_attack", "bin_lo": HIST_EDGES[i], "bin_hi": min(HIST_EDGES[i + 1], 1.0), "n": int(va[i]), "share": va[i] / max(1, va.sum())})
    return row, hist


def one_sided_wilcoxon(d):
    """One-sided signed-rank test (H1: median > 0). Works on old and new SciPy."""
    if (d == 0).all():
        return 1.0, "all differences zero (no test)"
    exact = (d != 0).all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = wilcoxon(d, alternative="greater", method="exact" if exact else "approx")
        except TypeError:  # SciPy < 1.9 has no 'method' argument
            res = wilcoxon(d, alternative="greater", mode="exact" if exact else "approx")
        except ValueError:
            return np.nan, "not computable"
    return float(res.pvalue), "exact" if exact else "normal approx. (zeros present)"


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", default="posthoc"); ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--tests-only", action="store_true",
                    help="recompute the across-run tests from an existing OUT/posthoc_runs.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.tests_only:
        return run_tests(pd.read_csv(os.path.join(a.out, "posthoc_runs.csv")), a.out)
    rows, hists = [], []
    for d, lab in zip(a.runs, a.labels):
        files = sorted(glob.glob(os.path.join(d, "*", "seed_*", "test_scores.npz")))
        files = [f for f in files if os.path.exists(os.path.join(os.path.dirname(f), "val_scores.npz"))]
        print(f"{lab}: {len(files)} runs with test and validation scores", flush=True)
        for f in files:
            r, h = one_run(f, lab, a.n_boot); rows.append(r); hists += h
            print(f"  {r['run']} seed={r['seed']} thr grid/exact={r['thr_grid']}/{r['thr_exact']:.4f}", flush=True)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "posthoc_runs.csv"), index=False)
    pd.DataFrame(hists).to_csv(os.path.join(a.out, "posthoc_histograms.csv"), index=False)
    run_tests(R, a.out)


def run_tests(R, out):
    # paired tests across runs (unit = run; folds analysed separately), Holm within each set
    tests = []
    for lab, S in R.groupby("set"):
        for run, T in S.groupby("run"):
            for col in [c for c in T.columns if c.startswith(("ood_auroc_diff_", "miss_auroc_diff_", "top500_diff_", "top1000_diff_"))]:
                d = T[col].dropna().values
                if len(d) < 3:
                    continue
                pval, method = one_sided_wilcoxon(d)
                tests.append({"set": lab, "run": run, "endpoint": col, "n_runs": len(d), "n_zero": int((d == 0).sum()),
                              "n_positive": int((d > 0).sum()), "mean": d.mean(), "sd": d.std(ddof=1),
                              "method": method, "p_one_sided": pval})
    Tt = pd.DataFrame(tests)
    if not Tt.empty:
        Tt["p_holm_within_set"] = np.nan
        for lab, idx in Tt.groupby("set").groups.items():
            Tt.loc[idx, "p_holm_within_set"] = holm(Tt.loc[idx, "p_one_sided"])
    Tt.to_csv(os.path.join(out, "posthoc_tests.csv"), index=False)
    print(f"Wrote tests for {len(R)} runs to {out}")


if __name__ == "__main__":
    main()
