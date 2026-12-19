#!/usr/bin/env python3
"""
Shift-aware evaluation of Random Forest calibration and uncertainty for
binary BENIGN vs DoS/DDoS detection on CIC-IDS2017.

Protocols
  p0    In-distribution reference: random split grouped by exact feature
        fingerprint (reproduces the design of the current manuscript).
  loao  Leave-one-attack-family-out: DDoS, Hulk, GoldenEye, slow-rate
        (slowloris + Slowhttptest). The held-out family is never trained on.
  day   Capture-day hold-out: train/validate on Monday-Wednesday files,
        test on Thursday-Friday files (unseen DDoS + day-shifted BENIGN).

Every choice that touches the test partition (threshold, calibrator,
indicator definitions) is fixed on training-period data before the test
partition is scored. Test partitions are scored once per seed.

Usage
  python uq_ddos_eval.py --data-dir DIR --protocol loao --seeds 0 1 2 3 4 --out results
  python uq_ddos_eval.py --data-dir DIR --protocol all  --seeds 0 1 2 3 4 --out results
  python uq_ddos_eval.py --summarize results          # aggregate existing runs
"""
from __future__ import annotations

import argparse
import warnings
import glob
import zlib
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

EPS = 1e-6
FPR_TARGETS = [0.001, 0.01]
H4_BUDGETS = [500, 1000]

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
ATTACKS = {
    "DDoS": "DDoS",
    "DoS Hulk": "Hulk",
    "DoS GoldenEye": "GoldenEye",
    "DoS slowloris": "SlowRate",
    "DoS Slowhttptest": "SlowRate",
}
FAMILIES = ["DDoS", "Hulk", "GoldenEye", "SlowRate"]
ID_COLS = {"Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp", "Label",
           "Src IP", "Src Port", "Dst IP",  # CSE-CIC-IDS2018 names
           "id", "Attempted Category", "Dst Port.1"}  # corrected releases: row id and a label-derived column
DAY_SPLITS = {"cic2017": ({"Monday", "Tuesday", "Wednesday"}, {"Thursday", "Friday"}),
              # CSE-CIC-IDS2018: DoS days 15-16 Feb (Thu, Fri) -> DDoS day 21 Feb (Wed)
              "cic2018": ({"Thursday", "Friday"}, {"Wednesday"})}
TRAIN_DAYS, TEST_DAYS = DAY_SPLITS["cic2017"]


def family_of(label: str):
    """Map an original label of either dataset to BENIGN / one of FAMILIES / None (excluded)."""
    l = str(label).strip().lower()
    if l == "benign":
        return "BENIGN"
    # corrected releases (Liu et al., CNS 2022): "<attack> - Attempted" flows show no
    # malicious behaviour; the dataset authors recommend relabelling them as BENIGN
    if "attempted" in l:
        return "BENIGN"
    if l in {k.lower() for k in ATTACKS}:
        return ATTACKS[next(k for k in ATTACKS if k.lower() == l)]
    if "goldeneye" in l:
        return "GoldenEye"
    if "hulk" in l:
        return "Hulk"
    if "slowloris" in l or "slowhttptest" in l:
        return "SlowRate"
    if "ddos" in l:  # 2018: DDoS attacks-LOIC-HTTP, DDOS attack-HOIC, DDOS attack-LOIC-UDP
        return "DDoS"
    return None


def day_of(fname: str) -> str:
    base = os.path.basename(fname).lower()  # corrected releases use lower-case names
    if base.startswith("thuesday"):  # file-name typo in CSE-CIC-IDS2018 (Tuesday 20 Feb)
        return "Tuesday"
    for d in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]:
        if base.startswith(d.lower()):
            return d
    raise ValueError(f"Cannot infer capture day from file name: {base}")


BENIGN_KEEP_EVERY = 1  # set from --benign-keep-every
BENIGN_SAMPLE = "stride"  # "stride": every N-th BENIGN row in file order; "random": each BENIGN row kept with prob. 1/N
SAMPLE_SEED = 0


def _read_raw(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        sys.exit(f"No CSV files found in {data_dir}")
    for f in files:
        # chunked read: keeps memory low on large CSE-CIC-IDS2018 files, drops repeated
        # header rows and out-of-scope labels early, stores features as float32
        chunks, n_raw, offset = [], 0, 0
        rng = np.random.default_rng([SAMPLE_SEED, zlib.crc32(os.path.basename(f).encode())])
        for c in pd.read_csv(f, low_memory=False, encoding="latin-1", chunksize=200_000, dtype=str):
            c.columns = [x.strip() for x in c.columns]
            c["row_in_file"] = np.arange(offset, offset + len(c))  # original line order
            offset += len(c); n_raw += len(c)
            fam = c["Label"].map(family_of)
            keep = fam.notna()
            if BENIGN_KEEP_EVERY > 1:
                if BENIGN_SAMPLE == "stride":  # deterministic BENIGN subsampling in file order
                    keep &= (fam != "BENIGN") | (c["row_in_file"] % BENIGN_KEEP_EVERY == 0)
                else:  # seeded Bernoulli sampling, independent of file order
                    keep &= (fam != "BENIGN") | (rng.random(len(c)) < 1.0 / BENIGN_KEEP_EVERY)
            c = c[keep]
            for col in c.columns:
                if col not in ID_COLS and col != "row_in_file":
                    c[col] = pd.to_numeric(c[col], errors="coerce").astype(np.float32)
            chunks.append(c)
        df = pd.concat(chunks, ignore_index=True)
        df["source_file"] = os.path.basename(f)
        yield os.path.basename(f), n_raw, df


def _read_prepared(paths):
    """CSV(s) from the project's audited pipeline: Source_File, Source_Line,
    Original_Label, Binary_Label + features. Records from all files are pooled;
    the original train/test assignment is ignored by the new protocols."""
    frames = []
    for p in paths:
        d = pd.read_csv(p, low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        num = d.select_dtypes(include=[np.number]).columns.difference(["Source_Line"])
        d[num] = d[num].astype(np.float32)  # halves memory; sklearn trees use float32 anyway
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    del frames
    d = d.rename(columns={"Original_Label": "Label"})
    d["source_file"] = d["Source_File"].astype(str).map(os.path.basename)
    d["row_in_file"] = pd.to_numeric(d["Source_Line"], errors="coerce").fillna(-1).astype(np.int64)
    d = d.drop(columns=["Source_File", "Source_Line", "Binary_Label"], errors="ignore")
    for f, g in d.groupby("source_file", sort=True):
        yield f, len(g), g.sort_values("row_in_file").copy()


def load_cicids(data_dir, block_rows, prepared=None):
    parts, info = [], {"files": {}, "input": "prepared" if prepared else "raw"}
    for fname, n_raw, df in (_read_prepared(prepared) if prepared else _read_raw(data_dir)):
        df["Label"] = df["Label"].astype(str).str.strip()
        fam = df["Label"].map(family_of)
        df = df[fam.notna()].copy()
        df["family"] = fam[fam.notna()].values
        df["day"] = day_of(fname)
        f = fname
        # Time groups: real 5-minute windows when a Timestamp column exists
        # (TrafficLabelling release); otherwise contiguous row blocks (proxy).
        if "Timestamp" in df.columns:
            raw_ts = df["Timestamp"].astype(str).str.strip()
            ts = pd.to_datetime(raw_ts, errors="coerce", format="%d/%m/%Y %H:%M:%S")
            miss = ts.isna()
            if miss.any():  # ISO format of the corrected releases (e.g. 2017-07-05 11:42:42.790920)
                try:
                    iso = pd.to_datetime(raw_ts.where(miss), errors="coerce", format="ISO8601")
                except (ValueError, TypeError):
                    iso = pd.to_datetime(raw_ts.where(miss), errors="coerce")
                ts = ts.fillna(iso)
            miss = ts.isna()
            if miss.any():  # any other format
                ts = ts.fillna(pd.to_datetime(raw_ts.where(miss), errors="coerce", dayfirst=True))
            win = ts.dt.floor("5min").dt.strftime("%Y%m%d%H%M").fillna("NaT").astype(str)
            # a 5-minute window is split further into blocks of at most block_rows records
            # in file order, so that no group (e.g. unparsed timestamps, or one dense
            # attack window) can move a whole family into one partition
            blk = (df["row_in_file"] // block_rows).astype(str)
            df["time_group"] = df["source_file"] + "|" + win + "|blk" + blk
            info["time_grouping"] = f"timestamp_5min_x_row_block_{block_rows}"
            info.setdefault("unparsed_timestamps", {})[fname] = int(ts.isna().sum())
        else:
            df["time_group"] = df["source_file"] + "|blk" + (df["row_in_file"] // block_rows).astype(str)
            # row blocks follow the original file order (a proxy for time; CICFlowMeter
            # writes flows roughly in completion order)
            info.setdefault("time_grouping", f"row_block_{block_rows}")
        info["files"][f] = {"rows_read": n_raw, "kept_rows": len(df)}
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    feats = [c for c in df.columns
             if c not in ID_COLS | {"source_file", "day", "row_in_file", "time_group", "family"}
             and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feats].astype(np.float32).replace([np.inf, -np.inf], np.nan)
    # drop constant columns (computed on the whole pool only for definition; no
    # labels are used, so this does not leak target information)
    const = [c for c in feats if X[c].nunique(dropna=True) <= 1]
    feats = [c for c in feats if c not in const]
    df[feats] = X[feats]
    df["y"] = (df["family"] != "BENIGN").astype(np.int8)
    fp = pd.util.hash_pandas_object(df[feats].round(10), index=False)
    df["fp_group"] = fp.values
    gs = df.groupby("time_group").size()
    info["time_groups"] = {"n": int(len(gs)), "max_size": int(gs.max()), "median_size": float(gs.median())}
    info.update(n_rows=len(df), n_features=len(feats), dropped_constant=const,
                features=feats, label_counts=df["Label"].value_counts().to_dict(),
                family_counts=df["family"].value_counts().to_dict())
    return df, feats, info


# ----------------------------------------------------------------------------
# Splits: each returns dicts of index arrays; test sets are never touched
# before the final scoring step.
# ----------------------------------------------------------------------------
def _gsplit(idx, groups, test_size, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    a, b = next(gss.split(idx, groups=groups))
    return idx[a], idx[b]


def split_p0(df, split_seed):
    idx = np.arange(len(df))
    pool, test = _gsplit(idx, df["fp_group"].values, 0.20, split_seed)
    tr, va = _gsplit(pool, df["fp_group"].values[pool], 0.20, split_seed)
    return [("p0", {"train": tr, "val": va, "test_id": test, "test_unseen": np.array([], int)})]


def split_loao(df, split_seed):
    out = []
    for fam in FAMILIES:
        unseen = np.where(df["family"].values == fam)[0]
        known = np.where(df["family"].values != fam)[0]
        g = df["time_group"].values
        pool, test_id = _gsplit(known, g[known], 0.20, split_seed)
        tr, va = _gsplit(pool, g[pool], 0.20, split_seed)
        out.append((f"loao_{fam}", {"train": tr, "val": va, "test_id": test_id, "test_unseen": unseen}))
    return out


def split_day(df, split_seed):
    d = df["day"].values
    trainpool = np.where(np.isin(d, list(TRAIN_DAYS)))[0]
    test = np.where(np.isin(d, list(TEST_DAYS)))[0]
    tr, va = _gsplit(trainpool, df["time_group"].values[trainpool], 0.20, split_seed)
    fam_train = set(df["family"].values[tr])
    is_unseen = ~np.isin(df["family"].values[test], list(fam_train))
    return [("day", {"train": tr, "val": va, "test_id": test[~is_unseen], "test_unseen": test[is_unseen]})]


# ----------------------------------------------------------------------------
# Model, scores, calibration
# ----------------------------------------------------------------------------
@dataclass
class RFConfig:
    n_estimators: int = 100
    max_samples: int = 300_000
    max_leaf_nodes: int = 512
    min_samples_leaf: int = 5
    max_features: str = "sqrt"
    class_weight: str | None = "balanced_subsample"
    n_jobs: int = -1


def fit_rf(X, y, cfg: RFConfig, seed):
    rf = RandomForestClassifier(
        n_estimators=cfg.n_estimators, max_samples=min(cfg.max_samples, len(y)),
        max_leaf_nodes=cfg.max_leaf_nodes, min_samples_leaf=cfg.min_samples_leaf,
        max_features=cfg.max_features, class_weight=cfg.class_weight,
        bootstrap=True, n_jobs=cfg.n_jobs, random_state=seed)
    return rf.fit(X, y)


def tree_probs(rf, X, chunk=200_000):
    """T x N matrix of per-tree positive-class probabilities (float32)."""
    out = np.empty((len(rf.estimators_), X.shape[0]), dtype=np.float32)
    for s in range(0, X.shape[0], chunk):
        Xs = X[s:s + chunk]
        for t, est in enumerate(rf.estimators_):
            pos = list(est.classes_).index(1) if 1 in est.classes_ else None
            out[t, s:s + chunk] = 0.0 if pos is None else est.predict_proba(Xs)[:, pos]
    return out


def h2(p):
    p = np.clip(p, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return np.nan_to_num(h, nan=0.0)


def uncertainty_scores(P, thr):
    """Higher = more uncertain. P is T x N per-tree probabilities."""
    pbar = P.mean(0).astype(np.float64)  # same precision as earlier runs
    pred_ent = h2(pbar)
    # per-tree quantities in record chunks: a float64 copy of the whole T x N matrix
    # needs about 2 GB per million records and caused out-of-memory kills
    N = P.shape[1]
    exp_ent, var, votes = np.empty(N), np.empty(N), np.empty(N)
    for s in range(0, N, 100_000):
        Pc = P[:, s:s + 100_000].astype(np.float64)
        exp_ent[s:s + 100_000] = h2(Pc).mean(0)
        var[s:s + 100_000] = Pc.var(0)
        votes[s:s + 100_000] = (Pc >= 0.5).mean(0)
    dist = np.abs(pbar - thr)
    return {
        # reference score; predictive entropy induces the same ranking (binary case)
        "confidence": 1.0 - np.maximum(pbar, 1.0 - pbar),
        "pred_entropy": pred_ent,
        "exp_entropy": exp_ent,                              # aleatoric component
        "mutual_info": np.maximum(pred_ent - exp_ent, 0.0),  # epistemic component
        "variance": var,
        "disagreement": 1.0 - np.maximum(votes, 1.0 - votes),
        "thr_dist_raw": -dist,
        "thr_dist_norm": -dist / np.where(pbar < thr, thr, 1.0 - thr),
    }, pbar


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Calibrator:
    def __init__(self, kind):
        self.kind = kind

    def _feat(self, p):
        p = np.clip(p, EPS, 1 - EPS)
        if self.kind == "platt_logit":
            return _logit(p)[:, None]
        if self.kind == "beta":  # Kull et al. (2017), 3-parameter beta calibration
            return np.column_stack([np.log(p), -np.log(1 - p)])
        raise ValueError(self.kind)

    def fit(self, p, y):
        if self.kind == "raw":
            return self
        if self.kind == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        else:
            self.m = LogisticRegression(C=1e6, max_iter=2000).fit(self._feat(p), y)
        return self

    def predict(self, p):
        if self.kind == "raw":
            return p
        if self.kind == "isotonic":
            return self.m.predict(p)
        return self.m.predict_proba(self._feat(p))[:, 1]


CALIBRATORS = ["raw", "platt_logit", "isotonic", "beta"]


def calib_metrics(p, y, n_bins=15):
    p = np.clip(p, 0, 1)
    pc = np.clip(p, EPS, 1 - EPS)
    out = {"n": int(len(y)), "brier": float(np.mean((p - y) ** 2)),
           "nll": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))}
    bins = []
    # equal-width
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    ece, mce = 0.0, 0.0
    for k in range(n_bins):
        m = b == k
        if m.sum() == 0:
            continue
        gap = abs(p[m].mean() - y[m].mean())
        ece += m.mean() * gap
        mce = max(mce, gap)
        bins.append({"scheme": "width", "bin": k, "n": int(m.sum()),
                     "mean_p": float(p[m].mean()), "freq": float(y[m].mean()), "gap": float(gap)})
    out.update(ece=float(ece), mce=float(mce))
    # adaptive (equal-mass) ECE
    order = np.argsort(p, kind="mergesort")
    aece = 0.0
    for k, chunk in enumerate(np.array_split(order, n_bins)):
        if len(chunk) == 0:
            continue
        gap = abs(p[chunk].mean() - y[chunk].mean())
        aece += len(chunk) / len(p) * gap
        bins.append({"scheme": "mass", "bin": k, "n": int(len(chunk)),
                     "mean_p": float(p[chunk].mean()), "freq": float(y[chunk].mean()), "gap": float(gap)})
    out["adaptive_ece"] = float(aece)
    # interior region where triage decisions are made
    m = (p > 0.05) & (p < 0.95)
    out["interior_n"] = int(m.sum())
    if m.sum() >= 30:
        out["interior_ece"] = _interior_ece(p[m], y[m], n_bins)
    else:
        out["interior_ece"] = None
    return out, bins


def _interior_ece(p, y, n_bins):
    edges = np.linspace(0.05, 0.95, n_bins + 1)
    b = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)



def select_threshold(p, y):
    grid = np.round(np.arange(0.1, 0.91, 0.1), 2)
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))]), dict(zip(map(float, grid), map(float, f1s)))


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------
def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def safe_ap(y, s):
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else None


def grouped_boot_diff(target, s_a, s_b, groups, n_boot, seed):
    """Percentile CI of AUROC(s_a) - AUROC(s_b), resampling whole groups."""
    if n_boot <= 0 or not (0 < target.sum() < len(target)):
        return None
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), len(ug))
        ix = np.concatenate([members[g] for g in pick])
        t = target[ix]
        if 0 < t.sum() < len(t):
            diffs.append(roc_auc_score(t, s_a[ix]) - roc_auc_score(t, s_b[ix]))
    if len(diffs) < 0.8 * n_boot:
        return None
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi), "n_valid": len(diffs)}


def budget_table(scores, targets, budgets):
    """Records caught in the top-K of each score. Ties at the cutoff are split in
    expectation (uniform random tie-breaking), so no target is favoured by row order."""
    rows = []
    for name, s in scores.items():
        for K in budgets:
            if K > len(s):
                continue
            kth = np.partition(-s, K - 1)[K - 1] * -1.0  # K-th largest score value
            above = s > kth
            tied = s == kth
            slots = K - int(above.sum())
            row = {"score": name, "budget": K, "records_tied_at_cutoff": int(tied.sum())}
            for tname, t in targets.items():
                exp = t[above].sum() + slots * (t[tied].mean() if tied.any() else 0.0)
                row[tname] = float(exp)
            rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------
def _topk_count(s, t, K):
    if K > len(s):
        return np.nan
    kth = -np.partition(-s, K - 1)[K - 1]
    above, tied = s > kth, s == kth
    return t[above].sum() + (K - above.sum()) * t[tied].mean()


def boot_budget_diff(scores, target, groups, budgets, names, n_boot, seed):
    """Point difference and grouped-bootstrap 95% CI of (score - confidence) in
    targets caught in the top-K. Groups are resampled whole."""
    out = {}
    base = {K: _topk_count(scores["confidence"], target, K) for K in budgets}
    point = {n: {K: float(_topk_count(scores[n], target, K) - base[K]) for K in budgets} for n in names}
    if n_boot <= 0 or target.sum() == 0:
        return {n: {str(K): {"diff": point[n][K]} for K in budgets} for n in names}
    rng = np.random.default_rng(seed + 1000)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    draws = {n: {K: [] for K in budgets} for n in names}
    for _ in range(n_boot):
        ix = np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))])
        t = target[ix]
        c = {K: _topk_count(scores["confidence"][ix], t, K) for K in budgets}
        for n in names:
            sn = scores[n][ix]
            for K in budgets:
                draws[n][K].append(_topk_count(sn, t, K) - c[K])
    for n in names:
        out[n] = {}
        for K in budgets:
            lo, hi = np.nanpercentile(draws[n][K], [2.5, 97.5])
            out[n][str(K)] = {"diff": point[n][K], "lo": float(lo), "hi": float(hi)}
    return out


def run_one(df, feats, name, sp, seed, cfg, args, outdir):
    t0 = time.time()
    X = df[feats].values
    y = df["y"].values.astype(int)
    tr, va = sp["train"], sp["val"]
    te = np.concatenate([sp["test_id"], sp["test_unseen"]])
    unseen = np.r_[np.zeros(len(sp["test_id"]), int), np.ones(len(sp["test_unseen"]), int)]

    imp = SimpleImputer(strategy="median").fit(X[tr])
    Xtr, Xva, Xte = imp.transform(X[tr]), imp.transform(X[va]), imp.transform(X[te])
    rf = fit_rf(Xtr, y[tr], cfg, seed)

    # --- everything below until "TEST" uses validation data only ---
    Pva = tree_probs(rf, Xva)
    pva = Pva.mean(0).astype(np.float64)
    thr, f1grid = select_threshold(pva, y[va])
    # operating points at fixed FPR, set on validation BENIGN only (no test data)
    pb_val = np.sort(pva[y[va] == 0])
    fpr_thr = {}
    for target in FPR_TARGETS:
        k = int(np.floor(target * len(pb_val)))
        fpr_thr[target] = float(pb_val[len(pb_val) - k - 1]) if k < len(pb_val) else -np.inf
    # calibrator selection: fit on half of validation groups, choose by NLL on the other half
    vg = df["time_group"].values[va] if name != "p0" else df["fp_group"].values[va]
    a, b = _gsplit(np.arange(len(va)), vg, 0.5, seed)
    sel = {}
    if len(np.unique(y[va][a])) == 2 and len(np.unique(y[va][b])) == 2:
        for k in CALIBRATORS:
            c = Calibrator(k).fit(pva[a], y[va][a])
            sel[k] = calib_metrics(c.predict(pva[b]), y[va][b])[0]["nll"]
        chosen = min(sel, key=sel.get)
    else:  # a validation half holds one class only: no basis for selection
        chosen = "raw"
    cals = {k: Calibrator(k).fit(pva, y[va]) for k in CALIBRATORS}  # refit on full validation
    sva, _ = uncertainty_scores(Pva, thr)
    err_va = ((pva >= thr).astype(int) != y[va]).astype(int)
    val_rank = {k: {"auroc": safe_auc(err_va, v), "ap": safe_ap(err_va, v)} for k, v in sva.items()}
    best_val_score = max((k for k in sva if k not in ("pred_entropy",)),
                         key=lambda k: (val_rank[k]["ap"] or -1))
    del Pva

    # --- TEST: scored once, nothing is fitted or selected below this line ---
    Pte = tree_probs(rf, Xte)
    ste, pte = uncertainty_scores(Pte, thr)
    del Pte
    yte = y[te]
    pred = (pte >= thr).astype(int)
    err = (pred != yte).astype(int)
    fn = ((pred == 0) & (yte == 1)).astype(int)
    groups = df["time_group"].values[te]

    # every family that is meant to be known must be present in training
    fam_tr = df["family"].values[tr]
    fam_all = set(df["family"].values[np.concatenate([tr, va, sp["test_id"]])])
    coverage = {f: float((fam_tr == f).sum() / max(1, (df["family"].values == f).sum())) for f in sorted(fam_all)}
    res = {"run": name, "seed": seed, "split_seed": sp.get("split_seed"), "threshold": thr,
           "train_coverage_of_known_families": coverage, "val_f1_grid": f1grid,
           "calibrator_selected_on_val": chosen, "val_selection_nll": sel,
           "score_selected_on_val": best_val_score, "val_error_ranking": val_rank,
           "n": {"train": int(len(tr)), "val": int(len(va)), "test_id": int(len(sp["test_id"])),
                 "test_unseen": int(len(sp["test_unseen"])), "val_errors": int(err_va.sum()),
                 "test_errors": int(err.sum()), "test_fn": int(fn.sum())}}
    m_id = unseen == 0
    res["classification_id"] = {
        "f1": float(f1_score(yte[m_id], pred[m_id], zero_division=0)),
        "fp": int(((pred == 1) & (yte == 0) & m_id).sum()),
        "fn": int(((pred == 0) & (yte == 1) & m_id).sum()),
        "fpr": float(((pred == 1) & (yte == 0) & m_id).sum() / max(1, ((yte == 0) & m_id).sum())),
        "note": "f1 is 0 by definition when the in-distribution test has no attacks (day protocol)"}
    if unseen.any():
        res["unseen_recall"] = float(pred[unseen == 1].mean())

    # calibration on in-distribution and on unseen/shifted parts separately
    calib, binrows = {}, []
    for part, m in [("test_id", m_id), ("test_all", np.ones_like(m_id, bool))]:
        for k, c in cals.items():
            met, bins = calib_metrics(c.predict(pte[m]), yte[m])
            calib[f"{part}|{k}"] = met
            binrows += [{**r, "part": part, "calibrator": k} for r in bins]
    res["calibration"] = calib

    # error ranking (H4 support), OOD (H1), confident misses (H2)
    res["error_ranking"] = {k: {"auroc": safe_auc(err, v), "ap": safe_ap(err, v)} for k, v in ste.items()}
    if unseen.any():
        res["ood_auroc"] = {k: safe_auc(unseen, v) for k, v in ste.items()}
        # missed unseen-family records vs correctly classified benign records
        miss_u = (unseen == 1) & (pred == 0)
        ok_benign = (unseen == 0) & (yte == 0) & (pred == 0)
        m2 = miss_u | ok_benign
        tgt2 = miss_u[m2].astype(int)
        res["n"]["missed_unseen"] = int(miss_u.sum())
        res["missed_unseen_auroc"] = {k: safe_auc(tgt2, v[m2]) for k, v in ste.items()}
        res["boot_vs_confidence"] = {}
        for k in ["mutual_info", "variance", "disagreement", "exp_entropy"]:
            res["boot_vs_confidence"][k] = {
                "ood": grouped_boot_diff(unseen, ste[k], ste["confidence"], groups, args.n_boot, seed),
                "missed_unseen": grouped_boot_diff(tgt2, ste[k][m2], ste["confidence"][m2],
                                                   groups[m2], args.n_boot, seed)}
    # sanity: predictive entropy and confidence must rank identically
    r1 = pd.Series(ste["pred_entropy"]).rank(method="min").values
    r2 = pd.Series(ste["confidence"]).rank(method="min").values
    res["sanity_entropy_confidence_rank_identical"] = bool(np.array_equal(r1, r2))

    targets = {"errors_caught": err, "fn_caught": fn, "unseen_caught": unseen,
               "missed_unseen_caught": ((unseen == 1) & (pred == 0)).astype(int)}
    res["budgets"] = budget_table(ste, targets, args.budgets)
    miss_u_all = targets["missed_unseen_caught"]
    n_miss = int(miss_u_all.sum())
    for b in res["budgets"]:  # fraction of the missed unseen-family attacks recovered
        b["missed_unseen_recall"] = (b["missed_unseen_caught"] / n_miss) if n_miss else None
    # fixed-FPR operating points with thresholds chosen on validation
    res["fixed_fpr_val_threshold"] = {}
    m_ben = (unseen == 0) & (yte == 0)
    for target, t in fpr_thr.items():
        res["fixed_fpr_val_threshold"][str(target)] = {
            "threshold": t, "test_fpr": float((pte[m_ben] > t).mean()),
            "unseen_detection": float((pte[unseen == 1] > t).mean()) if unseen.any() else None,
            "known_attack_detection": float((pte[(unseen == 0) & (yte == 1)] > t).mean())
                                       if ((unseen == 0) & (yte == 1)).any() else None}
    # H4: grouped-bootstrap CI of (score - confidence) in missed attacks recovered at fixed budgets
    tgt = miss_u_all if unseen.any() else fn
    res["h4_target"] = "missed_unseen" if unseen.any() else "fn"
    res["boot_budget_vs_confidence"] = boot_budget_diff(
        ste, tgt, groups, H4_BUDGETS, ["mutual_info", "variance", "disagreement"], args.n_boot, seed)
    res["runtime_s"] = round(time.time() - t0, 1)

    d = os.path.join(outdir, name, f"seed_{seed}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    pd.DataFrame(binrows).to_csv(os.path.join(d, "calibration_bins.csv"), index=False)
    if args.save_scores:  # per-record test outputs, for re-analysis without retraining
        np.savez_compressed(os.path.join(d, "val_scores.npz"), row=va, y=y[va].astype(np.int8),
                            p=pva.astype(np.float32), threshold=thr)
        np.savez_compressed(os.path.join(d, "test_scores.npz"), row=te, y=yte.astype(np.int8),
                            group=pd.factorize(groups)[0].astype(np.int32),
                            unseen=unseen.astype(np.int8), p=pte.astype(np.float32),
                            pred=pred.astype(np.int8), threshold=thr,
                            **{k: v.astype(np.float32) for k, v in ste.items()})
    print(f"[{name} seed={seed}] thr={thr} test_err={err.sum()} "
          f"unseen={len(sp['test_unseen'])} cal={chosen} ({res['runtime_s']}s)", flush=True)
    return res


# ----------------------------------------------------------------------------
# Aggregation across seeds and folds
# ----------------------------------------------------------------------------
EPI = ["mutual_info", "variance", "disagreement", "exp_entropy", "thr_dist_norm", "thr_dist_raw"]


def summarize(outdir):
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(outdir, "*", "seed_*", "metrics.json"))]
    if not runs:
        sys.exit(f"No runs under {outdir}")
    rows = []
    for r in runs:
        base = {"run": r["run"], "seed": r["seed"], "split_seed": r.get("split_seed")}
        for k, v in r["error_ranking"].items():
            rows.append({**base, "metric": "error_auroc", "score": k, "value": v["auroc"]})
            rows.append({**base, "metric": "error_ap", "score": k, "value": v["ap"]})
        for key in ["ood_auroc", "missed_unseen_auroc"]:
            for k, v in r.get(key, {}).items():
                rows.append({**base, "metric": key, "score": k, "value": v})
        for k, v in r["calibration"].items():
            part, cal = k.split("|")
            for m in ["brier", "nll", "ece", "adaptive_ece", "mce", "interior_ece"]:
                rows.append({**base, "metric": f"{m}|{part}", "score": cal, "value": v[m]})
        if "unseen_recall" in r:
            rows.append({**base, "metric": "unseen_recall", "score": "-", "value": r["unseen_recall"]})
        rows.append({**base, "metric": "id_f1", "score": "-", "value": r["classification_id"]["f1"]})
        for b in r["budgets"]:
            for t in ["errors_caught", "fn_caught", "unseen_caught", "missed_unseen_caught"]:
                if t in b:
                    rows.append({**base, "metric": f"budget{b['budget']}|{t}", "score": b["score"], "value": b[t]})
    long = pd.DataFrame(rows).dropna(subset=["value"])
    long.to_csv(os.path.join(outdir, "all_runs_long.csv"), index=False)
    agg = (long.groupby(["run", "metric", "score"])["value"]
           .agg(mean="mean", sd="std", n_seeds="count").reset_index())
    agg.to_csv(os.path.join(outdir, "summary_mean_sd.csv"), index=False)

    # paired tests vs confidence across all (fold x seed) pairs, per metric
    tests = []
    for metric in ["ood_auroc", "missed_unseen_auroc", "error_auroc", "error_ap"]:
        sub = long[long.metric == metric]
        if sub.empty:
            continue
        piv = sub.pivot_table(index=["run", "seed"], columns="score", values="value")
        if "confidence" not in piv:
            continue
        for k in EPI:
            if k not in piv:
                continue
            d = (piv[k] - piv["confidence"]).dropna()
            if len(d) < 5:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            tests.append({"metric": metric, "score": k, "n_pairs": len(d), "mean_diff": d.mean(),
                          "median_diff": d.median(), "n_positive": int((d > 0).sum()),
                          "wilcoxon_p": p})
    pd.DataFrame(tests).to_csv(os.path.join(outdir, "paired_tests_vs_confidence.csv"), index=False)

    # bootstrap-CI decision rule for H1/H2 (per fold, per seed)
    dec = []
    for r in runs:
        for k, v in r.get("boot_vs_confidence", {}).items():
            for tgt, ci in v.items():
                if ci:
                    dec.append({"run": r["run"], "seed": r["seed"], "score": k, "target": tgt,
                                "lo": ci["lo"], "hi": ci["hi"], "excludes_zero_positive": ci["lo"] > 0})
    pd.DataFrame(dec).to_csv(os.path.join(outdir, "bootstrap_ci_vs_confidence.csv"), index=False)

    # H4 (prespecified, see README): per run, CI of (score - confidence) in missed
    # unseen-family attacks recovered at K = 500 and 1,000.
    h4 = []
    for r in runs:
        for n, byk in r.get("boot_budget_vs_confidence", {}).items():
            for K, v in byk.items():
                h4.append({"run": r["run"], "seed": r["seed"], "split_seed": r.get("split_seed"),
                           "target": r.get("h4_target"), "score": n, "budget": int(K), **v})
    h4 = pd.DataFrame(h4)
    h4.to_csv(os.path.join(outdir, "h4_budget_ci_vs_confidence.csv"), index=False)
    if not h4.empty and "lo" in h4:
        h4["ci_above_0"] = h4["lo"] > 0
        h4["ci_below_0"] = h4["hi"] < 0
        agg4 = h4.groupby(["run", "score", "budget"]).agg(
            n_runs=("diff", "size"), mean_diff=("diff", "mean"), sd_diff=("diff", "std"),
            n_diff_positive=("diff", lambda x: int((x > 0).sum())),
            n_ci_above_0=("ci_above_0", "sum"), n_ci_below_0=("ci_below_0", "sum")).reset_index()
        pv = []
        for _, g in h4.groupby(["run", "score", "budget"]):
            d = g["diff"].dropna()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pv.append(wilcoxon(d, alternative="greater").pvalue if len(d) >= 5 and np.any(d != 0) else np.nan)
        agg4["wilcoxon_greater_p"] = pv
        agg4.to_csv(os.path.join(outdir, "h4_summary.csv"), index=False)

    fx = []
    for r in runs:
        for target, v in r.get("fixed_fpr_val_threshold", {}).items():
            fx.append({"run": r["run"], "seed": r["seed"], "split_seed": r.get("split_seed"),
                       "target_fpr": float(target), **v})
    if fx:
        fx = pd.DataFrame(fx)
        fx.to_csv(os.path.join(outdir, "fixed_fpr_val_threshold_runs.csv"), index=False)
        fx.groupby(["run", "target_fpr"])[["test_fpr", "unseen_detection", "known_attack_detection"]] \
          .agg(["mean", "std"]).to_csv(os.path.join(outdir, "fixed_fpr_val_threshold_summary.csv"))
    print(f"Wrote summaries for {len(runs)} runs to {outdir}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", help="folder with the original CSVs (CIC-IDS2017 or CSE-CIC-IDS2018)")
    ap.add_argument("--benign-keep-every", type=int, default=1,
                    help="keep only every N-th BENIGN record in file order (memory limit); attacks are all kept")
    ap.add_argument("--benign-sample", choices=["stride", "random"], default="stride",
                    help="how --benign-keep-every selects BENIGN rows (default: every N-th row in file order)")
    ap.add_argument("--sample-seed", type=int, default=0, help="seed for --benign-sample random")
    ap.add_argument("--max-leaf-nodes", type=int, default=512)
    ap.add_argument("--dataset", choices=["cic2017", "cic2018"], default="cic2017",
                    help="selects the capture-day split (labels are mapped automatically)")
    ap.add_argument("--prepared-csv", nargs="+",
                    help="instead of --data-dir: the project's audited CSVs with Source_File, "
                         "Source_Line, Original_Label (e.g. binary_train.csv binary_test.csv)")
    ap.add_argument("--protocol", choices=["p0", "loao", "day", "all"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--split-seed", type=int, default=42,
                    help="fixed split seed; model seeds vary (use --vary-split to vary both)")
    ap.add_argument("--vary-split", action="store_true")
    ap.add_argument("--class-weight", choices=["balanced_subsample", "none"], default="balanced_subsample")
    ap.add_argument("--n-estimators", type=int, default=100)
    ap.add_argument("--max-samples", type=int, default=300_000)
    ap.add_argument("--block-rows", type=int, default=5000,
                    help="row-block size for time groups when no Timestamp column exists")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--budgets", type=int, nargs="+", default=[100, 500, 1000, 5000])
    ap.add_argument("--save-scores", action="store_true", help="write per-record test scores (npz)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--summarize", metavar="DIR")
    args = ap.parse_args()

    if args.summarize:
        return summarize(args.summarize)
    if not (args.data_dir or args.prepared_csv):
        ap.error("--data-dir or --prepared-csv is required unless --summarize is used")

    global TRAIN_DAYS, TEST_DAYS, BENIGN_KEEP_EVERY, BENIGN_SAMPLE, SAMPLE_SEED
    TRAIN_DAYS, TEST_DAYS = DAY_SPLITS[args.dataset]
    BENIGN_KEEP_EVERY = max(1, args.benign_keep_every)
    BENIGN_SAMPLE, SAMPLE_SEED = args.benign_sample, args.sample_seed
    cfg = RFConfig(n_estimators=args.n_estimators, max_samples=args.max_samples,
                   max_leaf_nodes=args.max_leaf_nodes,
                   class_weight=None if args.class_weight == "none" else args.class_weight)
    outdir = os.path.join(args.out, f"cw_{args.class_weight}")
    os.makedirs(outdir, exist_ok=True)
    df, feats, info = load_cicids(args.data_dir, args.block_rows, args.prepared_csv)
    info["run_config"] = {**vars(args), "rf": asdict(cfg)}
    info["env"] = {"python": sys.version.split()[0], "sklearn": sklearn.__version__,
                   "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform()}
    with open(os.path.join(outdir, "data_and_config.json"), "w") as f:
        json.dump(info, f, indent=1, default=str)
    print(f"Loaded {info['n_rows']} rows, {info['n_features']} features, grouping={info['time_grouping']}")

    protos = ["p0", "loao", "day"] if args.protocol == "all" else [args.protocol]
    splitters = {"p0": split_p0, "loao": split_loao, "day": split_day}
    for seed in args.seeds:
        ss = seed if args.vary_split else args.split_seed
        for p in protos:
            for name, sp in splitters[p](df, ss):
                sp["split_seed"] = ss
                run_one(df, feats, name, sp, seed, cfg, args, outdir)
    summarize(outdir)


if __name__ == "__main__":
    main()
