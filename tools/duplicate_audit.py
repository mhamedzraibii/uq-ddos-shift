#!/usr/bin/env python3
"""
Exact-duplicate audit of the splits used in a run folder.

Reloads the data with the run's own settings (read from its data_and_config.json),
rebuilds every split for every seed exactly as src/uq_ddos_eval.py does, and counts
test flows whose feature vector (rounded to 10 decimals) also occurs in the training
set, separately for:

  test_known          known-family and BENIGN test flows
  test_unseen         flows of the held-out family
  unseen_as_benign    held-out-family flows whose exact feature vector appears in
                      training with the BENIGN label (a direct reason for a low score)

Only P0 groups by feature fingerprint; LOAO and the day split group by time, so
this audit reports how much exact overlap those protocols allow.

Usage:
  python tools/duplicate_audit.py --run RUN_ROOT [--out duplicate_audit.csv]
RUN_ROOT is a folder written by src/uq_ddos_eval.py (e.g. .../cw_balanced_subsample).
The data paths stored in its data_and_config.json must exist on this machine.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import uq_ddos_eval as U  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="duplicate_audit.csv")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.run, "data_and_config.json")))["run_config"]
    U.TRAIN_DAYS, U.TEST_DAYS = U.DAY_SPLITS[cfg.get("dataset", "cic2017")]
    U.BENIGN_KEEP_EVERY = max(1, cfg.get("benign_keep_every", 1))
    U.BENIGN_SAMPLE = cfg.get("benign_sample", "stride")
    U.SAMPLE_SEED = cfg.get("sample_seed", 0)
    df, feats, info = U.load_cicids(cfg.get("data_dir"), cfg.get("block_rows", 5000), cfg.get("prepared_csv"))
    fp = df["fp_group"].values
    benign = (df["family"].values == "BENIGN")
    rows = []
    for seed in cfg["seeds"]:
        ss = seed if cfg.get("vary_split") else cfg.get("split_seed", 42)
        for split in (U.split_p0, U.split_loao, U.split_day):
            for name, sp in split(df, ss):
                tr = sp["train"]
                tr_fp = set(fp[tr])
                tr_benign_fp = set(fp[tr[benign[tr]]])
                r = {"run": name, "seed": seed, "train": len(tr)}
                for part in ["test_id", "test_unseen"]:
                    idx = sp[part]
                    r[f"{part}_n"] = len(idx)
                    r[f"{part}_dup_in_train"] = int(np.isin(fp[idx], list(tr_fp)).sum()) if len(idx) else 0
                if len(sp["test_unseen"]):
                    r["unseen_dup_as_benign"] = int(np.isin(fp[sp["test_unseen"]], list(tr_benign_fp)).sum())
                rows.append(r)
                print(r, flush=True)
    D = pd.DataFrame(rows)
    for part in ["test_id", "test_unseen"]:
        D[f"{part}_dup_share"] = D[f"{part}_dup_in_train"] / D[f"{part}_n"].replace(0, np.nan)
    D.to_csv(a.out, index=False)
    print(D.groupby("run")[["test_id_dup_share", "test_unseen_dup_share", "unseen_dup_as_benign"]]
          .mean().round(4).to_string())
    print(f"Written to {a.out}")


if __name__ == "__main__":
    main()
