#!/usr/bin/env bash
# Reproduces every run reported in the paper, in the order they were run.
# Set the four data paths below. Runs are sequential on purpose: corrected
# CSE-CIC-IDS2018 comes close to 11 GB of RAM, so do not start two at once.
# Times are for 6 CPU cores: about 3 h for each CIC-IDS2017 set, about 12 h for
# corrected CSE-CIC-IDS2018.
set -euo pipefail

CIC2017_PREPARED=${CIC2017_PREPARED:-$HOME/cic2017_binary}       # binary_train.csv, binary_test.csv
CIC2017_CORRECTED=${CIC2017_CORRECTED:-$HOME/cns/cic2017_improved} # monday.csv ... friday.csv
CSE2018_ORIGINAL=${CSE2018_ORIGINAL:-$HOME/cic2018}                # 15, 16 and 21 Feb CSVs
CSE2018_CORRECTED=${CSE2018_CORRECTED:-$HOME/cns/cse2018_improved} # 15, 16 and 21 Feb CSVs
OUT=${OUT:-$HOME/uq_runs}

EVAL="python src/uq_ddos_eval.py --protocol all --save-scores"

# 1. Original CIC-IDS2017, fixed split (split seed 42), model seeds 0-4
$EVAL --prepared-csv "$CIC2017_PREPARED/binary_train.csv" "$CIC2017_PREPARED/binary_test.csv" \
      --seeds 0 1 2 3 4 --out "$OUT/cic2017_original_split42"

# 2. Original CIC-IDS2017, a new split for every seed, model seeds 10-14
$EVAL --prepared-csv "$CIC2017_PREPARED/binary_train.csv" "$CIC2017_PREPARED/binary_test.csv" \
      --seeds 10 11 12 13 14 --vary-split --out "$OUT/cic2017_original_splits"

# 3. Ablation: no class weighting (reported in the supplement only)
$EVAL --prepared-csv "$CIC2017_PREPARED/binary_train.csv" "$CIC2017_PREPARED/binary_test.csv" \
      --seeds 0 1 2 3 4 --class-weight none --out "$OUT/cic2017_original_nocw"

# 4. Corrected CIC-IDS2017 (Liu et al., CNS 2022)
$EVAL --data-dir "$CIC2017_CORRECTED" --dataset cic2017 --seeds 0 1 2 3 4 --vary-split \
      --out "$OUT/cic2017_corrected"

# 5. Original CSE-CIC-IDS2018
$EVAL --data-dir "$CSE2018_ORIGINAL" --dataset cic2018 --seeds 0 1 2 3 4 --vary-split \
      --out "$OUT/cse2018_original"

# 6. Corrected CSE-CIC-IDS2018, every 20th BENIGN record kept (memory limit)
$EVAL --data-dir "$CSE2018_CORRECTED" --dataset cic2018 --benign-keep-every 20 \
      --seeds 0 1 2 3 4 --vary-split --out "$OUT/cse2018_corrected"

# Post-hoc analyses: exact thresholds, 2,000-resample paired bootstrap, Holm, histograms
python src/posthoc.py --runs "$OUT/cic2017_original_split42/cw_balanced_subsample" \
                             "$OUT/cic2017_original_splits/cw_balanced_subsample" \
       --labels cic2017_split42 cic2017_splits --out "$OUT/posthoc_cic2017_original" --n-boot 2000
python src/posthoc.py --runs "$OUT/cic2017_corrected/cw_balanced_subsample" \
       --labels cic2017_corrected --out "$OUT/posthoc_cic2017_corrected" --n-boot 2000
python src/posthoc.py --runs "$OUT/cse2018_corrected/cw_balanced_subsample" \
       --labels cse2018_corrected --out "$OUT/posthoc_cse2018_corrected" --n-boot 2000

# Cross-dataset table: calibration effect against unseen-family recall
python tools/calibration_vs_recall.py --runs \
  "cic2017_original=$OUT/cic2017_original_split42/cw_balanced_subsample" \
  "cic2017_original=$OUT/cic2017_original_splits/cw_balanced_subsample" \
  "cic2017_corrected=$OUT/cic2017_corrected/cw_balanced_subsample" \
  "cse2018_original=$OUT/cse2018_original/cw_balanced_subsample" \
  "cse2018_corrected=$OUT/cse2018_corrected/cw_balanced_subsample" \
  --out "$OUT/calibration_vs_recall.csv"

# ---- Checks added after the v4.1 review ----
# 7. Corrected CSE-CIC-IDS2018 with random (seeded) BENIGN sampling instead of every 20th row
$EVAL --data-dir "$CSE2018_CORRECTED" --dataset cic2018 --benign-keep-every 20 \
      --benign-sample random --sample-seed 1 --seeds 0 1 2 3 4 --vary-split \
      --out "$OUT/cse2018_corrected_random"
python src/posthoc.py --runs "$OUT/cse2018_corrected_random/cw_balanced_subsample" \
       --labels cse2018_corrected_random --out "$OUT/posthoc_cse2018_corrected_random" --n-boot 2000

# 8. Calibration at the original BENIGN prevalence (weight 20), both sampling schemes
python tools/prior_reweight.py --runs "$OUT/cse2018_corrected/cw_balanced_subsample" \
       --weight 20 --out "$OUT/prior_reweight_stride.csv"
python tools/prior_reweight.py --runs "$OUT/cse2018_corrected_random/cw_balanced_subsample" \
       --weight 20 --out "$OUT/prior_reweight_random.csv"

# 9. Forest-size and leaf-count sensitivity on corrected CIC-IDS2017
$EVAL --data-dir "$CIC2017_CORRECTED" --dataset cic2017 --seeds 0 1 2 3 4 --vary-split \
      --n-estimators 300 --out "$OUT/cic2017_corrected_300trees"
$EVAL --data-dir "$CIC2017_CORRECTED" --dataset cic2017 --seeds 0 1 2 3 4 --vary-split \
      --max-leaf-nodes 2048 --out "$OUT/cic2017_corrected_2048leaves"

# 10. 500-tree sensitivity run reported in Table 3
$EVAL --data-dir "$CIC2017_CORRECTED" --dataset cic2017 --seeds 0 1 2 3 4 --vary-split \
      --n-estimators 500 --out "$OUT/cic2017_corrected_500trees"
python src/posthoc.py --runs "$OUT/cic2017_corrected_500trees/cw_balanced_subsample" \
       --labels cic2017_corrected_500trees --out "$OUT/posthoc_cic2017_corrected_500trees" --n-boot 2000
