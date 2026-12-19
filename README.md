# Random Forest calibration and uncertainty under unseen DoS/DDoS families

Code, configurations and result files for the paper *[title to be added]*.

The paper asks what happens to a Random Forest DoS/DDoS detector, its post-hoc
calibration and its uncertainty scores when an attack family or a capture day is
missing from training. Every experiment runs on four versions of the data: the
original CIC-IDS2017 and CSE-CIC-IDS2018 releases and the corrected releases of
both from Liu et al. (CNS 2022).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/uq_ddos_eval.py` | Training, threshold and calibrator selection, all scores and metrics, grouped bootstrap, summaries |
| `src/posthoc.py` | Analyses on saved per-record scores: exact F1 threshold, 2,000-resample paired bootstrap with Holm correction, score histograms, calibrator maps |
| `tools/calibration_vs_recall.py` | Cross-dataset table relating calibration effect to unseen-family recall |
| `tools/prior_reweight.py` | Calibration at the original BENIGN prevalence for BENIGN-subsampled runs (refits calibrators with BENIGN weight W) |
| `tools/make_synthetic.py` | Synthetic CSVs for a quick code check |
| `scripts/run_all.sh` | The exact commands behind every reported run |
| `results/` | Outputs of every reported run (per-record score files are left out because of size) |
| `data/README.md` | Where to get each dataset and how it is read |

## Setup

Python 3.12 was used. Install the pinned versions:

    pip install -r requirements.txt

No GPU is needed. The runs were made on 6 CPU cores and 11 GB of RAM. Corrected
CSE-CIC-IDS2018 comes close to that limit, so run one job at a time.

## Quick check (about 2 minutes, synthetic data)

    python tools/make_synthetic.py /tmp/synth
    python src/uq_ddos_eval.py --data-dir /tmp/synth --protocol all --seeds 0 1 \
        --n-estimators 30 --block-rows 300 --n-boot 50 --budgets 50 200 --save-scores --out /tmp/smoke
    python src/posthoc.py --runs /tmp/smoke/cw_balanced_subsample --labels smoke --out /tmp/smoke_ph --n-boot 50

The synthetic numbers mean nothing. The check only shows the code runs end to end.

## Full reproduction

Download the data as described in `data/README.md`, set the paths at the top of
`scripts/run_all.sh`, then run it from the repository root:

    bash scripts/run_all.sh

The runs go one after another. On 6 CPU cores the whole set takes about a day,
most of it on corrected CSE-CIC-IDS2018.

To rebuild the cross-dataset table from the shipped results, without retraining:

    python tools/calibration_vs_recall.py

## Options added after review

- `--benign-sample random --sample-seed S`: keep each BENIGN row with probability 1/N instead of every N-th row in file order.
- `--max-leaf-nodes`: leaf limit per tree (default 512).

## Protocols

- **p0**: random 64/16/20 split, grouped by exact feature fingerprint so duplicate records never cross partitions. In-distribution reference.
- **loao**: one family held out of training and validation: DDoS, Hulk, GoldenEye, or slow-rate (Slowloris and SlowHTTPTest together).
- **day**: train and validate on earlier capture days, test on later ones. CIC-IDS2017: Monday to Wednesday against Thursday and Friday. CSE-CIC-IDS2018: 15 and 16 February against 21 February.

The decision threshold, the calibrator and every score definition are fixed on
validation data before the test partition is scored. Each test partition is
scored once per seed.

## Score names

In the output files, the score called `confidence` is the least-confidence score
1 − max(p̄, 1 − p̄): higher means less confident. The paper calls it least confidence.

## Results folder

Each run folder holds:

- `data_and_config.json`: rows read and kept per file, label and family counts, dropped constant features, grouping mode, command-line settings, software versions
- `<protocol>/seed_<s>/metrics.json`: everything measured for one run
- `summary_mean_sd.csv`, `all_runs_long.csv`: all metrics, aggregated and per run
- `fixed_fpr_val_threshold_*.csv`: detection at thresholds set for 0.1% and 1% validation FPR
- `h4_summary.csv`, `h4_budget_ci_vs_confidence.csv`: alert-budget results
- `bootstrap_ci_vs_confidence.csv`, `paired_tests_vs_confidence.csv`: score comparisons
- `run.log`: console output of the run, where kept

| Folder | Data | Runs |
| --- | --- | --- |
| `cic2017_original/split42_seeds0-4` | original CIC-IDS2017 | 30 (6 protocols x 5 seeds) |
| `cic2017_original/varied_splits_seeds10-14` | original CIC-IDS2017 | 30 |
| `cic2017_original/ablation_no_class_weight` | original CIC-IDS2017 | 30, supplement only |
| `cic2017_corrected/runs` | corrected CIC-IDS2017 | 30 |
| `cse2018_original/runs` | original CSE-CIC-IDS2018 | 30 |
| `cse2018_corrected/runs` | corrected CSE-CIC-IDS2018 | 30 |
| `cse2018_corrected_random/runs` | corrected CSE-CIC-IDS2018, random BENIGN sampling (replication) | 30 |
| `cic2017_corrected_500trees/runs` | corrected CIC-IDS2017, 500 trees (sensitivity) | 30 |
| `prior_reweight/` | calibration at the original BENIGN prevalence, both sampling schemes | 25 + 25 |

Post-hoc outputs sit in a `posthoc/` folder next to each dataset. The post-hoc files for original CSE-CIC-IDS2018 are in `cic2017_original/posthoc/` under the set name `cse2018`, because they were produced in the same call.

## Script versions

All runs reported in the paper were produced by versions of `uq_ddos_eval.py`
whose outputs match the version shipped here. Later changes only added options
(corrected-release label handling, `--benign-keep-every`) or reduced memory use.
The memory change computes the per-record scores in chunks; a ranking check in
every run confirms the scores are unchanged. The no-class-weight ablation came
from an earlier version that did not write `data_and_config.json`.

## Licence and citation

Code under the MIT licence (see `LICENSE`). The datasets keep their own licences.
If you use this code, please cite the paper (see `CITATION.cff`).
