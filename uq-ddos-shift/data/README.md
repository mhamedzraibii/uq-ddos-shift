# Data

The datasets are not redistributed here. Get them from the sources below.

## Original CIC-IDS2017

Source: Canadian Institute for Cybersecurity, https://www.unb.ca/cic/datasets/ids-2017.html
(MachineLearningCVE CSV release, eight files).

The runs use an audited binary version of the six DoS/DDoS-relevant labels plus
BENIGN, stored as two files, `binary_train.csv` and `binary_test.csv`. Each row keeps
its source file (`Source_File`), its line in that file (`Source_Line`), the original
label (`Original_Label`) and the binary label (`Binary_Label`). The script reads them
with `--prepared-csv` and re-splits them itself; the train/test division in the
file names is not used.

TODO (authors): add the preparation script that builds these two files from the
MachineLearningCVE CSVs.

This release has no timestamps, so bootstrap groups are contiguous blocks of 5,000 rows.
The capture day used by the day split comes from the source file name kept in
`Source_File` (for example `Tuesday-WorkingHours.pcap_ISCX.csv`), not from timestamps.

## Corrected CIC-IDS2017 and CSE-CIC-IDS2018

Source: Liu, Engelen, Lynar, Essam and Joosen, "Error Prevalence in NIDS datasets",
IEEE CNS 2022. https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/

- `CICIDS2017_improved.zip`: five CSVs, `monday.csv` to `friday.csv`
- `CSECICIDS2018_improved.zip`: one CSV per day; the runs use 15, 16 and 21 February

As the dataset authors recommend, every label ending in "Attempted" is treated as
BENIGN. The "Attempted Category" column is dropped from the features, as are the
identifier columns (flow ID, addresses, ports other than the destination port, timestamp).

For corrected CSE-CIC-IDS2018 only every 20th BENIGN record in file order is kept
(`--benign-keep-every 20`), so the data fit in 11 GB of RAM. Attack records are all kept.

## Original CSE-CIC-IDS2018

Source: the processed CSVs of the CSE-CIC-IDS2018 release on AWS
(`s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/`), files for
Thursday 15, Friday 16 and Wednesday 21 February 2018.

## Family mapping

| Family | Labels mapped to it |
| --- | --- |
| DDoS | DDoS (CIC-IDS2017); DDoS-HOIC, DDoS-LOIC-UDP and the LOIC-HTTP variants (CSE-CIC-IDS2018) |
| Hulk | DoS Hulk |
| GoldenEye | DoS GoldenEye |
| SlowRate | DoS Slowloris, DoS SlowHTTPTest |

Other attack labels in the same files are removed. The exact mapping is
`family_of()` in `src/uq_ddos_eval.py`. Check the counts in each run's
`data_and_config.json` against your own download.
