# Source file to capture day and day-split role

Generated from each run's data_and_config.json with `day_of()` in src/uq_ddos_eval.py.

## Original CIC-IDS2017

| File | Rows kept | Day | Day-split role |
| --- | ---: | --- | --- |
| Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 225,734 | Friday | test |
| Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 127,530 | Friday | test |
| Friday-WorkingHours-Morning.pcap_ISCX.csv | 189,057 | Friday | test |
| Monday-WorkingHours.pcap_ISCX.csv | 529,915 | Monday | train/validation |
| Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 287,946 | Thursday | test |
| Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 168,177 | Thursday | test |
| Tuesday-WorkingHours.pcap_ISCX.csv | 432,041 | Tuesday | train/validation |
| Wednesday-workingHours.pcap_ISCX.csv | 687,418 | Wednesday | train/validation |

## Corrected CIC-IDS2017

| File | Rows kept | Day | Day-split role |
| --- | ---: | --- | --- |
| friday.csv | 387,755 | Friday | test |
| monday.csv | 371,624 | Monday | train/validation |
| thursday.csv | 290,169 | Thursday | test |
| tuesday.csv | 315,145 | Tuesday | train/validation |
| wednesday.csv | 496,630 | Wednesday | train/validation |

## Original CSE-CIC-IDS2018

| File | Rows kept | Day | Day-split role |
| --- | ---: | --- | --- |
| Friday-16-02-2018_TrafficForML_CICFlowMeter.csv | 1,048,574 | Friday | train/validation |
| Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv | 1,048,575 | Thursday | train/validation |
| Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv | 1,048,575 | Wednesday | test |

## Corrected CSE-CIC-IDS2018

| File | Rows kept | Day | Day-split role |
| --- | ---: | --- | --- |
| Friday-16-02-2018.csv | 2,082,485 | Friday | train/validation |
| Thursday-15-02-2018.csv | 300,004 | Thursday | train/validation |
| Wednesday-21-02-2018.csv | 1,377,948 | Wednesday | test |
