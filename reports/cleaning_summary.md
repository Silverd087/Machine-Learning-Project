# Data Cleaning — NF-CSE-CIC-IDS2018-v3

Code: `src/cleaning.py` (pipeline), `src/validate_clean.py` (checks), `src/profile_raw.py` (raw profile).
Output: `data/processed/NF-CICIDS2018-v3_clean.parquet` (zstd, sorted by flow start time, 820 MB).
Full numbers: `reports/cleaning_report.json`, `reports/raw_profile.json`.

## Results

| Step | Result |
|---|---|
| Raw rows | 20,115,529 (55 columns), 2018-02-14 → 2018-03-02 |
| Label/Attack consistency | 0 mismatches |
| Infinite / missing values | 0 / 0 (handling code kept for UNSW-NB15 and uploaded CSVs) |
| Negative values, end < start | 0 / 0 |
| Exact duplicate rows removed | **628,474 (3.1%)** |
| Constant features removed | `FTP_COMMAND_RET_CODE` (always 0) |
| Clean rows | **19,487,055**: 46 features + 2 timestamps, 2 IPs, 2 ports, Label, Attack, Family |

A duplicate is a row where every column matches, timestamps, IPs and ports included. Rows that only share
flow statistics are kept, because they are separate events in the temporal graph.

Duplicates are concentrated in attack classes. FTP-BruteForce lost 50% of its rows, SSH-Bruteforce 50%,
Bot 46%, Infilteration 38%, GoldenEye 50% and Slowloris 50%. Benign lost 0.7%. Without this step,
attack metrics would be inflated by records repeated across splits.

## Family counts after cleaning

| Family | Rows |
|---|---|
| benign | 17,392,754 |
| dos_ddos | 1,576,921 |
| brute_force | 287,597 |
| infiltration_botnet | 227,265 |
| web_attack | 2,518 |
| reconnaissance | 0 (no scan traffic in this dataset) |

## Findings that affect later deliverables

1. **Each attack happens on its own day(s).** A single chronological train/val/test split would put
   entirely different attacks in each period. The test period would hold only Infiltration and Bot.

   | Day | Attacks |
   |---|---|
   | Feb 14 | FTP, SSH brute force |
   | Feb 15 | DoS GoldenEye, Slowloris |
   | Feb 16 | DoS Hulk, SlowHTTPTest |
   | Feb 20 | DDoS LOIC-HTTP |
   | Feb 21 | DDoS HOIC, LOIC-UDP |
   | Feb 22 | Web brute force, XSS, SQL injection |
   | Feb 23 | none labeled (the original CIC-IDS2018 had web attacks this day) |
   | Feb 27 | 828 benign flows only |
   | Feb 28 – Mar 1 | Infiltration |
   | Mar 2 | Bot |

2. **Label noise.** 8,980 distinct feature vectors appear with more than one attack label, covering
   686,278 rows. Per-flow features alone cannot separate these rows, which matches the known Infiltration
   labeling issue in CIC-IDS2018. This should go in the report's limitations.
3. **Web attacks are tiny.** 2,518 rows in total, and SQL injection has 440. Expect unstable per-class scores.
4. **Taxonomy mapping for UNSW-NB15 is provisional.** Fuzzers/Analysis → reconnaissance,
   Generic → dos_ddos, Exploits/Backdoor/Shellcode/Worms → infiltration_botnet.
   The team should confirm this before E3.
