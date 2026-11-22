# EDA — NF-CSE-CIC-IDS2018-v3 (cleaned)

Code: `src/eda.py`. Figures: `reports/eda/*.png`. Numbers: `reports/eda/eda_stats.json`.
Counts, the timeline and window statistics use all 19.5M rows. Distributions, correlation and
mutual information use a stratified sample of 933K rows: up to 400K benign, up to 60K per attack class,
and every row of the smaller classes. Seed 42.

## Imputation: not needed

The cleaned data has no missing or infinite values (checked in `cleaning_report.json`), so there is nothing
to impute. What looks like missingness is **structural zeros** (`03_structural_zeros.png`): DNS fields are
100% zero on TCP flows, TCP flags and windows are 100% zero on UDP, and retransmissions are 100% zero outside
TCP. These zeros mean "not applicable", so imputing them with a mean or median would invent values that
cannot exist. Recommendation: keep them as 0, keep `PROTOCOL` as an input so the model can tell which fields
apply, and use log1p scaling so 0 stays 0.

## Findings

1. **Extreme imbalance** (`01_class_distribution.png`). Benign outnumbers SQL injection 39,529 to 1.
   Use a class-weighted or focal loss and macro metrics, as the proposal already plans.
2. **Attacks are short episodes on fixed days** (`02_attack_timeline.png`). Most last 1–3 hours. For example,
   Hulk runs 13 minutes on Feb 16 and HOIC under 1 hour on Feb 21. Infiltration (20 h over Feb 28 – Mar 1)
   is the longest. There are no captures on Feb 17–19 or Feb 24–26. A single global chronological split
   cannot have every class in every period.
3. **IPs and ports nearly identify the attack** (`eda_stats.json → attack_identifiers`). 9 of the 14 attack
   classes come from 1 to 10 source IPs and hit a single victim on a single port. For example, FTP-BruteForce
   is 1 source to 1 destination on port 21. A model given raw IP addresses or ports as features will memorise
   them instead of learning behaviour. The graph model must not use learned per-IP embeddings; nodes should be
   anonymous, with features computed from their flows. The 1,158 attacker IPs also send 1.8M benign flows,
   so "host = attacker" is not a usable shortcut anyway.
4. **Label-quality warnings to cite in the report.**
   - SlowHTTPTest targets port 21 (FTP), not HTTP.
   - Brute_Force_-Web spans 561 sources and 413 ports, mostly 500, 445 and 22, not 80.
   - XSS and SQL injection traffic is mostly on port 500.
   - 53% of Infiltration flows are DNS.

   These match known labeling problems in CIC-IDS2018: labels were assigned by time window and host, not
   per flow.
5. **Heavy tails** (`04_feature_distributions.png`). Raw skewness reaches 320 (`RETRANSMITTED_OUT_BYTES`).
   Use log1p plus a standard scaler fit on the training period only. Do not remove outliers: in this data,
   extreme values are often the attack, for example DoS flows with very large byte counts.
6. **Redundant features** (`05_correlation.png`, Spearman ≥ 0.95, 23 pairs). These pairs are exact
   duplicates:
   - `LONGEST_FLOW_PKT` = `MAX_IP_PKT_LEN`
   - `MIN_TTL` = `MAX_TTL`
   - `ICMP_TYPE` = `ICMP_IPV4_TYPE`
   - `RETRANSMITTED_*_BYTES` and `RETRANSMITTED_*_PKTS`

   Dropping one of each pair is optional for neural models, but helps feature-importance analysis for
   Random Forest and XGBoost.
7. **Most informative features** (`06_mutual_information.png`) are packet size, byte counts, throughput,
   TCP flags and timing. MI was computed on the stratified sample, so use the ranking, not the absolute values.
8. **Graph windows** (`07_graph_windows.png`). 60-second windows hold a median of 3,039 flows, 604 hosts and
   1,112 unique host pairs; the 99th percentile is 9,881 flows. Of 6,533 windows, 2,490 (38%) contain an
   attack, and in those windows 19.5% of flows are attacks. Window-level labels are therefore far less
   imbalanced than flow-level labels. Per-host fan-out is similar for benign and attacking hosts (median 1,
   99th percentile 40 vs 61). Most attacks here are one-to-one floods or brute force, not scans, so the
   graph signal will come from edge volume and timing rather than from fan-out.
