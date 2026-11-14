# Stress testing supply networks under limited structural visibility

Code, data and notebooks of the paper (`paper/manuscript.tex`). Two networks: **Antmicro** (the main case, 86
products) and **Electronic Cats** (the second case, k ≤ 30). Every reported result is produced by a notebook; the
notebooks run in a fixed order and the same notebooks run either network.

## Layout

| folder | content | in git |
|---|---|---|
| `notebooks/` | the only way to produce results, numbered in run order (below) | yes |
| `stresstest/` | the code the notebooks call; no results, no paths | yes |
| `configs/` | one file per network (`antmicro.yaml`, `electroniccats.yaml`): every path and setting | yes |
| `results/<network>/` | what a later notebook reads and every reported table and number (small) | yes |
| `runs/<network>/` | every single simulation run and the procedure's trace per sample (large) | no: in the bucket `gs://stress-test-phu-data` |
| `tests/` | fast checks that the code reproduces the reference results (`python -m pytest -q tests/test_fast.py`) | yes |
| `paper/` | the manuscript; it reads `results/antmicro/numbers.tex` and the figures | yes |

## Notebooks, in run order

Each notebook starts with `NETWORK = "antmicro"` (or `"electroniccats"`), stops with a message if an earlier
notebook's output is missing, and ends with checks that must pass before its results are saved.

| # | notebook | what it does | writes (results/<network>/) |
|---|---|---|---|
| 01 | map_network | screens the organisation's repositories (licence, hardware files), reads the bills of materials at fixed commits; Electronic Cats: hardware licence files and LCSC part numbers | `network/bom_*`, `repo_screening.csv` |
| 02 | suppliers_leadtimes | supplier names (checked against Mouser), backups, Mouser lead times and prices, the network | `network/slots.csv`, `qualified.csv`, … |
| 03 | network_report | the data appendix: tables, numbers, the 5-product figure | `tables/`, `numbers.tex`, `figures/` |
| 04 | network_generation | stage 1: samples, generator, stopping rule, evaluation | `stage1/`, `generation/` |
| 05 | simulator_tests | unit tests of the MRP simulation | — |
| 06 | ground_truth | the full network simulated: every supplier, 90 scenarios, 100 replications | `ground_truth/` |
| 07 | ground_truth_verification | the ground truth checked from its stored runs | — |
| 08 | tau_development | the acceptance threshold τ on development samples (never reported) | `experiment/tau_*` |
| 09 | experiment | benchmark and proposed approach on every sample; replay and trace of the procedure | `experiment/` |
| 10 | run_check | stored runs simulated again from their ids | — |
| 11 | comparisons | the proposed approach against other methods | `experiment/comparisons*` |
| 12 | update | updating the ranking as mapping proceeds (Table 5) | `update/` |
| 13 | robustness | settings changed one at a time (Table robustness) | `robustness/` |
| 14 | demand | unequal demand across products (Appendix F) | `demand/` |
| 15 | paper_tables | the tables with Holm-adjusted tests, from the saved results | `tables/` |
| 16 | inspect | opens any single run and any sample: reruns a run, traces it week by week, replays the surrogate procedure, rebuilds every reported number of the sample from its runs | nothing |
| 17 | partial_map_bias | Propositions 1–2 (the partial-map bias, what the map identifies) checked on the stored results | `theory/` |

## Reproduce

- **Locally** (any machine): `pip install -r requirements.txt`, then run the notebooks in order. Notebooks that
  simulate skip every run already on disk; get the runs with
  `gcloud storage rsync --recursive gs://stress-test-phu-data/data/generated runs/antmicro` (Antmicro).
- **On the VM** (`VM_GUIDE.md`): `bash vm_run.sh antmicro 03 16` pulls the runs from the bucket, runs the notebooks
  in order, saves each executed notebook to `results/<network>/notebooks/` and pushes.
- **Machine dependence.** Every simulation run is identical on any machine. Everything fitted with gradient-boosted
  trees (the surrogate procedure and the comparison surrogate without generated networks) depends on floating point
  (machine and library versions): it reproduces exactly on the VM type that produced the stored results, and only
  approximately elsewhere (checked locally: benchmark identical, procedure scores Spearman 0.98 on k05_s00).
- **Fast checks** after any code change: `python -m pytest -q tests/test_fast.py`.

## Ids and seeds

Every seed is derived from ids, never from a loop counter (`stresstest/experiments.py`): sample `k20_s07` (draw
j = 7, the first k = 20 products of random order j), generated network `k20_s07_r13`, replication q of a network
(`run_seed(network_id, q)`, the same for every supplier: common random numbers), scenario `T53_D08` (start week 53,
8 weeks). Any run can be simulated again from its ids alone (notebooks 10 and 16).
