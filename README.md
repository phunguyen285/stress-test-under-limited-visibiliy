# Stress testing supply chain production networks under limited visibility

Code, data and notebooks of the paper *Stress Testing Supply Chain Production Networks under Limited Visibility*
(Nguyen, Borodin, Dolgui, Ivanov). The case is the open-source hardware of Antmicro Ltd: every bill of materials is
public, so the full supply network is known and can serve as ground truth when part of it is hidden.

## Run order

| notebook | what it does | main outputs |
|---|---|---|
| `1_map_antmicro_network` | screens the organization's public repositories, reads the bills of materials at fixed commits, maps parts to materials, manufacturers and HS 2022 categories | `data/bom_*.csv` |
| `2_mapping_others` | settles supplier names (checked against Mouser), backups from form-fit-function classes, lead times and prices from the Mouser API | `data/slots.csv`, `data/qualified.csv`, `data/products.csv` |
| `3_network_report` | every table and number of the data appendix (Appendix C) and the 5-product network figure | `report/tables/`, `report/numbers.tex`, `report/figures/` |
| `3_1_network_generation` | fits the network generator on samples of visible products (three sampling strategies, nested samples), grows them to the full portfolio and compares with the hidden network; drift of the observed suppliers' features; the stopping rule (observed products and generator only) for k = 5…40 (20 samples each) and its evaluation, and the stage-1 summary table against the hidden network; `samples.csv` and `networks.csv` | `report/generation/` |
| `4_test_simulation` | unit tests of the MRP simulation on small networks, and calibration of the undisrupted baseline | — |
| `5_base_case` | disrupts every supplier of the collected network; reference impacts | `report/reference_impacts.csv` |
| `6_experiment1_visibility` | **Experiment 1**: ranks the observed suppliers of a mask by load, by simulating the observed subnetwork, with generated context, and with full visibility | `report/experiment1/` |
| `7_experiment2_budget` | **Experiment 2**: ranks all suppliers at equal simulation budgets with load, uniform allocation, adaptive allocation and the full simulation–surrogate procedure | `report/experiment2/` |

Notebooks 1 and 2 call the GitHub and Mouser APIs (a `GITHUB_TOKEN` raises the GitHub rate limit; the Mouser key is
read from `.env`); every later notebook works offline from `data/`. Notebook 6 writes the reference impacts if
notebook 5 has not, and reuses its saved simulation scores (`report/experiment1/scores.csv`) unless `RERUN = True`.
Every notebook uses fixed seeds; the same inputs give the same outputs. Never edit the files in `report/` by hand:
re-run the notebook that writes them.

## Modules

| file | content | paper |
|---|---|---|
| `mrp_sim.py` | MRP simulation of a supply network: demand, planning, capacity allocation, backups, paired disrupted and undisrupted runs, performance measures | Appendix B |
| `netgen.py` | network generator: masks, the observed subnetwork, parameter estimation (marginal-rate fit of new materials and new suppliers, simulated moments for the preferences), growth of $R$ networks, the stopping rule (`stop_rule`) and the drift diagnostic, conversion to `mrp_sim` | §3.3, Appendix A |
| `surrogate.py` | supplier features, the adaptive simulation–surrogate procedure (training rounds, replication allocation, acceptance, conformal calibration, audit) and the ranking methods it is compared with | §3.4 |
| `experiments.py` | the scenario and settings shared by the experiments (disruption, horizon, seeds, top shares, generator settings), reference impacts, and one job per mask (Experiment 1) or repetition (Experiment 2) | §4.2 |

## Bookkeeping: samples, networks, replications

Every result can be traced to the sample and the network it came from, and every seed is derived from these ids
(`experiments.py`, bookkeeping section), never from a loop counter:

| level | id | meaning | seed |
|---|---|---|---|
| sample | `k20_s07` | sample j = 7 of k = 20 visible products: the first k products of random order j (samples of one order are nested; other strategies are prefixed, `largest-k20_s07`) | `sample_seed(k, j)`: fits the sample's generator |
| network | `k20_s07_r13` | generated network r = 13 of that sample, stopped at the sample's $P^*$ | `netgen.network_rng(sample_seed, r)` |
| replication | `k20_s07_r13_q004` | replication q = 4 of a simulation in that network | `replication_seed(k, j, r, q)`: the same for every supplier of the network (common random numbers) |

Notebook 3.1 writes `report/generation/samples.csv` (one row per sample: products, seed, $P^*$) and
`report/generation/networks.csv` (one row per generated network: its statistics). Networks are not stored:
`ex.rebuild_networks(slots, links, k, j, P_star, rs)` recreates them exactly, which the notebook checks. Results of
later stages carry `sample_id` and `network_id` (and `replication_id` for single runs).

## Data

`data/` holds the collected network: `slots.csv` (product, material, category, supplier, quantity), `qualified.csv`
(admissible suppliers of each material, with lead times and prices), `products.csv`, `materials.csv`,
`suppliers.csv`, and the intermediate files of notebooks 1 and 2. The current extraction has 86 products, 1,671
materials, 4,539 product–material slots and 139 active suppliers.

## Setup

```
pip install -r requirements.txt
jupyter lab
```

Python ≥ 3.9 (tested with 3.13). `git` is needed outside pip for notebook 1. The experiments run their masks or
repetitions in parallel on up to four processes.
