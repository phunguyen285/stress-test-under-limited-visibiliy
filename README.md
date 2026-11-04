# Stress testing supply chain production networks under limited visibility

Code, data and notebooks of the paper *Stress Testing Supply Chain Production Networks under Limited Visibility*
(Nguyen, Borodin, Dolgui, Ivanov). The case is the open-source hardware of Antmicro Ltd: every bill of materials is
public, so the full supply network is known and can serve as ground truth when part of it is hidden.

## Notebooks: what each one is for (run order)

| notebook | stage | what it does | main outputs |
|---|---|---|---|
| `1_map_antmicro_network` | data | screens the organization's public repositories, reads the bills of materials at fixed commits, maps parts to materials, manufacturers and HS 2022 categories | `data/bom_*.csv` |
| `2_mapping_others` | data | settles supplier names (checked against Mouser), backups from form-fit-function classes, lead times and prices from the Mouser API | `data/slots.csv`, `data/qualified.csv`, `data/products.csv` |
| `3_0_network_report` | data | every table and number of the data appendix (Appendix C) and the 5-product network figure | `report/tables/`, `report/numbers.tex`, `report/figures/` |
| `3_1_network_generation` | **stage 1** | network generation under limited visibility, simple random samples of k = 5, 10, 15, 20, 25, 30, 35, 40 observed products (50 each). §1: the stopping rule, which **writes the stage-1 data** (`data/generated/stage1/`) and regenerates every network from its seed to check it; §2: evaluation of the stopping rule against the ground truth (`tab_gen_stage1`, `fig_gen_match`; appendix `tab_gen_stopeval`, `fig_stop_eval`); §3: validation of the generator grown to the size of the full network (`tab_gen_validation`) | `data/generated/stage1/`, `report/generation/` |
| `4_test_simulation` | stage 2 | unit tests of the MRP simulation on small networks, each against a result known by hand | — |
| `5_ground_truth` | **stage 2** | the ground truth: scenarios level 1 (start week 53–62 × duration 4–12 weeks) and level 2 (+ network + disrupted supplier), 100 replications each; validation of the undisrupted baseline (warm-up, fill rate, trend, replications) and of the disruption runs; every supplier's impact under every scenario. `RUN_SIMULATION`, `REPLICATIONS` (`[0]` checks one replication first) | `report/ground_truth/` |
| `5_1_verification` | stage 2 | verification of the ground truth from the data notebook 5 wrote (no simulation): ids, scenarios, seeds and settings of every stored run; the undisrupted run week by week (products, materials, suppliers) and three disruptions from the traces of replications 0–4, each matched to its stored run; impacts by start week and duration; first loss against stock cover | — |
| `6_0_tau` | stage 2 | the acceptance threshold τ of the procedure, chosen on 40 development samples (j = 50–54, never reported) by a rule fixed in advance | `report/experiment/tau_*.csv`, `data/generated/stage1/samples_dev.csv` |
| `6_experiment` | **stage 2** | the experiment (RQ1, RQ2): for each sample the benchmark (observed subnetwork) and the proposed approach (adaptive simulation–surrogate procedure on the 20 generated networks), against the ground truth; newly visible suppliers predicted without simulation; `CHECK`, `DRAWS` (part 1: j = 0–29, part 2: j = 30–49) | `report/experiment/` |
| `6_1_check_run` | stage 2 | one stored run of the experiment (random, or named) checked against its labels, simulated again from its ids and shown week by week; 20 more random runs re-simulated | — |
| `6_2_comparisons` | stage 2 | the proposed approach against stronger methods (load rule, unbacked-load rule, a surrogate without stage 1, the re-simulated benchmark), from the stored results, no simulation | `report/experiment/*comparisons*` |
| `7_variants` | stage 2 | ablation and sensitivity on draws 0–9: no surrogate (`even`), top-boundary rule, budget 2.5% / 10%, R = 10, start week 58, `rerun` (reproducibility), `seed2`; the combined score (benchmark + procedure) on all 400 samples; τ sensitivity | `report/variants/` |
| `8_walkthrough` | check | one simulation run and the proposed approach on `k20_s00`, checked step by step by hand: a toy network against an independent implementation, a real run week by week (stock balance, capacity, backups), every step of the procedure recomputed; glossary of the paper's terms | `report/walkthrough/` |
| `9_paper_tables` | paper | the paper's tables (RQ1 against every method, combined score, RQ2, variants) with Holm-adjusted p-values, from the stored per-sample results, no simulation | `report/paper/` |

Notebooks 1 and 2 call the GitHub and Mouser APIs (a `GITHUB_TOKEN` raises the GitHub rate limit; the Mouser key is
read from `.env`); every later notebook works offline from `data/`. Every notebook uses fixed seeds; the same inputs give the same outputs. Never edit the files in `report/` by hand:
re-run the notebook that writes them.

## Modules

| file | content | paper |
|---|---|---|
| `mrp_sim.py` | MRP simulation of a supply network: demand, planning, capacity allocation, backups, paired disrupted and undisrupted runs, performance measures | Appendix B |
| `netgen.py` | network generator: masks, the observed subnetwork, parameter estimation (marginal-rate fit of new materials and new suppliers, simulated moments for the preferences), growth of $R$ networks, the stopping rule (`stop_rule`) and the drift diagnostic, conversion to `mrp_sim` | §3.3, Appendix A |
| `experiments.py` | settings shared by the notebooks: the simulation settings, the stage-1 settings and bookkeeping (ids and seeds), the scenarios and the ground-truth replications | §4 |

## Stage-1 data and bookkeeping

**Stage 1 produces data, and everything reported for stage 1 is computed from that data.** Notebook 3.1 Q4 draws the
samples, fits the generator on each, applies the stopping rule and writes `data/generated/stage1/`:

| file | one row per | content |
|---|---|---|
| `samples.csv` | sample (400) | `sample_id`, k, j, seed, visible products, visible suppliers, stopping size `P_star` |
| `params.csv` | (sample, category) | the generator's fitted parameters |
| `networks.csv` | generated network (8,000) | `network_id`, `sample_id`, r, seed and the network's statistics |
| `<sample_id>.slots.csv.gz` | (network, product, material) | products in order, observed or generated, their materials and quantities |
| `<sample_id>.links.csv.gz` | (network, material, supplier) | materials in order with their category, admissible suppliers (rank 0 active), lead times, prices |
| `<sample_id>.suppliers.csv.gz` | (network, supplier) | suppliers in order, observed or generated, their categories |

**Generation or analysis only.** `RUN_GENERATION` in the first code cell of notebook 3.1: `True` generates the
stage-1 networks, checks every one and grows them to the full size (about 1 h on 20 CPUs); `False` (default) runs the
analysis only, from the saved files of the last generation run (`samples.csv`; `report/generation/stop_curves.csv`,
`stage1_verify.csv`, `stage1_match.csv`, `validation_stats.csv`), in about a minute and without the network files.
Set it to `True` after any change to the generator, the stopping rule or the samples.

`ex.load_stage1(sample_id)` reads a sample's networks back exactly (after a local run of notebook 3.1) (`netgen.read_network_tables`; floats are written
with 17 digits and read back bit for bit). The notebook checks reproducibility twice: every network read back from
disk has the statistics it had when generated, and every network generated again from its ids and seed alone
(`ex.verify_stage1_sample`) is identical to the saved one. Later stages read the networks from these files.

Every result can be traced to the sample and the network it came from, and every seed is derived from these ids
(`experiments.py`, bookkeeping section), never from a loop counter:

| level | id | meaning | seed |
|---|---|---|---|
| sample | `k20_s07` | sample j = 7 of k = 20 visible products: the first k products of random order j (samples of one order are nested; other strategies are prefixed, `largest-k20_s07`) | `sample_seed(k, j)`: fits the sample's generator |
| network | `k20_s07_r13` | generated network r = 13 of that sample, stopped at the sample's $P^*$ | `netgen.network_rng(sample_seed, r)` |
| replication | `k20_s07_r13_q004` | replication q = 4 of a simulation in that network | `replication_seed(k, j, r, q)`: the same for every supplier of the network (common random numbers) |

Results of later stages carry `sample_id` and `network_id` (and `replication_id` for single runs). The networks of
Q2 (grown to the full size for validation only) are not saved; `run_mask` regenerates them from the same seeds.

## Data policy: what is pushed and what is rebuilt

**Pushed:** everything the paper reports and everything the next step reads: the collected data (`data/*.csv`), the
ground truth (`report/ground_truth/`), the stage-1 metadata (`data/generated/stage1/samples.csv`,
`params.csv`, `networks.csv`), every table, figure and macro in `report/`, the per-sample and per-supplier results
of the experiments (with `sample_id`, `network_id`, supplier and number of runs), and the executed notebooks.

**Kept locally, not pushed** (`.gitignore`): data that is rebuilt exactly from ids and seeds:

| data | rebuilt by | guarantee |
|---|---|---|
| stage-1 networks, `data/generated/stage1/<sample_id>.{slots,links,suppliers}.csv.gz` | `ex.rebuild_networks(slots, links, k, j, P_star)` with `k`, `j`, `P_star` from `samples.csv` | notebook 3.1 regenerates every network from its seed and checks it is identical to the saved one |
| single simulation runs of the ground truth, `data/generated/ground_truth/` | the simulation with `ex.run_seed(network_id, q)` and the scenario ids | notebook 5 simulates 20 random runs again from their ids and checks they are identical |

Running notebook 3.1 writes the stage-1 networks locally; a later stage reads them from there or rebuilds the
samples it needs.

## Data

`data/` holds the collected network: `slots.csv` (product, material, category, supplier, quantity), `qualified.csv`
(admissible suppliers of each material, with lead times and prices), `products.csv`, `materials.csv`,
`suppliers.csv`, and the intermediate files of notebooks 1 and 2. The current extraction has 86 products, 1,671
materials, 4,539 product–material slots and 139 active suppliers.

`data/generated/stage1/` holds the stage-1 data written by notebook 3.1 Q4 (see above): the samples, the generator
fitted on each, and the 8,000 generated networks at their stopping sizes.

## Setup

```
pip install -r requirements.txt
jupyter lab
```

Python ≥ 3.9 (tested with 3.13). `git` is needed outside pip for notebook 1. The experiments run their masks or
repetitions in parallel on up to four processes.
