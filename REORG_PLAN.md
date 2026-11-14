# Reorganisation plan: one code base, reproducible notebooks, verifiable results

Status (implemented, pending the VM check of phase 4):
- Done: phase 0 (reference + fast tests, 5 pass), phase 1 (package, configs, results/<network>), phase 2 (replay and
  trace of the procedure, checks, storage), phase 3 (16 notebooks in run order), vm_run.sh.
- Notebook list as implemented (16, one per former notebook, plus 12 update and 14 demand): see README.md.
- Deviation: the data steps (notebooks 01-02) keep their code in the notebooks (with config switches for licence
  files, LCSC numbers and merged products) instead of a stresstest/data package.
- Machine dependence found: simulation runs reproduce on any machine; everything fitted with gradient-boosted trees
  reproduces exactly only on the VM type that produced it, so those checks run on the VM.
- Pending: phase 4 (`bash vm_run.sh antmicro 03 16` on the VM), phase 5 deletions (old exploratory scripts and
  pilots: checks/, report/, second_network/, vm_night*.sh, PROJECT_SUMMARY.md, VERIFICATION.md), phase 6 (Electronic
  Cats).

## 1. Goals

1. Every reported result (table, figure, number) is produced by a notebook, and the notebooks run in a fixed order.
2. The same notebooks run any network (Antmicro, Electronic Cats); a network is a config file, not new code.
3. Every single simulation run and every surrogate decision can be opened, rerun and traced to the reported number.
4. Only what is reported, or read by a later notebook, is saved. No pilots, no scratch outputs.
5. The reorganised code reproduces today's Antmicro results exactly before anything is deleted.

## 2. Target structure

```
stresstest/                  package: all logic, no results, no paths
  config.py                  loads configs/<network>.yaml; the only place paths and settings come from
  data/      screen.py       repositories, licences, BOM parsing            (notebook 1, cells 1-3; ec_screen.py)
             parts.py        names, HS 2022 categories, slots              (notebook 1, cells 4-6)
             lcsc.py         LCSC number -> manufacturer + MPN             (ec_build_data.py)
             mouser.py       Mouser search, lead times, prices, cache      (notebook 2)
             qualify.py      supplier names, backups (FFF), qualified network (notebook 2)
  network/   netgen.py       generator, estimation, stopping rule          (netgen.py)
             features.py     supplier features and percentiles             (surrogate.py, part)
  sim/       mrp.py          MRP simulator                                 (mrp_sim.py)
  method/    surrogate.py    models, acceptance, calibration, procedure    (surrogate.py)
             update.py       re-prediction when the map grows              (experiments.py, run_repredict.py)
  experiment/ samples.py     sampling, seeds, ids                          (experiments.py)
             truth.py        ground truth                                  (experiments.py)
             benchmark.py, procedure.py, demand.py, variants.py           (experiments.py, run_demand.py)
             store.py        writing runs to the bucket, reading them back, run index
             checks.py       run completeness, rerun equality, summary = mean of runs, surrogate replay
  report/    tables.py, figures.py, tests.py (Wilcoxon, Holm), numbers.py
configs/
  antmicro.yaml              org, licence rule, k = 5..40, R = 20, tau = 4, budget 5%, scenarios, seeds, bucket prefix
  electroniccats.yaml        same keys; k = 5..30, LCSC on, products merged (e.g. Bsides 2024 variants)
notebooks/                   the only way to produce results (section 3)
results/<network>/           small, versioned in git (section 4)
tests/                       reference tests (section 5)
```

Rules for the package: no hard-coded "data", "86", supplier names or k values; every function takes the config; every
random draw uses the existing seed scheme (`_seed(...)`), unchanged, so old and new runs are identical.

## 3. Notebooks, in run order

Every notebook starts with `NETWORK = "antmicro"` (or `"electroniccats"`), checks that the outputs of the notebooks
before it exist (and stops with a message naming the missing notebook otherwise), and ends with a **verification
section** whose checks must pass before it saves anything.

| # | Notebook | Reads | Writes (results/<net>/) | Reported results | Verification section |
|---|---|---|---|---|---|
| 01 | screen_and_read_boms | GitHub | network/screening, bom_* | data section, licence list | every repository has a decision and reason; licence of every included repository; parts with MPN share; hand audit of the HS categories (Cohen's kappa) |
| 02 | suppliers_leadtimes | 01, Mouser, LCSC | network/slots, qualified, products, suppliers | — | one active supplier per material; lead-time sources; hand audit of the Mouser matching |
| 03 | network_report | 02 | tables/data_* | App. D tables (HS, BOM, accumulation, breadth, reuse, quantity, backups, lead times), Fig. network of 5 products | counts equal those of 02 |
| 04 | network_generation | 02 | stage1/samples, params; tables/generation | Table generation, Fig. stopping rule, App. A estimation table | rebuilt networks equal the stored ones (sample of draws); feature-percentile error recomputed |
| 05 | ground_truth | 02 | ground_truth/impacts; runs -> bucket | ground truth, warm-up (MSER), disruption durations | all 139 x 90 x 100 runs present; 5 random runs rerun identically; impact = mean of runs; split-half correlation |
| 06 | tau_development | 04 | experiment/tau_choice | tau = 4 | development draws only (50-54), never reported elsewhere |
| 07 | experiment | 04, 05, 06 | experiment/scores, items, procedure trace; runs -> bucket | Tables accuracy, rank error, regret; App. C settings and audit coverage | every planned run present; random runs rerun identically; scores = means of runs and accepted predictions; surrogate replay of random samples (identical items table, acceptance, scores) |
| 08 | update | 07 | update/scores | Table update (k' = k+10, k' = 86) | frozen surrogate rebuilt by replay; predictions at k' equal the stored ones |
| 09 | robustness | 07 | robustness/ | Table robustness, single-duration results | as 07 for the changed settings |
| 10 | demand | 05, 07 | demand/ | Appendix unequal demand | equal-demand check reproduces 07; per-scenario truth split-half |
| 11 | results_tables | 03-10 | tables/, numbers.csv | every reported number, from the saved results only | each number traced to its file and row |
| 12 | inspect | bucket, results | nothing | none (inspection) | see below |

**Notebook 12, inspection** (opened by hand; it saves nothing):
- *A single run*: pick network, sample, generated network, supplier, scenario, replication; show its record (lost
  sales with and without the disruption, seed, commit); rerun it and check equality; trace it week by week
  (inventory, orders, receipts, production, lost sales per material and product).
- *Up the chain*: recompute a supplier's ground-truth impact, a benchmark score or a procedure score from its runs and
  match the saved value and the reported table cell.
- *The surrogate*: for any sample, replay the procedure from the stored runs (no simulation) and show the training
  rounds (items chosen, why, prediction and width at each round), the acceptance decision of every item (width
  against tau, novelty against its group threshold), calibration (raw against widened intervals), the audit
  (predicted against simulated), and every supplier's score as the mean of simulated values and accepted
  predictions over the networks.
- *The update*: rebuild the frozen surrogate, predict any supplier at k' and match the reported updated score.

## 4. What is stored where

| What | Where | Why |
|---|---|---|
| Everything a later notebook reads, and every reported table and number | git, `results/<network>/` (a few MB) | versioned; every change visible |
| Every single simulation run, the procedure trace (rounds, calibration, audit) per sample | bucket, `gs://stress-test-phu-data/<network>/` | too large for git; read by notebook 12 and by the checks |
| Mouser and LCSC answers | bucket, `<network>/cache/` (LCSC also in git, small) | the lookups are never repeated; the mapping can be audited |

Every saved file gets a header record (in `results/<network>/manifest.csv`): notebook, config hash, code commit,
input file hashes, date. A notebook refuses to run on inputs whose hash differs from the manifest of the notebook that
wrote them (stale results cannot mix).

Deleted after the check in step 4: `report/bias/` (pilots and exploratory generators), `report/repredict/supplier_first`,
`report/walkthrough`, `report/vm_logs` of finished runs, the `vm_night*.sh` scripts, `checks/` scripts that became
notebook sections, and the old notebooks once their content lives in the new ones. Nothing is deleted before the new
notebooks reproduce it.

## 5. Verification that nothing changed

- **Step 0, reference**: freeze today's Antmicro outputs (slots, qualified, stage-1 samples, ground-truth impacts,
  experiment scores, update scores, robustness and demand results, numbers.csv) with their hashes in
  `tests/reference/`.
- **Fast tests** (`pytest`, minutes, run after every move): network build from the stored BOMs; one sample per k
  (stage 1 + procedure from cached runs); the full table step from stored results. All must equal the reference
  exactly (floating-point tolerance 1e-12).
- **Full test** (VM, one night): notebooks 01-11 for Antmicro headless (`nbconvert`) with cached Mouser answers; every
  result must equal the reference. Only then are old files deleted.

## 6. VM

One script, `vm_run.sh NETWORK FROM TO`, runs notebooks FROM..TO headless with nbconvert, pushes `results/`, syncs the
bucket and switches the VM off; on failure it pushes the log and the failing notebook. The many `vm_nightN.sh` go.

## 7. Phases and acceptance criteria

| Phase | Work | Done when |
|---|---|---|
| 0 | Freeze the reference; write the fast tests against the current code | tests pass on the current code |
| 1 | Package: move modules one at a time (sim, netgen, surrogate, experiment, data) behind the config | fast tests pass after every move |
| 2 | Procedure trace saved per sample; replay function; checks module | replay of 10 samples reproduces items and scores exactly |
| 3 | Notebooks 01-12 in order, each with its verification section | every notebook runs on cached data and passes its checks |
| 4 | Full VM run for Antmicro | every result equals the reference |
| 5 | Clean-up: delete what section 4 lists | repository holds only package, configs, notebooks, results, tests |
| 6 | Second network: `electroniccats.yaml`, notebooks 01-11 with k <= 30 | review of its logic in the new structure, then the VM runs |

Estimated effort: phases 0-3 about 4-6 working days; phase 4 one VM night; phase 5 half a day.

## 8. Open decision

- The manuscript (`paper/`) is outside this structure: keep it where it is, or move it out of the repository?
