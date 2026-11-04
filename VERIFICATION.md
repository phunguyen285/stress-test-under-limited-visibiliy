# Verification of the code and the results

State: branch `claude/gracious-goodall-bsm5ze`; results of the VM runs (notebooks 5, 6, 7) and of the local checks
(notebooks 4, 6.2, 8). Every item below was run, not only read.

## 1. Simulation model (`mrp_sim.py`)

| check | how | result |
|---|---|---|
| test suite | notebook 4 | 59 of 59 pass |
| toy network computed by hand | notebook 8 §A1: a second implementation in plain loops, fixed demand and lead times | stock, production, lost sales identical every week |
| every feature of the model | notebook 8 §A3: the second implementation on 30 random networks: demand known 0–5 weeks ahead, both safety-stock rules, lead-time noise, capacity 1.1 / 1.5 × load, full and 50% disruptions, up to 2 backups | stock, production, shipments, lost sales identical every week in 30 of 30 |
| one real run, week by week | notebook 8 §A2 (Murata, `k20_s00_obs`, q = 238): stock balance of every material in every week, production ≤ demand, lost sales only with a short material, capacity never exceeded, backups only from t0 + 2, nothing shipped in the outage | all pass; the VM's stored impact (2,161) reproduced exactly |
| horizon long enough | ground truth: runs whose recovery reaches the end of the horizon | 0 of 12,510 level-2 scenarios |

## 2. Ground truth (notebooks 5, 5.1)

16 of 17 checks pass (the precision check fails at worst 18.9% relative error of a mean; the ranking is stable:
split-half top-20% agreement 0.975, start-week Spearman ≥ 0.985). Common random numbers within each network; one
horizon per network covering the latest start, the longest duration and lead time, plus 104 weeks.

## 3. Stage 1: no information from the hidden part

`netgen.build_network` uses the observed products, their materials and those materials' admissible suppliers only;
missing lead times are filled from the observed links. `estimate` fits on the observed subnetwork only (`N_total` is
not used). `stop_rule` uses the observed subnetwork and the fitted generator only; growth is capped at 400 products,
never at the true size (86). Generated networks are regenerated identically from their ids (notebook 3.1, notebook 6
§3).

## 4. Stage 2: the procedure (`surrogate.py`, `experiments.py`)

| check | how | result |
|---|---|---|
| every step recomputed by hand | notebook 8 §B (`k20_s00`): features, groups, acceptance (all 2,009 items), novelty, conformal q⁺ per group, scores from trusted items, audit coverage, budget, a new supplier's prediction | all pass |
| no ground truth in the method | `experiment_sample`, `variant_sample`, `run_procedure` never read the ground truth | confirmed |
| every run of the experiment | notebook 6 §3 (400 samples), notebook 7 §2 (640 variant samples): model label, ids, seeds, scenarios, complete blocks, budget, networks | all pass |
| reproducibility | 20 random runs re-simulated from their ids (notebooks 6, 7); variant `rerun` | identical; `rerun` reproduces all 6,688 supplier scores of the main run |
| logging added for notebook 8 | procedure before and after the change on a synthetic problem | identical results |

**Machine dependence.** Every simulation run is identical on every machine. The procedure's adaptive choices depend
on floating-point results, which differ slightly between machines and library versions (the VM: numpy 2.5.4; another
machine: 2.5.3); on `k20_s00` the procedure's ranking on another machine has Spearman 0.997 with the VM's. All reported
results come from one machine (the VM, `report/vm_logs/pip_freeze.txt`).

## 5. Analysis (notebooks 6, 6.2, 7)

- The headline numbers (Spearman of observed suppliers and of the full network, top-20% precision, all 8 k) were
  recomputed by separate code from the stored scores and the ground truth: identical to the notebook tables.
- No missing scores; every observed and newly visible supplier is in the ground truth; the ground truth is positive
  for all 139 suppliers (NDCG gains are valid).
- New suppliers are ranked last in the "old benchmark" at −1; the lowest benchmark score is −0.77, so they are below
  every observed supplier, as intended.
- Ties: 77 tied benchmark scores in 20,351 (suppliers with no impact); precision breaks ties by supplier order,
  Spearman uses average ranks. Negligible.
- 151 of 20,351 supplier scores (0.7%) had no trusted item and use the surrogate's prediction (documented rule).

## 6. Points to state in the paper

1. **τ and the ground truth.** The rule of notebook 6.0 has two conditions: audit coverage ≥ 0.90 (no ground truth)
   and top-20% precision not significantly below the strictest τ (uses the ground truth of the development draws,
   j = 50–54, never reported). The precision condition never binds: coverage alone (0.94–0.95 for every τ ≥ 1)
   gives the same τ = 4. State τ as chosen by coverage.
2. **Multiple tests.** Done: notebook 9 (`report/paper/`) gives every comparison with its Holm-adjusted p-value
   (family: the 8 k of one comparison, measure and view; for the variants, all variants of one view and measure).
   Significant before / after: RQ1 368 / 336 of 430 tests, combined score 59 / 53 of 96, variants 17 / 11 of 60.
   The main results are unchanged (full-network Spearman: better than every method at every k).
3. **Samples are nested** across k for the same draw j; every test compares methods within one k, never across k.

## 7. Issues found during the verification, and fixed

| issue | effect | fix |
|---|---|---|
| a check in notebook 8 compared with old 2-per-scenario files on disk | a false FAIL | compares with the VM's results in git, on the machine that ran them |
| variant `even` wrote empty new-supplier files that turned a column into text | notebook 7 stopped (caught in the local test, before the VM run) | column types set when reading |
| a toy-network helper read the products × materials matrix wrongly | notebook 8 stopped (caught before pushing) | fixed |

No issue changed any reported result.
