# Plan: stress testing under limited visibility

## 1. Definitions

| term | meaning | id |
|---|---|---|
| full network | all 86 collected products and their 139 active suppliers | `full` |
| ground truth | the stress test of the full network (notebook 5) | — |
| sample (k, j) | the first k products of random draw j of the 86 products (simple random sampling); k = 5, 10, …, 40; j = 0 … 49; for the same j, samples are nested (k = 10 contains k = 5) | `k20_s07` |
| observed subnetwork | the k products of a sample and their suppliers (the observed suppliers) | `k20_s07_obs` |
| hidden part | the other 86 − k products and the suppliers that appear only in them (the hidden suppliers) | — |
| generated networks | R = 20 networks grown from the observed subnetwork to its stopping size P* (stage 1, notebook 3.1) | `k20_s07_r00` … `r19` |
| scenario level 1 | disruption start week t0 and duration T_d; the supplier loses all its capacity | `T53_D04` |
| scenario level 2 | scenario level 1 + network + disrupted supplier | (`T53_D04`, `full`, `Murata`) |
| replication | seed q of a level-2 scenario; the same seed for the undisrupted run, every supplier and every level-1 scenario of a network | q = 0 … 99 |
| impact | lost sales of the disrupted run − lost sales of the undisrupted run (same seed), in units | `y` |

## 2. Simulation model (notebook 4: tests; `experiments.py`: settings)

- Demand: random weekly orders per product; orders known 4 weeks ahead.
- Safety stock per material: z = 2.33 × the standard deviation of its requirement over its own lead time.
- Supplier capacity: 1.5 × its mean load from Antmicro; a backup-only supplier: 1.5 × the load it backs up.
- Backups: from 2 weeks after the disruption starts, new orders go to the fastest backup that is not slower; the
  backup serves them from its own capacity, shared with its own orders.
- Antmicro (focal company): no production capacity limit.
- Warm-up 52 weeks; one horizon for every scenario.

## 3. Research questions

- **RQ1.** How well does the proposed approach (stage 1 + stage 2) rank the suppliers under limited visibility k:
  the observed ones, and those that become visible as visibility grows to k′ ≥ k (up to the full network)?
- **RQ2.** How much simulation does the adaptive simulation–surrogate procedure save, at that ranking quality?

## 4. Design (one experiment for RQ1 and RQ2)

Two references, both scored against the same ground truth:

- **Ground truth**: the answer key, the stress test of the full network (notebook 5).
- **Benchmark**: what a firm would do without the proposed approach: stress-test only the k observed products
  (the observed subnetwork), ignore the hidden part, rank its suppliers. The proposed approach must beat it.

For each sample (k, j):

Scenarios of the experiment: start week 53, the 9 durations 4–12 weeks (`T53_D04` … `T53_D12`; the ranking hardly
depends on the start week, notebook 5.1). Ground truth of a supplier: its mean impact over these 9 scenarios.

1. **Benchmark.** Simulate every observed supplier in the observed subnetwork, 9 scenarios × 30 runs (270 runs per
   supplier); rank them by mean impact.
2. **Proposed approach.** Stage 1: the 20 generated networks (done, notebook 3.1). Stage 2: the adaptive
   simulation–surrogate procedure on them, applied in full (restored from `surrogate.py`). Its unit is a **block**:
   the 9 runs of an item that cover every scenario once (their mean impact), so every item sees every scenario equally
   often. **Budget**: 5% of simulating every item 30 blocks (`EXP_BUDGET_SHARE`), so most items must be predicted
   by the surrogate:
   1. items: every active supplier in every generated network (observed suppliers are ranked; the others are
      training data); 9 structural features per item, no simulation; groups of similar items;
   2. initial set: a random sample of each group, simulated with a few seeds;
   3. training rounds: fit the surrogate (mean and interval of the impact from the features); add the items with a
      wide interval, near the top-set boundary or unlike those simulated; add seeds where the noise matters;
   4. acceptance: an item with a narrow interval is predicted, not simulated;
   5. calibration: a random sample of accepted items is simulated; the intervals are calibrated (conformal);
   6. rejected observed items are simulated;
   7. ranking: an observed supplier's score is its mean over its trusted items in the 20 networks (simulated, or an
      accepted prediction); predictions neither simulated nor accepted count only for a supplier with no trusted item;
   8. audit: a random sample of predicted items is simulated after the ranking is frozen.

   Output: the ranking of the observed suppliers and the accepted surrogate, used in RQ1 (a), RQ1 (b) and RQ2.
3. **RQ1 (a), observed suppliers.** Compare both rankings (1 and 2) with the ground truth.
4. **RQ1 (b), more visibility.** When more products become visible (larger k′ of the same draw j, up to the full
   network), the surrogate predicts the impacts of the newly visible suppliers from their features, without
   simulation; compare with the ground truth (their impacts in the full network).
5. **RQ1, combined (main result, notebook 6 §5b).** One ranking of every supplier visible at k′ ≥ k (k′ = k is
   (a); k′ = 86 is the full network, all 139 suppliers): observed suppliers by the procedure, newly visible ones by
   the surrogate, 0 extra runs. Against the old benchmark (the benchmark at k, new suppliers ranked last, 0 extra
   runs) and the re-simulated benchmark (the benchmark of sample (k′, j): the new suppliers simulated, extra runs).
   Measures: Spearman, Kendall, NDCG (gain = true impact), top-20% precision.
6. **RQ2.** Number of runs the procedure used in step 2, against the number needed to simulate every supplier in the
   20 generated networks.

Comparison with the ground truth joins on ids only (`scenario_l1`, `supplier`), never on row order.

## 5. Steps

| step | what | who | status |
|---|---|---|---|
| 1 | Ground truth, one replication: check | user runs notebook 5 (`REPLICATIONS = [0]`, about 20 min) | done: 11 of 11 pass |
| 1b | Verification from the ground-truth data (no simulation) | user runs notebook 5.1 after notebook 5 (about a minute) | — |
| 2 | Ground truth, 100 replications (90 level-1 scenarios × 139 suppliers × 100 seeds) | user runs notebook 5 (`REPLICATIONS = None`, about 1.5–2 h), pushes | — |
| 3 | Review the ground truth: all checks, which level-1 scenarios change the ranking | together | — |
| 4 | Choose the level-1 scenarios of the experiment | user | — |
| 5 | Restore the surrogate procedure (`surrogate.py`, from the git history) and write notebook 6: plan table of every run before simulating, ids and seeds from `experiments.py`, `SAMPLE_IDS` to run in two parts | Claude, tested before pushing | — |
| 5b | Choose τ on development samples (j = 50–54, all k; never reported): largest τ with audit coverage ≥ 90% and top-20% precision not significantly lower than the strictest τ; set `EXP_TAU` | user runs notebook 6.0 (after step 4); Claude sets `EXP_TAU` | — |
| 6 | Part 1: samples j = 0 … 29; check the mapping and the results | user runs, together review | — |
| 7 | Part 2: samples j = 30 … 49; final results | user runs | — |
| 8 | Paper: results for RQ1 and RQ2 | together | — |

## 6. Checks of every run (notebook 6)

- every planned run exists exactly once (no missing, extra or duplicate rows);
- every seed equals the seed computed from its ids;
- the same level-1 ids, model label and settings as the ground truth; every observed supplier is in the ground truth;
- the generated networks are those of the stage-1 data (notebook 3.1);
- random runs simulated again from their ids alone are identical.

## 7. Decisions

- Experiment design (after the first run with 2 runs per scenario and 90 random scenarios: every item was simulated
  in training, the surrogate never accepted an item, and each item's mean came from 3–4 random scenarios): 9
  durations at start week 53, 30 runs per scenario, the procedure in blocks of 9 runs, budget 5% of simulating
  every item (on `k20_s00`, 10% ranked no better than 5%); τ chosen again in notebook 6.0 (grid 0.5–4).
- Known limitation of stage 1 (found on `k20_s00`): Panasonic (true rank 4) is ranked about 12th on average by the
  proposed approach (benchmark about 8th). In the full network it has 11 materials with lead times of 33–48 weeks
  and no backup, all in products hidden at k = 20; the generator gives Panasonic the 15–19-week lead times it
  observed, so its generated networks understate it. Not a surrogate error: simulated directly in the generated
  networks it ranks the same.
- Sample sizes in stage 2: all 8 (k = 5, 10, …, 40), 50 samples each, run in two parts (j = 0–29, j = 30–49).
  Reason (stage 1): the generated networks help at every k, but the generator is valid from k = 20 (nodes) and
  k = 30 (nodes and edges); all k show whether the ranking follows the same thresholds.

## 8. Open decisions

1. Level-1 scenarios of the experiment: all 90 (mapped to replications) or a subset (after step 3).
2. Ground truth for newly visible suppliers (step 4 of the design): their impact in the full network (to confirm).

## Author decisions (do not revisit)
- Do NOT propose the Willems (2008) MSOM data set, for any purpose (second network, benchmark or otherwise).
- Second network (Electronic Cats): run the experiment only for k <= 30 (author decision).
