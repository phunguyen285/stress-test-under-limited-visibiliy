# Simulation model and experiment design: what can be reused

Extracted from the paper "Stress Testing Supply Networks under Limited Structural Visibility": the code in
`stresstest/` (mainly `mrp_sim.py` and `experiments.py`) and the manuscript (Section 4.2, Appendices B–D). The values
below are those used in the paper. "Code" names the place each item is implemented.

---

## 1. The networks (data)

| | Antmicro (antmicro2 rebuild) | Electronic Cats |
|---|---|---|
| Source | public open-hardware repositories, bills of materials at fixed commits | same, hardware licence files required |
| Products | 105 (paper v1: 86) | 53 |
| Materials | 1,762 (paper v1: 1,671) | 458 |
| Product–material slots | — (paper v1: 4,539) | 1,055 |
| Active suppliers | 136 (paper v1: 139) | 124 |
| Lead times from Mouser | 92% of parts | 40% (the rest: category median) |

Files (`results/<network>/network/`): `products.csv`, `materials.csv`, `slots.csv` (product, material, quantity per
assembly), `qualified.csv` (material → supplier links: active and backup, lead time in weeks, price),
`suppliers.csv`, `leadtime_price.csv`; provenance in `repo_screening.csv`, `repos_used.csv`, `mapping_info.json`.

What is real and what is assumed:
- **Real:** products, bills of materials, quantities, manufacturers (suppliers), backup sources (form-fit-function
  alternatives), quoted lead times and prices (a dated Mouser snapshot; not lead times realised by the firm).
- **Assumed:** demand, safety stocks, capacities, transit noise. The sources contain none of these.

Materials are grouped by HS 2022 heading (8542 ICs, 8541 diodes/transistors, 8532 capacitors, 8533 resistors,
8504, 8536, 7318, other). Lead times by category are log-normal (Appendix D, Table "Lead time by material category");
they are rounded up to whole weeks, the model's time step.

---

## 2. The simulation model (code: `stresstest/mrp_sim.py`)

A weekly, multi-product, single-echelon MRP model: products are assembled from materials; each material has one
active supplier and possibly backups; suppliers have finite weekly capacity.

### 2.1 Elements

| Element | Definition | Paper value |
|---|---|---|
| Time | weeks t = 0 … T−1 | T = latest disruption end + longest lead time + 104 |
| Warm-up | first t_w weeks excluded from every measure | 52 (checked with MSER-5 on the fill rate) |
| Demand | product p receives orders in a week with prob. ρ_p; number 1 + Poisson(o_p − 1); size ⌈Gamma(α_p, β_p)⌉ | ρ = 0.6, o = 2, (α, β) = (2, 5), equal for all products |
| Demand visibility | an order received in week t is due in week t + T_dl | T_dl = 4 |
| Bill of materials | q_pm, quantity of material m per unit of product p (sparse P × M) | from the data |
| Safety stock | SS_m = z σ_m, σ_m the std. dev. of m's requirement over max(1, L_m − T_dl) weeks plus transit noise | z = 2.33 (99% cycle service) |
| Capacity | C⁰_s = c_C × mean weekly load of supplier s; a backup-only supplier takes the load it backs up | c_C = 1.5 |
| Transit time | max(1, round(L_sm (1 + c_L ε))), ε ~ N(0,1) truncated to ±3 | c_L = 0.1 |
| Lot sizing | lot-for-lot | — |
| Backup rule | the backup with the shortest lead time among those not slower than the active supplier (ties: lower price) | "not_slower" |

### 2.2 One week (Algorithm "Disruption of supplier s^d", Appendix B)

1. **Receipts:** shipments whose transit ends this week enter on-hand stock.
2. **Production:** due demand is produced as far as every material allows. A short material is shared over its
   products in proportion to their requirements: f_m = min{1, OH_m / Σ_p q_pm D_p(t)}, Y_p = ⌊D_p min_m f_m⌋.
   Unmet demand is **lost** (no backorders).
3. **Planning (MRP):** the order X_m(t) = max{0, ⌈SS_m + H_m(t) − IP_m(t)⌉}, with H_m the requirement of weeks
   t+1 … t+L_m (known orders for T_dl weeks, mean demand beyond) and IP_m the inventory position (on hand + in
   transit + backlog at suppliers).
4. **Supply:** each supplier ships what its weekly capacity allows, shared over its materials in proportion to
   (priority-weighted, φ_m = 1) requirements; the rest stays in backlog.
5. **Disruption:** from t0 for T^d weeks the disrupted supplier keeps (1 − ψ) of its capacity. From t0 + 2 until the
   end of the disruption, **new** orders of its materials go to the backup (if one exists); orders already placed
   stay. The backup ships from its own capacity, shared with its own materials.

Initial state: steady state (stock at the safety stock, one mean shipment arriving in each of the next L weeks, no
backlog).

### 2.3 Output of a run and the disruption impact

- Lost sales LS = Σ_{t ≥ t_w} Σ_p (D_p(t) − Y_p(t)); per product and per week also stored.
- Fill rates FR(t), FTA (share of weeks with FR ≥ θ = 0.95), TTS (time to first loss), FRT (time until 99% of the
  loss has occurred), backup units and backup price-gap cost (`measures()`).
- **Disruption impact** of supplier s in one scenario and replication ℓ: y_s^(ℓ) = LS_s^(ℓ) − LS_0^(ℓ), the disrupted
  run minus its undisrupted twin.

### 2.4 Random numbers: common random numbers

All random numbers of a run (demand and transit noise) are drawn **before** the run from its seed
(`_draws()`), so the disrupted run and the undisrupted twin, every supplier and every scenario of replication q see
the same demand and transit noise. Seed of replication q of network id n: `run_seed(n, q) = _seed(4, n, q)` — derived
from ids only, never from a loop counter, so any run can be simulated again from its ids alone.

### 2.5 Scenario design (disruptions)

| | Ground truth | Experiment |
|---|---|---|
| Who is disrupted | every active supplier, one at a time | every supplier simulated by the method |
| Severity ψ | 1 (full outage) | 1 |
| Start week t0 | 53 … 62 (10 values) | 53 |
| Duration T^d | 4 … 12 weeks (9 values) | 4 … 12 |
| Scenarios | 90 | 9 |
| Replications | 100 per scenario | 30 (benchmark) or the adaptive budget |
| Impact used | mean over scenarios, equal weights | same |

Scenario id: `T53_D08` = start week 53, 8 weeks. Start weeks 54–62 give the same critical suppliers as week 53,
which is why the experiment uses week 53 only. Rankings average over durations because the duration is unknown in
advance; results against each single duration are reported separately (robustness).

---

## 3. The experiment design (code: `stresstest/experiments.py`, manuscript §4.2)

### 3.1 Principle

The full network is known, so its simulation is the **ground truth**. Limited visibility is mimicked by hiding part of
it; each method sees only the visible part, and its output is scored against the ground truth.

### 3.2 Sampling (limited visibility)

- k products drawn by simple random sampling without replacement; k = 5, 10, …, 40 (Electronic Cats: ≤ 30).
- 50 samples per k (draws j = 0 … 49), **nested**: sample (k, j) is the first k products of random order j, so the
  samples of one draw differ only in size. This gives the "map grows" experiment for free (k → k + 10 → full).
- Sample id `k20_s07`, generated network `k20_s07_r13`; seeds derived from these ids.
- Development draws j = 50 … 54, used only to tune τ, never reported.

### 3.3 Methods compared

| Method | What it does |
|---|---|
| Benchmark | simulates the observed subnetwork alone, every observed supplier, 30 replications |
| Proposed approach | network generator (R = 20 generated networks) + adaptive simulation–surrogate procedure, budget 5% of 30 replications for every item |
| Surrogate without generated networks | the same surrogate trained on the benchmark's simulations (isolates the value of the generator) |
| Load rule | ranks suppliers by load w_s, no simulation |
| Update | frozen surrogate predicts every supplier visible at k′ > k, no new simulation |

### 3.4 Measures

For a set of N ranked suppliers, top set size M = ⌈ζN⌉:
- Spearman correlation with the ground-truth ranking.
- Precision@M = |predicted top ∩ true top| / M.
- **Regret** Reg_M = (Σ_{true top} μ − Σ_{predicted top} μ) / Σ_{true top} μ: the share of the critical suppliers'
  impact left unprotected. Critical suppliers: true top 20% (also 10%).
- Rank error |r̂_s − r_s| / N for groups of suppliers (concentrated, disputed).
- Simulation effort: number of simulation runs.
- Network generation: feature-percentile error, relative error of five structural statistics.

### 3.5 Statistics

- Paired Wilcoxon signed-rank tests over the 50 samples of each k, Holm adjustment over the values of k.
- Sign test for the network-generation comparison.
- Differences rounded to 10 decimals before the test (`stats_tests.zeroed`), so ties and zeros do not depend on the
  last digit of a CSV parser.
- **Pre-registered decision rule** (written before the run): e.g. adopt the update only if it has a significantly
  higher Spearman correlation at ≥ 6 values of k in each view and a regret not significantly higher at any k.

### 3.6 Robustness (one setting changed at a time, 10 draws per k)

`even` allocation, accept below top, budget 2.5% / 10%, R = 10, start week 58, a rerun (must equal the main run), a
second procedure seed; unequal demand across products (Appendix F); each single duration.

---

## 4. Verification and validation that was done (reusable as a protocol)

1. **Unit tests of the simulator** (59, notebook 05), each against a result derived by hand: demand mean and
   variance; steady state without loss; transit times; lot-for-lot MRP never short under full visibility; full outage
   without backup (time to first loss = L + w, loss = (T_d − w) d); partial outage; backup choice, switch at t0 + 2 and
   shared backup capacity; backup cost; proportional capacity and material sharing; measurement against the
   undisrupted twin; common random numbers (same seed → identical run, severity 0 → every measure 0).
2. **Warm-up** checked with MSER-5 on the fill rate of the undisrupted run (notebook 06).
3. **Ground truth complete:** every supplier × scenario × replication present once; 20 random runs re-simulated
   identically from their ids; split-half precision of the truth (top 10% ≤ 5.8%, top 20% ≤ 9.5% of members change).
4. **Every stored run re-simulated** week by week from its ids (notebooks 10, 16).
5. **Replay of every surrogate decision** from stored runs, with 0 runs simulated: same acceptance, predictions, scores.
6. **Reference comparison:** every result file equal to the frozen reference up to 1e-9.

Reproducibility facts learned:
- Simulation runs are identical on any machine (NumPy `SeedSequence`, draws before the run).
- Anything fitted with gradient-boosted trees is machine- and library-dependent: it reproduces exactly only on the
  same VM and package versions. Pin packages and record `pip freeze`.
- Parsing floats from CSV differs across pandas versions in the last digit: round before tests on ties/zeros.

---

## 5. Run sizes (for planning the computation)

- Ground truth: (active suppliers) × 90 scenarios × 100 replications, each a disrupted run plus its twin. Antmicro:
  139 × 90 × 100 ≈ 1.25 M disrupted runs.
- Experiment: 8 values of k × 50 samples; benchmark 30 replications × 9 scenarios per observed supplier; the proposed
  approach 5% of that per item.
- On 56 CPUs: Antmicro notebooks 01–17 from scratch ≈ 25–30 h; Electronic Cats 04–17 ≈ 10–15 h.

---

## 6. Possible uses in an "autonomous planning" paper (suggestions, not results)

- **The simulator as the environment:** the weekly loop (receipts → production → MRP order → supplier shipment →
  disruption) is a planning environment where the MRP rule in step 3 and the backup switch in step 5 can be replaced
  by an autonomous planner's decisions (order quantities, when and to whom to switch, how to allocate scarce
  materials over products). The paper's MRP + "switch at t0 + 2" is then the baseline policy.
- **The disruption scenarios** (one supplier, full outage, start 53–62, 4–12 weeks) as the test set, with ground truth
  from the full network.
- **Limited visibility** (k of P products visible) as the information the planner has; the nested samples give a
  ready design for "the planner learns as the map grows".
- **Common random numbers** for paired comparison of planners on identical demand and transit noise.
- **Measures:** lost sales relative to the undisrupted twin, fill rate, time to recover (FRT), backup cost; regret
  when a planner must choose which suppliers to protect.
- **Protocol:** development samples for tuning only, pre-registered decision rules, paired Wilcoxon with Holm,
  re-simulation of stored runs from ids.

What would have to change: the paper's demand, inventory and capacity are assumptions with equal demand; a planning
paper may need demand heterogeneity (Appendix F gives one design) and must justify its capacity factor (1.5) and
safety-stock rule.
