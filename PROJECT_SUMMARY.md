# Stress testing under limited visibility — project summary

What the project set out to do, what was built, what the evidence shows, and the path to a paper for
*IISE Transactions*. Numbers refer to the current data (86 products, 1,671 materials, 4,539 slots, 139 active
suppliers) and the outputs in `report/`.

---

## 1. The question

A firm wants to stress-test its supply network: disrupt each supplier in a simulation and find the suppliers whose
loss hurts most. Two obstacles:

1. **Limited visibility.** Only part of the network is mapped (some products' bills of materials).
2. **Computational cost.** Simulating every supplier, with replications, across many network versions is expensive.

Research questions of the paper:

- **RQ1** How reliably can critical suppliers be identified under limited visibility, and when does stochastic network
  generation improve this identification?
- **RQ2** How much can adaptive simulation and surrogate prediction reduce the computational effort at a given accuracy?

## 2. What was built

| component | file | role |
|---|---|---|
| Data pipeline | notebooks 1, 2, 3.0 | 893 Antmicro repositories screened → 86 products with complete public BOMs; manufacturers as suppliers; HS 2022 categories; backups from form-fit-function classes; Mouser lead times and prices; every table of Appendix C generated (`report/tables`, `report/numbers.tex`) |
| MRP simulation | `mrp_sim.py`, notebook 4 | weekly MRP with demand, safety stock, capacity allocation, backups; paired disrupted/undisrupted runs (common random numbers); 0.08 s per run |
| Network generator | `netgen.py`, notebook 3.1 | grows the observed subnetwork product by product (material reuse, supplier choice, backups, lead times, quantities); $R$ networks per sample; stopping rule (Δ(P) ≤ U(P)); drift diagnostic |
| Stage-1 data | notebook 3.1 Q4 → `data/generated/stage1/` | 400 samples (50 per k = 5, 10, 15, 20, 25, 30, 35, 40), the generator fitted on each, 8,000 networks at P*; ids and seeds per sample/network; regenerated and checked identical |
| Simulation–surrogate procedure | `surrogate.py` | clustering, initial sample, training rounds, replication allocation (eq. allocation), acceptance (width + novelty), conformal calibration, audit |
| Experiments | `experiments.py`, notebooks 5–7 | reference impacts (100 replications per supplier); Experiment 1 (visibility); Experiment 2 (budget) |

## 3. What was explored, what failed, what was fixed

### 3.1 Generator calibration (the main technical finding)

- **Original estimation** (simulated method of moments, matching the observed network built from empty) matched the
  *average* new-material share over the observed products, not the share the *next* product sees. Trace on a random
  mask of 20 products: true share of new materials in the next products 0.39 → 0.31 → 0.23; generator flat at 0.62.
  Result: 2–2.6× too many new materials, and too many suppliers (e.g. 432 instead of 139 from 5 products).
- **Fix: marginal-rate fit.** Over random orders of the observed products, count for the $j$-th product the slots
  needing a new material (and the new suppliers of new materials), sum the counts by position, fit
  $\nu_c(P)=a_cP^{-t_c}$ and $\pi_c(n)=\pi^0_c(1+n)^{-\theta_c}$ log-log; materials on the later half of the positions.
  Two bugs found on the way: flooring zero shares before the log (biased the supplier rate up 25%) and fitting the
  whole curve (too flat at the end).
- **After the fix** (random masks, median over 5 orders × 20 networks, reference 139 suppliers, 1,671 materials):

  | k revealed | 5 | 10 | 15 | 20 | 30 | 40 |
  |---|---|---|---|---|---|---|
  | active suppliers | 210 | 190 | 162 | 147 | 145 | 146 |
  | materials | 2,002 | 2,066 | 1,818 | 1,688 | 1,648 | 1,674 |
  | statistics within the 5–95% band | 62% | 50% | 88% | 88% | 88% | 88% |

  **The generator is credible from about 15 representatively chosen products.**

### 3.2 Which products to map first (sampling)

Share of the 139 suppliers revealed (mean over 5 nested orders):

| k | random | largest first | diverse (most new suppliers first) |
|---|---|---|---|
| 10 | 48% | 57% | 70% |
| 20 | 58% | 67% | 89% |
| 40 | 78% | 88% | 100% |

But the generator fails on the non-random samples (0–38% of statistics within the band): largest products give too
many materials, diverse ones too many suppliers. **Map for coverage, fit on a representative sample.**

### 3.3 Network size / stopping rule (stage 1, notebook 3.1 Q4)

The size of the hidden network cannot be estimated from the visible products (a random sample of k products looks
the same whatever the portfolio size), and the supplier base does not saturate within the portfolio (~0.6 new
suppliers per product near 86 products). Rules tried and dropped:

| version | idea | outcome |
|---|---|---|
| novelty share of "supplier kinds" (Good–Turing missing mass) | stop when new suppliers stop being new kinds | η ≈ 0 from the start; stopped at the earliest allowed size for every ε |
| drift of the observed suppliers' feature percentiles | stop when more products no longer move them | falls with size, never settles (0.017–0.022 per 5 products at 86); P* set by the chosen ε |
| number of supplier clusters (elbow, silhouette; 6 features + 8 network metrics) | stop when the number of supplier types stops growing | k* moves 4 → 5 → 6 and changes until the end, on the real data and on generated networks up to 258 products |

**Rule adopted** (`netgen.stop_rule`, uses the visible products and the generator only — no portfolio size, no
simulation, no hidden data): grow R = 20 networks; at each size P compare the uncertainty U(P) (how much the networks
disagree about the visible suppliers' feature percentiles) with the shift Δ(P) (how much their mean moves when the
networks double); stop at the first P with Δ(P) ≤ U(P).

Test: 20 random samples of k visible products per k, 20 networks per sample (`tab_gen_stoprule`, `tab_gen_summary`,
`fig_stop_rule`, `fig_stop_eval`; every sample and network is listed in `samples.csv` and `networks.csv`). Error = distance between the visible suppliers' generated features and their
features in the full network (evaluation only):

| k visible | 5 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| P* median [range] | 8 [7–10] | 16 [13–18] | 31 [28–39] | 46 [43–50] | 60 [55–66] |
| error: visible only → at P* | 0.377 → 0.320 | 0.286 → 0.244 | 0.215 → 0.181 | 0.171 → 0.150 | 0.129 → 0.121 |
| samples improved (sign test) | 20/20 (p<0.001) | 20/20 | 20/20 | 20/20 | 15/20 (p=0.041) |

P* ≈ 1.55 k on these data (about a third of the network generated). Generation improves the picture in 95 of 100
samples; the gain shrinks with visibility (6% at k = 40; at k = 50 a pilot run made it slightly worse). The rule is
conservative: for small k it captures about half of the possible gain, because it cannot know how much is hidden.

**How close the stage-1 picture is to the truth** (`tab_gen_match`, `fig_gen_match`; evaluation only, no
simulation): less visibility means more variance, and stage 1 reduces it. The share of visible suppliers whose six
structural features all lie within 20 percentile points of their values in the full network rises with stage 1 (about
22% → 30% at k = 5, 76% → 83% at k = 40 in the exploratory run); the variation of the error across samples falls by up
to about 40%; the order of the visible suppliers on each feature agrees slightly less with the truth than from the
visible products alone (stage 1 corrects their level in the whole network, not their order among themselves). The
notebook gives the final numbers.

### 3.4 Experiment 1 — does generated context improve the ranking of the observed suppliers?

Random nested masks, 5 orders, every observed supplier simulated (no surrogate), same 5 replications for all rankings;
precision against the reference impacts of the same suppliers.

| k | top 10%: observed only / context | top 20%: observed only / context | top 30%: observed only / context |
|---|---|---|---|
| 10 | **0.70** / 0.61 | 0.76 / **0.79** | 0.77 / 0.78 |
| 15 | **0.74** / 0.62 | 0.80 / **0.84** | **0.84** / 0.78 |
| 20 | 0.79 / 0.77 | 0.83 / 0.83 | 0.80 / **0.83** |
| 30 | **0.94** / 0.88 | 0.88 / 0.88 | 0.88 / 0.86 |
| 40 | 0.89 / **0.91** | 0.90 / **0.95** (5 of 5 masks) | 0.85 / **0.88** |

Load ranking: 0.35–0.53 of the top 10%. Full visibility with 5 replications: 0.91–1.00.

**Findings:** simulation ≫ load heuristic; under random visibility, simulating the observed subnetwork alone already
finds most critical observed suppliers; generated context does not help consistently — it helps at the margin (top
20%, larger k) and hurts among the most critical (top 10%, small k). Most differences < 0.05.

### 3.5 Experiment 2 — does the surrogate procedure save simulation?

Full network, 4 methods at equal budget $B=b\times139$, 10 repetitions, τ chosen on 3 development repetitions.

| b | 0.25 | 0.5 | 1 | 2 | 10 |
|---|---|---|---|---|---|
| uniform (top 10%) | **0.86** | **0.90** | 0.90 | 0.92 | 0.94 |
| adaptive | 0.57 | 0.88 | 0.92 | 0.92 | 0.93 |
| full procedure | 0.54 | 0.80 | 0.92 | 0.92 | 0.93 |

**Findings:** the problem is easy on this network — uniform allocation reaches 0.90 with half a replication per
supplier (70 runs, ~6 s). The full procedure is worse at small budgets and equal above. Its predictions are almost
never accepted (0 at b ≥ 0.5, insensitive to τ): the novelty condition (κ_h) blocks acceptance when few suppliers are
simulated — a design issue.

## 4. Where the paper stands

| claim | evidence | status |
|---|---|---|
| Simulation identifies critical suppliers far better than load | 0.70–0.94 vs 0.35–0.53 (top 10%) | **strong** |
| Generator reproduces the hidden structure from a representative sample | 88% within band for k ≥ 15 | **strong**, with clear limits |
| Mapping order matters; coverage and fitting need different samples | Q1 + Q2 of notebook 3.1 | **strong**, practical |
| Generated context improves the ranking (RQ1) | Experiment 1 | **not supported** (mixed, small) |
| Surrogate reduces cost at equal accuracy (RQ2) | Experiment 2 | **not supported** on this network |
| A stopping rule chooses the network size from the visible data only | notebook 3.1 Q4 | **supported** (95/100 samples improve; conservative) |

As it stands the manuscript would likely be rejected at *IISE Transactions*: the two headline methodological claims
are not supported, there is one dataset, and the introduction, literature review, discussion and conclusion are
empty or out of date.

## 5. The path to IISE Transactions

The data, the simulation and the validated generator are solid. What is missing is a methodological contribution
that the evidence supports. Three steps, in order of value.

### Step 1 — Explain *why* the observed subnetwork suffices, and *when* it does not (theory + test)

- **Formal argument.** Under random sampling of products, a supplier's lost sales in the observed subnetwork are,
  in expectation, proportional to its lost sales in the full portfolio (each product's contribution is sampled with
  the same probability), so the ranking is preserved up to sampling noise; derive the probability of a ranking error
  as a function of $k$, the number of products a supplier serves, and the gap between impacts. This turns the
  "negative" Experiment 1 result into a proposition with a testable prediction.
- **Where it breaks.** Non-random visibility (largest or most strategic products mapped first, the realistic case)
  biases the observed exposures. Test the four rankings on the *largest* and *diverse* masks. If generated context
  — with a generator corrected for the sampling bias (e.g. weighting compositions by inverse inclusion probability)
  — beats "observed only" there, that is the positive result for generation, and it matches practice.

### Step 2 — Make the computational question hard enough to matter

- The full network (139 suppliers, 0.08 s per run) is too small for RQ2. The surrogate is designed for **pooled
  generated networks**: the context ranking of Experiment 1 needed ~4,000 runs per mask. Test the procedure there,
  against direct simulation, at a fraction of that budget.
- **Fix acceptance first**: compute novelty against all simulated items, or relax κ_h when groups are small; check
  that predictions are accepted and that conformal coverage holds in the audit.
- Optionally scale: a synthetic network of several thousand suppliers grown by the validated generator, where
  exhaustive simulation is expensive.

### Step 3 — Robustness and generality

- 10 or more orders per $k$ and paired tests (sign test / Wilcoxon) for every comparison.
- Sensitivity of the reference ranking to the assumed demand, capacity and disruption scenario (severity, duration).
- A second network: another open-hardware portfolio, or a synthetic benchmark with known structure.
- Input uncertainty (delete-$d$ jackknife, §3.3.4) is specified but not yet run.

### Step 4 — Rewrite the manuscript around what holds

Suggested framing: *"Stress testing under limited visibility: when is the observed network enough, and how to extend
it when it is not."* Contributions:

1. an open, reproducible benchmark with ground truth (data + code);
2. a generator calibrated on marginal rates, validated against held-out structure, with explicit limits
   (representative samples, k ≥ 15);
3. evidence and theory on when simulating the observed subnetwork suffices, and the mapping strategy that follows
   (map for coverage, fit on a representative sample);
4. (if Steps 1–2 succeed) the case where generated context and the surrogate add value: non-random visibility and
   pooled generated networks.

Also: write the literature review (supply network visibility and mapping; network generation and random graphs for
supply chains; simulation-based stress tests; ranking and selection, subset selection and metamodels; conformal
prediction), the discussion with managerial implications, and the abstract; report the negative results (stopping
rule, context at small k, surrogate on the small network) briefly and honestly.

**If Steps 1–2 do not produce a positive methodological result**, the work is still publishable — as a data-driven
study of stress testing under partial visibility — in a more applied venue (e.g. *IJPR*, *IJPE*, or the WSC
proceedings as a first step).

## 6. Reproducibility

### Notebooks: what each one is for

| notebook | stage | purpose |
|---|---|---|
| 1, 2 | data | collect the bills of materials, suppliers, backups, lead times and prices (GitHub and Mouser APIs) → `data/` |
| 3.0 | data | data appendix: every table and number about the collected network |
| **3.1** | **stage 1** | network generation (simple random samples only): §1 stopping rule and **the stage-1 data**, §2 evaluation of the stopping rule (`tab_gen_stage1`, `fig_gen_match`), §3 validation of the generator (`tab_gen_validation`) |
| 4 | stage 2 | tests of the MRP simulation, baseline calibration |
| 5 | stage 2 | reference impacts of every supplier (100 replications) |
| 6 (`6_experiment1_visibility`) | stage 2 | Experiment 1: ranking the visible suppliers (still grows to the true size; to be moved onto the stage-1 data) |
| 7 (`7_experiment2_budget`) | stage 2 | Experiment 2: simulation budget, uniform / adaptive / surrogate |
| `6_experiment1`, `7_experiment2` | stage 2 | a second version of Experiments 1 and 2 from another session; one pair is to be kept |

### Stage-1 data: generated once, then everything is computed from it

Stage 1 is a data-producing step. Notebook 3.1 Q4 writes `data/generated/stage1/`:

- `samples.csv`: one row per sample (`k20_s07` = sample 7 with 20 visible products): k, j, seed, visible products,
  visible suppliers, stopping size P*;
- `params.csv`: the generator's fitted parameters per sample;
- `networks.csv`: one row per generated network (`k20_s07_r13`): sample, r, seed, statistics;
- `<sample_id>.{slots,links,suppliers}.csv.gz`: the networks themselves (products, materials, admissible suppliers in
  order, lead times, prices; observed or generated).

The stage-1 tables and figures are computed from these files, and the notebook verifies reproducibility twice:
every network read back from disk has the statistics it had when generated, and every one of the 8,000 networks
generated again from its ids and seed alone is identical to the saved one (`ex.verify_stage1_sample`). Stage 2 reads
the networks from these files (`ex.load_stage1`) and records every run with `sample_id`, `network_id` and
`replication_id` (seed `ex.replication_seed`).

### Running

Run order 1 → 2 → 3.0 → 3.1 → 4 → 5 → 6 → 7 (see `README.md`). Settings shared by the experiments live in
`experiments.py` (`REUSE_FIT`, `STOP_*`, `GEN_*`, `TOP_SHARES`, the bookkeeping ids and seeds); every notebook uses
fixed seeds and writes its tables, figures and `\…` number macros to `report/`. Runtimes on 4 cores: notebook 3.1
≈ 1 h on 20 CPUs with `RUN_GENERATION = True` (including the regeneration check and the validation), about a
minute with `RUN_GENERATION = False` (analysis only, from the saved files), notebook 6 ≈ 45 min (5 min when reusing `scores.csv`), notebook 7 ≈ 20
min.
