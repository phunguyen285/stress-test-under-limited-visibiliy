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

## Running on the VM

Everything heavy runs on the Google Cloud VM `stress-test` (56 CPUs). One command runs any range of notebooks for one
network; another runs several such ranges in a row, so a long night's work needs one command and no attention.

### Every session: start the VM and update the code

1. Google Cloud → Compute Engine → VM instances → `stress-test` → **Start** → **SSH**.
2. In the SSH window:

```bash
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate && git pull
```

`git pull` should end with "Fast-forward" or "Already up to date".

### One run: `vm_run.sh NETWORK FROM TO`

```bash
tmux new -d -s run "bash vm_run.sh antmicro 08 17"
```

It runs notebooks FROM..TO of NETWORK in order and:

1. tests the code first (`tests/test_fast.py`, without the reference comparison) and stops if a test fails;
2. copies from the bucket every single run that is not on disk (runs already simulated are never simulated again);
3. runs each notebook headless; a notebook that raises an error **or prints a failed check** stops the run;
4. after each notebook saves its executed copy (outputs and checks) to `results/<network>/notebooks/`, pushes the
   results to git and the new single runs to the bucket;
5. at the end compares every result file with the reference (`tests/test_fast.py`), pushes and switches the VM off.

### Several runs overnight: `vm_queue.sh`

```bash
tmux new -d -s run 'bash vm_queue.sh "antmicro 08 17" "electroniccats 01 03"'
```

The jobs (each "NETWORK FROM TO") run one after another. A failed job does not stop the queue, but the later jobs of
the same network are skipped. At the end the queue writes `results/queue_summary.md` (one line per job: done, failed
at which notebook, or skipped, with start and end times), pushes it and switches the VM off. The VM costs nothing
while it is off; the bucket keeps every run.

### While it runs, and in the morning

- Leave: close the SSH window; the run continues in tmux.
- Watch (optional): `tail -f results/<network>/logs/vm_run.log` (Ctrl+C stops watching, not the run);
  `tmux attach -t run` shows the run itself (Ctrl+B then D leaves it running).
- Morning: on any machine, `git pull`, then read `results/queue_summary.md` and
  `results/<network>/logs/vm_run.log`: every notebook must end with `checks: N passed, 0 failed`.
- A failed notebook: its executed copy with the error is in `results/<network>/notebooks/NN_*.ipynb`. After the fix,
  restart from that notebook: `bash vm_run.sh NETWORK NN 17` (finished notebooks and runs are reused).
- Keep the VM on after a run: put `NO_SHUTDOWN=1 ` before `bash`.

### Typical durations (56 CPUs)

| run | time |
|---|---|
| `antmicro 08 17` with the stored runs (no simulation) | ≈ 70 min |
| `electroniccats 01 03` (network from GitHub, LCSC and Mouser) | ≈ 1 h |
| `antmicro 01 17` from scratch | ≈ 25–30 h |
| `electroniccats 04 17` from scratch | ≈ 10–15 h |

### One-time set-up (done)

The VM (`c2d-highcpu-56`, europe-west4, Ubuntu 24.04, full Cloud API access), the bucket `gs://stress-test-phu-data`
with versioning, the GitHub token, and the Mouser keys in `.env` on the VM (`MOUSER_API_KEY_HWR`,
`MOUSER_API_KEY_TUB`; notebook 02 switches to the second key when the first reaches its daily limit). Details in
`VM_GUIDE.md`.

## Validation and verification

Five layers, each run automatically; nothing is reported unless every layer passes.

| layer | what it checks | where it runs | where to read it |
|---|---|---|---|
| 1. Code tests | `tests/test_fast.py`: stage-1 parameters refitted exactly; stored runs re-simulated identical from their ids; ids and seeds unchanged | start of every VM run; after every code change | `vm_run.log` |
| 2. Smoke test and rehearsal | every notebook end to end on a tiny setting (`bash tests/smoke.sh 04 17`); before any VM job, a rehearsal of that exact job: same network, notebooks and default settings, tiny sizes (`bash tests/smoke.sh 04 17 <network>`, `configs/smoke_<network>.yaml`) | after every change of a notebook; before every VM job | terminal |
| 3. Checks inside each notebook | each notebook ends with checks that must pass before it saves: e.g. 59 unit tests of the simulator (05); ground truth complete, 20 runs re-simulated identical, precision of the truth used (06–07); every planned run present once, seeds and scenarios derived from the ids, budget respected (09); stored runs re-simulated week by week (10); procedure replay identical, 0 runs simulated (09, 12); the variant "rerun" equal to the main run (13); equal demand reproduces notebook 09 (14); Propositions 1–2 (17) | every notebook, every run | the notebook's last cells; `checks.csv` next to its results; `checks: N passed, 0 failed` in `vm_run.log` |
| 4. Inspection | notebook 16 opens any single run and any sample: reruns the run and traces it week by week, replays the surrogate procedure (training rounds, acceptance of every item, calibration, audit) and rebuilds every reported number of the sample from its single runs (D1 benchmark, D2 ground truth, D3 procedure score, D4 updated score) | every run; by hand for any sample (`cfg.inspect` or `SAMPLE = ...`) | `results/<network>/notebooks/16_inspect.ipynb` |
| 5. Reference | every result file compared with the paper's results frozen before the reorganisation (`tests/reference/`); values equal up to 1e-9; files that differ on purpose are re-baselined with the reason in `reference.json` | end of every VM run | `vm_run.log`: "results = reference" |

What reproduces exactly and what does not:
- Every single simulation run is identical on any machine (layer 1 re-simulates them).
- Everything fitted with gradient-boosted trees (the surrogate procedure, the comparison surrogate without generated
  networks) depends on the machine and library versions: it reproduces exactly on the VM, where the stored results
  were produced, and only approximately elsewhere (here: procedure scores Spearman 0.98 on k05_s00). `vm_run.sh` never
  upgrades installed packages for this reason, and records them in `results/<network>/logs/pip_freeze.txt`.
- Paired tests round the differences to 10 decimals (`stresstest/stats_tests.py`), so ties and zero differences do
  not depend on the last digit of a CSV parser.

Every single run (in the bucket, `runs/<network>/` on the VM) carries its ids, seed, scenario and both lost-sales
values, so any number can be traced back to the runs it averages.

## Ids and seeds

Every seed is derived from ids, never from a loop counter (`stresstest/experiments.py`): sample `k20_s07` (draw
j = 7, the first k = 20 products of random order j), generated network `k20_s07_r13`, replication q of a network
(`run_seed(network_id, q)`, the same for every supplier: common random numbers), scenario `T53_D08` (start week 53,
8 weeks). Any run can be simulated again from its ids alone (notebooks 10 and 16).
