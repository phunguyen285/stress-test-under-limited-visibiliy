# Running the simulations on a Google Cloud VM

Everything from the stage-1 networks to the experiment runs on one VM. Every result depends only on ids and seeds,
so the VM gives exactly the numbers your PC would.

**Where results go**

| what | where | size |
|---|---|---|
| tables, figures, checks, executed notebooks (`report/`, `*.ipynb`) | **git** (Claude reads them from there) | under 25 MB in total, every file well under GitHub's 50 MB warning |
| stage-1 networks, ground-truth runs, experiment runs (`data/generated/`) | **Cloud Storage bucket** with versioning (not git: too large; `.gitignore`) | about 1.5 GB |

**Time and cost** (`c2d-highcpu-56`): about 6.5 hours of computing, about $13 on demand; storage about 3 cents per
month. Stop the VM during the pauses (a stopped VM costs only its disk).

| step | notebook | time on the VM | then |
|---|---|---|---|
| 5 | 3.1: stage-1 networks | 25 min | upload to the bucket |
| 6 | 5 + 5.1: ground truth, verification | 40 min | push, upload; **review with Claude, choose the level-1 scenarios** |
| 7 | 6.0: τ on the development samples | 40 min | push, upload; **Claude sets τ** |
| 8 | 6 + 6.1: one check sample | 30 min | push, upload; **review with Claude** |
| 9 | 6: all samples, part 1 (j = 0–29) and part 2 (j = 30–49) | 4 h | push, upload |

## 1. Budget alert (done)

Billing → Budgets & caps → Create budget → **Alerts only (available to all services)**; projects: all; services:
**all services**; savings: **untick "Free tier credits" and "Promotional credits"** (otherwise the free credit hides
the cost and the alert never fires); amount €200; alerts at 50%, 90% and 100%. A budget only sends emails; stopping
and deleting the VM is what limits the cost.

## 2. CPU quota (done)

The free trial allows only 8 vCPUs; the approved request raised **CPUs (all regions)** to 64. Check: IAM & Admin →
Quotas & system limits → filter `CPUs (all regions)` → value 64; filter `C2D CPUs` → region `europe-west4` → value
100 (at least 56 is needed).

## 3. GitHub token (done)

GitHub → Settings → Developer settings → Personal access tokens → **Fine-grained tokens** → Generate: owner
`phunguyen285`, repository `stress-test-under-limited-visibiliy` only, permission **Contents: Read and write**,
30 days. The repository is private: git asks for it at the first `git clone` (username `phunguyen285`, password: the
token) and stores it.

## 4. Create the VM

Compute Engine → VM instances → **Create instance**:

- name `stress-test`, region **europe-west4**, any zone;
- machine configuration: series **C2D**, machine type **`c2d-highcpu-56`**;
- provisioning model: **Standard** (Spot is about a third of the price but can be stopped; the notebooks restart where
  they stopped);
- OS and storage → Change: **Ubuntu 24.04 LTS (x86/64)**, **100 GB**, balanced persistent disk;
- Security → **Access scopes: "Allow full access to all Cloud APIs"** (the default can only read Cloud Storage);
- **Create**, then **SSH**.

Set up (once):

```bash
sudo apt update && sudo apt install -y python3-venv git tmux
git config --global credential.helper store
git clone https://github.com/phunguyen285/stress-test-under-limited-visibiliy.git     # username + token
cd stress-test-under-limited-visibiliy
git checkout claude/gracious-goodall-bsm5ze
git config user.name "Phu Nguyen" && git config user.email "phu.nguyen.gd@gmail.com"
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
nproc                                          # 56
```

Bucket with versioning (once; the name must be unique worldwide). The VM's default service account has no storage
rights in a new project, so first log the VM in as yourself (the project owner): `gcloud auth login
--no-launch-browser`, open the link, sign in, paste the code back.

```bash
BUCKET=gs://stress-test-phu-data
gcloud storage buckets create $BUCKET --location=europe-west4 --uniform-bucket-level-access
gcloud storage buckets update $BUCKET --versioning
echo '{"rule": [{"action": {"type": "Delete"}, "condition": {"daysSinceNoncurrentTime": 90}}]}' > lifecycle.json
gcloud storage buckets update $BUCKET --lifecycle-file=lifecycle.json && rm lifecycle.json
```

Versioning keeps the previous version of every file automatically when it is overwritten or deleted; the rule
deletes old versions after 90 days.

**Upload after every step** (only changed files are sent; `COMMIT.txt` records the code that produced the data):

```bash
git rev-parse HEAD > data/generated/COMMIT.txt
gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated
```

**Long runs in tmux** (they keep running when the SSH window closes): `tmux new -s run` to start, `tmux attach -t run`
to come back, Ctrl+B then D to leave it running. In every new shell: `cd stress-test-under-limited-visibiliy && source
.venv/bin/activate`.

## 5. Stage-1 networks (about 25 minutes)

```bash
git pull
sed -i 's/RUN_GENERATION = False /RUN_GENERATION = True  /' 3_1_network_generation.ipynb
grep -o '"RUN_GENERATION = [A-Za-z]*' 3_1_network_generation.ipynb      # "RUN_GENERATION = True
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 3_1_network_generation.ipynb
git status -sb                                 # only the notebook and the figures (fonts) may have changed
git checkout -- 3_1_network_generation.ipynb report/generation     # keep the pushed versions
git rev-parse HEAD > data/generated/COMMIT.txt
gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated
```

The notebook stops with an error if any of the 8,000 networks differs from its seed.

## 6. Ground truth and its verification (about 40 minutes)

```bash
git pull
sed -i 's/REPLICATIONS = \[0\] /REPLICATIONS = None/' 5_ground_truth.ipynb
grep -o '"REPLICATIONS = [^ ]*' 5_ground_truth.ipynb                  # "REPLICATIONS = None
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 5_ground_truth.ipynb
jupyter nbconvert --to notebook --execute --inplace 5_1_verification.ipynb
git add 5_ground_truth.ipynb 5_1_verification.ipynb report/ground_truth
git commit -m "Run notebooks 5 and 5.1: ground truth, 100 replications" && git push origin claude/gracious-goodall-bsm5ze
git rev-parse HEAD > data/generated/COMMIT.txt
gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated
```

Progress in a second shell: `ls data/generated/ground_truth/full_q*.runs.csv.gz | wc -l` (100 when done).
**Stop the VM**; review the ground truth with Claude and choose the level-1 scenarios of the experiment.

## 7. τ on the development samples (about 40 minutes)

```bash
git pull                                        # EXP_SCENARIOS as chosen
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 6_0_tau.ipynb
git add 6_0_tau.ipynb report/experiment data/generated/stage1/samples_dev.csv
git commit -m "Run notebook 6.0: tau on the development samples" && git push origin claude/gracious-goodall-bsm5ze
git rev-parse HEAD > data/generated/COMMIT.txt
gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated
```

**Stop the VM**; Claude sets `EXP_TAU` in `experiments.py` from the result and pushes.

## 8. One check sample (about 30 minutes)

```bash
git pull                                        # EXP_TAU set
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 6_experiment.ipynb
jupyter nbconvert --to notebook --execute --inplace 6_1_check_run.ipynb      # one random run, checked
git add -A && git commit -m "Run notebook 6: check sample" && git push origin claude/gracious-goodall-bsm5ze
git rev-parse HEAD > data/generated/COMMIT.txt
gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated
```

**Stop the VM**; review the checks with Claude.

## 9. All samples (about 4 hours)

```bash
git pull
sed -i 's/CHECK = \[\\"k20_s00\\"\]/CHECK = None/' 6_experiment.ipynb
grep -o '"CHECK = [^ ]*' 6_experiment.ipynb                            # "CHECK = None
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 6_experiment.ipynb   # part 1: j = 0-29
git add -A && git commit -m "Run notebook 6: part 1 (j = 0-29)" && git push origin claude/gracious-goodall-bsm5ze
sed -i 's/DRAWS = range(0, 30)/DRAWS = range(30, 50)/' 6_experiment.ipynb
grep -o '"DRAWS = range([^)]*)' 6_experiment.ipynb                    # "DRAWS = range(30, 50)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 6_experiment.ipynb   # part 2: j = 30-49
jupyter nbconvert --to notebook --execute --inplace 6_1_check_run.ipynb
git add -A && git commit -m "Run notebook 6: part 2 (j = 30-49)" && git push origin claude/gracious-goodall-bsm5ze
git rev-parse HEAD > data/generated/COMMIT.txt
gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated
```

Progress: `ls data/generated/experiment/*.scores.csv.gz | wc -l` (240 after part 1, 400 after part 2). Notebook 6.1
can also run on your PC (`report/experiment/runs_sample.csv` is in git); each run checks another random run.

## 9b. Rerun with the block design (`vm_night3.sh`, about 13–14 hours)

The first run (2 runs per scenario, 90 random scenarios) is replaced by the block design: 9 durations at start week
53, 30 runs per scenario, procedure budget 5% of simulating every item. The stage-1 networks and the ground truth stay;
only notebooks 6.0 and 6 run again (τ, check sample, part 1, part 2). First raise or remove the VM's time limit
(Edit → Management → VM provisioning model advanced settings → time limit), then start the VM and:

```bash
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
git checkout -- . && git pull origin claude/gracious-goodall-bsm5ze
git log --oneline -1                           # the latest commit on GitHub
tmux new -d -s night3 "bash vm_night3.sh"
tail -f report/vm_logs/night3.log              # Ctrl+C leaves it running; the VM switches off at the end
```

## 9c. Re-prediction as the map grows (`vm_night5.sh`, about 2.5 hours, about $5)

**Question.** When more products are mapped (k → k′), the main run keeps the scores of the suppliers observed at k
and predicts only the newly visible ones. Does predicting *every* visible supplier again with the frozen surrogate,
from its features at k′ and without simulation, rank the visible suppliers better?

| step | what | simulation | time |
|---|---|---|---|
| A | generator of the paper, all 400 samples: the main run's procedure again, then the prediction of every supplier visible at k′ = k, k + 5, …, 40, 86 | none: the blocks are read from the main run's runs files in the bucket (a missing block is simulated) | about 1 h |
| B | corrected generator (suppliers first), draws 0–9 (80 samples), same sizes P* | the procedure's budget | about 1.5 h |

`STEP_B=0 bash vm_night5.sh` runs A only. Without the runs files step A simulates everything (about 5.5 h).

**The VM must be the main run's**: machine type `c2d-highcpu-56` and the library versions of
`report/vm_logs/pip_freeze.txt`. The simulation gives the same numbers on any machine, but the procedure's path
(clusters, trees) does not: on another processor it asks for other blocks, which are then simulated and give other
(equally valid) scores. On a new VM (section 4), replace the two set-up lines by:

```bash
git checkout claude/bold-faraday-lklwyq
python3 -m venv .venv && source .venv/bin/activate
grep == report/vm_logs/pip_freeze.txt > /tmp/freeze.txt && pip install -r /tmp/freeze.txt
gcloud auth login --no-launch-browser          # the bucket (section 4)
```

Start:

```bash
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
git checkout -- . && git pull origin claude/bold-faraday-lklwyq
tmux new -d -s night5 "bash vm_night5.sh"
tail -f report/vm_logs/night5.log              # Ctrl+C leaves it running; the VM switches off at the end
```

**What comes back** (git, `report/repredict/<generator>/`): `run_checks.csv` (the procedure's scores and the
predictions of the newly visible suppliers must equal the main run's; share of blocks read from the files),
`all_suppliers.csv.gz` (every prediction), `eval.txt` and `tab_tests.csv` (the analysis, `repredict_eval.py`).

**Analysis, fixed before the run** (`repredict_eval.py`): Spearman, precision and regret of the top 10% and 20% over
the suppliers visible at k′; paired Wilcoxon over the 50 samples of each (k, k′), Holm over the 8 k. Re-prediction is
adopted for k′ > k if it is significantly better than keeping the scores on Spearman at 6 or more of the 8 k in the
views k′ = k + 10 and k′ = 86, and nowhere significantly worse on the regret of the top 20%.

## 9d. Unequal demand across products (`vm_night6.sh`)

**Question.** In the paper every product has the same demand. With unequal demand (top 20% of products = about 70%
of volume) and the demand of every product known to the firm, does the proposed approach gain on the benchmark?

**Demand levels** (`experiments.demand_levels`, `demand_weights`): 86 fixed levels (evenly spaced lognormal quantiles,
floor 0.1, mean 1). A level scales the order size; weekly orders stay random. Which product gets which level:
`a0`..`a9` ten random assignments (design 1), `typical` / `unusual` the two extremes by a rule from the data
(design 2). Each scenario has its own ground truth, and every measure is computed within its scenario.

| stage | what | samples | time |
|---|---|---|---|
| pilot (`STAGE=pilot`, default) | check that all levels 1 reproduce the main run's benchmark; `c70-a0`, draws 0–19 | 160 | about 2 h |
| full (`STAGE=full`) | `c70-a1`..`a9`, draws 0–4; `c70-typical`, `c70-unusual`, draws 0–19 | 680 | about 7–8 h |

Start (same VM and set-up as 9c):

```bash
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
git checkout -- . && git pull origin claude/bold-faraday-lklwyq
tmux new -d -s night6 "bash vm_night6.sh"
tail -f report/vm_logs/night6_pilot.log
```

**Every single run is kept**, per scenario: `data/generated/demand/<tag>/ground_truth/full_q<q>.runs.csv.gz` (one
row per replication x scenario x supplier: seed, lost sales without and with the disruption, impact y, other
measures), `experiment/<sample_id>.runs.csv.gz` (every benchmark and procedure run), `<sample_id>.demand.csv.gz`
(the demand level of every product of every network), and consolidated `all_truth_runs.csv.gz`,
`all_experiment_runs.csv.gz`. All in the bucket (too large for git):
`gcloud storage cp -r gs://stress-test-phu-data/data/generated/demand/c70-a0 .`
In git (`report/demand/<tag>/`): truth, demand levels, scores, newly visible suppliers, run index; and
`report/demand/eval_*` (analysis, `demand_eval.py`).

## 10. When finished

1. Check the bucket has everything: `gcloud storage du --summarize gs://stress-test-phu-data` (about 1.5 GB).
2. **Delete the VM** (Compute Engine → VM instances → Delete); the bucket stays.
3. To use the data on any machine: `gcloud storage rsync --recursive gs://stress-test-phu-data/data/generated
   data/generated` (download about $0.12 per GB); an older version: `gcloud storage ls --all-versions
   gs://stress-test-phu-data/data/generated/...`.

## 10. Second network (Electronic Cats), stage A: build the network

Screening (done, `second_network/ec_screen.py`): 57 products in 37 repositories with an open hardware licence.
Stage A looks up the LCSC part numbers, runs notebook 1 (cells 4-6) and notebook 2 unchanged with
`DATA = second_network/data_ec`. It needs the Mouser key in `.env` on the VM:

    echo 'MOUSER_API_KEY_HWR=<your key>' >> ~/stress-test-under-limited-visibiliy/.env
    cd ~/stress-test-under-limited-visibiliy && git pull && tmux new -d -s eca "bash second_network/ec_vm_a.sh"

Log: `second_network/ec_vm_a.log` (pushed at the end). Stage B (stage 1, ground truth, experiment) runs only k <= 30.
