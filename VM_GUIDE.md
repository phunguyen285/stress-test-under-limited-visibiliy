# Running notebooks 6.0 and 6 on a Google Cloud VM

Every result depends only on ids and seeds, so the VM gives exactly the numbers your PC would. Results come back
through git; large run files stay on the VM's disk.

## 0. Before you start (on your PC)

1. Notebook 5 (ground truth, 100 replications) and 5.1 are finished and pushed: `report/ground_truth/impacts.csv`
   must be in git.
2. The level-1 scenarios of the experiment are chosen (`EXP_SCENARIOS` in `experiments.py`).

## 1. Google Cloud (once)

1. Billing → **Budgets & alerts** → create a budget of $250 with alerts.
2. **Activate full account** (the free trial allows only 8 vCPUs at once; the $300 credit stays).
3. IAM & Admin → **Quotas** → "CPUs" in one region (e.g. `europe-west4` or `us-central1`) → request **64**.
4. Compute Engine → **Create instance**:
   - region: the one of the quota; machine type `c2d-highcpu-56` (or the largest the quota allows);
   - boot disk: **Ubuntu 24.04 LTS** (Python 3.12, as on your PC), 100 GB;
   - optional: provisioning model *Spot* (about a third of the price; it may be stopped, and the notebooks restart
     where they stopped).
5. Cost: about $2 per hour on demand, about $0.5 per hour spot; the whole of 6.0 and 6 takes about 5 hours.

## 2. GitHub access from the VM (once)

GitHub → Settings → Developer settings → **Fine-grained personal access token**: repository
`phunguyen285/stress-test-under-limited-visibiliy`, permission *Contents: read and write*, expiry 30 days. Copy it;
git asks for it as the password when the VM pushes.

## 3. Set up the VM (once; SSH button in the console)

```bash
sudo apt update && sudo apt install -y python3-venv git tmux
git clone https://github.com/phunguyen285/stress-test-under-limited-visibiliy.git
cd stress-test-under-limited-visibiliy
git checkout claude/gracious-goodall-bsm5ze
git config user.name "Phu Nguyen" && git config user.email "phu.nguyen.gd@gmail.com"
git config credential.helper store            # asks for the token once
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
nproc                                         # the number of CPUs the notebooks will use
```

## 4. Stage-1 networks on the VM (once, about 25 minutes)

The networks are not in git; notebook 3.1 generates them from their seeds and checks every one:

```bash
tmux new -s run                               # keeps running if the SSH window closes (reattach: tmux attach -t run)
source .venv/bin/activate
sed -i 's/RUN_GENERATION = False /RUN_GENERATION = True  /' 3_1_network_generation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 3_1_network_generation.ipynb
git status -sb                                # only the notebook and the figures (fonts) may have changed
git checkout -- 3_1_network_generation.ipynb report/generation    # keep the pushed versions
```

The notebook stops with an error if any network differs from its seed.

## 5. Notebook 6.0: choose τ (about 40 minutes)

```bash
git pull
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 6_0_tau.ipynb
git add 6_0_tau.ipynb report/experiment/ data/generated/stage1/samples_dev.csv
git commit -m "Run notebook 6.0: tau on the development samples"
git push origin claude/gracious-goodall-bsm5ze
```

Tell Claude: τ is set in `experiments.py` (`EXP_TAU`) and pushed. Stop the VM while waiting (Compute Engine →
Stop); a stopped VM costs only its disk.

## 6. Notebook 6: one check sample (about 30 minutes)

```bash
git pull
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 6_experiment.ipynb
jupyter nbconvert --to notebook --execute --inplace 6_1_check_run.ipynb      # one random run, checked
git add -A
git commit -m "Run notebook 6: check sample" && git push origin claude/gracious-goodall-bsm5ze
```

Review the checks with Claude before the full run.

## 7. Notebook 6: part 1 (j = 0–29), then part 2 (j = 30–49)

```bash
sed -i 's/CHECK = \["k20_s00"\]/CHECK = None/' 6_experiment.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 6_experiment.ipynb
git add -A && git commit -m "Run notebook 6: part 1 (j = 0-29)" && git push origin claude/gracious-goodall-bsm5ze
```

Part 2: `sed -i 's/DRAWS = range(0, 30)/DRAWS = range(30, 50)/' 6_experiment.ipynb`, run and push the same way.
Notebook 6.1 can be run any time, on the VM or on your PC (`report/experiment/runs_sample.csv` is in git);
each run checks another random run, or the one named in `PICK`.

## 8. When finished

1. Optional: keep the full run files (`data/generated/experiment/`, about 0.5 GB) in a Cloud Storage bucket or
   download them: `gcloud compute scp --recurse VM_NAME:~/stress-test-under-limited-visibiliy/data/generated/experiment .`
2. **Delete the VM** (Compute Engine → Delete) so that the disk stops costing.
