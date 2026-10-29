#!/bin/bash
# Unattended run of everything on the VM (VM_GUIDE.md): ground truth (notebooks 5, 5.1), tau (6.0), EXP_TAU set from
# 6.0's rule and committed, the experiment's check sample (6, 6.1; stops if a mapping check fails), all 400 samples
# (6, two parts), 6.1 again; pushes each result, uploads the run files to the bucket, logs every step
# (report/vm_logs/night.log), then switches the VM off. Replications and samples already on disk are not run again.
# Start: tmux new -d -s night2 "bash vm_night2.sh"
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
mkdir -p report/vm_logs
LOG=report/vm_logs/night.log
exec > >(tee -a "$LOG") 2>&1
BR=claude/gracious-goodall-bsm5ze
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') $1"; }
upload() { git rev-parse HEAD > data/generated/COMMIT.txt
           gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated; }
push() { git add -A && git commit -q -m "$1"; git push -q origin $BR || fail "push: $1"; }
fail() { step "FAILED: $1"; git add -A; git commit -q -m "VM run: failed at $1"; git push -q origin $BR
         sudo shutdown -h now; exit 1; }
pull() { git pull -q --no-edit origin $BR || fail "git pull"; }   # picks up fixes pushed during the night
run() { jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$1" || fail "notebook $1"; }

step "ground truth (notebook 5; replications on disk are kept)"
sed -i 's/REPLICATIONS = \[0\] /REPLICATIONS = None/' 5_ground_truth.ipynb
grep -o '"REPLICATIONS = [^ ]*' 5_ground_truth.ipynb
run 5_ground_truth.ipynb
step "verification (notebook 5.1)"
run 5_1_verification.ipynb
cat report/ground_truth/checks.csv
push "Run notebooks 5 and 5.1 on the VM: ground truth, 100 replications"
upload || fail "upload of the ground truth"

step "tau on the development samples (notebook 6.0)"
pull
run 6_0_tau.ipynb
cat report/experiment/tau_choice.csv
TAU=$(python -c "import pandas as pd; print(float(pd.read_csv('report/experiment/tau_choice.csv').tau.iloc[0]))")
sed -i "s/^EXP_TAU = None /EXP_TAU = $TAU /" experiments.py
grep -n "^EXP_TAU" experiments.py
python -c "import experiments as ex; assert ex.EXP_TAU == $TAU" || fail "setting EXP_TAU"
push "Run notebook 6.0 on the VM; EXP_TAU = $TAU from its rule"
upload || fail "upload of 6.0"

step "experiment: check sample (notebook 6, CHECK = k20_s00) and a random run check (6.1)"
pull
run 6_experiment.ipynb
cat report/experiment/checks_check.csv
python -c "import pandas as pd, sys; c = pd.read_csv('report/experiment/checks_check.csv'); sys.exit(int((c.result == 'FAIL').any()))" \
    || fail "a check of the check sample"
run 6_1_check_run.ipynb
cat report/experiment/check_run_checks.csv
python -c "import pandas as pd, sys; c = pd.read_csv('report/experiment/check_run_checks.csv'); sys.exit(int((c.result == 'FAIL').any()))" \
    || fail "a check of a random run"
push "Run notebook 6 on the VM: check sample; notebook 6.1"
upload || fail "upload of the check sample"

step "experiment: part 1 (j = 0-29)"
pull
sed -i 's/CHECK = \[\\"k20_s00\\"\]/CHECK = None/' 6_experiment.ipynb
grep -o '"CHECK = [^ ]*' 6_experiment.ipynb
run 6_experiment.ipynb
push "Run notebook 6 on the VM: part 1 (j = 0-29)"
upload || fail "upload of part 1"

step "experiment: part 2 (j = 30-49 simulated; results over all j = 0-49)"
pull
sed -i 's/DRAWS = range(0, 30)/DRAWS = range(0, 50)/' 6_experiment.ipynb   # simulates j = 30-49 only (the rest is on disk); tables over all 400 samples
grep -o '"DRAWS = range([^)]*)' 6_experiment.ipynb
run 6_experiment.ipynb
run 6_1_check_run.ipynb
cat report/experiment/check_run_checks.csv
push "Run notebook 6 on the VM: part 2 (j = 30-49), results over all 400 samples; notebook 6.1"
upload || fail "upload of part 2"

step "all done; the VM switches off"
git add -A && git commit -q -m "VM run: log" && git push -q origin $BR
sudo shutdown -h now
