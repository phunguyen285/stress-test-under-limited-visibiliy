#!/bin/bash
# Unattended run on the VM (VM_GUIDE.md): waits for stage 1 (notebook 3.1), uploads it, runs notebooks 5, 5.1 and 6.0,
# pushes each result to git and uploads the run files to the bucket, logs every step (report/vm_logs/night.log),
# then switches the VM off. Start: tmux new -d -s night "bash vm_night.sh"
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
mkdir -p report/vm_logs
LOG=report/vm_logs/night.log
exec > >(tee -a "$LOG") 2>&1
BR=claude/gracious-goodall-bsm5ze
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') $1"; }
upload() { git rev-parse HEAD > data/generated/COMMIT.txt
           gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated; }
fail() { step "FAILED: $1"; git add report/vm_logs; git commit -q -m "VM night run: failed at $1"
         git push -q origin $BR; sudo shutdown -h now; exit 1; }

step "waiting for stage 1 (notebook 3.1)"
while pgrep -f "nbconvert.*3_1_network_generation" > /dev/null; do sleep 60; done
step "stage 1 finished; files changed by the run (only the notebook and figures expected):"
git status -sb
git diff --stat -- report/generation
git checkout -- 3_1_network_generation.ipynb report/generation
git pull -q --no-edit origin $BR || fail "git pull"
upload || fail "upload of stage 1"

step "ground truth (notebook 5)"
sed -i 's/REPLICATIONS = \[0\] /REPLICATIONS = None/' 5_ground_truth.ipynb
grep -o '"REPLICATIONS = [^ ]*' 5_ground_truth.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 5_ground_truth.ipynb || fail "notebook 5"
step "verification (notebook 5.1)"
jupyter nbconvert --to notebook --execute --inplace 5_1_verification.ipynb || fail "notebook 5.1"
cat report/ground_truth/checks.csv
git add 5_ground_truth.ipynb 5_1_verification.ipynb report/ground_truth report/vm_logs
git commit -q -m "Run notebooks 5 and 5.1 on the VM: ground truth, 100 replications"
git push -q origin $BR || fail "push of the ground truth"
upload || fail "upload of the ground truth"

step "tau on the development samples (notebook 6.0)"
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 6_0_tau.ipynb || fail "notebook 6.0"
cat report/experiment/tau_choice.csv
git add 6_0_tau.ipynb report/experiment data/generated/stage1/samples_dev.csv report/vm_logs
git commit -q -m "Run notebook 6.0 on the VM: tau on the development samples"
git push -q origin $BR || fail "push of 6.0"
upload || fail "upload of 6.0"

step "all done; the VM switches off"
git add report/vm_logs && git commit -q -m "VM night run: log" && git push -q origin $BR
sudo shutdown -h now
