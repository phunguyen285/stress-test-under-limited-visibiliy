#!/bin/bash
# Unattended step C on the VM: re-prediction as the map grows (run_repredict.py, repredict_eval.py).
#   A. generator of the paper, all 400 samples. The main run's procedure again (same ids, seeds, settings), its blocks
#      read from the main run's runs files (data/generated/experiment/*.runs.csv.gz, on disk or fetched from the
#      bucket): nothing is simulated, about 1 h. Without these files the procedure is simulated: about 5.5 h.
#      Then the frozen surrogate predicts every supplier visible at every k' >= k. Checks against the main run.
#   B. corrected generator (suppliers first), draws 0-9 (80 samples), simulated: about 1.5 h.  STEP_B=0 skips it.
# Results: report/repredict (pushed), the run files to the bucket, the log report/vm_logs/night5.log; then the VM
# switches off.   Start: tmux new -d -s night5 "bash vm_night5.sh"
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
mkdir -p report/vm_logs
LOG=report/vm_logs/night5.log
exec > >(tee -a "$LOG") 2>&1
BR=claude/bold-faraday-lklwyq
BUCKET=gs://stress-test-phu-data/data/generated
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') $1"; }
upload() { git rev-parse HEAD > data/generated/COMMIT.txt
           gcloud storage rsync --recursive data/generated $BUCKET; }
push() { git add -A && git commit -q -m "$1"
         for i in 1 2 3; do git pull -q --no-rebase --no-edit -X ours origin $BR && git push -q origin $BR && return 0
                            sleep 30; done; fail "push: $1"; }
fail() { step "FAILED: $1"; git add -A; git commit -q -m "VM run: failed at $1"
         git pull -q --no-rebase --no-edit -X ours origin $BR; git push -q origin $BR
         sudo shutdown -h now; exit 1; }

step "set-up"
git fetch -q origin $BR && git checkout -q $BR && git pull -q --no-rebase --no-edit -X ours origin $BR || fail "git pull"
python -c "import experiments as ex; assert ex.EXP_TAU == 4.0 and ex.EXP_BUDGET_SHARE == 0.05" || fail "settings"
pip freeze > report/vm_logs/pip_freeze_night5.txt
mkdir -p data/generated/experiment data/generated/stage1
if [ "$(ls data/generated/experiment/*.runs.csv.gz 2>/dev/null | wc -l)" -lt 400 ]; then
  gcloud storage rsync --recursive $BUCKET/experiment data/generated/experiment || echo "no runs fetched"
fi
if [ "$(ls data/generated/stage1/*.slots.csv.gz 2>/dev/null | wc -l)" -lt 400 ]; then
  gcloud storage rsync --recursive $BUCKET/stage1 data/generated/stage1 || echo "no stage-1 networks fetched (rebuilt from the seeds)"
fi
echo "runs files of the main run on disk: $(ls data/generated/experiment/*.runs.csv.gz 2>/dev/null | wc -l) of 400"

step "A: generator of the paper, all samples"
python run_repredict.py --generator paper || fail "run_repredict paper"
python repredict_eval.py paper > report/repredict/paper/eval.txt || fail "repredict_eval paper"
tail -8 report/repredict/paper/eval.txt
push "Run step C on the VM: re-prediction as the map grows, generator of the paper (400 samples)"
upload || fail "upload after A"

if [ "${STEP_B:-1}" = "1" ]; then
  step "B: corrected generator (suppliers first), draws 0-9"
  python run_repredict.py --generator supplier_first --draws 0-9 || fail "run_repredict supplier_first"
  python repredict_eval.py supplier_first > report/repredict/supplier_first/eval.txt || fail "repredict_eval supplier_first"
  push "Run step C on the VM: re-prediction, corrected generator (80 samples)"
  upload || fail "upload after B"
fi

step "all done; the VM switches off"
git add -A && git commit -q -m "VM run: log"; git pull -q --no-rebase --no-edit -X ours origin $BR; git push -q origin $BR
sudo shutdown -h now
