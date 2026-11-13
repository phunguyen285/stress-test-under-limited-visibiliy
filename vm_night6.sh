#!/bin/bash
# Unattended run on the VM: unequal demand across products (run_demand.py, demand_eval.py).
#   STAGE=pilot (default): the equal-demand check, then one random assignment of demand levels (c70-a0), draws 0-19,
#                          every k (160 samples), about 2 h.
#   STAGE=full:            the other nine random assignments (c70-a1..a9, draws 0-4, 360 samples) and the two extremes
#                          (c70-typical, c70-unusual, draws 0-19, 320 samples), about 7-8 h.
# Every single run is kept: per tag, data/generated/demand/<tag>/{ground_truth,experiment}/ (one file per replication
# or sample) and all_truth_runs.csv.gz, all_experiment_runs.csv.gz; all uploaded to the bucket. Results (git):
# report/demand. The log: report/vm_logs/night6_<stage>.log. The VM switches off at the end.
#   Start: tmux new -d -s night6 "bash vm_night6.sh"      or      tmux new -d -s night6 "STAGE=full bash vm_night6.sh"
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
STAGE=${STAGE:-pilot}
mkdir -p report/vm_logs
LOG=report/vm_logs/night6_${STAGE}.log
exec > >(tee -a "$LOG") 2>&1
BR=claude/bold-faraday-lklwyq
BUCKET=gs://stress-test-phu-data/data/generated
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') $1"; }
upload() { git rev-parse HEAD > data/generated/COMMIT.txt
           gcloud storage rsync --recursive data/generated/demand $BUCKET/demand; }
push() { git add -A report .gitignore && git commit -q -m "$1"
         for i in 1 2 3; do git pull -q --no-rebase --no-edit -X ours origin $BR && git push -q origin $BR && return 0
                            sleep 30; done; fail "push: $1"; }
fail() { step "FAILED: $1"; git add -A report; git commit -q -m "VM run (demand, $STAGE): failed at $1"
         git pull -q --no-rebase --no-edit -X ours origin $BR; git push -q origin $BR
         upload; sudo shutdown -h now; exit 1; }

step "set-up ($STAGE)"
git fetch -q origin $BR && git checkout -q $BR && git pull -q --no-rebase --no-edit -X ours origin $BR || fail "git pull"
python -c "import experiments as ex; assert ex.EXP_TAU == 4.0 and ex.EXP_BUDGET_SHARE == 0.05 and ex.DEMAND is None" || fail "settings"
pip freeze > report/vm_logs/pip_freeze_night6.txt
mkdir -p data/generated/stage1 data/generated/demand
if [ "$(ls data/generated/stage1/*.slots.csv.gz 2>/dev/null | wc -l)" -lt 400 ]; then
  gcloud storage rsync --recursive $BUCKET/stage1 data/generated/stage1 || echo "no stage-1 networks fetched (rebuilt from the seeds)"
fi
gcloud storage rsync --recursive $BUCKET/demand data/generated/demand 2>/dev/null || echo "no earlier demand runs in the bucket"

if [ "$STAGE" = "pilot" ]; then
  step "check: all levels 1 reproduce the main run's benchmark"
  python run_demand.py --check-equal || fail "equal-demand check"
  step "pilot: c70-a0, draws 0-19"
  python run_demand.py --assign a0 --draws 0-19 || fail "run_demand pilot"
else
  step "design 1: c70-a1..a9, draws 0-4"
  python run_demand.py --assign a1-a9 --draws 0-4 || fail "run_demand design 1"
  upload
  step "design 2: c70-typical, c70-unusual, draws 0-19"
  python run_demand.py --assign typical,unusual --draws 0-19 || fail "run_demand design 2"
fi
step "analysis"
python demand_eval.py > /dev/null || fail "demand_eval"
tail -40 report/demand/eval_tables.txt
push "Run on the VM: unequal demand, $STAGE"
upload || fail "upload"
step "all done; the VM switches off"
git add -A report && git commit -q -m "VM run (demand, $STAGE): log"; git pull -q --no-rebase --no-edit -X ours origin $BR; git push -q origin $BR
sudo shutdown -h now
