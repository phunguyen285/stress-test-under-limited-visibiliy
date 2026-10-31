#!/bin/bash
# Unattended step B on the VM: notebook 7 (variants: even, top, budget2.5, budget10, R10, start58, rerun, seed2 on
# draws 0-9, all k),
# its checks, push of the results (report/variants), upload of the run files to the bucket, log
# (report/vm_logs/night4.log), then the VM switches off. Needs the main run's files (notebook 6) on disk and in git.
# Start: tmux new -d -s night4 "bash vm_night4.sh"
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
mkdir -p report/vm_logs
LOG=report/vm_logs/night4.log
exec > >(tee -a "$LOG") 2>&1
BR=claude/gracious-goodall-bsm5ze
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') $1"; }
upload() { git rev-parse HEAD > data/generated/COMMIT.txt
           gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated; }
push() { git add -A && git commit -q -m "$1"
         for i in 1 2 3; do git pull -q --no-rebase --no-edit -X ours origin $BR && git push -q origin $BR && return 0
                            sleep 30; done; fail "push: $1"; }
fail() { step "FAILED: $1"; git add -A; git commit -q -m "VM run: failed at $1"
         git pull -q --no-rebase --no-edit -X ours origin $BR; git push -q origin $BR
         sudo shutdown -h now; exit 1; }
run() { jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$1" || fail "notebook $1"; }

step "variants (notebook 7)"
git pull -q --no-rebase --no-edit -X ours origin $BR || fail "git pull"
python -c "import experiments as ex; assert ex.EXP_TAU == 4.0 and ex.EXP_BUDGET_SHARE == 0.05" || fail "settings"
ls data/generated/experiment/*.scores.csv.gz | wc -l       # 400: the main run's files on disk
pip freeze > report/vm_logs/pip_freeze.txt; lscpu | grep "Model name" >> report/vm_logs/pip_freeze.txt
run 7_variants.ipynb
cat report/variants/checks.csv
push "Run notebook 7 on the VM: variants (ablation, top rule, budget, R, start week), combined score, tau"
upload || fail "upload of the variants"

step "all done; the VM switches off"
git add -A && git commit -q -m "VM run: log"; git pull -q --no-rebase --no-edit -X ours origin $BR; git push -q origin $BR
sudo shutdown -h now
