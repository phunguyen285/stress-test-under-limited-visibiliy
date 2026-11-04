#!/bin/bash
# Unattended rerun of the experiment on the VM with the block design (30 runs per scenario, 9 durations at start week
# 53, procedure budget EXP_BUDGET_SHARE of simulating every item): tau (6.0), EXP_TAU set from 6.0's rule and
# committed, the check sample (6, 6.1; stops if a check fails), all 400 samples (6, two parts), 6.1 again; pushes each
# result, uploads the run files to the bucket, logs every step (report/vm_logs/night3.log), then switches the VM off.
# The ground truth (notebook 5) is not run again. The files of the earlier design (2 runs per scenario) are moved to
# data/old_per2/ first. Start: tmux new -d -s night3 "bash vm_night3.sh"
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
mkdir -p report/vm_logs
LOG=report/vm_logs/night3.log
exec > >(tee -a "$LOG") 2>&1
BR=claude/gracious-goodall-bsm5ze
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') $1"; }
upload() { git rev-parse HEAD > data/generated/COMMIT.txt
           gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated; }
# push: merge what is on GitHub first (a fix pushed during the run), then push; 3 tries
push() { git add -A && git commit -q -m "$1"
         for i in 1 2 3; do git pull -q --no-rebase --no-edit -X ours origin $BR && git push -q origin $BR && return 0
                            sleep 30; done; fail "push: $1"; }
fail() { step "FAILED: $1"; git add -A; git commit -q -m "VM run: failed at $1"
         git pull -q --no-rebase --no-edit -X ours origin $BR; git push -q origin $BR
         sudo shutdown -h now; exit 1; }
pull() { git pull -q --no-rebase --no-edit -X ours origin $BR || fail "git pull"; }   # picks up fixes pushed during the run
run() { jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$1" || fail "notebook $1"; }

step "files of the 2-per-scenario design moved to data/old_per2/"
mkdir -p data/old_per2
for d in experiment experiment_dev; do [ -d data/generated/$d ] && mv data/generated/$d data/old_per2/$d.$(date +%s); done
python -c "import experiments as ex; assert ex.EXP_PER_SCENARIO == 30 and len(ex.EXP_SCENARIOS) == 9 and ex.EXP_TAU is None" \
    || fail "settings of the block design"

step "tau on the development samples (notebook 6.0)"
pull
run 6_0_tau.ipynb
cat report/experiment/tau_choice.csv
TAU=$(python -c "import pandas as pd; print(float(pd.read_csv('report/experiment/tau_choice.csv').tau.iloc[0]))")
sed -i "s/^EXP_TAU = None /EXP_TAU = $TAU /" experiments.py
grep -n "^EXP_TAU" experiments.py
python -c "import experiments as ex; assert ex.EXP_TAU == $TAU" || fail "setting EXP_TAU"
push "Run notebook 6.0 on the VM (block design); EXP_TAU = $TAU from its rule"
upload || fail "upload of 6.0"

step "experiment: check sample (notebook 6, CHECK = k20_s00) and a random run check (6.1)"
pull
grep -o '"CHECK = [^ ]*' 6_experiment.ipynb
run 6_experiment.ipynb
cat report/experiment/checks_check.csv
python -c "import pandas as pd, sys; c = pd.read_csv('report/experiment/checks_check.csv'); sys.exit(int((c.result == 'FAIL').any()))" \
    || fail "a check of the check sample"
run 6_1_check_run.ipynb
cat report/experiment/check_run_checks.csv
python -c "import pandas as pd, sys; c = pd.read_csv('report/experiment/check_run_checks.csv'); sys.exit(int((c.result == 'FAIL').any()))" \
    || fail "a check of a random run"
push "Run notebook 6 on the VM (block design): check sample; notebook 6.1"
upload || fail "upload of the check sample"

step "experiment: part 1 (j = 0-29)"
pull
sed -i 's/CHECK = \[\\"k20_s00\\"\]/CHECK = None/' 6_experiment.ipynb
grep -o '"CHECK = [^ ]*' 6_experiment.ipynb
run 6_experiment.ipynb
push "Run notebook 6 on the VM (block design): part 1 (j = 0-29)"
upload || fail "upload of part 1"

step "experiment: part 2 (j = 30-49 simulated; results over all j = 0-49)"
pull
sed -i 's/DRAWS = range(0, 30)/DRAWS = range(0, 50)/' 6_experiment.ipynb
grep -o '"DRAWS = range([^)]*)' 6_experiment.ipynb
run 6_experiment.ipynb
run 6_1_check_run.ipynb
cat report/experiment/check_run_checks.csv
push "Run notebook 6 on the VM (block design): part 2 (j = 30-49), results over all 400 samples; notebook 6.1"
upload || fail "upload of part 2"

step "all done; the VM switches off"
git add -A && git commit -q -m "VM run: log"; git pull -q --no-rebase --no-edit -X ours origin $BR; git push -q origin $BR
sudo shutdown -h now
