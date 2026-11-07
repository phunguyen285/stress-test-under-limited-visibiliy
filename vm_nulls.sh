#!/bin/bash
# Unattended step 2 of notebook 10 on the VM: the decisions of the null generator N1 (variant "N1",
# experiments.variant_sample) on draws 0-9 of every k (80 samples), then notebook 10, push of the results
# (report/variants/tab_nulls_decision.csv, nulls_decision_eval.csv, the notebook), upload of the run files to the
# bucket, log (report/vm_logs/nulls.log); then the VM switches off. About 2 h on c2d-highcpu-56.
# Needs only the code and data in git (N1's networks are rebuilt from their seeds).
# Start: tmux new -d -s nulls "bash vm_nulls.sh"
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
mkdir -p report/vm_logs
LOG=report/vm_logs/nulls.log
exec > >(tee -a "$LOG") 2>&1
BR=claude/amazing-mayer-dhtldc
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') $1"; }
upload() { git rev-parse HEAD > data/generated/COMMIT.txt
           gcloud storage rsync --recursive data/generated gs://stress-test-phu-data/data/generated; }
push() { git add -A && git commit -q -m "$1"
         for i in 1 2 3; do git pull -q --no-rebase --no-edit -X ours origin $BR && git push -q origin $BR && return 0
                            sleep 30; done; fail "push: $1"; }
fail() { step "FAILED: $1"; git add -A; git commit -q -m "VM run: failed at $1"
         git pull -q --no-rebase --no-edit -X ours origin $BR; git push -q origin $BR
         sudo shutdown -h now; exit 1; }

step "N1 decisions: 80 samples"
git pull -q --no-rebase --no-edit -X ours origin $BR || fail "git pull"
python -c "import experiments as ex; assert ex.EXP_TAU == 4.0 and ex.EXP_BUDGET_SHARE == 0.05 and 'N1' in ex.VARIANTS" \
    || fail "settings"
pip freeze > report/vm_logs/pip_freeze_nulls.txt; lscpu | grep "Model name" >> report/vm_logs/pip_freeze_nulls.txt
python - <<'PY' || fail "N1 decision runs"
import time, pandas as pd, netgen as ng, experiments as ex
from multiprocessing import Pool
slots, links = ng.load_data()
S = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv")
jobs = [dict(slots=slots, links=links, k=int(r.k), j=int(r.j), P_star=int(r.P_star), samples=S, variant="N1")
        for r in S.itertuples() if r.j in ex.VAR_DRAWS]
jobs.sort(key=lambda d: -d["k"])                 # the largest samples first: the pool finishes evenly
t0 = time.time()
with Pool(ex.n_jobs()) as pool:
    for name, sid, sec in pool.imap_unordered(ex.variant_sample, jobs):
        print(f"{name} {sid} {sec / 60:.1f} min  ({(time.time() - t0) / 60:.0f} min so far)", flush=True)
PY
step "notebook 10"
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 10_null_models.ipynb \
    || fail "notebook 10"
push "Run notebook 10 on the VM: decisions of the null generator N1 on 80 samples"
upload || fail "upload of the N1 runs"
step "all done; the VM switches off"
git add -A && git commit -q -m "VM run: log (nulls)"; git pull -q --no-rebase --no-edit -X ours origin $BR; git push -q origin $BR
sudo shutdown -h now
