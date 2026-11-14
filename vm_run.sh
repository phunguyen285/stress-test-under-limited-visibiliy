#!/bin/bash
# Run notebooks FROM..TO (notebooks/NN_*.ipynb) for one network, headless and in order, on the VM.
#
#   bash vm_run.sh antmicro 03 16          # reuse: every run already in the bucket is read, not simulated again
#   bash vm_run.sh electroniccats 01 16    # the second network from scratch
#   start detached:  tmux new -d -s run "bash vm_run.sh antmicro 03 16"      log: results/<network>/logs/vm_run.log
#
# Before: pulls the network's runs (and the Mouser/LCSC caches) from the bucket. After each notebook: saves the executed
# copy (with its outputs and checks) to results/<network>/notebooks/, pushes results to git and the new runs to the
# bucket. A failed notebook (an error or a failed check) stops the run, its executed copy and the log are pushed.
# The VM switches off at the end unless NO_SHUTDOWN=1.
NET=${1:?network}; FROM=${2:-01}; TO=${3:-17}
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
BR=claude/bold-faraday-lklwyq
RES=results/$NET; RUNS=runs/$NET
BUCKET=$(python -c "from stresstest.config import setup; print(setup('$NET', chdir=False).bucket)")
mkdir -p $RES/logs $RES/notebooks $RUNS
exec > >(tee -a "$RES/logs/vm_run.log") 2>&1
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') $1"; }
gitpush() { git add -A $RES && git commit -q -m "$1" || true
            for i in 1 2 3; do git pull -q --no-rebase --no-edit -X ours origin $BR && git push -q origin $BR && return 0; sleep 30; done; }
runs_up() { gcloud storage rsync --recursive $RUNS $BUCKET --exclude="supplier_first/.*|walkthrough/.*" >/dev/null; }
finish() { [ -z "$NO_SHUTDOWN" ] && sudo shutdown -h now; exit $1; }

step "set-up: $NET, notebooks $FROM to $TO, bucket $BUCKET"
git fetch -q origin $BR && git checkout -q $BR && git pull -q --no-rebase --no-edit -X ours origin $BR || { step "FAILED: git pull"; finish 1; }
# only what the reorganisation added; installed packages are never upgraded (the procedure's replay must use the same
# library versions as the stored runs)
pip install -q "pyyaml>=6.0" "pytest>=8.0" "nbclient>=0.10" "nbformat>=5.10" ipykernel
pip freeze > $RES/logs/pip_freeze.txt
# at the start only the tests of the code; the comparison of the results with the reference runs at the end, after the
# notebooks have written their results (before, the files are those of the previous run)
python -m pytest -q tests/test_fast.py -k "not reference" || { step "FAILED: fast tests"; gitpush "VM ($NET): fast tests failed"; finish 1; }
if [ "$NET" = antmicro ] && [ -d data/generated/experiment ] && [ ! -d $RUNS/experiment ]; then
  step "runs of the former layout on disk (data/generated) moved to $RUNS"; rmdir $RUNS; mv data/generated $RUNS
fi
step "runs from the bucket (only files not on disk)"
gcloud storage rsync --recursive $BUCKET $RUNS --exclude="supplier_first/.*|walkthrough/.*" >/dev/null 2>&1 || echo "no runs in the bucket yet"
for c in mouser mouser_tolerant mouser_keyword; do
  gcloud storage rsync --recursive gs://stress-test-phu-data/cache/$c cache/$c >/dev/null 2>&1 || true
done

for nb in $(ls notebooks/*.ipynb | sort); do
  id=$(basename $nb | cut -c1-2)
  [[ "$id" < "$FROM" || "$id" > "$TO" ]] && continue
  step "notebook $id: $nb"
  python tests/run_notebook.py $nb --set NETWORK="\"$NET\"" --out $RES/notebooks/$(basename $nb)
  ok=$?
  runs_up
  if [ $ok -ne 0 ]; then
    step "FAILED: notebook $id (executed copy with the error: $RES/notebooks/$(basename $nb))"
    gitpush "VM ($NET): notebook $id failed"; finish 1
  fi
  gitpush "VM ($NET): notebook $id"
done
python -m pytest -q tests/test_fast.py && step "fast tests pass after the run (results = reference)" || step "results differ from the reference: see the test output above"
step "all done"
gitpush "VM ($NET): notebooks $FROM-$TO done"
finish 0
