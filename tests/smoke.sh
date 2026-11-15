#!/bin/bash
# Smoke test of every notebook (configs/smoke.yaml: the Antmicro network with tiny sizes): runs notebooks FROM..TO in
# order, headless, and stops at the first error or failed check. Executed copies: runs/smoke/notebooks/.
#   bash tests/smoke.sh 04 17                  (the paper's Antmicro network)
#   bash tests/smoke.sh 04 17 electroniccats   (rehearsal of a VM job: that network, configs/smoke_<network>.yaml)
FROM=${1:-04}; TO=${2:-17}; NET=${3:-}
CFG=${NET:+smoke_$NET}; CFG=${CFG:-smoke}
mkdir -p runs/$CFG/notebooks
for nb in $(ls notebooks/*.ipynb | sort); do
  id=$(basename $nb | cut -c1-2)
  [[ "$id" < "$FROM" || "$id" > "$TO" ]] && continue
  extra=""
  # notebook 04 decides itself (generates for a new network)
  echo "=== $(date -u '+%H:%M:%S') notebook $id"
  python tests/run_notebook.py $nb --set NETWORK="\"$CFG\"" $extra --out runs/$CFG/notebooks/$(basename $nb) 2>&1 \
    | grep -v -E "MissingIDField|_validate|IPKernelApp|Kernel is running" | sed "s/\x1b\[[0-9;]*m//g" | tail -25
  [ ${PIPESTATUS[0]} -ne 0 ] && { echo "=== FAILED at notebook $id"; exit 1; }
done
echo "=== smoke test passed ($CFG): notebooks $FROM-$TO"
