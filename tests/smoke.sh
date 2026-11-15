#!/bin/bash
# Smoke test of every notebook (configs/smoke.yaml: the Antmicro network with tiny sizes): runs notebooks FROM..TO in
# order, headless, and stops at the first error or failed check. Executed copies: runs/smoke/notebooks/.
#   bash tests/smoke.sh 04 16
FROM=${1:-04}; TO=${2:-16}
mkdir -p runs/smoke/notebooks
for nb in $(ls notebooks/*.ipynb | sort); do
  id=$(basename $nb | cut -c1-2)
  [[ "$id" < "$FROM" || "$id" > "$TO" ]] && continue
  extra=""
  # notebook 04 decides itself (generates for a new network)
  echo "=== $(date -u '+%H:%M:%S') notebook $id"
  python tests/run_notebook.py $nb --set NETWORK='"smoke"' $extra --out runs/smoke/notebooks/$(basename $nb) 2>&1 \
    | grep -v -E "MissingIDField|_validate|IPKernelApp|Kernel is running" | sed "s/\x1b\[[0-9;]*m//g" | tail -25
  [ ${PIPESTATUS[0]} -ne 0 ] && { echo "=== FAILED at notebook $id"; exit 1; }
done
echo "=== smoke test passed: notebooks $FROM-$TO"
