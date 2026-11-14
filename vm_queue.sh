#!/bin/bash
# Several runs in a row, unattended (e.g. overnight): each job is "NETWORK FROM TO" as for vm_run.sh.
#
#   tmux new -d -s run 'bash vm_queue.sh "antmicro 08 17" "electroniccats 01 03"'
#
# The jobs run one after another. A failed job does not stop the queue, but the later jobs of the same network are
# skipped (they would build on a failed step). Every job pushes after each notebook, as vm_run.sh does; at the end the
# queue writes results/queue_summary.md (one line per job: done, failed at notebook NN, or skipped), pushes it and
# switches the VM off (NO_SHUTDOWN=1 keeps it on).
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
BR=claude/bold-faraday-lklwyq
SUMMARY=results/queue_summary.md
declare -A FAILED
{ echo "# Queue of $(date -u '+%Y-%m-%d %H:%M UTC')"; echo; echo "| job | result | started | finished |"; echo "|---|---|---|---|"; } > $SUMMARY
for job in "$@"; do
  set -- $job; net=$1
  start=$(date -u '+%H:%M')
  if [ -n "${FAILED[$net]}" ]; then
    echo "| $job | skipped: an earlier job of $net failed | $start | — |" >> $SUMMARY; continue
  fi
  NO_SHUTDOWN=1 bash vm_run.sh $job
  rc=$?
  last=$(grep -E "^=== .*(notebook [0-9]+:|FAILED)" results/$net/logs/vm_run.log | tail -1 | sed 's/^=== //')
  if [ $rc -eq 0 ]; then res="done"; else res="FAILED: $last"; FAILED[$net]=1; fi
  echo "| $job | $res | $start | $(date -u '+%H:%M') |" >> $SUMMARY
done
cat $SUMMARY
git add $SUMMARY && git commit -q -m "VM queue: summary" 
for i in 1 2 3; do git pull -q --no-rebase --no-edit -X ours origin $BR && git push -q origin $BR && break; sleep 30; done
[ -z "$NO_SHUTDOWN" ] && sudo shutdown -h now
