#!/bin/bash
# Second network (Electronic Cats), stage A on the VM: LCSC lookup, notebook 1 (cells 4-6) and notebook 2 with
# DATA = second_network/data_ec. Needs the Mouser key in .env (MOUSER_API_KEY_HWR), as for the Antmicro network.
# Start: tmux new -d -s eca "bash second_network/ec_vm_a.sh"      Log: second_network/ec_vm_a.log
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
LOG=second_network/ec_vm_a.log
exec > >(tee -a "$LOG") 2>&1
BR=claude/bold-faraday-lklwyq
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') $1"; }
push() { git add -A second_network && git commit -q -m "$1"
         for i in 1 2 3; do git pull -q --no-rebase --no-edit -X ours origin $BR && git push -q origin $BR && return 0; sleep 30; done; }
fail() { step "FAILED: $1"; push "Second network, stage A: failed at $1"; exit 1; }

step "set-up"
git fetch -q origin $BR && git checkout -q $BR && git pull -q --no-rebase --no-edit -X ours origin $BR || fail "git pull"
grep -q "MOUSER_API_KEY" .env 2>/dev/null || fail "no Mouser key in .env"
step "LCSC lookup and notebook 1 (cells 4-6)"
PYTHONPATH=. python second_network/ec_build_data.py || fail "ec_build_data.py"
step "notebook 2 with DATA = second_network/data_ec"
python - <<'PY' || fail "copy of notebook 2"
import json
nb = json.load(open("2_mapping_others.ipynb"))
n = 0
for c in nb["cells"]:
    s = "".join(c["source"])
    if 'DATA, CACHE = "data", "cache"' in s:
        c["source"] = s.replace('DATA, CACHE = "data", "cache"', 'DATA, CACHE = "second_network/data_ec", "cache"'); n += 1
    c.pop("outputs", None) if c["cell_type"] == "code" else None
    if c["cell_type"] == "code": c["outputs"], c["execution_count"] = [], None
assert n == 1
json.dump(nb, open("second_network/2_mapping_ec.ipynb", "w"), indent=1)
PY
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 second_network/2_mapping_ec.ipynb || fail "notebook 2"
python - <<'PY'
import pandas as pd
d = "second_network/data_ec"
s = pd.read_csv(f"{d}/slots.csv"); q = pd.read_csv(f"{d}/qualified.csv")
a = q[q.role == "active"]
print(f"products {s['product'].nunique()}, materials {s.material.nunique()}, slots {len(s)}, suppliers {s.supplier.nunique()}")
print(f"active parts with a Mouser lead time: {(a.lead_time_source == 'mouser').mean():.1%}; found on Mouser: {(a.mouser_status == 'found').mean():.1%}")
PY
push "Second network, stage A: Electronic Cats network built on the VM (LCSC, notebooks 1 and 2)"
step "stage A done"
