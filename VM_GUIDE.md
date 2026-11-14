# Running the notebooks on the Google Cloud VM

The complete instructions (one run, several runs overnight, reading the results, validation and verification) are in
`README.md`, sections "Running on the VM" and "Validation and verification". This file keeps the step-specific notes.

One script runs any range of notebooks for one network: `vm_run.sh`. It pulls the network's runs from the bucket
(only files not on disk), runs the notebooks in order, writes each executed notebook to
`results/<network>/notebooks/`, pushes the results to git and the new runs to the bucket after every notebook, stops
at the first failed notebook or check, and switches the VM off at the end.

## Start the VM and update the code

Compute Engine → VM instances → `stress-test` → Start → SSH. Then:

```bash
cd ~/stress-test-under-limited-visibiliy && source .venv/bin/activate
```

```bash
git fetch origin claude/bold-faraday-lklwyq && git checkout claude/bold-faraday-lklwyq && git pull
```

## Antmicro: check that the reorganised notebooks reproduce every result (reuse, no new simulation)

```bash
tmux new -d -s run "bash vm_run.sh antmicro 03 16"
```

The runs of the bucket (`gs://stress-test-phu-data/data/generated`) are read, so nothing is simulated again; the
notebooks recompute every summary and table from them, replay the surrogate procedure of every sample (its trace is
saved next to its runs) and check each against the stored results. Then `python -m pytest -q tests/test_fast.py`
compares every result file with the reference.

Notebooks 01–02 rebuild the network from GitHub and Mouser. For Antmicro they reproduce the paper's network only
with the Mouser answers of the original run: upload your local `cache/` folder once with
`gcloud storage rsync --recursive cache gs://stress-test-phu-data/cache`, then `bash vm_run.sh antmicro 01 02`.

## Electronic Cats: the second network

Needs the Mouser key in `.env` on the VM (as for Antmicro):

```bash
echo 'MOUSER_API_KEY_HWR=<your key>' >> ~/stress-test-under-limited-visibiliy/.env
```

```bash
tmux new -d -s run "bash vm_run.sh electroniccats 01 03"
```

Stop after notebook 03 and review the network (suppliers, Mouser match rate) before the simulations:

```bash
tmux new -d -s run "bash vm_run.sh electroniccats 04 16"
```

## Watching and finishing

- Progress: `tail -f results/<network>/logs/vm_run.log`; `tmux attach -t run` (Ctrl+B then D to leave it running).
- Keep the VM on after the run: `NO_SHUTDOWN=1 bash vm_run.sh …`.
- A failed notebook: its executed copy with the error is in `results/<network>/notebooks/` (pushed).
- When finished: delete or stop the VM (Compute Engine → VM instances); the bucket keeps every run.

## One-time set-up (already done)

Budget alert, CPU quota (64 CPUs), GitHub token, the VM (`c2d-highcpu-56`, europe-west4, Ubuntu 24.04, 100 GB,
full Cloud API access), the bucket `gs://stress-test-phu-data` with versioning. On a new VM:

```bash
sudo apt update && sudo apt install -y python3-venv git tmux
```

```bash
git clone https://github.com/phunguyen285/stress-test-under-limited-visibiliy.git && cd stress-test-under-limited-visibiliy
```

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
