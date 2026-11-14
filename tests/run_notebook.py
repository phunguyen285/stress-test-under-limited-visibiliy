"""Run a notebook headless, as the VM does, with optional settings changed for this run only (the file on disk keeps
its settings unless --inplace):

    python tests/run_notebook.py notebooks/04_network_generation.ipynb --set RUN_GENERATION=False --set NETWORK='"antmicro"'
"""
import argparse, re, sys, time

import nbformat
from nbclient import NotebookClient


def run(path, settings=(), inplace=False, timeout=None, out=None):
    nb = nbformat.read(path, as_version=4)
    for s in settings:
        name, value = s.split("=", 1)
        pat = re.compile(rf"^{re.escape(name)}\s*=.*$", re.M)
        cell = next((c for c in nb.cells if c.cell_type == "code" and pat.search(c.source)), None)
        if cell is None:
            raise SystemExit(f"{name} is not set in any cell of {path}")
        cell.source = pat.sub(f"{name} = {value}", cell.source, count=1)
    t0 = time.time()
    try:
        NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": "notebooks"}}).execute()
    finally:                                     # the executed copy is written also when a cell fails (shows the error)
        if out:
            nbformat.write(nb, out)
        if inplace:
            nbformat.write(nb, path)
    print(f"{path}: ran in {(time.time() - t0) / 60:.1f} min")
    return nb


def failed_checks(nb):
    """Every printed check line that failed ('FAIL  <check>') in the executed notebook."""
    out = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            text = o.get("text", "") if o.get("output_type") == "stream" else ""
            out += [l for l in text.splitlines() if l.startswith("FAIL")]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--inplace", action="store_true")
    ap.add_argument("--out", default=None, help="write the executed notebook here")
    a = ap.parse_args()
    nb = run(a.notebook, a.set, a.inplace, out=a.out)
    bad = failed_checks(nb)
    print(f"checks: {sum(l.startswith('PASS') for c in nb.cells for o in c.get('outputs', []) if o.get('output_type') == 'stream' for l in o.get('text', '').splitlines())} passed, {len(bad)} failed")
    for l in bad:
        print("  " + l)
    sys.exit(2 if bad else 0)
