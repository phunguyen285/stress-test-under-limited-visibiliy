"""Fast checks that the reorganised code reproduces the reference (tests/reference/reference.json, made from the
code before the reorganisation). Run after every change:  python -m pytest -q tests/test_fast.py
Slow and machine-dependent checks (ground truth, the procedure) run on the VM in the notebooks' check sections."""
import gzip, hashlib, json, os, sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from paths import new_path                                     # noqa: E402

REF = json.load(open(os.path.join(ROOT, "tests", "reference", "reference.json")))


@pytest.fixture(scope="module")
def cfg():
    from stresstest.config import setup
    return setup("antmicro")


@pytest.fixture(scope="module")
def data(cfg):
    from stresstest import netgen as ng
    return ng.load_data(cfg.data)


def _text(path):
    raw = open(path, "rb").read()
    return gzip.decompress(raw) if path.endswith(".gz") else raw


NB = {"1": "01", "2": "02", "3.0": "03", "3.1": "04", "4": "05", "5": "06", "5.1": "07", "6.0": "08", "6": "09",
      "6.1": "10", "6.2": "11", "7": "13", "8": "16", "9": "15"}


def _normal(text):
    """Text of a result file without what the reorganisation changes on purpose: paths, notebook numbers, the input
    digest line of a manifest, and the manifest's list of files."""
    import re
    from paths import RENAMES
    t = text.decode("utf-8", "replace")
    for a, b in RENAMES:
        t = t.replace(a, b)
    t = re.sub(r"\b([Nn]otebooks?) (\d(?:\.\d)?)(?![\d.]*\d)", lambda m: f"{m.group(1)} {NB.get(m.group(2), m.group(2))}", t)
    t = "\n".join(l for l in t.splitlines() if not l.startswith("% Inputs:"))
    return t


def _same_values(a, b, name, rtol=1e-9):
    """Two CSV files with the same table up to floating-point noise (other machine or library build)."""
    import io
    if not name.endswith((".csv", ".csv.gz")):
        return False
    A, B = (pd.read_csv(io.BytesIO(x), dtype=str, keep_default_na=False) for x in (a, b))
    if A.shape != B.shape or list(A.columns) != list(B.columns):
        return False
    for c in A.columns:
        if (A[c] == B[c]).all():
            continue
        x, y = pd.to_numeric(A[c], errors="coerce"), pd.to_numeric(B[c], errors="coerce")
        if x.isna().ne(y.isna()).any() or (A[c][x.isna()] != B[c][y.isna()]).any():
            return False
        if not np.allclose(x.dropna(), y.dropna(), rtol=rtol, atol=1e-12):
            return False
    return True


def test_every_reference_file_unchanged(cfg):
    """Every result file of the reference is at its new place with identical content (or was dropped on purpose)."""
    bad = []
    for old, ref in REF["files"].items():
        new = new_path(old)
        if new is None:
            continue
        p = os.path.join(ROOT, new)
        if not os.path.exists(p):
            bad.append(f"missing {new} (was {old})")
        elif hashlib.sha256(_text(p)).hexdigest() != ref["sha256"]:
            if new.endswith("manifest.csv") or os.path.basename(new).startswith(("checks", "run_checks", "check_run")):
                continue                                   # manifests and check records are rewritten by every run
            import subprocess
            rb = REF.get("rebaselined", {}).get(old)          # re-baselined on purpose (reason in reference.json)
            src = f"{rb['commit']}:{rb['path']}" if rb else f"{REF['commit']}:{old}"
            old_text = subprocess.run(["git", "show", src], cwd=ROOT, capture_output=True).stdout
            if old.endswith(".gz"):
                old_text = gzip.decompress(old_text)
            if _normal(_text(p)) != _normal(old_text) and not _same_values(_normal(_text(p)).encode(), _normal(old_text).encode(), new):
                bad.append(f"changed {new} (was {old})")
    assert not bad, "\n".join(bad[:30])


def test_network_loads(cfg, data):
    slots, links = data
    assert slots["product"].nunique() == 86 and slots.supplier.replace("", np.nan).nunique() >= 139


def test_stage1_parameters_reproduced(cfg, data):
    """The generator fitted on sample k05_s00 gives the stored parameters exactly."""
    from stresstest import experiments as ex, netgen as ng
    slots, links = data
    _, _, prm = ex.fit_sample(slots, links, 5, 0)
    mine = ng.param_table(prm).reset_index()
    P = pd.read_csv(f"{ex.STAGE1_OUT}/params.csv", dtype={"category": str}, keep_default_na=False, na_values=[""])
    P = P[P.sample_id == "k05_s00"].reset_index(drop=True)
    mine["category"] = mine["category"].astype(str)
    num = [c for c in mine.columns if c in P.columns and c != "category" and pd.api.types.is_numeric_dtype(P[c])]
    assert list(mine.category) == list(P.category.astype(str))
    np.testing.assert_allclose(mine[num].to_numpy(float), P[num].to_numpy(float), rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("n", [4])
def test_stored_runs_reproduced(cfg, data, n):
    """Benchmark runs of the stored random sample of runs, simulated again from their ids alone, are identical."""
    from stresstest import experiments as ex
    slots, links = data
    RS = pd.read_csv(f"{ex.EXP_OUT}/runs_sample.csv")
    RS = RS[RS.network_id.str.endswith("_obs")]
    S = pd.read_csv(f"{ex.STAGE1_OUT}/samples.csv")
    for _, row in RS.iloc[np.random.default_rng(1).permutation(len(RS))[:n]].iterrows():
        assert ex.rerun_experiment(slots, links, S, row) == row.y, (row.network_id, row.supplier, row.q)


def test_ids_and_seeds_unchanged(cfg):
    from stresstest import experiments as ex
    RS = pd.read_csv(f"{ex.EXP_OUT}/runs_sample.csv").head(200)
    assert all(ex.run_seed(r.network_id, int(r.q)) == r.seed for r in RS.itertuples())
    assert all(ex.scenario_of(r.network_id, int(r.q)) == r.scenario_l1 for r in RS.itertuples())


def test_every_notebook_compiles():
    """Every code cell of every notebook compiles (catches syntax and scope errors before a VM run)."""
    import glob, json, re
    bad = []
    for p in sorted(glob.glob(os.path.join(ROOT, "notebooks", "*.ipynb"))):
        for i, c in enumerate(json.load(open(p))["cells"]):
            if c["cell_type"] != "code":
                continue
            src = "".join(c["source"])
            src = "\n".join("pass  # " + l if re.match(r"\s*[%!]", l) else l for l in src.splitlines())
            try:
                compile(src, f"{os.path.basename(p)} cell {i}", "exec")
            except SyntaxError as e:
                bad.append(f"{os.path.basename(p)} cell {i}: {e}")
    assert not bad, "\n".join(bad)
