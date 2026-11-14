"""The order of the notebooks: what each one needs from the notebooks before it."""
import os

NEEDS = {   # notebook: [(file relative to cfg.results, notebook that writes it)]
    "02": [("network/bom_slots.csv", "01")],
    "03": [("network/slots.csv", "02"), ("network/qualified.csv", "02")],
    "04": [("network/slots.csv", "02"), ("network/qualified.csv", "02")],
    "06": [("network/slots.csv", "02")],
    "07": [("ground_truth/impacts.csv", "06")],
    "08": [("stage1/samples.csv", "04")],
    "09": [("stage1/samples.csv", "04"), ("ground_truth/impacts.csv", "06"), ("experiment/tau_choice.csv", "08")],
    "10": [("experiment/scores.csv.gz", "09")],
    "11": [("experiment/scores.csv.gz", "09")],
    "12": [("experiment/scores.csv.gz", "09"), ("experiment/new_suppliers.csv.gz", "09")],
    "13": [("experiment/scores.csv.gz", "09")],
    "14": [("experiment/scores.csv.gz", "09"), ("ground_truth/impacts.csv", "06")],
    "15": [("experiment/comparisons.csv.gz", "11"), ("robustness/variants_eval.csv.gz", "13")],
    "16": [("experiment/scores.csv.gz", "09")],
    "17": [("experiment/scores.csv.gz", "09"), ("ground_truth/impacts.csv", "06")],
}


def _path(cfg, f):
    return f"{cfg.data}/{f[len('network/'):]}" if f.startswith("network/") else f"{cfg.results}/{f}"


def require(cfg, notebook):
    missing = [(f, nb) for f, nb in NEEDS.get(notebook, []) if not os.path.exists(_path(cfg, f))]
    if missing:
        raise RuntimeError("run these notebooks first: " + "; ".join(f"notebook {nb} (writes {_path(cfg, f)})"
                                                                     for f, nb in missing))
    print(f"notebook {notebook} ({cfg.network}): every input present")
