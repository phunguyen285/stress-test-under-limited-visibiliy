"""One network's settings, from configs/<network>.yaml, applied to the package. Every notebook starts with

    from stresstest.config import setup
    cfg = setup("antmicro")          # or "electroniccats"

setup() moves to the repository root (notebooks live in notebooks/), points every path of the package to the
network's folders, and returns the config. Results (small, in git) go to cfg.results/<step>; single runs (large, not in
git) to cfg.runs/<step>, mirrored in the bucket (stresstest.store)."""
import os
from dataclasses import dataclass, field

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    network: str
    org: str
    results: str
    runs: str
    bucket: str
    licence_rule: str = "repository"
    lcsc: bool = False
    merge_products: dict = field(default_factory=dict)
    k: list = field(default_factory=lambda: [5, 10, 15, 20, 25, 30, 35, 40])
    samples_per_k: int = 50
    trace: list = field(default_factory=list)
    inspect: dict = field(default_factory=dict)        # notebook 16: the sample and the run it opens by default

    # folders of results (git) and runs (bucket), one per step
    def out(self, step):
        return f"{self.results}/{step}"

    def run_dir(self, step):
        return f"{self.runs}/{step}"

    @property
    def data(self):
        """The network itself (notebooks 01-02): slots, qualified, products, ..."""
        return self.out("network")


def setup(network, chdir=True):
    """Load configs/<network>.yaml, move to the repository root and apply the paths to the package."""
    from stresstest import experiments as ex
    if chdir:
        os.chdir(ROOT)
    with open(os.path.join(ROOT, "configs", f"{network}.yaml")) as f:
        cfg = Config(**yaml.safe_load(f))
    ex.DATA_DIR = cfg.data
    ex.STAGE1_DIR = cfg.run_dir("stage1")               # per-sample networks (runs)
    ex.STAGE1_OUT = cfg.out("stage1")                   # samples.csv, networks.csv, params.csv, samples_dev.csv
    ex.DEV_SAMPLES = f"{ex.STAGE1_OUT}/samples_dev.csv"
    ex.GT_DIR = cfg.run_dir("ground_truth")
    ex.GT_TRACE_DIR = f"{ex.GT_DIR}/traces"
    ex.GT_OUT = cfg.out("ground_truth")
    ex.EXP_DIR = cfg.run_dir("experiment")
    ex.DEV_DIR = cfg.run_dir("experiment_dev")
    ex.EXP_OUT = cfg.out("experiment")
    ex.REP_DIR = cfg.run_dir("repredict")
    ex.REP_OUT = cfg.out("update")
    ex.VAR_DIR = cfg.run_dir("variants")
    ex.VAR_OUT = cfg.out("robustness")
    ex.DEM_DIR = cfg.run_dir("demand")
    ex.DEM_OUT = cfg.out("demand")
    ex.STOP_K = tuple(cfg.k)
    ex.STOP_SAMPLES = cfg.samples_per_k
    ex.GT_TRACE = tuple(tuple(t) for t in cfg.trace)
    for d in (cfg.results, cfg.runs, ex.STAGE1_OUT, ex.GT_OUT, ex.EXP_OUT, ex.REP_OUT, ex.VAR_OUT, ex.DEM_OUT):
        os.makedirs(d, exist_ok=True)
    return cfg
