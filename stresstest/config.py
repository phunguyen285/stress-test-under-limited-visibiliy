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
    same_product_boards: dict = field(default_factory=dict)   # product -> boards that are versions of it with
                                                       # identical parts: one board is kept (notebook 01)
    k: list = field(default_factory=lambda: [5, 10, 15, 20, 25, 30, 35, 40])
    samples_per_k: int = 50
    trace: object = field(default_factory=list)       # [[supplier, scenario], ...] or "auto"
    inspect: dict = field(default_factory=dict)        # notebook 16: the sample and the run it opens by default
    network_dir: str = ""                              # read the network from here instead of results/<network>/network
    gt_reps: int = None                                # ground-truth replications per level-2 scenario (None: the
                                                       # default, 100); raised where 100 miss the precision target
    overrides: dict = field(default_factory=dict)      # settings of stresstest.experiments changed for this config only
                                                       # (the smoke test: tiny sizes); empty for the real networks

    # folders of results (git) and runs (bucket), one per step
    def out(self, step):
        return f"{self.results}/{step}"

    def run_dir(self, step):
        return f"{self.runs}/{step}"

    @property
    def data(self):
        """The network itself (notebooks 01-02): slots, qualified, products, ..."""
        return self.network_dir or self.out("network")


def _auto_trace(cfg, n=3, scenario="T53_D08"):
    """The disruptions traced week by week (notebooks 06-07) when the config says "auto": the n suppliers that serve
    the most products (ties by name), at the 8-week outage from week 53. Empty before the network exists."""
    import pandas as pd
    path = os.path.join(ROOT, cfg.data, "slots.csv")
    if not os.path.exists(path):
        return ()
    s = pd.read_csv(path, keep_default_na=False)
    s = s[s.supplier != ""]
    breadth = s.groupby("supplier")["product"].nunique().reset_index().sort_values(["product", "supplier"],
                                                                                   ascending=[False, True])
    return tuple((sup, scenario) for sup in breadth.supplier.head(n))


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
    if cfg.gt_reps is not None:
        ex.GT_REPS = int(cfg.gt_reps)
    ex.GT_TRACE = tuple(tuple(t) for t in cfg.trace) if cfg.trace != "auto" else _auto_trace(cfg)
    for name, value in cfg.overrides.items():          # smoke test only
        if not hasattr(ex, name):
            raise KeyError(f"configs/{network}.yaml overrides unknown setting {name}")
        setattr(ex, name, tuple(value) if isinstance(value, list) else value)
    if cfg.overrides:
        import pandas as pd
        ex.SCENARIOS_L1 = pd.DataFrame([dict(scenario_l1=ex.scenario_l1(t0, td), t0=t0, duration=td)
                                        for t0 in ex.GT_STARTS for td in ex.GT_DURATIONS])
        ex.EXP_SCENARIOS = tuple(ex.scenario_l1(53, td) for td in ex.GT_DURATIONS)
    for d in (cfg.results, cfg.runs, ex.STAGE1_OUT, ex.GT_OUT, ex.EXP_OUT, ex.REP_OUT, ex.VAR_OUT, ex.DEM_OUT):
        os.makedirs(d, exist_ok=True)
    return cfg
