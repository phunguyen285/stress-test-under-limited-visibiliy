"""Replay of the proposed approach for one sample from its stored runs, without simulation (phase 2 of REORG_PLAN.md).

The procedure is deterministic given its seed and the impacts of the blocks it asks for. replay_sample() rebuilds the
sample's networks, answers every block from the sample's runs file (experiments.run_cache) and runs the procedure
again. It returns the full trace (training rounds, acceptance of every item, calibration, audit, scores, the frozen
surrogate) and checks that the replay equals the stored items and scores. The procedure's floating-point path depends
on the machine and library versions, so equality is expected on the machine type that produced the runs (the VM).
"""
import math
import os

import numpy as np
import pandas as pd

from stresstest import experiments as ex
from stresstest import surrogate as sg

TRACE = ("rounds", "calibration", "audit", "replay_checks")


def trace_paths(sid):
    return {k: f"{ex.EXP_DIR}/{sid}.{k}.csv.gz" for k in TRACE}


def replay_sample(sid, slots, links, samples, save=False, allow_simulation=False):
    """Replay the procedure of sample sid. Returns dict(res, items, X, mnets, gen_ng, obs_ng, observed, cfg, oracle,
    checks). save=True writes the trace (rounds, calibration, audit) next to the sample's runs file."""
    row = samples.set_index("sample_id").loc[sid]
    k, j, P_star = int(row.k), int(row.j), int(row.P_star)
    obs_ng, gen_ng = ex.experiment_networks(slots, links, k, j, P_star)
    observed = sorted(obs_ng.active_all)
    mnets, items, X = ex.procedure_items(gen_ng, observed)
    B = ex.procedure_budget(len(items))
    src = ex.exp_paths(sid)["runs"]
    if not os.path.exists(src) and not allow_simulation:
        raise FileNotFoundError(f"{src}: download the sample's runs first (stresstest.store.fetch)")
    cache = ex.run_cache(src, list(gen_ng)) if os.path.exists(src) else {}
    oracle = ex.ExpOracle(sid, list(gen_ng), mnets, ex.EXP_SCENARIOS, cache=cache)
    cfg = sg.ProcSettings(M=int(math.ceil(ex.EXP_TOP_SHARE * len(observed))), tau=float(ex.EXP_TAU))
    res = sg.run_procedure(oracle, items, X, B, cfg, seed=ex._seed(6, k, j))
    tab = res["items"].copy()
    tab.insert(0, "sample_id", sid)
    checks = []
    stored_items = ex.exp_paths(sid)["items"]
    if os.path.exists(stored_items):
        st = pd.read_csv(stored_items)
        mine = tab.drop(columns=["g", "s"])
        same_status = len(st) == len(mine) and (st["status"].to_numpy() == mine["status"].to_numpy()).all()
        checks.append(("acceptance of every item equals the stored items", bool(same_status), f"{len(mine)} items"))
        num = [c for c in ("mu", "lo_raw", "hi_raw", "width", "novelty", "n_rep") if c in st and c in mine]
        d = max((np.nanmax(np.abs(st[c].to_numpy(float) - mine[c].to_numpy(float))) for c in num), default=0.0)
        checks.append(("predictions and intervals equal the stored items", bool(d <= 1e-9), f"largest difference {d:.2e}"))
    sc_path = ex.exp_paths(sid)["scores"]
    if os.path.exists(sc_path):
        sc = pd.read_csv(sc_path).set_index("supplier").procedure
        mine = res["scores"].reindex(sc.index)
        d = float(np.nanmax(np.abs(mine.to_numpy() - sc.to_numpy()) / np.maximum(np.abs(sc.to_numpy()), 1e-9)))
        checks.append(("procedure scores equal the stored scores", bool(d <= 1e-9), f"largest relative difference {d:.2e}"))
    simulated = len(oracle.rows) // len(ex.EXP_SCENARIOS)
    checks.append(("no block simulated in the replay", simulated == 0, f"{oracle.cached} blocks from the runs file"))
    if save:
        for key, df in (("rounds", res["rounds_log"]), ("calibration", res["calibration"]), ("audit", res["audit"])):
            ex._write_gz(pd.DataFrame(df).assign(sample_id=sid), trace_paths(sid)[key])
        ex._write_gz(pd.DataFrame(checks, columns=["check", "result", "detail"]).assign(sample_id=sid),
                     trace_paths(sid)["replay_checks"])
    return dict(res=res, items=tab, X=X, mnets=mnets, gen_ng=gen_ng, obs_ng=obs_ng, observed=observed, cfg=cfg,
                oracle=oracle, checks=pd.DataFrame(checks, columns=["check", "result", "detail"]).assign(sample_id=sid))


def replay_job(job):
    """Picklable: replay one sample and save its trace; returns its checks."""
    out = replay_sample(job["sample_id"], job["slots"], job["links"], job["samples"], save=True)
    return out["checks"]


def supplier_score_table(rep, supplier):
    """How a supplier's score is built: one row per generated network in which it is an observed item, with its
    status, number of simulated blocks, item score (simulated mean, else prediction), interval and whether it is
    trusted. The supplier's score is the mean of the trusted item scores (eq. rankscore)."""
    it = rep["items"]
    h = it[(it.name == supplier) & it.observed][["network_id", "status", "n_rep", "score", "pred", "lo", "hi",
                                                 "width", "novelty", "kappa", "trusted"]]
    return h, float(h.loc[h.trusted, "score"].mean()) if h.trusted.any() else float(h.score.mean())
