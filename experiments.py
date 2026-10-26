"""Settings shared by the experiments (notebooks 5, 6 and 7), defined once.

The disruption scenario: a supplier loses all its capacity (SEVERITY) for TD weeks, starting in a week drawn at
random from WARMUP .. WARMUP + START_SPAN (one start per replication, the same for every supplier: start_of()). The
undisrupted baseline is the calibrated one of notebook 4 (service-level safety stock z = 3.5, capacity 1.25 -> 1.5).
Impacts are lost sales in units of finished product. Reference impacts are means over N_REF paired replications with
seeds REF_SEEDS, which no method ever uses.
"""
import math
from dataclasses import replace

import numpy as np
import pandas as pd

import mrp_sim as ms

SCEN = ms.Settings(ss_rule="service", z=3.5, cap_factor=1.5)   # notebook 4 §13
WARMUP = 52              # weeks; notebook 5 §2 detects 0-10 from the fill rate
START_SPAN = 10          # start weeks t0 = WARMUP .. WARMUP + START_SPAN
TD = 10                  # disruption duration T_d (weeks)
SEVERITY = 1.0           # psi
AFTER = 104              # horizon: weeks after the latest disruption end + the longest lead time
TOP_SHARES = (0.1, 0.2, 0.3)  # Experiment 1: top set = this share of the suppliers ranked, rounded up (§4.2)
M_TOP = 10               # Experiment 2 (in progress): top-set size used by the adaptive procedure
M_ALSO = (5, 20)
R_NET = 100              # generated networks per mask (notebook 6)
DRIFT_EPS = 0.01         # drift diagnostic (§3.3.3): tolerance on the mean largest percentile change of an observed
                         # supplier over B products; networks are grown to the known portfolio size, the drift is
                         # reported there (it does not settle within the collected portfolio, notebook 3.1 Q3)
DRIFT_B = 5              # window B (products) of the drift
STOP_LAMBDA = 2.0        # stopping rule (§3.3.3, netgen.stop_rule): growth factor lambda of the shift Delta(P)
STOP_P_MAX = 400         # largest size the stopping rule may grow to (computing budget; not the portfolio size)
REUSE_FIT = "marginal"   # reuse and new-supplier probabilities fitted on the observed products' marginal rates
REUSE_DECLINE = True     # (REUSE_FIT = "smm" only) reuse rises with the number of materials in the network
N_REF = 100              # replications of the reference impacts
REF_SEEDS = list(range(100_001, 100_001 + N_REF))
STARTS = list(range(WARMUP, WARMUP + START_SPAN + 1))
REFERENCE_FILE = "report/reference_impacts.csv"


def settings_for(net, td=TD):
    """The scenario's settings for a network: the horizon covers the latest start, the disruption, the network's
    longest lead time (active or backup) and AFTER more weeks."""
    L = net.link_L[net.active_link].max()
    fb = net.fast_backup[net.fast_backup >= 0]
    if len(fb):
        L = max(L, net.link_L[fb].max())
    return replace(SCEN, warmup=WARMUP, T=int(WARMUP + START_SPAN + td + L + AFTER))


def active_suppliers(net):
    """Suppliers that are the active supplier of at least one material (only these can cause a loss)."""
    return np.flatnonzero(np.bincount(net.link_s[net.active_link], minlength=net.shape[2]) > 0)


def precision_regret(selected, mu_ref, M):
    """Precision@M and screening regret R_M (eq. metrics) of a selected set against reference impacts mu_ref
    (a Series indexed by supplier name, over the suppliers being ranked)."""
    selected = list(selected)[:M]
    ref_top = mu_ref.sort_values(ascending=False).index[:M]
    prec = len(set(selected) & set(ref_top)) / M
    regret = float(mu_ref.loc[ref_top].sum() - mu_ref.reindex(selected).fillna(0).sum())
    return prec, regret


def load_reference():
    """Reference impacts written by notebook 5 §9: one row per supplier (supplier, mu_ref, sd, n)."""
    return pd.read_csv(REFERENCE_FILE).set_index("supplier")


# ----------------------------------------------------------------------------------------------------------------
# reference impacts (notebook 5 §9)
# ----------------------------------------------------------------------------------------------------------------
def reference_impacts(net, demand, n_jobs=1):
    """Reference impact of every active supplier: mean over N_REF paired replications (seeds REF_SEEDS, one random
    start week per replication), T_d = TD, psi = SEVERITY. Returns (summary DataFrame, all runs)."""
    st = settings_for(net)
    runs = ms.impacts(net, demand, st, active_suppliers(net), REF_SEEDS, durations=[TD], starts=STARTS,
                      start_mode="random", severity=SEVERITY, n_jobs=n_jobs)
    ref = (runs.groupby("supplier").y.agg(mu_ref="mean", sd="std", n="size")
           .sort_values("mu_ref", ascending=False).reset_index())
    return ref, runs


# ----------------------------------------------------------------------------------------------------------------
# Experiment 1: rank the observed suppliers of a mask with and without generated context (notebook 6)
# ----------------------------------------------------------------------------------------------------------------
EXP1_SEEDS = list(range(200_001, 200_006))   # paired replications per supplier and network (never REF_SEEDS)


def sim_scores(mnet, names, seeds):
    """Mean impact (lost sales, eq. sim-impact) of disrupting each named supplier of an mrp_sim.Network, over paired
    replications with the given seeds, under the scenario of this module. Suppliers not in the network are skipped."""
    st = settings_for(mnet)
    demand = ms.Demand.equal(len(mnet.products))
    idx = {s: i for i, s in enumerate(mnet.suppliers)}
    sup = [idx[s] for s in names if s in idx]
    runs = ms.impacts(mnet, demand, st, sup, seeds, durations=[TD], starts=STARTS, start_mode="random",
                      severity=SEVERITY)
    return runs.groupby("supplier").y.mean()


def exp1_mask(job):
    """One mask of Experiment 1 (picklable for multiprocessing). job: dict(slots, links, prods, P_full, R, seed,
    n_rep_est, seeds). Returns the scores of the mask's observed active suppliers under three rankings:
    load (w_s in the observed subnetwork), obs_only (simulation of the observed subnetwork alone) and context (mean
    simulated impact over R networks generated from the mask and grown to P_full products), plus timings."""
    import time
    import netgen as ng
    t0 = time.time()
    net, lk = ng.build_network(job["slots"], job["links"], job["prods"])
    obs = sorted(net.active_all)
    out = dict(observed=obs, load=pd.Series({s: net.w[s] for s in obs}))
    mo, _ = ng.to_mrp(net)
    out["obs_only"] = sim_scores(mo, obs, job["seeds"]).reindex(obs).fillna(0.0)
    t1 = time.time()
    prm, _ = ng.estimate(net, lk, n_rep=job["n_rep_est"], seed=job["seed"], reuse=REUSE_FIT,
                         reuse_decline=REUSE_DECLINE)
    grown = ng.grow_ensemble(net, prm, job["R"], seed=job["seed"], P_known=job["P_full"], coverage=False)
    per_net = []
    for g in grown["at_known"]:
        mg, _ = ng.to_mrp(g)
        per_net.append(sim_scores(mg, obs, job["seeds"]).reindex(obs).fillna(0.0))
    P = pd.concat(per_net, axis=1)
    out["context"] = P.mean(axis=1)
    out["context_per_net"] = P
    out.update(seconds_obs=t1 - t0, seconds_context=time.time() - t1)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Experiment 2: one repetition, every method and budget on common random numbers (notebook 7)
# ----------------------------------------------------------------------------------------------------------------
EXP2_BUDGETS = (0.25, 0.5, 1, 2, 5, 10)      # replications per supplier: B = round(b x N)
EXP2_SEED_BASE = 1_000_000                   # repetition r uses seeds EXP2_SEED_BASE + 10_000 r + j
EXP2_DEV_SEED_BASE = 2_000_000               # development repetitions (tau)
N_KEEP = None                                # length of the stored ranking (None: all suppliers, for the top shares)


def exp2_repetition(rep, net, demand, budgets=EXP2_BUDGETS, taus=None, methods=("load", "uniform", "adaptive", "full"),
                    seed_base=EXP2_SEED_BASE, M=None, proc=None):
    """All methods and budgets of Experiment 2 in repetition `rep`, sharing one oracle (common random numbers).
    taus: acceptance thresholds for the full procedure (one run each). M: top-set size that adaptive allocation and
    the procedure aim at (default: the first of TOP_SHARES of the suppliers, rounded up). Returns a list of rows: method, budget per
    supplier, B, tau, used replications by phase, executed simulations, and the top N_KEEP suppliers by name."""
    import surrogate as sg
    st = settings_for(net)
    sup = active_suppliers(net)
    names = np.array(net.suppliers)
    F = sg.supplier_features(net, demand, st, sup)
    X = sg.percentiles(F)
    priority = sup[np.argsort(-F.w_rel.to_numpy(), kind="stable")]
    oracle = sg.SimOracle([net], [demand], [st], base=seed_base + 10_000 * rep, starts=STARTS, duration=TD,
                          severity=SEVERITY)
    items = pd.DataFrame(dict(g=0, s=sup, name=names[sup], observed=True))
    proc = proc or sg.ProcSettings(M=M)
    taus = [proc.tau] if taus is None else list(taus)
    N = len(sup)
    M = M or int(math.ceil(TOP_SHARES[0] * N))
    proc = replace(proc, M=M)
    rows = []
    if "load" in methods:
        rows.append(dict(rep=rep, method="load", b=0.0, B=0, tau=np.nan, used=0, phases={},
                         top=list(names[priority][:N_KEEP])))
    for b in budgets:
        B = int(round(b * N))
        if "uniform" in methods:
            sc, bud = sg.rank_uniform(oracle, sup, B, priority, seed=rep)
            rows.append(dict(rep=rep, method="uniform", b=b, B=B, tau=np.nan, used=bud.used, phases=bud.by_phase,
                             top=list(names[sg.ranking(sc, priority)][:N_KEEP])))
        if "adaptive" in methods:
            sc, bud = sg.rank_adaptive(oracle, sup, B, M, priority, seed=rep)
            rows.append(dict(rep=rep, method="adaptive", b=b, B=B, tau=np.nan, used=bud.used, phases=bud.by_phase,
                             top=list(names[sg.ranking(sc, priority)][:N_KEEP])))
        if "full" in methods:
            for tau in taus:
                res = sg.run_procedure(oracle, items, X, B, replace(proc, tau=tau), seed=rep)
                rows.append(dict(rep=rep, method="full", b=b, B=B, tau=tau, used=res["used"], phases=res["by_phase"],
                                 top=list(res["scores"].index[:N_KEEP]), accepted=res["n_accepted"],
                                 unresolved=res["n_unresolved"], audit_n=len(res["audit"]),
                                 audit_covered=float(res["audit"].covered.mean()) if len(res["audit"]) else np.nan))
    for r in rows:
        r["simulations"] = oracle.runs
    return rows
