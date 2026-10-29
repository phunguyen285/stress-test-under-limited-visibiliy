"""Settings shared by the experiments (notebooks 5, 6 and 7), defined once.

The disruption scenario: a supplier loses all its capacity (SEVERITY) for TD weeks, starting in a week drawn at
random from WARMUP .. WARMUP + START_SPAN (one start per replication, the same for every supplier: start_of()). The
undisrupted baseline is the calibrated one of notebook 4 (service-level safety stock z = 3.5, capacity 1.25 -> 1.5).
Impacts are lost sales in units of finished product. Reference impacts are means over N_REF paired replications with
seeds REF_SEEDS, which no method ever uses.
"""
import math
import time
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
STOP_K = (5, 10, 15, 20, 25, 30, 35, 40)  # notebook 3.1: sample sizes k (observed products per sample)
STOP_SAMPLES = 50        # notebook 3.1: samples per k (simple random sampling, nested); ids 0-49
REUSE_FIT = "marginal"   # reuse and new-supplier probabilities fitted on the observed products' marginal rates
REUSE_DECLINE = True     # (REUSE_FIT = "smm" only) reuse rises with the number of materials in the network
N_REF = 100              # replications of the reference impacts
REF_SEEDS = list(range(100_001, 100_001 + N_REF))
STARTS = list(range(WARMUP, WARMUP + START_SPAN + 1))
REFERENCE_FILE = "report/reference_impacts.csv"



# ----------------------------------------------------------------------------------------------------------------
# bookkeeping: identifiers, and every seed derived from them (never from a loop counter or a job's position)
#   sample       k20_s07            sample j = 7 of k = 20 visible products: the first k products of random order j
#   network      k20_s07_r13        generated network r = 13 of that sample (stopped at the sample's P*)
#   replication  k20_s07_r13_q004   replication q = 4 in that network (the same seed for every supplier: CRN)
# Other sampling strategies prefix the sample id ("largest-k20_s07"). Networks are not stored: rebuild_networks()
# recreates them from samples.csv (written by notebook 3.1).
# ----------------------------------------------------------------------------------------------------------------
SEED = 2026
STRATEGIES = ("random", "largest", "diverse")
GEN_R = 20               # generated networks per sample
GEN_N_REP_EST = 10       # replications of the simulated method of moments when the generator is fitted (netgen.estimate)


def sample_id(k, j, strategy="random"):
    return ("" if strategy == "random" else f"{strategy}-") + f"k{k:02d}_s{j:02d}"


def network_id(sid, r):
    return f"{sid}_r{r:02d}"


def replication_id(nid, q):
    return f"{nid}_q{q:03d}"


def sample_order(slots, j, strategy="random"):
    """Order j in which products become visible (netgen.mask_order); samples of one order are nested."""
    import netgen as ng
    return ng.mask_order(slots, np.random.default_rng([SEED, STRATEGIES.index(strategy), j]), strategy)


def sample_products(slots, k, j, strategy="random"):
    import netgen as ng
    return ng.mask_from_order(sample_order(slots, j, strategy), k)


def _seed(*key):
    return int(np.random.SeedSequence([SEED, *key]).generate_state(1)[0])


def sample_seed(k, j, strategy="random"):
    """Seed of a sample: fits its generator and, with r, grows its networks (netgen.network_rng)."""
    return _seed(1, STRATEGIES.index(strategy), k, j)


def replication_seed(k, j, r, q, strategy="random"):
    """Seed of replication q in network r of a sample; shared by every supplier of the network (common random
    numbers)."""
    return _seed(2, STRATEGIES.index(strategy), k, j, r, q)


def fit_sample(slots, links, k, j, strategy="random"):
    """The observed subnetwork of a sample and the generator fitted on it. Returns (net, links, params)."""
    import netgen as ng
    net, lk = ng.build_network(slots, links, sample_products(slots, k, j, strategy))
    prm, _ = ng.estimate(net, lk, n_rep=GEN_N_REP_EST, seed=sample_seed(k, j, strategy), reuse=REUSE_FIT,
                         reuse_decline=REUSE_DECLINE)
    return net, lk, prm


STAGE1_DIR = "data/generated/stage1"   # the stage-1 data (notebook 3.1 Q4): samples.csv, networks.csv, params.csv and
                                       # <sample_id>.{slots,links,suppliers}.csv.gz with the networks of each sample


def stage1_prefix(sid):
    return f"{STAGE1_DIR}/{sid}"


def n_jobs():
    """Processes for the parallel steps: the environment variable N_JOBS if set, else every logical CPU."""
    import os
    return max(1, int(os.environ.get("N_JOBS", os.cpu_count() or 1)))


def stage1_network_rows(job):
    """Read one stage-1 sample's networks back from disk (picklable) and check that each has the statistics it had
    when generated. job: dict(sample_id, k, j, seed, stats: DataFrame of the networks' statistics in generation order).
    Returns one row per network for networks.csv."""
    import netgen as ng
    rows = []
    for q, (nid, g) in enumerate(load_stage1(job["sample_id"]).items()):
        st = ng.network_stats(g)
        mem = job["stats"].iloc[q]
        assert all(np.isclose(st[c], mem[c], equal_nan=True) for c in mem.index), nid
        rows.append(dict(network_id=nid, sample_id=job["sample_id"], k=job["k"], j=job["j"], r=q, seed=job["seed"],
                         **st))
    return rows


def load_stage1(sample_id, network_ids=None):
    """The generated networks of a stage-1 sample as saved on disk, {network_id: Network} (netgen.Network)."""
    import netgen as ng
    return ng.read_network_tables(stage1_prefix(sample_id), network_ids)


def verify_stage1_sample(job):
    """Regenerate the networks of one stage-1 sample from its ids and seed and compare them with the saved ones
    (picklable). job: dict(slots, links, k, j, P_star). Returns dict(sample_id, networks, identical)."""
    import netgen as ng
    sid = sample_id(job["k"], job["j"])
    new = rebuild_networks(job["slots"], job["links"], job["k"], job["j"], job["P_star"])
    disk = load_stage1(sid)
    return dict(sample_id=sid, networks=len(new),
                identical=sum(nid in disk and ng.same_network(n, disk[nid]) for nid, n in new.items()))


MATCH_TOL = (0.10, 0.20)   # tolerances (percentile points / 100) of the stage-1 match check (notebook 3.1)


def stage1_match(job):
    """Evaluation of a stage-1 sample against the full network (picklable): how close the visible suppliers' feature
    percentiles are to their percentiles in the full network, from the visible products alone and as the mean over the
    sample's saved networks at P*. job: dict(slots, links, sample_id, products (list), XF: DataFrame of the full
    network's feature percentiles indexed by supplier)."""
    import netgen as ng
    from scipy.stats import spearmanr
    obs, _ = ng.build_network(job["slots"], job["links"], job["products"])
    sups = obs.sup_order
    n = len(sups)
    T = job["XF"].loc[sups].to_numpy()
    Xg = np.stack([ng.pct_features(g)[:n] for g in load_stage1(job["sample_id"]).values()])   # (R, n, features)
    out = dict(sample_id=job["sample_id"], n_visible=n, spread=float(np.abs(Xg - Xg.mean(0)).max(-1).mean()))
    for name, X in (("visible", ng.pct_features(obs)[:n]), ("stage1", Xg.mean(0))):
        e = np.abs(X - T).max(1)                       # each visible supplier's largest error over the features
        out[f"error_{name}"] = float(e.mean())
        for t in MATCH_TOL:
            out[f"within{round(100 * t)}_{name}"] = float((e <= t).mean())
        out[f"order_{name}"] = float(np.mean([spearmanr(X[:, f], T[:, f])[0] for f in range(T.shape[1])]))
    return out


VALIDATION_STATS = ["n_suppliers", "n_materials", "repetition", "sup_per_product", "share_sup_2plus", "gini_breadth",
                    "h_cont", "backup_share"]   # the eight structural statistics of the generator's validation


def validate_sample(job):
    """Validation of the generator on one sample (picklable): the sample's R networks grown to the size of the full
    network (the stage-1 networks continued with the same random numbers), and their structural statistics.
    job: dict(slots, links, k, j, strategy, P_full). Returns a DataFrame, one row per network."""
    import netgen as ng
    k, j, strategy = job["k"], job["j"], job["strategy"]
    net, _, prm = fit_sample(job["slots"], job["links"], k, j, strategy)
    sid, seed = sample_id(k, j, strategy), sample_seed(k, j, strategy)
    rows = []
    for r in range(GEN_R):
        st = ng.network_stats(ng.grow_network(net, prm, seed, r, job["P_full"]))
        rows.append(dict(sample_id=sid, strategy=strategy, k=k, j=j, r=r, **{c: st[c] for c in VALIDATION_STATS}))
    return pd.DataFrame(rows)


def rebuild_networks(slots, links, k, j, P_star, rs=None, strategy="random"):
    """The generated networks of a sample at its stopping size P_star (samples.csv), as {network_id: Network}."""
    import netgen as ng
    net, _, prm = fit_sample(slots, links, k, j, strategy)
    sid = sample_id(k, j, strategy)
    return {network_id(sid, r): ng.grow_network(net, prm, sample_seed(k, j, strategy), r, P_star)
            for r in (range(GEN_R) if rs is None else rs)}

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


def exp1_visibility_mask(job):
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
            for tau, res in sg.run_procedure(oracle, items, X, B, proc, seed=rep, taus=taus).items():
                rows.append(dict(rep=rep, method="full", b=b, B=B, tau=tau, used=res["used"], phases=res["by_phase"],
                                 top=list(res["scores"].index[:N_KEEP]), accepted=res["n_accepted"],
                                 unresolved=res["n_unresolved"], audit_n=len(res["audit"]),
                                 audit_covered=float(res["audit"].covered.mean()) if len(res["audit"]) else np.nan))
    for r in rows:
        r["simulations"] = oracle.runs
    return rows


# ----------------------------------------------------------------------------------------------------------------
# generated ensembles (notebooks 6 and 7)
# ----------------------------------------------------------------------------------------------------------------
EXP_SEED = 2026


def observed_suppliers(net_rev):
    """Suppliers ranked in a mask: those active for at least one material of the revealed products."""
    return sorted(net_rev.active_all)


def ensemble_items(gen_nets, observed):
    """mrp_sim networks of generated networks, their settings, and one item per active supplier and network with
    its percentile features (observed: the supplier is one of `observed`). Returns (nets, demands, settings, items,
    X, raw features)."""
    import netgen as ng
    import surrogate as sg
    nets, dems, sts, rows, Xs, Fs = [], [], [], [], [], []
    obs = set(observed)
    for g, gn in enumerate(gen_nets):
        mnet, _ = ng.to_mrp(gn)
        dem = ms.Demand.equal(mnet.shape[0])
        st = settings_for(mnet)
        sup = active_suppliers(mnet)
        F = sg.supplier_features(mnet, dem, st, sup)
        nets.append(mnet), dems.append(dem), sts.append(st)
        Xs.append(sg.percentiles(F))
        Fs.append(F.assign(g=g))
        rows.append(pd.DataFrame(dict(g=g, s=sup, name=F.supplier.to_numpy(),
                                      observed=[n in obs for n in F.supplier])))
    return nets, dems, sts, pd.concat(rows, ignore_index=True), np.vstack(Xs), pd.concat(Fs, ignore_index=True)


def _ensemble_ref_worker(g, nets, dems, sts, sup_idx, n_rep, base):
    rows = []
    net, dem, st = nets[g], dems[g], sts[g]
    for j in range(n_rep):
        seed = base + j
        draws = ms._draws(net, dem, st, seed)
        b = ms.simulate(net, dem, st, None, seed, draws=draws)["LS"]
        t0 = ms.start_of(seed, STARTS)
        for s in sup_idx:
            r = ms.simulate(net, dem, st, ms.Disruption(int(s), t0, TD, SEVERITY), seed, draws=draws)
            rows.append((g, int(s), net.suppliers[int(s)], j, r["LS"] - b))
    return rows


def ensemble_reference(nets, dems, sts, items, n_rep=2, base=3_000_000, n_jobs=1):
    """Brute-force ensemble impacts: every observed item simulated n_rep times; an observed supplier's reference is
    its mean over the networks and replications (eq. rankscore with every item simulated). Seeds base + j are used
    by no method. Returns (Series by name, runs)."""
    o = items[items.observed]
    jobs = [(g, o[o.g == g].s.to_numpy(int)) for g in sorted(o.g.unique())]
    if n_jobs > 1:
        with ms.pool(n_jobs) as ex:
            futs = [ex.submit(_ensemble_ref_worker, g, nets, dems, sts, s, n_rep, base) for g, s in jobs]
            rows = [r for f in futs for r in f.result()]
    else:
        rows = [r for g, s in jobs for r in _ensemble_ref_worker(g, nets, dems, sts, s, n_rep, base)]
    runs = pd.DataFrame(rows, columns=["g", "s", "name", "rep", "y"])
    return runs.groupby(["name", "g"]).y.mean().groupby("name").mean().sort_values(ascending=False), runs


def ensemble_load_order(items, F):
    """Observed suppliers by their mean relative load over the networks, largest first (the load ranking)."""
    o = F.merge(items[items.observed][["g", "name"]], left_on=["g", "supplier"], right_on=["g", "name"])
    return list(o.groupby("name").w_rel.mean().sort_values(ascending=False).index)


def exp2b_repetition(rep, nets, dems, sts, items, X, priority, budgets, taus, M=M_TOP, seed_base=4_000_000,
                     proc=None):
    """Experiment 2b, repetition rep: the methods on the observed suppliers of R generated networks at equal budgets
    B = b x (number of observed suppliers), sharing one oracle. priority: ensemble_load_order (the load ranking)."""
    import surrogate as sg
    oracle = sg.SimOracle(nets, dems, sts, base=seed_base + 10_000 * rep, starts=STARTS, duration=TD,
                          severity=SEVERITY)
    proc = proc or sg.ProcSettings(M=M)
    N = len(priority)
    rows = [dict(rep=rep, method="load", b=0.0, B=0, tau=np.nan, used=0, phases={}, top=priority[:N_KEEP])]
    for b in budgets:
        B = int(round(b * N))
        sc, bud = sg.rank_uniform_ensemble(oracle, items, B, priority, seed=rep)
        rows.append(dict(rep=rep, method="uniform", b=b, B=B, tau=np.nan, used=bud.used, phases=bud.by_phase,
                         top=sg.ranking(sc, priority)[:N_KEEP]))
        sc, bud = sg.rank_adaptive_ensemble(oracle, items, B, M, priority, seed=rep)
        rows.append(dict(rep=rep, method="adaptive", b=b, B=B, tau=np.nan, used=bud.used, phases=bud.by_phase,
                         top=sg.ranking(sc, priority)[:N_KEEP]))
        res = sg.run_procedure(oracle, items, X, B, proc, seed=rep, taus=list(taus))
        for tau, r in res.items():
            rows.append(dict(rep=rep, method="full", b=b, B=B, tau=tau, used=r["used"], phases=r["by_phase"],
                             top=list(r["scores"].index[:N_KEEP]), accepted=r["n_accepted"],
                             unresolved=r["n_unresolved"], audit_n=len(r["audit"]),
                             audit_covered=float(r["audit"].covered.mean()) if len(r["audit"]) else np.nan,
                             W=r["W"]))
    for r in rows:
        r["simulations"] = oracle.runs
    return rows


# ----------------------------------------------------------------------------------------------------------------
# Experiment 1: one mask (notebook 6)
# ----------------------------------------------------------------------------------------------------------------
EXP1_K = (5, 10, 20, 40, 80)
EXP1_PATTERNS = ("random", "largest")
EXP1_SEED_BASE = 6_000_000


def exp1_default_cfg():
    return dict(R=R_NET, b=10, n_obs_reps=10, tau=4.0, taus=None, est_rep=20, p_max_factor=2.0, widen=True,
                pstar=True, R_widen=20, M=M_TOP)


def _ranking_rows(tag, scores, names_obs):
    s = pd.Series(scores).reindex(names_obs)
    return dict(method=tag, top=list(s.sort_values(ascending=False).index[:N_KEEP]), scores=s.to_dict())


def exp1_mask(pattern, k, mask, cfg=None, data_dir="data"):
    """Experiment 1 for one mask: reveal k products (families together), estimate the generator on them only, grow
    R networks to the known size (sample-aware estimation) and to the coverage size P* (estimation as written), and
    rank the observed suppliers by (a) load in the observed subnetwork, (b) simulating the observed subnetwork alone
    (n_obs_reps replications each) and (c) the full procedure on each ensemble, budget b x (observed suppliers).
    Returns a dict with the rankings, validation statistics, selection frequencies, feature spreads, the widened-mask
    check, timings and the frozen model and parameters (for input uncertainty)."""
    import netgen as ng
    import surrogate as sg
    cfg = {**exp1_default_cfg(), **(cfg or {})}
    t_all = time.time()
    pc = EXP1_PATTERNS.index(pattern)
    rng = np.random.default_rng([EXP_SEED, 1000 + k, mask, pc])
    slots, links = ng.load_data(data_dir)
    P_full = slots["product"].nunique()
    perm_rng = np.random.default_rng([EXP_SEED, 1000 + k, mask, pc, 1])
    rev = ng.reveal(slots, k, perm_rng, pattern)
    net_rev, lk_rev = ng.build_network(slots, links, rev)
    obs = observed_suppliers(net_rev)
    full_net, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
    true_stats = ng.network_stats(full_net)
    out = dict(pattern=pattern, k=k, mask=mask, revealed=len(rev), observed=obs, rankings=[], timing={})
    base = EXP1_SEED_BASE + 100_000 * (1000 * pc + 10 * k + mask)
    B = int(round(cfg["b"] * len(obs)))
    # (a) load in the observed subnetwork, (b) the observed subnetwork alone
    mrev, _ = ng.to_mrp(net_rev)
    drev = ms.Demand.equal(mrev.shape[0])
    strev = settings_for(mrev)
    sup_rev = active_suppliers(mrev)
    Frev = sg.supplier_features(mrev, drev, strev, sup_rev)
    out["rankings"].append(_ranking_rows("load", dict(zip(Frev.supplier, Frev.w_rel)), obs))
    t = time.time()
    orc = sg.SimOracle([mrev], [drev], [strev], base=base, starts=STARTS, duration=TD, severity=SEVERITY)
    sc, _b = sg.rank_uniform(orc, sup_rev, cfg["n_obs_reps"] * len(sup_rev), seed=mask)
    out["rankings"].append(_ranking_rows("observed_only", dict(zip(np.array(mrev.suppliers)[sup_rev], sc.to_numpy())),
                                         obs))
    out["timing"]["observed_only"] = time.time() - t
    # (c) the full procedure with generated context
    ensembles = [("known", P_full, False, P_full)]
    if cfg["pstar"]:
        ensembles.append(("pstar", None, True, None))
    for tag, P_known, coverage, N_total in ensembles:
        t = time.time()
        prm, _tg = ng.estimate(net_rev, lk_rev, N_total=N_total, n_rep=cfg["est_rep"], seed=int(rng.integers(1e9)))
        out["timing"][f"estimate_{tag}"] = time.time() - t
        t = time.time()
        E = ng.grow_ensemble(net_rev, prm, cfg["R"], seed=int(rng.integers(1e9)), P_known=P_known, coverage=coverage,
                             p_max=int(cfg["p_max_factor"] * P_full))
        gen = E["at_known"] if tag == "known" else E["at_star"]
        out["timing"][f"grow_{tag}"] = time.time() - t
        if tag == "known":
            out["prm_known"] = prm
            out["validation"] = pd.DataFrame([ng.network_stats(n) for n in gen])[ng.VAL_STATS]
            out["true_stats"] = {s: true_stats[s] for s in ng.VAL_STATS}
        else:
            out["P_star"] = E["P_star"]
            out["pstar_hist"] = E["hist"]
            if gen is None:
                continue
        t = time.time()
        nets, dems, sts, items, X, F = ensemble_items(gen, obs)
        oracle = sg.SimOracle(nets, dems, sts, base=base + 50_000 * (1 + len(out["timing"])), starts=STARTS,
                              duration=TD, severity=SEVERITY)
        proc = sg.ProcSettings(M=cfg["M"], tau=cfg["tau"])
        taus = cfg["taus"] or [cfg["tau"]]
        res = sg.run_procedure(oracle, items, X, B, proc, seed=mask, taus=taus)
        out["timing"][f"procedure_{tag}"] = time.time() - t
        for tau, r in res.items():
            row = _ranking_rows(f"full_{tag}", r["scores"], obs)
            row.update(tau=tau, used=r["used"], phases=r["by_phase"], accepted=r["n_accepted"],
                       unresolved=r["n_unresolved"], W=r["W"], f_s=None if r["f_s"] is None else r["f_s"].to_dict(),
                       audit_covered=float(r["audit"].covered.mean()) if len(r["audit"]) else np.nan,
                       P=len(gen[0].products))
            out["rankings"].append(row)
        if tag == "known":
            r = res[taus[0]]
            out["frozen"] = r["frozen"]
            # spread of each observed supplier's percentile features over the networks (before any simulation)
            o = items.observed.to_numpy()
            spread = pd.DataFrame(X[o], columns=sg.FEATURES).assign(name=items.name[o].to_numpy())
            out["feature_spread"] = spread.groupby("name").std().mean(axis=1).to_dict()
            # widened mask: the suppliers that appear when min(2k, P) products are revealed, scored by the frozen
            # model in networks grown from the widened mask, without simulation
            if cfg["widen"] and k < P_full:
                rev2 = ng.reveal(slots, min(2 * k, P_full), np.random.default_rng([EXP_SEED, 1000 + k, mask, pc, 1]),
                                 pattern)
                net_rev2, _ = ng.build_network(slots, links, rev2)
                new = sorted(set(observed_suppliers(net_rev2)) - set(obs))
                if new:
                    E2 = ng.grow_ensemble(net_rev2, prm, cfg["R_widen"], seed=int(rng.integers(1e9)), P_known=P_full,
                                          coverage=False)
                    n2, d2, s2, it2, X2, _F2 = ensemble_items(E2["at_known"], new)
                    pr = sg.predict_frozen(r["frozen"], X2, proc).assign(name=it2.name.to_numpy(),
                                                                         observed=it2.observed.to_numpy())
                    pr = pr[pr.observed]
                    out["widen"] = dict(revealed=len(rev2), new=new, pred=pr.groupby("name").pred.mean().to_dict(),
                                        accepted=float(pr.accepted.mean()))
    out["timing"]["total"] = time.time() - t_all
    return out


def exp1_run(job, cfg, out_dir, data_dir="data"):
    """Run one mask job (pattern, k, mask) unless its result file exists; returns the file name."""
    import os
    import pickle
    pattern, k, mask = job
    path = f"{out_dir}/{pattern}_k{k:03d}_m{mask:02d}.pkl"
    if not os.path.exists(path):
        res = exp1_mask(pattern, k, mask, cfg, data_dir)
        with open(path + ".tmp", "wb") as fh:
            pickle.dump(res, fh)
        os.replace(path + ".tmp", path)
    return path


def exp1_jackknife(res, d=None, J_max=10, R=20, est_rep=20, data_dir="data", seed=0):
    """Input uncertainty for one mask (paper §3.2.5): delete-d jackknife over the revealed products. Each replicate
    re-estimates the generator without d products (sample-aware), grows R networks from the full observed subnetwork
    and scores the observed suppliers with the mask's frozen model (no new simulation). Returns a DataFrame of the
    observed suppliers' scores by replicate."""
    import netgen as ng
    import surrogate as sg
    slots, links = ng.load_data(data_dir)
    P_full = slots["product"].nunique()
    pc = EXP1_PATTERNS.index(res["pattern"])
    rev = ng.reveal(slots, res["k"], np.random.default_rng([EXP_SEED, 1000 + res["k"], res["mask"], pc, 1]),
                    res["pattern"])
    net_rev, _ = ng.build_network(slots, links, rev)
    n = len(rev)
    d = d or (1 if n <= 15 else int(round(np.sqrt(n))))
    rng = np.random.default_rng([EXP_SEED, 77, res["k"], res["mask"]])
    drops = [[p] for p in rev] if d == 1 else [list(rng.choice(rev, d, replace=False)) for _ in range(J_max)]
    drops = drops[:J_max] if d == 1 and len(drops) > J_max else drops
    proc = sg.ProcSettings(M=M_TOP, tau=res["frozen"]["tau"])
    rows = []
    for j, drop in enumerate(drops):
        keep = [p for p in rev if p not in set(drop)]
        net_k, lk_k = ng.build_network(slots, links, keep)
        prm, _ = ng.estimate(net_k, lk_k, N_total=P_full, n_rep=est_rep, seed=EXP_SEED + 31)   # same random numbers
        E = ng.grow_ensemble(net_rev, prm, R, seed=seed + j, P_known=P_full, coverage=False)
        nets, dems, sts, items, X, _F = ensemble_items(E["at_known"], res["observed"])
        pr = sg.predict_frozen(res["frozen"], X, proc).assign(name=items.name.to_numpy(), obs=items.observed.to_numpy())
        sc = pr[pr.obs].groupby("name").pred.mean()
        rows += [dict(replicate=j, dropped=len(drop), name=nm, score=v) for nm, v in sc.items()]
    return pd.DataFrame(rows).assign(d=d, n=n)


def exp1_zeta(res, zetas, cfg=None, data_dir="data"):
    """Sensitivity to the lead-time preference zeta for one mask: the mask's known-size parameters with zeta
    replaced, R networks, the full procedure (same budget). Returns ranking rows (method 'full_known', zeta)."""
    import netgen as ng
    import surrogate as sg
    cfg = {**exp1_default_cfg(), **(cfg or {})}
    slots, links = ng.load_data(data_dir)
    P_full = slots["product"].nunique()
    pc = EXP1_PATTERNS.index(res["pattern"])
    rev = ng.reveal(slots, res["k"], np.random.default_rng([EXP_SEED, 1000 + res["k"], res["mask"], pc, 1]),
                    res["pattern"])
    net_rev, _ = ng.build_network(slots, links, rev)
    obs = res["observed"]
    B = int(round(cfg["b"] * len(obs)))
    rows = []
    for i, z in enumerate(zetas):
        prm = replace(res["prm_known"], zeta=float(z))
        E = ng.grow_ensemble(net_rev, prm, cfg["R"], seed=EXP_SEED + 500 + i, P_known=P_full, coverage=False)
        nets, dems, sts, items, X, _F = ensemble_items(E["at_known"], obs)
        oracle = sg.SimOracle(nets, dems, sts, base=8_000_000 + 10_000 * i, starts=STARTS, duration=TD,
                              severity=SEVERITY)
        r = sg.run_procedure(oracle, items, X, B, sg.ProcSettings(M=cfg["M"], tau=res["frozen"]["tau"]), seed=i)
        row = _ranking_rows("full_known", r["scores"], obs)
        row.update(zeta=float(z), used=r["used"])
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------------------------
# Experiment 1 on the stage-1 data (notebook 6.1): every observed active supplier of a sample is disrupted in the
# observed subnetwork alone and in each of the sample's generated networks at P*; the runs are written once per sample
# and never repeated. The ground truth is the full network's reference impacts (notebook 5, REFERENCE_FILE).
#   observed subnetwork  network id k20_s07_obs,  replications q = 0 .. EXP1_N_OBS - 1  (seed observed_seed)
#   generated network    network id k20_s07_r13,  replications q = 0 .. EXP1_N_REP - 1  (seed replication_seed)
# Every supplier of a network shares the replication's seed (common random numbers) and its start week (start_of).
# ----------------------------------------------------------------------------------------------------------------
EXP1_N_REP = 5                    # replications per generated network: R x EXP1_N_REP = 100 runs per supplier
EXP1_N_OBS = GEN_R * EXP1_N_REP   # replications of the observed subnetwork: the same 100 runs per supplier
EXP1_DIR = "data/generated/runs/exp1"   # <sample_id>.runs.csv.gz, one row per disrupted run (not pushed)
EXP1_OUT = "report/experiment1_stage2"  # scores, rankings, tables and figures of notebook 6.1


def observed_network_id(sid):
    return f"{sid}_obs"


def observed_seed(k, j, q, strategy="random"):
    """Seed of replication q of a sample's observed subnetwork (shared by its suppliers: common random numbers)."""
    return _seed(3, STRATEGIES.index(strategy), k, j, q)


def _network_runs(net, names, seeds):
    """Lost sales y of disrupting each named supplier of a netgen network, one row per (supplier, seed)."""
    import netgen as ng
    mnet, _ = ng.to_mrp(net)
    idx = {s: i for i, s in enumerate(mnet.suppliers)}
    runs = ms.impacts(mnet, ms.Demand.equal(len(mnet.products)), settings_for(mnet), [idx[s] for s in names], seeds,
                      durations=[TD], starts=STARTS, start_mode="random", severity=SEVERITY)
    return runs[["supplier", "seed", "t0", "y"]]


def exp1_sample(job):
    """Experiment 1 for one stage-1 sample (picklable), unless its runs file exists. job: dict(slots, links, k, j,
    P_star). The observed active suppliers are disrupted in the observed subnetwork (EXP1_N_OBS replications) and in
    each generated network at P* (EXP1_N_REP replications each; networks read from the stage-1 data, or rebuilt from
    their seeds when the files are missing). Writes EXP1_DIR/<sample_id>.runs.csv.gz; returns (sample_id, seconds)."""
    import os
    import netgen as ng
    k, j = job["k"], job["j"]
    sid = sample_id(k, j)
    path = f"{EXP1_DIR}/{sid}.runs.csv.gz"
    if os.path.exists(path):
        return sid, 0.0
    t0 = time.time()
    obs, _ = ng.build_network(job["slots"], job["links"], sample_products(job["slots"], k, j))
    names = sorted(obs.active_all)
    rows = []
    seeds = {observed_seed(k, j, q): q for q in range(EXP1_N_OBS)}
    rows.append(_network_runs(obs, names, list(seeds)).assign(network_id=observed_network_id(sid))
                .assign(q=lambda d: d.seed.map(seeds)))
    if os.path.exists(f"{stage1_prefix(sid)}.slots.csv.gz"):
        nets = load_stage1(sid)
    else:
        nets = rebuild_networks(job["slots"], job["links"], k, j, job["P_star"])
    for r, (nid, g) in enumerate(nets.items()):
        assert nid == network_id(sid, r) and obs.active_all <= g.active_all, nid
        seeds = {replication_seed(k, j, r, q): q for q in range(EXP1_N_REP)}
        rows.append(_network_runs(g, names, list(seeds)).assign(network_id=nid, q=lambda d: d.seed.map(seeds)))
    runs = pd.concat(rows, ignore_index=True)
    runs.insert(0, "sample_id", sid)
    runs["replication_id"] = [replication_id(n, q) for n, q in zip(runs.network_id, runs.q)]
    runs = runs[["sample_id", "network_id", "replication_id", "supplier", "seed", "t0", "y"]]
    os.makedirs(EXP1_DIR, exist_ok=True)
    import gzip
    with gzip.GzipFile(path + ".tmp", "wb", mtime=0) as fh:
        fh.write(runs.to_csv(index=False).encode())
    os.replace(path + ".tmp", path)
    return sid, time.time() - t0


def exp1_scores(sid):
    """A sample's runs reduced to one row per (network, supplier): mean lost sales, standard deviation, replications."""
    runs = pd.read_csv(f"{EXP1_DIR}/{sid}.runs.csv.gz")
    return (runs.groupby(["sample_id", "network_id", "supplier"], sort=False).y
            .agg(mean="mean", sd="std", n="size").reset_index())
