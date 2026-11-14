"""Settings shared by the notebooks (stage 1: 3.1; ground truth: 5; Experiment 1: 6), defined once.

The simulation scenario of every network: a safety stock per material, z = 2.33 standard deviations of its requirement
over its own lead time beyond the demand visibility (mrp_sim.safety_stock, rule "service"), supplier capacity 1.5 x
its mean load, a warm-up of WARMUP weeks, and a disruption in which one supplier loses SEVERITY of its capacity.
Impacts are lost sales in units of finished product, measured against the undisrupted twin run (same seed).
"""
import math
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from stresstest import mrp_sim as ms

SCEN = ms.Settings(ss_rule="service", z=2.33, cap_factor=1.5)   # SS_m = z sigma_m: per material, from its lead time
WARMUP = 52              # weeks excluded from every measure; notebook 06 validates it from the fill rate (MSER-5)
SEVERITY = 1.0           # psi: share of capacity the disrupted supplier loses
AFTER = 104              # horizon: weeks after the latest disruption end + the longest lead time
TOP_SHARES = (0.1, 0.2, 0.3)  # top set = this share of the suppliers ranked, rounded up
STOP_LAMBDA = 2.0        # stopping rule (§3.3.3, netgen.stop_rule): growth factor lambda of the shift Delta(P)
STOP_P_MAX = 400         # largest size the stopping rule may grow to (computing budget; not the portfolio size)
STOP_K = (5, 10, 15, 20, 25, 30, 35, 40)  # notebook 04: sample sizes k (observed products per sample)
STOP_SAMPLES = 50        # notebook 04: samples per k (simple random sampling, nested); ids 0-49
REUSE_FIT = "marginal"   # reuse and new-supplier probabilities fitted on the observed products' marginal rates
REUSE_DECLINE = True     # (REUSE_FIT = "smm" only) reuse rises with the number of materials in the network



# ----------------------------------------------------------------------------------------------------------------
# bookkeeping: identifiers, and every seed derived from them (never from a loop counter or a job's position)
#   sample       k20_s07            sample j = 7 of k = 20 visible products: the first k products of random order j
#   network      k20_s07_r13        generated network r = 13 of that sample (stopped at the sample's P*)
#   replication  k20_s07_r13_q004   replication q = 4 in that network (the same seed for every supplier: CRN)
# Other sampling strategies prefix the sample id ("largest-k20_s07"). Networks are not stored: rebuild_networks()
# recreates them from samples.csv (written by notebook 04).
# ----------------------------------------------------------------------------------------------------------------
SEED = 2026
STRATEGIES = ("random", "largest", "diverse")
GEN_R = 20               # generated networks per sample
GEN_N_REP_EST = 10       # replications of the simulated method of moments when the generator is fitted (netgen.estimate)


# ----------------------------------------------------------------------------------------------------------------
# demand across products (Appendix D: equal in the paper's base case). DEMAND = None keeps every product's demand
# equal and reproduces every earlier result exactly. Otherwise DEMAND = dict(tag, weights): weights[p] is the demand
# level of real product p (mean 1 over the 86 products); it scales the order size (Gamma scale beta x weight), so
# orders stay whole units. A product the generator adds gets the level of an unmapped real product, drawn without
# replacement per network (seeded by the network id): the firm knows the demand of all its products, mapped or not.
# ----------------------------------------------------------------------------------------------------------------
DEMAND = None
DEM_FLOOR = 0.1                          # smallest level, as a multiple of the mean (orders of about one unit)
DEM_DIR = "runs/<network>/demand"        # <tag>/{ground_truth,experiment}/... (not pushed)
DEM_OUT = "results/<network>/demand"                # <tag>/{truth.csv,scores.csv.gz,new.csv.gz,checks.csv} (pushed)


def demand_levels(share, n, floor=DEM_FLOOR):
    """n demand levels, mean 1, from evenly spaced quantiles of a lognormal whose top 20% carry `share` of the total
    (sigma = z_share + z_0.8), floored at `floor`. Deterministic."""
    from scipy import stats as st_
    sigma = st_.norm.ppf(share) + st_.norm.ppf(0.8)
    w = np.exp(sigma * st_.norm.ppf((np.arange(n) + 0.5) / n))
    w = w / w.mean()
    for _ in range(50):                  # floor, then rescale to mean 1 (a few rounds keep both)
        w = np.maximum(w, floor)
        w = w / w.mean()
    return np.sort(w)[::-1]


def product_typicality(slots):
    """Per product: mean over its suppliers of the share of the other products that use the supplier (high: built
    from widely shared suppliers; low: many suppliers few other products use)."""
    s = slots.dropna(subset=["supplier"])[["product", "supplier"]].drop_duplicates()
    n = s["product"].nunique()
    b = s.groupby("supplier")["product"].nunique()
    return s.assign(sh=(s.supplier.map(b) - 1) / (n - 1)).groupby("product").sh.mean()


def demand_weights(slots, share, assignment):
    """Demand level of every real product. assignment: 'a<i>' random assignment i (seeded), 'typical' (highest levels
    to the most typical products), 'unusual' (highest levels to the least typical)."""
    typ = product_typicality(slots).sort_index()
    w = demand_levels(share, len(typ))
    if assignment == "typical":
        order = typ.sort_values(ascending=False, kind="stable").index
    elif assignment == "unusual":
        order = typ.sort_values(ascending=True, kind="stable").index
    elif assignment.startswith("a"):
        rng = np.random.default_rng(_seed(9, int(round(share * 1000)), int(assignment[1:])))
        order = typ.index[rng.permutation(len(typ))]
    else:
        raise ValueError(assignment)
    return pd.Series(w, index=order).sort_index()


def exp_demand(net, nid):
    """Demand of an mrp_sim network (network id nid) under DEMAND."""
    P = net.shape[0]
    if DEMAND is None:
        return ms.Demand.equal(P)
    W = DEMAND["weights"]
    prods = list(net.products)
    real = [p for p in prods if p in W.index]
    gen = [i for i, p in enumerate(prods) if p not in W.index]
    w = np.array([W[p] if p in W.index else np.nan for p in prods], float)
    if gen:
        pool = W.drop(index=real).to_numpy()
        rng = np.random.default_rng(_seed(10, int.from_bytes(f"{DEMAND['tag']}|{nid}".encode(), "big")))
        w[gen] = rng.choice(pool, size=len(gen), replace=len(gen) > len(pool))
    d = ms.Demand.equal(P)
    return ms.Demand(d.p, d.mu, d.alpha, d.beta * w)


def sample_id(k, j, strategy="random"):
    return ("" if strategy == "random" else f"{strategy}-") + f"k{k:02d}_s{j:02d}"


def network_id(sid, r):
    return f"{sid}_r{r:02d}"


def replication_id(nid, q):
    return f"{nid}_q{q:03d}"


def sample_order(slots, j, strategy="random"):
    """Order j in which products become visible (netgen.mask_order); samples of one order are nested."""
    from stresstest import netgen as ng
    return ng.mask_order(slots, np.random.default_rng([SEED, STRATEGIES.index(strategy), j]), strategy)


def sample_products(slots, k, j, strategy="random"):
    from stresstest import netgen as ng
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
    from stresstest import netgen as ng
    net, lk = ng.build_network(slots, links, sample_products(slots, k, j, strategy))
    prm, _ = ng.estimate(net, lk, n_rep=GEN_N_REP_EST, seed=sample_seed(k, j, strategy), reuse=REUSE_FIT,
                         reuse_decline=REUSE_DECLINE)
    return net, lk, prm


# Paths: defaults of the Antmicro network before the reorganisation; stresstest.config.setup() sets them per network.
DATA_DIR = "data"                      # the network (notebooks 01-02): slots, qualified, products, ...
STAGE1_DIR = "runs/<network>/stage1"   # <sample_id>.{slots,links,suppliers}.csv.gz: the networks of each sample (runs)
STAGE1_OUT = STAGE1_DIR                # samples.csv, networks.csv, params.csv, samples_dev.csv (results)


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
    from stresstest import netgen as ng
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
    from stresstest import netgen as ng
    return ng.read_network_tables(stage1_prefix(sample_id), network_ids)


def verify_stage1_sample(job):
    """Regenerate the networks of one stage-1 sample from its ids and seed and compare them with the saved ones
    (picklable). job: dict(slots, links, k, j, P_star). Returns dict(sample_id, networks, identical)."""
    from stresstest import netgen as ng
    sid = sample_id(job["k"], job["j"])
    new = rebuild_networks(job["slots"], job["links"], job["k"], job["j"], job["P_star"])
    disk = load_stage1(sid)
    return dict(sample_id=sid, networks=len(new),
                identical=sum(nid in disk and ng.same_network(n, disk[nid]) for nid, n in new.items()))


MATCH_TOL = (0.10, 0.20)   # tolerances (percentile points / 100) of the stage-1 match check (notebook 04)


def stage1_match(job):
    """Evaluation of a stage-1 sample against the full network (picklable): how close the visible suppliers' feature
    percentiles are to their percentiles in the full network, from the visible products alone and as the mean over the
    sample's saved networks at P*. job: dict(slots, links, sample_id, products (list), XF: DataFrame of the full
    network's feature percentiles indexed by supplier)."""
    from stresstest import netgen as ng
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
    from stresstest import netgen as ng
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
    from stresstest import netgen as ng
    net, _, prm = fit_sample(slots, links, k, j, strategy)
    sid = sample_id(k, j, strategy)
    return {network_id(sid, r): ng.grow_network(net, prm, sample_seed(k, j, strategy), r, P_star)
            for r in (range(GEN_R) if rs is None else rs)}


# ----------------------------------------------------------------------------------------------------------------
# scenarios and the ground truth (notebook 06)
#   scenario level 1   T53_D04                    disruption start week t0 = 53, duration T_d = 4 weeks
#   scenario level 2   T53_D04 | full | Murata    level 1 + network + disrupted supplier
#   replication        q = 0 .. GT_REPS - 1       seed run_seed(network_id, q): the same for the undisrupted run, every
#                                                 supplier and every level-1 scenario of the network (common random
#                                                 numbers); it draws the demand and the transit times
# ----------------------------------------------------------------------------------------------------------------
GT_STARTS = tuple(range(53, 63))        # disruption start weeks t0 = 53 .. 62
GT_DURATIONS = tuple(range(4, 13))      # disruption durations T_d = 4 .. 12 weeks
GT_REPS = 100                           # replications (seeds) per level-2 scenario
GT_NETWORK = "full"                     # network id of the full network (the ground truth)
GT_DIR = "runs/<network>/ground_truth"  # <network_id>_q007.{runs,base}.csv.gz, one pair per replication (not pushed)
GT_OUT = "results/<network>/ground_truth"          # validation tables, figures and the ground-truth impacts (pushed)
GT_DETAIL_REPS = 5                      # replications whose undisrupted run is traced in detail (validation)
SIM_MODEL = "backup capacity shared"    # model label written with every replication: change it when the simulator
                                        # changes, so that replications of another model are refused


def scenario_l1(t0, td):
    return f"T{t0}_D{td:02d}"


SCENARIOS_L1 = pd.DataFrame([dict(scenario_l1=scenario_l1(t0, td), t0=t0, duration=td)
                             for t0 in GT_STARTS for td in GT_DURATIONS])


def run_seed(nid, q):
    """Seed of replication q in network nid (shared by its undisrupted run, every supplier and every scenario)."""
    return _seed(4, int.from_bytes(nid.encode(), "big"), q)


def full_network(slots, links):
    """The full network (every collected product) as an mrp_sim.Network, through the generator's conversion, as the
    generated networks are."""
    from stresstest import netgen as ng
    full, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
    return ng.to_mrp(full)[0]


def scenario_settings(net):
    """Settings of a network: one horizon for every level-1 scenario, from the latest start, the longest duration and
    the network's longest lead time (active or backup), plus AFTER weeks."""
    L = net.link_L[net.active_link].max()
    fb = net.fast_backup[net.fast_backup >= 0]
    if len(fb):
        L = max(L, net.link_L[fb].max())
    return replace(SCEN, warmup=WARMUP, T=int(max(GT_STARTS) + max(GT_DURATIONS) + L + AFTER))


def active_suppliers(net):
    """Suppliers that are the active supplier of at least one material (only these can cause a loss)."""
    return np.flatnonzero(np.bincount(net.link_s[net.active_link], minlength=net.shape[2]) > 0)


def gt_paths(nid, q):
    return f"{GT_DIR}/{nid}_q{q:03d}.runs.csv.gz", f"{GT_DIR}/{nid}_q{q:03d}.base.csv.gz"


def _write_gz(df, path):
    import gzip
    import os
    with gzip.GzipFile(path + ".tmp", "wb", mtime=0) as fh:
        fh.write(df.to_csv(index=False, float_format="%.17g").encode())
    os.replace(path + ".tmp", path)


def replication(job):
    """Replication q of a network (picklable), unless its files exist: the undisrupted run, then every active supplier
    disrupted under every level-1 scenario, all with seed run_seed(nid, q). job: dict(net, nid, q). Writes
    <nid>_q<q>.base.csv.gz (the undisrupted run, week by week: demand, lost sales, fill rate) and
    <nid>_q<q>.runs.csv.gz (one row per (scenario, supplier): lost sales of both runs, impact y and the other
    measures). Returns (nid, q, seconds)."""
    import os
    net, nid, q = job["net"], job["nid"], job["q"]
    runs_path, base_path = gt_paths(nid, q)
    if os.path.exists(runs_path) and os.path.exists(base_path):
        b = pd.read_csv(base_path, nrows=1)
        st = scenario_settings(net)
        same = "model" in b and b.model.iloc[0] == SIM_MODEL and b.z.iloc[0] == st.z and b.cap_factor.iloc[0] == st.cap_factor
        if not same:
            raise RuntimeError(f"{base_path} was simulated with other settings: delete {GT_DIR} and run again")
        return nid, q, 0.0
    t_ = time.time()
    st = scenario_settings(net)
    demand = exp_demand(net, nid)
    seed = run_seed(nid, q)
    draws = ms._draws(net, demand, st, seed)
    base = ms.simulate(net, demand, st, None, seed, draws=draws)
    weekly = pd.DataFrame(dict(network_id=nid, q=q, seed=seed, model=SIM_MODEL, z=st.z, cap_factor=st.cap_factor,
                               week=np.arange(st.T), demand=draws[0][:, :st.T].sum(0), lost=base["LS_t"], FR=base["FR"]))
    rows = []
    for s in active_suppliers(net):
        for sc in SCENARIOS_L1.itertuples():
            dis = ms.Disruption(int(s), int(sc.t0), int(sc.duration), SEVERITY)
            r = ms.simulate(net, demand, st, dis, seed, draws=draws)
            rows.append(dict(scenario_l1=sc.scenario_l1, t0=sc.t0, duration=sc.duration, network_id=nid,
                             supplier=net.suppliers[s], q=q, seed=seed, LS0=base["LS"], LS=r["LS"],
                             **ms.measures(net, st, dis, base, r)))
    os.makedirs(GT_DIR, exist_ok=True)
    _write_gz(weekly, base_path)
    _write_gz(pd.DataFrame(rows), runs_path)
    return nid, q, time.time() - t_


def rerun(net, nid, q, supplier, t0, duration):
    """One disrupted run again from its ids alone: its impact y (for the reproducibility check)."""
    st = scenario_settings(net)
    demand = exp_demand(net, nid)
    seed = run_seed(nid, q)
    m, _, _ = ms.paired(net, demand, st, ms.Disruption(net.suppliers.index(supplier), t0, duration, SEVERITY), seed)
    return m["y"]


def mser(series, batch=5):
    """MSER-5 truncation point (weeks) of a series (White 1997): batch means of `batch` weeks; the d batches dropped
    minimise sum_{i>d} (b_i - mean)^2 / (n - d)^2, d <= n/2."""
    n = len(series) // batch
    b = np.asarray(series[:n * batch]).reshape(n, batch).mean(1)
    crit = np.array([((b[k:] - b[k:].mean()) ** 2).sum() / (n - k) ** 2 for k in range(n // 2 + 1)])
    return int(np.argmin(crit)) * batch


def baseline_detail(job):
    """The undisrupted run of replication q in detail (picklable), after the warm-up, for the validation of the model.
    job: dict(net, nid, q). Returns dict of DataFrames:
      materials  per material: mean requirement d, safety stock SS, lead time L, mean on-hand / SS, smallest on-hand,
                 share of weeks the material is short (stock before production < requirement), orders / consumption
      suppliers  per supplier: capacity (shared by active and backup orders), utilisation = shipped / capacity, share of weeks at
                 capacity
      products   per product: fill rate (sold / due)
      flow       per run: conservation of material: the receipts implied by the stock against the shipments
                 arriving after their drawn transit times (largest gap, in units)."""
    net, nid, q = job["net"], job["nid"], job["q"]
    st = scenario_settings(net)
    demand = ms.Demand.equal(net.shape[0])
    seed = run_seed(nid, q)
    r = ms.simulate(net, demand, st, None, seed, trace=True)
    P, M, S, K = net.shape
    W, T = st.warmup, st.T
    d = net.qT @ demand.mean()
    SS = ms.safety_stock(net, demand, st, d)
    L = net.link_L[net.active_link]
    cons = np.asarray(net.qT @ r["Y"]).T                          # T x M: consumed in production
    need = np.asarray(net.qT @ r["due"]).T                        # T x M: required by the demand due
    oh = r["oh"]                                                  # T x M: on hand at the end of the week
    before = oh + cons                                            # on hand before production (after receipts)
    received = np.diff(np.vstack([SS, oh]), axis=0) + cons        # receipts: stock change + consumption
    sl = slice(W, T)
    mat = pd.DataFrame(dict(
        material=net.materials, supplier=[net.suppliers[s] for s in net.link_s[net.active_link]], d=d, SS=SS, L=L,
        oh_over_SS=oh[sl].mean(0) / np.maximum(SS, 1e-12), oh_min=oh[sl].min(0),
        short_weeks=(before[sl] < need[sl] - 1e-9).mean(0),
        orders_over_consumption=r["order"][sl].sum(0) / np.maximum(cons[sl].sum(0), 1e-12)))
    cap = ms.capacities(net, d, st.cap_factor)
    ship_s = np.zeros((T, S))
    np.add.at(ship_s.T, net.link_pool, r["ship"].T)
    own = np.bincount(net.link_s[net.active_link], weights=d, minlength=S) > 0
    sup = pd.DataFrame(dict(supplier=net.suppliers, capacity=cap, active=own,
                            utilisation=ship_s[sl].mean(0) / np.maximum(cap, 1e-12),
                            at_capacity=(ship_s[sl] >= cap - 1e-6).mean(0)))
    sup = sup[sup.capacity > 0]
    prod = pd.DataFrame(dict(product=net.products, FR=r["Y"][:, sl].sum(1) / np.maximum(r["due"][:, sl].sum(1), 1e-12)))
    # conservation: the receipts implied by the stock (change + consumption) must equal the shipments arriving, each
    # after its own drawn transit time, plus the initial pipeline (one mean shipment in each of the first L weeks)
    z = ms._draws(net, demand, st, seed)[1]
    arrive = np.zeros((T + 2 * int(net.link_L.max()) + 2, M))
    arrive[:int(L.max())] += np.where(np.arange(int(L.max()))[:, None] < L[None, :], d[None, :], 0.0)
    for t in range(T):
        go = r["ship"][t] > 0
        tt = t + np.maximum(1, np.rint(net.link_L[go] + st.lt_cv * net.link_L[go] * z[t, go])).astype(int)
        np.add.at(arrive, (tt, net.link_m[go]), r["ship"][t, go])
    gap = np.abs(arrive[:T] - received)
    flow = pd.DataFrame([dict(shipped=float(r["ship"].sum()), received=float(received.sum()),
                              arrival_gap=float(gap.max()), arrival_gap_rel=float(gap.sum() / received.sum()),
                              received_min=float(received.min()), oh_min=float(oh.min()))])
    for df in (mat, sup, prod, flow):
        df.insert(0, "q", q)
    return dict(materials=mat, suppliers=sup, products=prod, flow=flow)


GT_TRACE = (("Murata", "T53_D08"), ("Bourns", "T53_D08"), ("Texas Instruments", "T53_D08"))   # traced disruptions
GT_TRACE_DIR = f"{GT_DIR}/traces"       # <network_id>_q007.{materials,suppliers,products,measures}.csv.gz (not pushed)


def trace_paths(nid, q):
    return {k: f"{GT_TRACE_DIR}/{nid}_q{q:03d}.{k}.csv.gz" for k in ("materials", "suppliers", "products", "measures")}


def trace_replication(job):
    """Week-by-week traces of replication q (picklable), for the verification (notebook 07), unless they exist: the
    undisrupted run (run 'base') and the disruptions of GT_TRACE (run '<scenario_l1>|<supplier>'), same seed as the
    ground truth. Writes:
      materials  per run, week and material (base: every material; a disruption: the disrupted supplier's materials):
                 on hand at the end of the week, order, orders to the active supplier and to the backup, consumption
      suppliers  per run, week and supplier: shipped, backlog
      products   per run, week and product: demand due, made
      measures   per disrupted run: the measures of mrp_sim.measures (y, TTS, FRT, backup units, ...)
    job: dict(net, nid, q). Returns (nid, q)."""
    import os
    net, nid, q = job["net"], job["nid"], job["q"]
    paths = trace_paths(nid, q)
    if all(os.path.exists(p) for p in paths.values()):
        return nid, q
    st = scenario_settings(net)
    demand = ms.Demand.equal(net.shape[0])
    seed = run_seed(nid, q)
    draws = ms._draws(net, demand, st, seed)
    P, M, S, K = net.shape
    weeks = np.arange(st.T)
    act_s = net.link_s[net.active_link]
    bk = np.where(net.fast_backup >= 0, net.fast_backup, 0)
    sc1 = SCENARIOS_L1.set_index("scenario_l1")
    runs = [("base", None, np.arange(M))]
    for supplier, l1 in GT_TRACE:
        s = net.suppliers.index(supplier)
        runs.append((f"{l1}|{supplier}", ms.Disruption(s, int(sc1.loc[l1, "t0"]), int(sc1.loc[l1, "duration"]), SEVERITY),
                     np.flatnonzero(act_s == s)))
    mats, sups, prods, meas = [], [], [], []
    base = None
    for run, dis, mi in runs:
        r = ms.simulate(net, demand, st, dis, seed, trace=True, draws=draws)
        if dis is None:
            base = r
        else:
            meas.append(dict(run=run, seed=seed, **ms.measures(net, st, dis, base, r)))
        cons = np.asarray(net.qT @ r["Y"]).T
        mats.append(pd.DataFrame(dict(
            run=run, week=np.repeat(weeks, len(mi)), material=np.tile(np.array(net.materials)[mi], st.T),
            on_hand=r["oh"][:, mi].ravel(), order=r["order"][:, mi].ravel(),
            to_active=r["new"][:, net.active_link[mi]].ravel(),
            to_backup=np.where(net.fast_backup[mi] >= 0, r["new"][:, bk[mi]], 0.0).ravel(),
            consumption=cons[:, mi].ravel())))
        ship_s, back_s = np.zeros((st.T, S)), np.zeros((st.T, S))
        np.add.at(ship_s.T, net.link_pool, r["ship"].T)
        np.add.at(back_s.T, net.link_pool, r["backlog"].T)
        sups.append(pd.DataFrame(dict(run=run, week=np.repeat(weeks, S), supplier=np.tile(net.suppliers, st.T),
                                      shipped=ship_s.ravel(), backlog=back_s.ravel())))
        prods.append(pd.DataFrame(dict(run=run, week=np.repeat(weeks, P), product=np.tile(net.products, st.T),
                                       due=r["due"].T.ravel(), made=r["Y"].T.ravel())))
    os.makedirs(GT_TRACE_DIR, exist_ok=True)
    for key, parts in (("materials", mats), ("suppliers", sups), ("products", prods), ("measures", [pd.DataFrame(meas)])):
        df = pd.concat(parts, ignore_index=True)
        df.insert(1, "q", q)
        df.insert(1, "network_id", nid)
        df["model"] = SIM_MODEL
        _write_gz(df, paths[key])
    return nid, q


# ----------------------------------------------------------------------------------------------------------------
# the experiment (notebook 09): for each sample, the benchmark and the proposed approach, scored against the ground truth
#   networks     k20_s07_obs (observed subnetwork: the benchmark), k20_s07_r00 .. r19 (generated networks, stage 1),
#                full (the full network, ground truth)
#   replication  q of a network: seed run_seed(network_id, q) and level-1 scenario scenario_of(network_id, q), the same
#                for the undisrupted run and every supplier of the network (common random numbers)
#   scenario     each network has a fixed random order of the level-1 scenarios in blocks: q = 0 .. S-1 covers every
#                scenario once, q = S .. 2S-1 again, ...; the benchmark (S x EXP_PER_SCENARIO runs per supplier) covers
#                each exactly EXP_PER_SCENARIO times
#   block        the procedure's unit: block b of an item = its S runs q = bS .. (b+1)S - 1 (every scenario once); the
#                item's value for block b is their mean impact, so every item sees every scenario equally often
# Every simulated run is written with these ids (EXP_DIR/<sample_id>.runs.csv.gz) and can be simulated again from them
# alone (rerun_experiment), for the verification.
# ----------------------------------------------------------------------------------------------------------------
EXP_SCENARIOS = tuple(scenario_l1(53, td) for td in GT_DURATIONS)   # level-1 scenarios of the experiment: start week
                                        # 53 (the ranking hardly depends on it: notebook 07), every duration 4-12
EXP_PER_SCENARIO = 30                   # benchmark: runs per supplier and level-1 scenario
EXP_BUDGET_SHARE = 0.05                 # procedure budget: this share of simulating every item EXP_PER_SCENARIO blocks
EXP_TOP_SHARE = 0.2                     # the procedure focuses on the top 20% of the observed suppliers
EXP_TAU = 4.0                          # acceptance threshold tau of the procedure: set from notebook 08 (development
                                        # samples) before the experiment is run; None refuses to run the experiment
DEV_DRAWS = range(50, 55)               # development draws j = 50..54 (all k): used only to choose tau, never reported
TAU_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)   # tau values compared on the development samples
EXP_DIR = "runs/<network>/experiment"   # <sample_id>.{runs,scores,items,new}.csv.gz per sample (not pushed)
DEV_DIR = "runs/<network>/experiment_dev"   # <sample_id>.{runs,tau}.csv.gz per development sample (not pushed)
DEV_SAMPLES = f"{STAGE1_OUT}/samples_dev.csv"   # stage-1 metadata of the development samples (pushed)
EXP_OUT = "results/<network>/experiment"           # results of notebook 09 (pushed)


def observed_network_id(sid):
    return f"{sid}_obs"


def parse_network_id(nid):
    """'full' -> (None, None, None); 'k20_s07_obs' -> (20, 7, 'obs'); 'k20_s07_r13' -> (20, 7, 13)."""
    if nid == GT_NETWORK:
        return None, None, None
    k, j, part = nid.split("_")
    return int(k[1:]), int(j[1:]), part if part == "obs" else int(part[1:])


def scenario_of(nid, q, scenarios=EXP_SCENARIOS):
    """Level-1 scenario of replication q of network nid: block q // S is a random order of the S scenarios, seeded by
    (network, block), so every block of S replications covers each scenario once."""
    S = len(scenarios)
    b, r = divmod(int(q), S)
    perm = np.random.default_rng(_seed(5, int.from_bytes(nid.encode(), "big"), b)).permutation(S)
    return scenarios[perm[r]]


def experiment_networks(slots, links, k, j, P_star):
    """The netgen networks of a sample by network id: the observed subnetwork and the R generated networks (read from
    the stage-1 data, or rebuilt from their seeds when the files are missing)."""
    import os
    from stresstest import netgen as ng
    sid = sample_id(k, j)
    obs, _ = ng.build_network(slots, links, sample_products(slots, k, j))
    if os.path.exists(f"{stage1_prefix(sid)}.slots.csv.gz"):
        gen = load_stage1(sid)
    else:
        gen = rebuild_networks(slots, links, k, j, P_star)
    return obs, gen


class ExpOracle:
    """Impact of disrupting supplier s of network g in block b (surrogate.Budget calls it with j = b): the mean impact
    of its S runs q = bS .. (b+1)S - 1, which cover every level-1 scenario once (scenario_of), each with the seed of
    (network, q). Every run is recorded with its ids in rows."""

    def __init__(self, sid, nids, nets, scenarios=EXP_SCENARIOS, cache=None):
        self.sid, self.nids, self.nets, self.scenarios = sid, list(nids), list(nets), tuple(scenarios)
        self.cache = cache or {}                  # {(network id, supplier name, block): impact} of an earlier run
        self.cached = 0                           # blocks answered from the cache instead of simulated
        self.dem = [exp_demand(n, i) for n, i in zip(self.nets, self.nids)]
        self.st = [scenario_settings(n) for n in self.nets]
        self.sc = SCENARIOS_L1.set_index("scenario_l1")
        self._base, self._y = {}, {}
        self.rows = []
        self.seconds = 0.0                        # time spent simulating (the rest of the procedure: the models)

    def __call__(self, g, s, b):
        if (g, s, b) in self._y:                  # asked again (the copy of the budget of another tau): the same block
            return self._y[(g, s, b)]
        key = (self.nids[g], self.nets[g].suppliers[int(s)], int(b))
        if key in self.cache:                     # the same block of an earlier run: its impact, not simulated again
            self.cached += 1
            self._y[(g, s, b)] = self.cache[key]
            return self.cache[key]
        nid, net, dem, st = self.nids[g], self.nets[g], self.dem[g], self.st[g]
        t_ = time.time()
        S = len(self.scenarios)
        ys = []
        for q in range(int(b) * S, (int(b) + 1) * S):
            seed = run_seed(nid, q)
            l1 = scenario_of(nid, q, self.scenarios)
            t0, td = int(self.sc.loc[l1, "t0"]), int(self.sc.loc[l1, "duration"])
            draws = ms._draws(net, dem, st, seed)
            if (g, q) not in self._base:
                self._base[(g, q)] = ms.simulate(net, dem, st, None, seed, draws=draws)["LS"]
            LS = ms.simulate(net, dem, st, ms.Disruption(int(s), t0, td, SEVERITY), seed, draws=draws)["LS"]
            ys.append(LS - self._base[(g, q)])
            self.rows.append(dict(sample_id=self.sid, network_id=nid, supplier=net.suppliers[int(s)], scenario_l1=l1,
                                  t0=t0, duration=td, q=q, block=int(b), seed=seed, LS0=self._base[(g, q)], LS=LS,
                                  y=ys[-1]))
        y = float(np.mean(ys))
        self._y[(g, s, b)] = y
        self.seconds += time.time() - t_
        return y


def procedure_items(nets_ng, observed):
    """Items of the procedure: every active supplier of every generated network, with its percentile features within
    its network. Returns (mrp networks, items table: g, s, name, observed, network_id; feature matrix X)."""
    from stresstest import netgen as ng
    from stresstest import surrogate as sg
    mnets, rows, Xs = [], [], []
    obs = set(observed)
    for g, (nid, gn) in enumerate(nets_ng.items()):
        mnet = ng.to_mrp(gn)[0]
        sup = active_suppliers(mnet)
        F = sg.supplier_features(mnet, exp_demand(mnet, nid), scenario_settings(mnet), sup)
        mnets.append(mnet)
        Xs.append(sg.percentiles(F))
        rows.append(pd.DataFrame(dict(g=g, s=sup, name=F.supplier.to_numpy(), network_id=nid,
                                      observed=[n in obs for n in F.supplier])))
    return mnets, pd.concat(rows, ignore_index=True), np.vstack(Xs)


def _benchmark_runs(sid, nid, net, names, scenarios, per_scenario):
    """Benchmark: every named supplier of the observed subnetwork, replications q = 0 .. S x per_scenario - 1."""
    st, dem = scenario_settings(net), exp_demand(net, nid)
    sc = SCENARIOS_L1.set_index("scenario_l1")
    idx = {s: i for i, s in enumerate(net.suppliers)}
    rows = []
    for q in range(len(scenarios) * per_scenario):
        seed = run_seed(nid, q)
        l1 = scenario_of(nid, q, scenarios)
        t0, td = int(sc.loc[l1, "t0"]), int(sc.loc[l1, "duration"])
        draws = ms._draws(net, dem, st, seed)
        LS0 = ms.simulate(net, dem, st, None, seed, draws=draws)["LS"]
        for name in names:
            LS = ms.simulate(net, dem, st, ms.Disruption(idx[name], t0, td, SEVERITY), seed, draws=draws)["LS"]
            rows.append(dict(sample_id=sid, network_id=nid, supplier=name, scenario_l1=l1, t0=t0, duration=td, q=q,
                             seed=seed, LS0=LS0, LS=LS, y=LS - LS0, phase="benchmark"))
    return rows


def procedure_budget(n_items, per_scenario=None, share=None):
    """Budget of the procedure in blocks (S runs each): share of simulating every item per_scenario blocks (defaults:
    EXP_PER_SCENARIO and EXP_BUDGET_SHARE, read when called)."""
    per_scenario = EXP_PER_SCENARIO if per_scenario is None else per_scenario
    share = EXP_BUDGET_SHARE if share is None else share
    return int(math.ceil(share * n_items * per_scenario))


def _host():
    """The machine a run was timed on: name, processor, logical CPUs."""
    import os
    import platform
    return f"{platform.node()} | {platform.processor() or platform.machine()} | {os.cpu_count()} CPUs"


def exp_paths(sid):
    return {k: f"{EXP_DIR}/{sid}.{k}.csv.gz" for k in ("runs", "scores", "items", "new")}


def experiment_sample(job):
    """The experiment for one sample (picklable), unless its files exist. job: dict(slots, links, k, j, P_star,
    samples: samples.csv as a DataFrame (for the larger samples of the same draw), scenarios, per_scenario).
      1. benchmark: every observed active supplier of the observed subnetwork, S x per_scenario replications;
      2. the procedure (surrogate.run_procedure) on the R generated networks, budget B = procedure_budget blocks
         (S runs each, every scenario once); M = the top EXP_TOP_SHARE of the observed suppliers;
      3. newly visible suppliers: for every larger sample k' of the same draw j and for the full network, the frozen
         surrogate predicts the suppliers observed there but not here, from their features (generated networks of
         (k', j); the full network itself), without simulation.
    Writes EXP_DIR/<sample_id>.{runs,scores,items,new}.csv.gz. Returns (sample_id, seconds)."""
    import os
    from stresstest import netgen as ng
    from stresstest import surrogate as sg
    k, j = job["k"], job["j"]
    scen, per = tuple(job.get("scenarios", EXP_SCENARIOS)), job.get("per_scenario", EXP_PER_SCENARIO)
    tau = job.get("tau", EXP_TAU)
    if tau is None:
        raise ValueError("EXP_TAU is not set: choose it on the development samples (notebook 08)")
    sid = sample_id(k, j)
    paths = exp_paths(sid)
    if all(os.path.exists(p) for p in paths.values()):
        return sid, 0.0
    t_ = time.time()
    slots, links = job["slots"], job["links"]
    obs_ng, gen_ng = experiment_networks(slots, links, k, j, job["P_star"])
    observed = sorted(obs_ng.active_all)
    obs_mrp = ng.to_mrp(obs_ng)[0]
    # 1. benchmark
    t1 = time.time()
    rows = _benchmark_runs(sid, observed_network_id(sid), obs_mrp, observed, scen, per)
    sec_bench = time.time() - t1
    bench = pd.DataFrame(rows).groupby("supplier").y.agg(["mean", "size"])
    # 2. the procedure
    t1 = time.time()
    mnets, items, X = procedure_items(gen_ng, observed)
    B = procedure_budget(len(items), per)
    oracle = ExpOracle(sid, list(gen_ng), mnets, scen)
    cfg = sg.ProcSettings(M=int(math.ceil(EXP_TOP_SHARE * len(observed))), tau=float(tau))
    res = sg.run_procedure(oracle, items, X, B, cfg, seed=_seed(6, k, j))
    sec_proc = time.time() - t1
    budget_phase = {(oracle.nids[g], mnets[g].suppliers[s], q): ph
                    for (g, s, q), ph in res.get("phase_of", {}).items()}
    proc_rows = pd.DataFrame(oracle.rows)
    proc_rows["phase"] = [budget_phase.get((r.network_id, r.supplier, r.block), "") for r in proc_rows.itertuples()]
    runs = pd.concat([pd.DataFrame(rows), proc_rows], ignore_index=True)
    runs.insert(0, "model", SIM_MODEL)
    scores = pd.DataFrame(dict(supplier=observed)).assign(
        benchmark=bench["mean"].reindex(observed).to_numpy(), benchmark_runs=bench["size"].reindex(observed).to_numpy(),
        procedure=res["scores"].reindex(observed).to_numpy())
    scores.insert(0, "sample_id", sid)
    scores.insert(1, "k", k)
    scores.insert(2, "j", j)
    scores["procedure_runs_total"] = res["used"] * len(scen)
    scores["procedure_budget_runs"] = B * len(scen)
    scores["items"] = len(items)
    scores["accepted"] = res["n_accepted"]
    scores["procedure_trusted_items"] = res["n_trusted"].reindex(observed).to_numpy()
    scores["full_simulation_runs"] = len(items) * len(scen) * per
    it = res["items"].drop(columns=["g", "s"]).assign(sample_id=sid)
    # 3. newly visible suppliers
    t1 = time.time()
    new_df = _new_suppliers(slots, links, job["samples"], k, j, observed, res["frozen"], cfg)
    scores = scores.assign(seconds_benchmark=sec_bench, seconds_procedure=sec_proc,
                           seconds_procedure_simulation=oracle.seconds,
                           seconds_procedure_models=sec_proc - oracle.seconds, seconds_new=time.time() - t1,
                           host=_host())
    os.makedirs(EXP_DIR, exist_ok=True)
    for key, df in (("runs", runs), ("scores", scores), ("items", it), ("new", new_df)):
        _write_gz(df, paths[key])
    return sid, time.time() - t_


def _new_suppliers(slots, links, samples, k, j, observed, frozen, cfg, R=None):
    """Step 3 of a sample: for every larger sample k' of draw j and for the full network, the frozen surrogate
    predicts the suppliers visible there but not among observed, from their features in the generated networks of
    (k', j) (the first R of them if R is set) or in the full network itself, without simulation."""
    from stresstest import netgen as ng
    from stresstest import surrogate as sg
    sid = sample_id(k, j)
    new_rows = []
    targets = [(int(r_.k), r_.sample_id) for r_ in samples[(samples.j == j) & (samples.k > k)].itertuples()]
    for k2, sid2 in targets + [(None, GT_NETWORK)]:
        if sid2 == GT_NETWORK:
            full_ng, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
            vis = sorted(full_ng.active_all)
            nets2 = {GT_NETWORK: full_ng}
        else:
            obs2, nets2 = experiment_networks(slots, links, k2, j,
                                              int(samples.set_index("sample_id").loc[sid2, "P_star"]))
            vis = sorted(obs2.active_all)
            if R is not None:
                nets2 = dict(list(nets2.items())[:R])
        new = sorted(set(vis) - set(observed))
        if not new:
            continue
        _, it2, X2 = procedure_items(nets2, new)
        pr = sg.predict_frozen(frozen, X2, cfg).assign(name=it2.name.to_numpy(), observed=it2.observed.to_numpy())
        pr = pr[pr.observed].groupby("name").agg(pred=("pred", "mean"), accepted=("accepted", "mean"))
        new_rows.append(pr.reset_index().rename(columns={"name": "supplier"}).assign(
            sample_id=sid, k=k, j=j, k_prime=k2 if k2 is not None else len(slots["product"].unique()), target=sid2))
    return pd.concat(new_rows, ignore_index=True) if new_rows else pd.DataFrame(
        columns=["supplier", "pred", "accepted", "sample_id", "k", "j", "k_prime", "target"])


def rerun_experiment(slots, links, samples, row, scenarios=EXP_SCENARIOS):
    """One run of the experiment again from its ids alone (network_id, supplier, q): its impact y. The scenario and the
    seed are derived from the ids, not read from the row (for the verification)."""
    from stresstest import netgen as ng
    nid = row["network_id"]
    k, j, part = parse_network_id(nid)
    P_star = int(samples.set_index("sample_id").loc[sample_id(k, j), "P_star"])
    obs, gen = experiment_networks(slots, links, k, j, P_star)
    net = ng.to_mrp(obs if part == "obs" else gen[nid])[0]
    q = int(row["q"])
    l1 = scenario_of(nid, q, scenarios)
    sc = SCENARIOS_L1.set_index("scenario_l1").loc[l1]
    st, dem = scenario_settings(net), exp_demand(net, nid)
    m, _, _ = ms.paired(net, dem, st, ms.Disruption(net.suppliers.index(row["supplier"]), int(sc.t0), int(sc.duration),
                                                    SEVERITY), run_seed(nid, q))
    return m["y"]


# ----------------------------------------------------------------------------------------------------------------
# re-prediction as the map grows (run_repredict.py)
#   The main run keeps the scores of the suppliers observed at k when more products are mapped, and predicts only the
#   newly visible suppliers. Here the frozen surrogate of a sample predicts EVERY supplier visible at k' >= k again
#   from its features at k', without simulation. The procedure is the main run's (same ids, seeds and settings), so
#   its blocks are read from the main run's runs file when it is on disk (no simulation), and simulated otherwise.
#   generator "paper": the stage-1 networks. "supplier_first": netgen.grow_supplier_first at the same sizes P*.
# ----------------------------------------------------------------------------------------------------------------
REP_DIR = "runs/<network>/repredict"    # <generator>/<sample_id>.{all,check,runs}.csv.gz (not pushed)
REP_OUT = "report/repredict"            # collected results (pushed)
REP_GENERATORS = ("paper", "supplier_first")


def rep_paths(generator, sid):
    return {k: f"{REP_DIR}/{generator}/{sid}.{k}.csv.gz" for k in ("all", "check")}


def run_cache(path, nids, S=len(EXP_SCENARIOS)):
    """{(network id, supplier, block): impact} from a runs file: the mean of the S runs of each complete block of the
    generated networks nids, taken in the order of q as ExpOracle does (the same floating-point result)."""
    d = pd.read_csv(path, usecols=["network_id", "supplier", "q", "block", "y"])
    d = d[d.network_id.isin(set(nids)) & d.block.notna()].sort_values(["network_id", "supplier", "block", "q"])
    out = {}
    for (nid, sup, b), h in d.groupby(["network_id", "supplier", "block"], sort=False):
        if len(h) == S:
            out[(nid, sup, int(b))] = float(np.mean(h.y.to_numpy()))
    return out


def supplier_first_networks(slots, links, k, j, P_star, R=None):
    """The observed subnetwork of a sample and R networks grown suppliers first (netgen.grow_supplier_first) to
    P_star, with the sample's seed; ids k20_s07_r13sf."""
    from stresstest import netgen as ng
    net, _, prm = fit_sample(slots, links, k, j)
    prm = replace(prm, ibp=ng.fit_ibp(net), sup_ibp=ng.ibp_mle(list(ng.active_incidence(net).values()), k))
    sid = sample_id(k, j)
    return net, {network_id(sid, r) + "sf": ng.grow_network(net, prm, sample_seed(k, j), r, P_star)
                 for r in range(GEN_R if R is None else R)}


def visible_predictions(slots, links, samples, k, j, obs_ng, gen_ng, frozen, cfg, networks_of):
    """The frozen surrogate's prediction of every supplier visible at k' = k, every larger k' of draw j and the full
    network, without simulation, from its percentile features
      gen: in the generated networks of (k', j), mean over the networks (k' = k: the sample's own networks; the full
           network: itself), as the main run does for the newly visible suppliers;
      obs: in the observed subnetwork of the k' products.
    networks_of(k') -> (observed subnetwork, generated networks). One row per (k', supplier): pred_gen, accepted_gen,
    pred_obs, accepted_obs, observed_at_k."""
    from stresstest import netgen as ng
    from stresstest import surrogate as sg
    sid, observed = sample_id(k, j), set(obs_ng.active_all)
    n_all = slots["product"].nunique()
    out = []
    larger = sorted(int(r_.k) for r_ in samples[(samples.j == j) & (samples.k > k)].itertuples())
    for k2 in [k] + larger + [n_all]:
        if k2 == n_all:
            full_ng, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
            vis = sorted(full_ng.active_all)
            sets = {"gen": {GT_NETWORK: full_ng}, "obs": {GT_NETWORK: full_ng}}
        else:
            obs2, gen2 = (obs_ng, gen_ng) if k2 == k else networks_of(k2)
            vis = sorted(obs2.active_all)
            sets = {"gen": gen2, "obs": {observed_network_id(sample_id(k2, j)): obs2}}
        d = pd.DataFrame(dict(sample_id=sid, k=k, j=j, k_prime=k2, supplier=vis,
                              observed_at_k=[v in observed for v in vis]))
        for name, nets in sets.items():
            _, it2, X2 = procedure_items(nets, vis)
            pr = sg.predict_frozen(frozen, X2, cfg).assign(name=it2.name.to_numpy(), observed=it2.observed.to_numpy())
            pr = pr[pr.observed].groupby("name").agg(pred=("pred", "mean"), accepted=("accepted", "mean"))
            d[f"pred_{name}"] = pr.pred.reindex(vis).to_numpy()
            d[f"accepted_{name}"] = pr.accepted.reindex(vis).to_numpy()
        out.append(d)
    return pd.concat(out, ignore_index=True)


def repredict_sample(job):
    """The procedure of one sample again and the prediction of every visible supplier at every k' (picklable), unless
    its files exist. job: dict(slots, links, k, j, samples, generator). Writes REP_DIR/<generator>/<sample_id>.
    {all,check}.csv.gz (and .runs.csv.gz when blocks were simulated). Returns (generator, sample_id, seconds)."""
    import os
    from stresstest import netgen as ng                                                        # noqa: F401
    from stresstest import surrogate as sg
    k, j, gen = job["k"], job["j"], job.get("generator", "paper")
    sid = sample_id(k, j)
    paths = rep_paths(gen, sid)
    if all(os.path.exists(p) for p in paths.values()):
        return gen, sid, 0.0
    t_ = time.time()
    slots, links, samples = job["slots"], job["links"], job["samples"]
    P_of = samples.set_index("sample_id").P_star
    if gen == "paper":
        networks_of = lambda k2: experiment_networks(slots, links, k2, j, int(P_of[sample_id(k2, j)]))       # noqa: E731
    elif gen == "supplier_first":
        networks_of = lambda k2: supplier_first_networks(slots, links, k2, j, int(P_of[sample_id(k2, j)]))   # noqa: E731
    else:
        raise ValueError(gen)
    obs_ng, gen_ng = networks_of(k)
    observed = sorted(obs_ng.active_all)
    mnets, items, X = procedure_items(gen_ng, observed)
    B = procedure_budget(len(items))
    src = exp_paths(sid)["runs"]
    cache = run_cache(src, list(gen_ng)) if gen == "paper" and os.path.exists(src) else {}
    oracle = ExpOracle(sid, list(gen_ng), mnets, EXP_SCENARIOS, cache=cache)
    cfg = sg.ProcSettings(M=int(math.ceil(EXP_TOP_SHARE * len(observed))), tau=float(EXP_TAU))
    res = sg.run_procedure(oracle, items, X, B, cfg, seed=_seed(6, k, j))
    sec_proc = time.time() - t_
    allp = visible_predictions(slots, links, samples, k, j, obs_ng, gen_ng, res["frozen"], cfg, networks_of)
    allp.insert(0, "generator", gen)
    check = pd.DataFrame(dict(generator=gen, sample_id=sid, k=k, j=j, supplier=observed,
                              procedure=res["scores"].reindex(observed).to_numpy())).assign(
        blocks_used=res["used"], blocks_cached=oracle.cached, blocks_simulated=len(oracle.rows) // len(EXP_SCENARIOS),
        budget_blocks=B, items=len(items), accepted=res["n_accepted"], seconds_procedure=sec_proc,
        seconds_simulation=oracle.seconds, seconds=time.time() - t_, host=_host())
    os.makedirs(os.path.dirname(paths["all"]), exist_ok=True)
    if oracle.rows:
        _write_gz(pd.DataFrame(oracle.rows), paths["all"].replace(".all.", ".runs."))
    _write_gz(allp, paths["all"])
    _write_gz(check, paths["check"])
    return gen, sid, time.time() - t_


# ----------------------------------------------------------------------------------------------------------------
# development samples: choosing tau (notebook 08)
# ----------------------------------------------------------------------------------------------------------------
def dev_stage1_job(slots, links, k, j):
    """The stage-1 job (netgen.run_stop, as notebook 04) of development sample (k, j): writes its networks."""
    return dict(slots=slots, links=links, prods=sample_products(slots, k, j), R=GEN_R, seed=sample_seed(k, j),
                n_rep=GEN_N_REP_EST, reuse_decline=REUSE_DECLINE, reuse=REUSE_FIT, lam=STOP_LAMBDA, p_max=STOP_P_MAX,
                out_prefix=stage1_prefix(sample_id(k, j)))


def dev_paths(sid):
    return {k: f"{DEV_DIR}/{sid}.{k}.csv.gz" for k in ("runs", "tau")}


def dev_sample(job):
    """The procedure on one development sample for every tau of TAU_GRID (picklable), unless its files exist: training
    once, then steps 4-8 for each tau from a copy of its state (surrogate.run_procedure, taus), same budget and seed as
    in the experiment. job: dict(slots, links, k, j, P_star, scenarios, per_scenario). Writes DEV_DIR/<sample_id>.
    {runs,tau}.csv.gz: every run with its ids; per tau and observed supplier: score, and per tau: audit coverage,
    accepted items, runs used. Returns (sample_id, seconds)."""
    import os
    from stresstest import netgen as ng
    from stresstest import surrogate as sg
    k, j = job["k"], job["j"]
    scen, per = tuple(job.get("scenarios", EXP_SCENARIOS)), job.get("per_scenario", EXP_PER_SCENARIO)
    sid = sample_id(k, j)
    paths = dev_paths(sid)
    if all(os.path.exists(p) for p in paths.values()):
        return sid, 0.0
    t_ = time.time()
    obs_ng, gen_ng = experiment_networks(job["slots"], job["links"], k, j, job["P_star"])
    observed = sorted(obs_ng.active_all)
    mnets, items, X = procedure_items(gen_ng, observed)
    B = procedure_budget(len(items), per)
    oracle = ExpOracle(sid, list(gen_ng), mnets, scen)
    cfg = sg.ProcSettings(M=int(math.ceil(EXP_TOP_SHARE * len(observed))))
    res = sg.run_procedure(oracle, items, X, B, cfg, seed=_seed(6, k, j), taus=list(TAU_GRID))
    rows = []
    for tau, r in res.items():
        a = r["audit"]
        for name, score in r["scores"].items():
            rows.append(dict(sample_id=sid, k=k, j=j, tau=tau, supplier=name, score=score, used=r["used"],
                             accepted=r["n_accepted"], items=len(items), audited=len(a),
                             audit_covered=float(a.covered.mean()) if len(a) else np.nan))
    os.makedirs(DEV_DIR, exist_ok=True)
    _write_gz(pd.DataFrame(oracle.rows).assign(model=SIM_MODEL), paths["runs"])
    _write_gz(pd.DataFrame(rows), paths["tau"])
    return sid, time.time() - t_


def network_of_run(slots, links, samples, nid):
    """The netgen network of a run's network id: 'full', 'k20_s07_obs' or 'k20_s07_r13' (stage-1 files, or rebuilt
    from the ids when they are missing). samples: samples.csv (or samples_dev.csv) as a DataFrame."""
    from stresstest import netgen as ng
    if nid == GT_NETWORK:
        return ng.build_network(slots, links, sorted(slots["product"].unique()))[0]
    k, j, part = parse_network_id(nid)
    P_star = int(samples.set_index("sample_id").loc[sample_id(k, j), "P_star"])
    obs, gen = experiment_networks(slots, links, k, j, P_star)
    return obs if part == "obs" else gen[nid]


def trace_run(slots, links, samples, row, scenarios=EXP_SCENARIOS):
    """One stored run simulated again from its ids, week by week (notebook 10). row: network_id, supplier, q and, for
    the full network, scenario_l1 (the ground truth runs every level-1 scenario for every q). For any other network
    the scenario and the seed are derived from (network, q). Returns dict(net: mrp_sim network, settings, disruption,
    scenario_l1, seed, measures, base and disrupted traces)."""
    from stresstest import netgen as ng
    nid, q = row["network_id"], int(row["q"])
    net = ng.to_mrp(network_of_run(slots, links, samples, nid))[0]
    l1 = row["scenario_l1"] if nid == GT_NETWORK else scenario_of(nid, q, scenarios)
    sc = SCENARIOS_L1.set_index("scenario_l1").loc[l1]
    st, dem = scenario_settings(net), ms.Demand.equal(net.shape[0])
    seed = run_seed(nid, q)
    dis = ms.Disruption(net.suppliers.index(row["supplier"]), int(sc.t0), int(sc.duration), SEVERITY)
    m, base, d = ms.paired(net, dem, st, dis, seed, trace=True)
    return dict(net=net, settings=st, demand=dem, disruption=dis, scenario_l1=l1, seed=seed, measures=m, base=base,
                disrupted=d)


# ----------------------------------------------------------------------------------------------------------------
# variants (notebook 13): ablation and sensitivity on the draws VAR_DRAWS (all k), each against the same ground truth
#   even      stage 1 without the surrogate: the same budget spread evenly over the observed items (no acceptance,
#             no prediction of new suppliers)
#   top       the procedure, accepting only items whose interval lies below the top-20% boundary
#   budget2.5, budget10   budget share 2.5% and 10% (main run: 5%)
#   R10       the first 10 of the 20 generated networks
#   start58   the 9 durations starting in week 58 (main run: week 53); the benchmark is simulated again
#   rerun     no change: must reproduce the main run exactly on the same machine (the procedure's path depends on the
#             floating-point results of the machine and library versions; every simulation run does not)
#   seed2     another seed of the procedure (its own random choices): how much the results depend on them
# Every other setting as in the main run (notebook 09), whose results are the reference (variant "main").
# ----------------------------------------------------------------------------------------------------------------
VAR_DRAWS = range(0, 10)
VARIANTS = {
    "even": dict(mode="even"),
    "top": dict(cfg=dict(accept_below_top=True)),
    "budget2.5": dict(budget_share=0.025),
    "budget10": dict(budget_share=0.10),
    "R10": dict(R=10),
    "start58": dict(scenarios=tuple(scenario_l1(58, td) for td in GT_DURATIONS)),
    "rerun": dict(),
    "seed2": dict(seed_key=9),
}
VAR_DIR = "runs/<network>/variants"     # <variant>/<sample_id>.{runs,scores,new}.csv.gz (not pushed)
VAR_OUT = "results/<network>/robustness"             # collected results of the variants (pushed)


def var_paths(variant, sid):
    return {k: f"{VAR_DIR}/{variant}/{sid}.{k}.csv.gz" for k in ("runs", "scores", "new")}


def variant_sample(job):
    """One sample under one variant (picklable), unless its files exist. job: dict(slots, links, k, j, P_star,
    samples, variant). The benchmark is simulated only when the scenarios differ from the main run's (otherwise it is
    the main run's, read in notebook 13). Writes VAR_DIR/<variant>/<sample_id>.{runs,scores,new}.csv.gz; returns
    (variant, sample_id, seconds)."""
    import os
    from stresstest import netgen as ng
    from stresstest import surrogate as sg
    k, j, name = job["k"], job["j"], job["variant"]
    v = VARIANTS[name]
    scen = tuple(v.get("scenarios", EXP_SCENARIOS))
    per, share, R = EXP_PER_SCENARIO, v.get("budget_share", EXP_BUDGET_SHARE), v.get("R", GEN_R)
    sid = sample_id(k, j)
    paths = var_paths(name, sid)
    if all(os.path.exists(p) for p in paths.values()):
        return name, sid, 0.0
    t_ = time.time()
    slots, links = job["slots"], job["links"]
    obs_ng, gen_ng = experiment_networks(slots, links, k, j, job["P_star"])
    gen_ng = dict(list(gen_ng.items())[:R])
    observed = sorted(obs_ng.active_all)
    rows = []
    if scen != tuple(EXP_SCENARIOS):
        rows = _benchmark_runs(sid, observed_network_id(sid), ng.to_mrp(obs_ng)[0], observed, scen, per)
    bench = pd.DataFrame(rows).groupby("supplier").y.mean() if rows else pd.Series(dtype=float)
    mnets, items, X = procedure_items(gen_ng, observed)
    B = procedure_budget(len(items), per, share)
    oracle = ExpOracle(sid, list(gen_ng), mnets, scen)
    if v.get("mode") == "even":
        # the same budget spread evenly over the observed items, in a random order of the items for the remainder
        obs_idx = np.flatnonzero(items.observed.to_numpy(bool))
        order = np.random.default_rng(_seed(8, k, j)).permutation(obs_idx)
        n_b = np.full(len(order), B // len(order))
        n_b[:B % len(order)] += 1
        val = {}
        for i, nb in zip(order, n_b):
            g, s = int(items.g.iloc[i]), int(items.s.iloc[i])
            val[i] = np.mean([oracle(g, s, b) for b in range(nb)]) if nb else np.nan
        score = pd.Series([val[i] for i in obs_idx], index=items.name.to_numpy()[obs_idx]).groupby(level=0).mean()
        used, n_acc, new_df = int(n_b.sum()), 0, pd.DataFrame(
            columns=["supplier", "pred", "accepted", "sample_id", "k", "j", "k_prime", "target"])
        phase = "even"
    else:
        cfg = replace(sg.ProcSettings(M=int(math.ceil(EXP_TOP_SHARE * len(observed))), tau=float(EXP_TAU)),
                      **v.get("cfg", {}))
        res = sg.run_procedure(oracle, items, X, B, cfg, seed=_seed(v.get("seed_key", 6), k, j))
        score, used, n_acc = res["scores"], res["used"], res["n_accepted"]
        new_df = _new_suppliers(slots, links, job["samples"], k, j, observed, res["frozen"], cfg,
                                R=R if R != GEN_R else None)
        phase = "procedure"
    proc_rows = pd.DataFrame(oracle.rows).assign(phase=phase)
    runs = pd.concat([pd.DataFrame(rows).assign(phase="benchmark") if rows else None, proc_rows], ignore_index=True)
    runs.insert(0, "variant", name)
    runs.insert(1, "model", SIM_MODEL)
    scores = pd.DataFrame(dict(supplier=observed)).assign(
        variant=name, sample_id=sid, k=k, j=j, benchmark=bench.reindex(observed).to_numpy(),
        procedure=score.reindex(observed).to_numpy(), procedure_runs_total=used * len(scen),
        procedure_budget_runs=B * len(scen), items=len(items), accepted=n_acc,
        full_simulation_runs=len(items) * len(scen) * per, seconds=time.time() - t_, host=_host())
    os.makedirs(os.path.dirname(paths["runs"]), exist_ok=True)
    for key, df in (("runs", runs), ("scores", scores), ("new", new_df.assign(variant=name))):
        _write_gz(df, paths[key])
    return name, sid, time.time() - t_
