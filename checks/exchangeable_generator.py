"""Current generator against the generator with exchangeable material reuse (netgen.fit_ibp), no simulation.
For each sample and each generator: R networks grown to the portfolio size (86) and R at the sample's stopping size.
  per sample : audit of the added products, structural statistics at 86, feature-percentile error at 86 and at P*
  per supplier: breadth share in the observed subnetwork, the generated networks and the full network
Draws j < N_DRAWS.  Writes report/bias/exch_samples.csv and exch_suppliers.csv.gz.
Usage: python checks/exchangeable_generator.py [variant ...]   (default: current ibp)
"""
import sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import netgen as ng
import experiments as ex
from checks.generator_audit import product_stats

N_DRAWS, R = 6, 6
STATS = ["n_suppliers", "n_materials", "repetition", "sup_per_product", "backup_share"]
VARIANTS = sys.argv[1:] or ["current", "ibp"]


def variant_params(name, obs, prm, seed, P):
    """(GenParams, tilt) of a generator variant."""
    if name == "current":
        return prm, None
    if name == "ibp":
        return replace(prm, ibp=ng.fit_ibp(obs)), None
    if name == "supplier-first":
        return replace(prm, ibp=ng.fit_ibp(obs), sup_ibp=ng.ibp_mle(list(ng.active_incidence(obs).values()), len(obs.products))), None
    if name == "supplier-first+reuse":      # and the reuse of mapped materials calibrated on held-out mapped products
        p0 = replace(prm, ibp=ng.fit_ibp(obs), sup_ibp=ng.ibp_mle(list(ng.active_incidence(obs).values()), len(obs.products)))
        return ng.calibrate_heldout(obs, p0, seed, P, parts=("reuse",))[0], None
    if name.startswith("heldout"):          # heldout: all three statistics; heldout-rate etc.: one of them only
        parts = ("reuse", "rate", "unseen") if name == "heldout" else tuple(name.split("-")[1:])
        pv, tilt, _ = ng.calibrate_heldout(obs, replace(prm, ibp=ng.fit_ibp(obs)), seed, P, parts=parts)
        return pv, tilt
    raise ValueError(name)


def job(a):
    k, j, P_star = a
    slots, links = ng.load_data("data")
    P = slots["product"].nunique()
    obs, _, prm = ex.fit_sample(slots, links, k, j)
    full, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
    names = obs.sup_order
    n = len(names)
    om, osup, op = set(obs.mat_cat), set(obs.active_all), set(obs.products)
    fpct = dict(zip(full.sup_order, ng.pct_features(full)))
    T = np.array([fpct[s] for s in names])
    tst = ng.network_stats(full)
    hid = [p for p in full.products if p not in op]
    truth = product_stats(full, hid, om, osup)
    seed = ex.sample_seed(k, j)
    srow, sup = [], []
    base = dict(sample_id=ex.sample_id(k, j), k=k, j=j)
    srow.append(dict(**base, variant="observed only", err86=np.nan,
                     errPs=float(np.abs(ng.pct_features(obs)[:n] - T).max(1).mean()), **{f"audit_{c}": truth[c] for c in truth.index},
                     **{f"true_{c}": tst[c] for c in STATS}))
    for v in VARIANTS:
        pv, tilt = variant_params(v, obs, prm, seed, P)
        big = [ng.grow_network(obs, pv, seed, r, P, tilt) for r in range(R)]
        small = [ng.grow_network(obs, pv, seed, r, P_star, tilt) for r in range(R)]
        aud = pd.concat([product_stats(g, [p for p in g.products if p not in op], om, osup) for g in big], axis=1).mean(1)
        st = pd.DataFrame([ng.network_stats(g) for g in big])[STATS].median()
        e86 = np.abs(np.mean([ng.pct_features(g)[:n] for g in big], axis=0) - T).max(1)
        ePs = np.abs(np.mean([ng.pct_features(g)[:n] for g in small], axis=0) - T).max(1)
        srow.append(dict(**base, variant=v, err86=float(e86.mean()), errPs=float(ePs.mean()),
                         **{f"audit_{c}": aud[c] for c in aud.index},
                         **{f"rel_{c}": abs(st[c] - tst[c]) / tst[c] for c in STATS}, **{f"gen_{c}": st[c] for c in STATS}))
        act = [s for s in names if s in osup]
        sup.append(pd.DataFrame(dict(
            **base, variant=v, supplier=act, x=[len(obs.prods[s]) for s in act], b_full=[len(full.prods[s]) for s in act],
            b_gen86=np.mean([[len(g.prods[s]) for s in act] for g in big], axis=0),
            b_genPs=np.mean([[len(g.prods[s]) for s in act] for g in small], axis=0), P_star=P_star,
            pe86=[e86[names.index(s)] for s in act], pePs=[ePs[names.index(s)] for s in act])))
    return pd.DataFrame(srow), pd.concat(sup, ignore_index=True)


if __name__ == "__main__":
    S = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv")
    S = S[S.j < N_DRAWS]
    jobs = sorted(((int(r.k), int(r.j), int(r.P_star)) for r in S.itertuples()), key=lambda a: -a[0])
    with Pool(ex.n_jobs()) as pool:
        res = pool.map(job, jobs, chunksize=1)
    tag = "" if VARIANTS == ["current", "ibp"] else "_" + "_".join(v.replace("+", "") for v in VARIANTS)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(f"report/bias/exch_samples{tag}.csv", index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(f"report/bias/exch_suppliers{tag}.csv.gz", index=False)
