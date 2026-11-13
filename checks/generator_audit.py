"""Audit of the generator against the unmapped products (evaluation only, no simulation).
For each sample: the true unmapped products and the products the generator adds (grown to 86) are compared on
  slots per product; share of slots that reuse an observed material; share of slots whose active supplier is an
  observed supplier; suppliers per product; observed suppliers per product; new suppliers per product.
Draws j < N_DRAWS, R networks.  Writes report/bias/generator_audit.csv.
"""
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import netgen as ng
import experiments as ex

N_DRAWS, R = 4, 4


def product_stats(net, prods, obs_mats, obs_sups):
    rows = []
    for p in prods:
        sl = net.slots[p]
        act = [net.A[m][0] for m, _ in sl if net.A[m]]
        sup = set(act)
        rows.append(dict(slots=len(sl), reuse_obs_mat=np.mean([m in obs_mats for m, _ in sl]),
                         slot_obs_sup=np.mean([s in obs_sups for s in act]) if act else np.nan,
                         spp=len(sup), spp_obs=len(sup & obs_sups), spp_new=len(sup - obs_sups)))
    return pd.DataFrame(rows).mean()


def job(a):
    k, j = a
    slots, links = ng.load_data("data")
    P = slots["product"].nunique()
    obs, _, prm = ex.fit_sample(slots, links, k, j)
    full, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
    om, osup = set(obs.mat_cat), set(obs.active_all)
    hidden = [p for p in full.products if p not in set(obs.products)]
    t = product_stats(full, hidden, om, osup)
    seed = ex.sample_seed(k, j)
    g = pd.concat([product_stats(n, [p for p in n.products if p not in set(obs.products)], om, osup)
                   for n in (ng.grow_network(obs, prm, seed, r, P) for r in range(R))], axis=1).mean(axis=1)
    return pd.concat([t.rename(lambda c: c + "|true"), g.rename(lambda c: c + "|gen")]).to_frame().T.assign(k=k, j=j)


if __name__ == "__main__":
    jobs = [(k, j) for k in range(5, 45, 5) for j in range(N_DRAWS)]
    with Pool(ex.n_jobs()) as pool:
        D = pd.concat(pool.map(job, jobs, chunksize=1), ignore_index=True)
    D.to_csv("report/bias/generator_audit.csv", index=False)
    pd.set_option("display.width", 220)
    M = D.groupby("k").mean().drop(columns="j")
    M.columns = pd.MultiIndex.from_tuples([tuple(c.split("|")) for c in M.columns])
    print(M.round(3).sort_index(axis=1).to_string())
