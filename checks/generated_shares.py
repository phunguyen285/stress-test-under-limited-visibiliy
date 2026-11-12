"""Breadth and load shares of the observed suppliers in the observed subnetwork, the generated networks at P* and
the full network. Regenerates the networks from their ids and seeds (about 20 min on 4 cores; no simulation).
Writes report/bias/generated_shares.csv.gz.   Run from the repository root:  python checks/generated_shares.py
"""
import os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import netgen as ng
import experiments as ex

OUT = "report/bias"


def shares(net, names):
    P = len(net.products)
    W = sum(net.w.values())
    return (np.array([len(net.prods[s]) / P for s in names]), np.array([net.w[s] / W for s in names]))


def job(a):
    k, j, P_star = a
    slots, links = ng.load_data("data")
    obs, _ = ng.build_network(slots, links, ex.sample_products(slots, k, j))
    names = sorted(obs.active_all)
    full, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
    gen = ex.rebuild_networks(slots, links, k, j, P_star)
    g = [shares(n, names) for n in gen.values()]
    bo, wo = shares(obs, names)
    bf, wf = shares(full, names)
    return pd.DataFrame(dict(sample_id=ex.sample_id(k, j), k=k, supplier=names, b_obs=bo, w_obs=wo,
                             b_gen=np.mean([x[0] for x in g], axis=0), w_gen=np.mean([x[1] for x in g], axis=0),
                             b_full=bf, w_full=wf))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    S = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv")
    jobs = sorted(((int(r.k), int(r.j), int(r.P_star)) for r in S.itertuples()), key=lambda a: -a[0])
    parts = []
    with Pool(ex.n_jobs()) as pool:
        for i, d in enumerate(pool.imap_unordered(job, jobs, chunksize=1), 1):
            parts.append(d)
            if i % 20 == 0:
                print(i, "of", len(jobs), flush=True)
    pd.concat(parts, ignore_index=True).sort_values(["k", "sample_id", "supplier"]).to_csv(
        f"{OUT}/generated_shares.csv.gz", index=False)
