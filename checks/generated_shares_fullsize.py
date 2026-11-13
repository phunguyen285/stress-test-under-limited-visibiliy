"""As generated_shares.py, but the generated networks are grown to the portfolio size (86 products) instead of the
stopping size P*: does a larger generated network tell better which observed suppliers are overrated?
Draws j < N_DRAWS, R networks per sample.  Writes report/bias/generated_shares_fullsize.csv.gz.
"""
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import netgen as ng
import experiments as ex
from checks.generated_shares import shares

N_DRAWS, R = 8, 10


def job(a):
    k, j = a
    slots, links = ng.load_data("data")
    P = slots["product"].nunique()
    obs, _, prm = ex.fit_sample(slots, links, k, j)
    names = sorted(obs.active_all)
    full, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
    g = [shares(ng.grow_network(obs, prm, ex.sample_seed(k, j), r, P), names) for r in range(R)]
    bo, wo = shares(obs, names)
    bf, wf = shares(full, names)
    return pd.DataFrame(dict(sample_id=ex.sample_id(k, j), k=k, supplier=names, b_obs=bo, w_obs=wo,
                             b_gen=np.mean([x[0] for x in g], axis=0), w_gen=np.mean([x[1] for x in g], axis=0),
                             b_sd=np.std([x[0] for x in g], axis=0), b_full=bf, w_full=wf))


if __name__ == "__main__":
    jobs = [(k, j) for k in range(5, 45, 5) for j in range(N_DRAWS)]
    with Pool(ex.n_jobs()) as pool:
        parts = pool.map(job, jobs, chunksize=1)
    pd.concat(parts, ignore_index=True).to_csv("report/bias/generated_shares_fullsize.csv.gz", index=False)
