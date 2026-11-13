"""Pilot with simulation: does a better generator rank the observed suppliers better?
Every observed supplier is disrupted in R generated networks (the nine durations once each, common random numbers
with the undisrupted run), and ranked by its mean impact. No surrogate, so the arms differ only in the networks:
  current@P*          the generator of the paper at the stopping size (what the proposed approach uses)
  current@86          the same generator grown to the portfolio size
  supplier-first@86   suppliers first (netgen.grow_supplier_first), grown to the portfolio size
Scored against the ground truth on the observed suppliers, next to the benchmark and the proposed approach of the
main run on the same samples.  Writes report/bias/pilot_scores.csv.gz.   About 1 h on 4 cores.
"""
import math, sys, time
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import netgen as ng
import experiments as ex

KS, DRAWS, R = (5, 10, 20), range(4), 6
ARMS = ("current@P*", "current@86", "supplier-first@86")


def job(a):
    k, j, P_star, arm = a
    t0 = time.time()
    slots, links = ng.load_data("data")
    P = slots["product"].nunique()
    obs, _, prm = ex.fit_sample(slots, links, k, j)
    seed, sid = ex.sample_seed(k, j), ex.sample_id(k, j)
    if arm.startswith("supplier-first"):
        prm = replace(prm, ibp=ng.fit_ibp(obs), sup_ibp=ng.ibp_mle(list(ng.active_incidence(obs).values()), k))
    size = P_star if arm.endswith("P*") else P
    out = []
    for r in range(R):
        mnet = ng.to_mrp(ng.grow_network(obs, prm, seed, r, size))[0]
        nid = f"{sid}_pilot_{arm}_r{r}"
        orc = ex.ExpOracle(sid, [nid], [mnet])
        for s in ex.active_suppliers(mnet):
            name = mnet.suppliers[int(s)]
            if name in obs.active_all:
                out.append(dict(sample_id=sid, k=k, j=j, arm=arm, r=r, supplier=name, y=orc(0, int(s), 0)))
    d = pd.DataFrame(out)
    d["seconds"] = time.time() - t0
    return d


if __name__ == "__main__":
    S = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv")
    S = S[S.k.isin(KS) & S.j.isin(list(DRAWS))]
    jobs = sorted(((int(r.k), int(r.j), int(r.P_star), arm) for r in S.itertuples() for arm in ARMS),
                  key=lambda a: -(a[0] * (3 if a[3].endswith("86") else 1)))
    parts = []
    with Pool(ex.n_jobs()) as pool:
        for i, d in enumerate(pool.imap_unordered(job, jobs, chunksize=1), 1):
            parts.append(d)
            print(i, "of", len(jobs), d.sample_id.iloc[0], d.arm.iloc[0], round(d.seconds.iloc[0] / 60, 1), "min", flush=True)
            pd.concat(parts, ignore_index=True).to_csv("report/bias/pilot_scores.csv.gz", index=False)
