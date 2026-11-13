"""Stage 1 with partially verified breadths: the generator is told the true breadth of a share of the observed
suppliers and the portfolio size P, and is tilted to match them (netgen.calibrate_tilts). No simulation.
Configurations: none (the current generator grown to P), the 20% of observed suppliers with the largest
observed load, 20% at random, 20% at random with the tilt of the others predicted from the verified ones.  Draws j < N_DRAWS, R networks per configuration.
Writes report/bias/verified_generator.csv.gz (one row per sample, configuration and observed supplier).
"""
import math, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import netgen as ng
import experiments as ex

N_DRAWS, R = 6, 8
CONFIGS = {"none": None, "load 20%": ("load", .2, False), "random 20%": ("random", .2, False),
           "random 20% + line": ("random", .2, True)}


def job(a):
    k, j = a
    slots, links = ng.load_data("data")
    P = slots["product"].nunique()
    obs, _, prm = ex.fit_sample(slots, links, k, j)
    full, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
    names = sorted(obs.active_all)
    seed = ex.sample_seed(k, j)
    b_full = {s: len(full.prods[s]) for s in names}
    fpct = dict(zip(full.sup_order, ng.pct_features(full)))
    load = np.array([obs.w[s] for s in names])
    out = []
    for cfg, spec in CONFIGS.items():
        if spec is None:
            ver, tilt = [], None
        else:
            n = int(math.ceil(spec[1] * len(names)))
            idx = np.argsort(-load, kind="stable")[:n] if spec[0] == "load" else \
                np.random.default_rng([seed, 7]).permutation(len(names))[:n]
            ver = [names[i] for i in idx]
            tilt = ng.calibrate_tilts(obs, prm, seed, P, {s: b_full[s] for s in ver}, extend=spec[2])
        nets = [ng.grow_network(obs, prm, seed, r, P, tilt) for r in range(R)]
        pct = np.mean([[dict(zip(n.sup_order, ng.pct_features(n)))[s] for s in names] for n in nets], axis=0)
        err = np.abs(pct - np.array([fpct[s] for s in names])).max(axis=1)
        out.append(pd.DataFrame(dict(
            sample_id=ex.sample_id(k, j), k=k, config=cfg, supplier=names, verified=[s in ver for s in names],
            b_obs=[len(obs.prods[s]) / k for s in names], b_full=[b_full[s] / P for s in names],
            b_gen=np.mean([[len(n.prods[s]) / P for s in names] for n in nets], axis=0),
            pct_err=err, tilt=[1.0 if tilt is None else tilt.get(s, 1.0) for s in names],
            n_suppliers=np.mean([len(n.active_all) for n in nets]))))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    jobs = sorted(((k, j) for k in range(5, 45, 5) for j in range(N_DRAWS)), key=lambda a: -a[0])
    if len(sys.argv) > 1:
        import time; t = time.time(); d = job((int(sys.argv[1]), 0)); print(round(time.time() - t), "s")
        print(d.groupby("config").apply(lambda h: pd.Series(dict(corr=np.corrcoef(np.log(h.b_gen / h.b_obs), np.log(h.b_full / h.b_obs))[0, 1], err=h.pct_err.mean(), n=h.n_suppliers.iloc[0]))))
        sys.exit()
    with Pool(ex.n_jobs()) as pool:
        parts = pool.map(job, jobs, chunksize=1)
    pd.concat(parts, ignore_index=True).to_csv("report/bias/verified_generator.csv.gz", index=False)
