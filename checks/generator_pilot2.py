"""Pilot 2 with simulation: the surrogate trained on generated networks and applied to the full network.
Every active supplier of R generated networks is disrupted once (nine durations); a gradient-boosted model
(settings of the paper) is fitted on log(1 + impact) from the percentile features within each network, and predicts
every supplier of the full network from its percentile features there (no simulation of the full network).
Arms: the generator of the paper or suppliers first, at the stopping size P* or at the portfolio size.
Writes report/bias/pilot2_pred.csv.gz (one row per sample, arm and supplier of the full network).
"""
import sys, time
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
sys.path.insert(0, ".")
import netgen as ng
import experiments as ex
import mrp_sim as ms
import surrogate as sg

KS, DRAWS = (5, 10), range(4)
ARMS = {"current@P*": 6, "supplier-first@P*": 6, "current@86": 3, "supplier-first@86": 3}   # networks per arm


def features(mnet):
    sup = ex.active_suppliers(mnet)
    F = sg.supplier_features(mnet, ms.Demand.equal(mnet.shape[0]), ex.scenario_settings(mnet), sup)
    return sup, F.supplier.to_numpy(), sg.percentiles(F)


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
    Xs, ys, tr = [], [], []
    for r in range(ARMS[arm]):
        mnet = ng.to_mrp(ng.grow_network(obs, prm, seed, r, size))[0]
        sup, names, X = features(mnet)
        orc = ex.ExpOracle(sid, [f"{sid}_pilot2_{arm}_r{r}"], [mnet])
        y = np.array([orc(0, int(s), 0) for s in sup])
        Xs.append(X); ys.append(y)
        tr.append(pd.DataFrame(dict(r=r, supplier=names, y=y, observed=[n in obs.active_all for n in names])))
    X, y = np.vstack(Xs), np.concatenate(ys)
    model = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=0).fit(X, sg.zt(y))
    full, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
    _, fnames, FX = features(ng.to_mrp(full)[0])
    T = pd.concat(tr)
    gen_mean = T[T.observed].groupby("supplier").y.mean()
    return pd.DataFrame(dict(sample_id=sid, k=k, j=j, arm=arm, supplier=fnames, pred=np.expm1(model.predict(FX)),
                             observed=[n in obs.active_all for n in fnames],
                             gen_mean=gen_mean.reindex(fnames).to_numpy(), n_train=len(y),
                             seconds=time.time() - t0))


if __name__ == "__main__":
    S = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv")
    S = S[S.k.isin(KS) & S.j.isin(list(DRAWS))]
    jobs = sorted(((int(r.k), int(r.j), int(r.P_star), arm) for r in S.itertuples() for arm in ARMS),
                  key=lambda a: -(10 if a[3] == "current@86" else 6 if a[3].endswith("86") else 1))
    parts = []
    with Pool(ex.n_jobs()) as pool:
        for i, d in enumerate(pool.imap_unordered(job, jobs, chunksize=1), 1):
            parts.append(d)
            print(i, "of", len(jobs), d.sample_id.iloc[0], d.arm.iloc[0], round(d.seconds.iloc[0] / 60, 1), "min", flush=True)
            pd.concat(parts, ignore_index=True).to_csv("report/bias/pilot2_pred.csv.gz", index=False)
