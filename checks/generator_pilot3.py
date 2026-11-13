"""Pilot 3 with simulation: one simulation at k mapped products, then the ranking is kept up to date as the map
grows to k' products WITHOUT further simulation, by predicting EVERY visible supplier again from its features at k'.
Training as in the paper's configuration: every active supplier of R generated networks (generator of the paper,
stopping size P*) disrupted once; gradient-boosted model on log(1 + impact) from percentile features.
At each k' (k, k + 5, ..., 40, 86) the visible suppliers are predicted from their percentile features
  a) in the observed subnetwork of the k' products;
  b) in the generated networks of (k', j) at their stopping size, mean over the networks (86: the full network).
The same without generated networks: the model trained on the benchmark of the main run (observed suppliers at k).
Writes report/bias/pilot3_pred.csv.gz and pilot3_train.csv.gz (the simulated training items).
"""
import sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
sys.path.insert(0, ".")
import netgen as ng
import experiments as ex
import surrogate as sg
from checks.generator_pilot2 import features

KS, DRAWS, R = (5, 10, 20), range(6), 6
gbt = lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=0)   # noqa: E731


def job(a):
    k, j = a
    t0 = time.time()
    slots, links = ng.load_data("data")
    S = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv").set_index("sample_id")
    SC = pd.read_csv("report/experiment/scores.csv.gz")[["sample_id", "supplier", "benchmark"]]
    P = slots["product"].nunique()
    sid, seed = ex.sample_id(k, j), ex.sample_seed(k, j)
    obs, _, prm = ex.fit_sample(slots, links, k, j)
    Xs, ys, tr = [], [], []
    for r in range(R):
        mnet = ng.to_mrp(ng.grow_network(obs, prm, seed, r, int(S.loc[sid, "P_star"])))[0]
        sup, names, X = features(mnet)
        orc = ex.ExpOracle(sid, [f"{sid}_pilot2_current@P*_r{r}"], [mnet])
        y = np.array([orc(0, int(s), 0) for s in sup])
        Xs.append(X); ys.append(y)
        tr.append(pd.DataFrame(X, columns=sg.FEATURES).assign(sample_id=sid, k=k, j=j, r=r, supplier=names, y=y,
                                                              observed=[n in obs.active_all for n in names]))
    model = gbt().fit(np.vstack(Xs), sg.zt(np.concatenate(ys)))
    _, on, OX = features(ng.to_mrp(obs)[0])
    nogen = gbt().fit(OX, sg.zt(SC[SC.sample_id == sid].set_index("supplier").benchmark.reindex(on).to_numpy()))
    out = []
    for k2 in list(range(k, 45, 5)) + [P]:
        if k2 == P:
            net2, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
        else:
            net2, _ = ng.build_network(slots, links, ex.sample_products(slots, k2, j))
        _, n2, X2 = features(ng.to_mrp(net2)[0])
        d = pd.DataFrame(dict(sample_id=sid, k=k, j=j, k_prime=k2, supplier=n2, observed=np.isin(n2, on),
                              pred_a=np.expm1(model.predict(X2)), nogen_a=np.expm1(nogen.predict(X2))))
        if k2 == P:
            d["pred_b"], d["nogen_b"] = d.pred_a, d.nogen_a
        else:
            obs2, _, prm2 = (obs, None, prm) if k2 == k else ex.fit_sample(slots, links, k2, j)
            pb, nb = [], []
            for r in range(R):
                g = ng.grow_network(obs2, prm2, ex.sample_seed(k2, j), r, int(S.loc[ex.sample_id(k2, j), "P_star"]))
                _, gn, GX = features(ng.to_mrp(g)[0])
                idx = pd.Series(np.arange(len(gn)), index=gn).reindex(n2).to_numpy().astype(int)
                pb.append(model.predict(GX[idx])); nb.append(nogen.predict(GX[idx]))
            d["pred_b"], d["nogen_b"] = np.expm1(np.mean(pb, axis=0)), np.expm1(np.mean(nb, axis=0))
        out.append(d)
    return pd.concat(out, ignore_index=True).assign(seconds=time.time() - t0), pd.concat(tr, ignore_index=True)


if __name__ == "__main__":
    jobs = sorted(((k, j) for k in KS for j in DRAWS), key=lambda a: -a[0])
    P_, T_ = [], []
    with Pool(ex.n_jobs()) as pool:
        for i, (d, t) in enumerate(pool.imap_unordered(job, jobs, chunksize=1), 1):
            P_.append(d); T_.append(t)
            print(i, "of", len(jobs), d.sample_id.iloc[0], round(d.seconds.iloc[0] / 60, 1), "min", flush=True)
            pd.concat(P_, ignore_index=True).to_csv("report/bias/pilot3_pred.csv.gz", index=False)
            pd.concat(T_, ignore_index=True).to_csv("report/bias/pilot3_train.csv.gz", index=False)
