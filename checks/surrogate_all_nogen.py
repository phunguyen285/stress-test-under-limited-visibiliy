"""Surrogate without generated networks, applied to every supplier of the full network (no simulation here).
Trained on the observed suppliers: percentile features within the observed subnetwork -> benchmark impact (main run).
Predicts all 139 suppliers from their percentile features in the full network.  All 400 samples.
Writes report/bias/nogen_all.csv (one row per sample)."""
import math, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
sys.path.insert(0, ".")
import netgen as ng
import experiments as ex
import surrogate as sg
from checks.generator_pilot2 import features


def meas(v, t):
    o = dict(spearman=stats.spearmanr(v, t)[0])
    for q in (.1, .2):
        n = int(math.ceil(q * len(t)))
        tt, tv = np.argsort(-t, kind="stable")[:n], np.argsort(-v, kind="stable")[:n]
        o[f"regret{int(q * 100)}"] = 100 * (t[tt].sum() - t[tv].sum()) / t[tt].sum()
    return o


def job(a):
    k, j = a
    slots, links = ng.load_data("data")
    sid = ex.sample_id(k, j)
    obs, _ = ng.build_network(slots, links, ex.sample_products(slots, k, j))
    _, names, X = features(ng.to_mrp(obs)[0])
    y = SC[SC.sample_id == sid].set_index("supplier").benchmark.reindex(names).to_numpy()
    m = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=0).fit(X, sg.zt(y))
    full, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
    _, fn, FX = features(ng.to_mrp(full)[0])
    pred = np.expm1(m.predict(FX))
    t = TRUTH.reindex(fn).to_numpy()
    ob = np.isin(fn, names)
    return dict(sample_id=sid, k=k, j=j, **meas(pred, t), spearman_observed=stats.spearmanr(pred[ob], t[ob])[0],
                spearman_new=stats.spearmanr(pred[~ob], t[~ob])[0] if (~ob).sum() > 2 else np.nan)


SC = pd.read_csv("report/experiment/scores.csv.gz")[["sample_id", "supplier", "benchmark"]]
GT = pd.read_csv("report/ground_truth/impacts.csv")
TRUTH = GT[GT.scenario_l1.isin([f"T53_D{d:02d}" for d in range(4, 13)])].groupby("supplier")["mean"].mean()
if __name__ == "__main__":
    S = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv")
    with Pool(ex.n_jobs()) as pool:
        D = pd.DataFrame(pool.map(job, [(int(r.k), int(r.j)) for r in S.itertuples()], chunksize=4))
    D.to_csv("report/bias/nogen_all.csv", index=False)
    pd.set_option("display.width", 200)
    print("all 400 samples, mean by k"); print(D.groupby("k")[["spearman", "spearman_observed", "spearman_new", "regret10", "regret20"]].mean().round(3).T.to_string())
    print("the 8 samples of pilot 2"); print(D[D.k.isin([5, 10]) & (D.j < 4)].groupby("k")[["spearman", "spearman_observed", "spearman_new", "regret10", "regret20"]].mean().round(3).T.to_string())
