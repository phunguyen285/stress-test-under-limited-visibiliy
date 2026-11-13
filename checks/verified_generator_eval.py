"""Evaluation of checks/verified_generator.py (no simulation): does a generator that is told the breadth of 20% of
the observed suppliers place the observed suppliers better?  Fair baseline with the same information: the benchmark
rescaled by the verified breadths only ("rescaled benchmark").  Ranking proxy for the generator: the benchmark
rescaled by generated breadth share / observed breadth share.
"""
import math
import numpy as np
import pandas as pd
from scipy import stats

V = pd.read_csv("report/bias/verified_generator.csv.gz")
SC = pd.read_csv("report/experiment/scores.csv.gz")[["sample_id", "supplier", "benchmark", "procedure"]]
GT = pd.read_csv("report/ground_truth/impacts.csv")
TRUTH = GT[GT.scenario_l1.isin([f"T53_D{d:02d}" for d in range(4, 13)])].groupby("supplier")["mean"].mean()
V = V.merge(SC, on=["sample_id", "supplier"])
V["t"] = V.supplier.map(TRUTH)
V["need"], V["got"] = np.log(V.b_full / V.b_obs), np.log(V.b_gen / V.b_obs)


def meas(v, t):
    o = dict(spearman=stats.spearmanr(v, t)[0])
    for q in (.1, .2):
        n = int(math.ceil(q * len(t)))
        tt, tv = np.argsort(-t, kind="stable")[:n], np.argsort(-v, kind="stable")[:n]
        o[f"regret{int(q * 100)}"] = 100 * (t[tt].sum() - t[tv].sum()) / t[tt].sum()
    return o


rows, st = [], []
for (cfg, k, sid), h in V.groupby(["config", "k", "sample_id"]):
    t = h.t.values
    u = ~h.verified.values
    st.append(dict(config=cfg, k=k, corr_all=np.corrcoef(h.need, h.got)[0, 1],
                   corr_unverified=np.corrcoef(h.need[u], h.got[u])[0, 1], err_all=100 * h.pct_err.mean(),
                   err_verified=100 * h.pct_err[~u].mean() if (~u).any() else np.nan, err_unverified=100 * h.pct_err[u].mean(),
                   suppliers=h.n_suppliers.iloc[0]))
    rows.append(dict(method=f"generator, {cfg}", k=k, sample_id=sid, **meas((h.benchmark * h.b_gen / h.b_obs).values, t)))
    if cfg != "none" and "line" not in cfg:
        fac = np.where(h.verified, h.b_full / h.b_obs, 1.0)
        rows.append(dict(method=f"rescaled benchmark, {cfg}", k=k, sample_id=sid, **meas((h.benchmark * fac).values, t)))
    if cfg == "none":
        rows.append(dict(method="benchmark", k=k, sample_id=sid, **meas(h.benchmark.values, t)))
        rows.append(dict(method="proposed", k=k, sample_id=sid, **meas(h.procedure.values, t)))
        rows.append(dict(method="oracle (all verified)", k=k, sample_id=sid, **meas((h.benchmark * h.b_full / h.b_obs).values, t)))
S, E = pd.DataFrame(st), pd.DataFrame(rows)
pd.set_option("display.width", 220)
for c in ("corr_all", "corr_unverified", "err_all", "err_verified", "err_unverified", "suppliers"):
    tb = S.pivot_table(index="config", columns="k", values=c)
    tb.to_csv(f"report/bias/tab_verified_{c}.csv"); print(c); print(tb.round(3).to_string(), "\n")
for c in ("spearman", "regret10", "regret20"):
    tb = E.pivot_table(index="method", columns="k", values=c)
    tb.to_csv(f"report/bias/tab_verified_{c}.csv"); print(c); print(tb.round(3).to_string(), "\n")
