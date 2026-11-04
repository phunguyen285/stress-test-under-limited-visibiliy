"""Precision of the top q% (q = 5..25) and Spearman, for benchmark, proposed, combined and load rule, on the observed
suppliers and on all suppliers of the full network; from the stored results (no simulation)."""
import sys, math; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy import stats
from multiprocessing import Pool
import netgen as ng, experiments as ex, surrogate as sg, mrp_sim as ms
slots, links = ng.load_data("data")
S = pd.read_csv("report/experiment/scores.csv.gz"); NEW = pd.read_csv("report/experiment/new_suppliers.csv.gz")
GT = pd.read_csv("report/ground_truth/impacts.csv")
T = GT[GT.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean()
N_ALL = slots["product"].nunique(); Q = (0.05, 0.10, 0.15, 0.20, 0.25)

def load_of(arg):
    k, j = arg
    prods = sorted(slots["product"].unique()) if k == N_ALL else ex.sample_products(slots, k, j)
    net = ng.to_mrp(ng.build_network(slots, links, prods)[0])[0]
    F = sg.supplier_features(net, ms.Demand.equal(net.shape[0]), ex.scenario_settings(net), ex.active_suppliers(net))
    return (k, j), F.set_index("supplier").w_rel

def prec(x, t, q):
    m = math.ceil(q * len(t)); return len(set(np.argsort(-x, kind="stable")[:m]) & set(np.argsort(-t, kind="stable")[:m])) / m

def pct_in(ref, x):
    ref = np.sort(np.asarray(ref, float)); return np.searchsorted(ref, np.asarray(x, float), side="right") / len(ref)

if __name__ == "__main__":
    keys = sorted({(int(k), int(j)) for k, j in S[["k", "j"]].drop_duplicates().itertuples(index=False)}) + [(N_ALL, 0)]
    with Pool() as p:
        LOAD = dict(p.map(load_of, keys))
    rows = []
    for sid, o in S.groupby("sample_id"):
        o = o.set_index("supplier"); k, j = int(o.k.iloc[0]), int(o.j.iloc[0])
        comb = pd.Series((stats.rankdata(o.benchmark) + stats.rankdata(o.procedure)) / (2 * len(o)), index=o.index)
        new = NEW[(NEW.sample_id == sid) & (NEW.k_prime == N_ALL)].set_index("supplier").pred
        idx = o.index.append(new.index)
        views = {"observed": (o.index, {"Benchmark": o.benchmark, "Proposed approach": o.procedure, "Combined": comb,
                                        "Load rule": LOAD[(k, j)]}),
                 "full network": (idx, {"Benchmark": pd.concat([o.benchmark, pd.Series(-1e9, index=new.index)]),
                                        "Proposed approach": pd.concat([o.procedure, new]),
                                        "Combined": pd.concat([comb, pd.Series(pct_in(o.procedure, new), index=new.index)]),
                                        "Load rule": LOAD[(N_ALL, 0)]})}
        for view, (ix, meth) in views.items():
            t = T.reindex(ix).values
            for name, x in meth.items():
                xv = x.reindex(ix).values
                r = dict(view=view, sample_id=sid, k=k, method=name, spearman=stats.spearmanr(xv, t)[0])
                r.update({f"top{int(q*100)}": prec(xv, t, q) for q in Q})
                rows.append(r)
    pd.DataFrame(rows).to_csv("report/paper/T6_precision_q.csv", index=False)
