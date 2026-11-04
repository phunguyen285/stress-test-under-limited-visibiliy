import sys, math; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy import stats
from multiprocessing import Pool
import netgen as ng, experiments as ex, surrogate as sg, mrp_sim as ms
slots, links = ng.load_data("data")
S = pd.read_csv("report/experiment/scores.csv.gz"); NEW = pd.read_csv("report/experiment/new_suppliers.csv.gz")
GT = pd.read_csv("report/ground_truth/impacts.csv")
T = GT[GT.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean()
N_ALL = slots["product"].nunique()
full, _ = ng.build_network(slots, links, sorted(slots["product"].unique()))
fm = ng.to_mrp(full)[0]
F = sg.supplier_features(fm, ms.Demand.equal(fm.shape[0]), ex.scenario_settings(fm), ex.active_suppliers(fm)).set_index("supplier")
UNB = F.w_rel * (1 - F.r_switch)
def regret(x, t, share=0.2):
    m = math.ceil(share * len(t)); best = np.sort(t)[::-1][:m].sum()
    pick = t[np.argsort(-x, kind="stable")[:m]].sum()
    return 100 * (best - pick) / best, best - pick
def pct_in(ref, x):
    ref = np.sort(np.asarray(ref, float)); return np.searchsorted(ref, np.asarray(x, float), side="right") / len(ref)
rows = []
for sid, o in S.groupby("sample_id"):
    o = o.set_index("supplier"); k = int(o.k.iloc[0])
    comb = pd.Series((stats.rankdata(o.benchmark) + stats.rankdata(o.procedure)) / (2 * len(o)), index=o.index)
    t = T.reindex(o.index).values
    for m, x in (("benchmark", o.benchmark), ("proposed", o.procedure), ("combined", comb)):
        for sh in (0.1, 0.2):
            r, a = regret(x.values, t, sh); rows.append(dict(view="observed", sample_id=sid, k=k, method=m, share=sh, regret=r, missed=a))
    new = NEW[(NEW.sample_id == sid) & (NEW.k_prime == N_ALL)].set_index("supplier").pred
    idx = o.index.append(new.index); tt = T.reindex(idx).values
    full_r = {"benchmark": pd.concat([o.benchmark, pd.Series(-1e9, index=new.index)]),
              "proposed": pd.concat([o.procedure, new]),
              "combined": pd.concat([comb, pd.Series(pct_in(o.procedure, new), index=new.index)]),
              "unbacked-load rule": UNB}
    for m, x in full_r.items():
        for sh in (0.1, 0.2):
            r, a = regret(x.reindex(idx).values, tt, sh); rows.append(dict(view="full network", sample_id=sid, k=k, method=m, share=sh, regret=r, missed=a))
R = pd.DataFrame(rows)
R.to_csv("report/paper/T5_regret.csv", index=False)
pd.set_option("display.width", 250)
for v in ("observed", "full network"):
    for sh in (0.2, 0.1):
        t_ = R[(R.view == v) & (R.share == sh)].pivot_table(index="k", columns="method", values="regret").round(1)
        print(f"== {v}, top {int(sh*100)}%: regret (% of the true top set's impact)"); print(t_.to_string())
best = math.ceil(0.2 * len(T)); print("true top-20% (28) total impact:", round(np.sort(T.values)[::-1][:best].sum()), "lost sales per disruption")
