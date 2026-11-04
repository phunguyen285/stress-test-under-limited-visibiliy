"""Ranking of the suppliers that are visible but not simulated (Results): at k' = 86, the newly visible suppliers of
each sample (visible in the full network, not observed) ranked by the proposed approach (frozen surrogate trained on the
generated networks), by the same surrogate trained on the benchmark's simulations of the observed subnetwork (as in
notebook 6.2) and by the load rule in the full network. All three use the same information: the structure of the full
network, no simulation of the newly visible suppliers. Measures over the newly visible suppliers only: Spearman, precision
and regret of the top 20%; paired Wilcoxon per k, Holm-adjusted over the 8 values of k.
Writes report/paper/T11_new_suppliers.csv (per sample and method).  Run: python tools/new_suppliers_ranking.py
"""
import sys, math; sys.path.insert(0, ".")
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
import netgen as ng, experiments as ex, surrogate as sg, mrp_sim as ms
slots, links = ng.load_data("data")
S = pd.read_csv("report/experiment/scores.csv.gz"); NEW = pd.read_csv("report/experiment/new_suppliers.csv.gz")
GT = pd.read_csv("report/ground_truth/impacts.csv")
T = GT[GT.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean()
N_ALL = slots["product"].nunique()
def visible_features(arg):
    k2, j = arg
    prods = sorted(slots["product"].unique()) if k2 == N_ALL else ex.sample_products(slots, k2, j)
    net = ng.to_mrp(ng.build_network(slots, links, prods)[0])[0]
    F = sg.supplier_features(net, ms.Demand.equal(net.shape[0]), ex.scenario_settings(net), ex.active_suppliers(net))
    F["pct"] = list(sg.percentiles(F))
    return (k2, j), F.set_index("supplier")
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(ps) - i) * ps[j]); adj[j] = min(1.0, run)
    return adj
if __name__ == "__main__":
    keys = sorted({(int(k), int(j)) for k, j in S[["k", "j"]].drop_duplicates().itertuples(index=False)}) + [(N_ALL, 0)]
    with Pool() as p: FEAT = dict(p.map(visible_features, keys))
    GBT = sg.ProcSettings().gbt
    full = FEAT[(N_ALL, 0)]
    rows = []
    for sid, o in S.groupby("sample_id"):
        o = o.set_index("supplier"); k, j = int(o.k.iloc[0]), int(o.j.iloc[0])
        Fk = FEAT[(k, j)]
        obs_model = GradientBoostingRegressor(loss="squared_error", random_state=ex._seed(7, k, j), **GBT).fit(
            np.vstack(Fk.pct.reindex(o.index).to_numpy()), np.log1p(np.maximum(o.benchmark.to_numpy(), 0)))
        new = NEW[(NEW.sample_id == sid) & (NEW.k_prime == 86)].set_index("supplier")
        nidx = new.index
        sc = {"proposed": new.pred,
              "surrogate without generated networks": pd.Series(np.expm1(obs_model.predict(np.vstack(full.pct.loc[nidx].to_numpy()))), index=nidx),
              "load rule": full.w_rel.loc[nidx]}
        t = T.reindex(nidx)
        top_all = set(T.sort_values(ascending=False).index[:28])          # true top 20% of all 139
        hid = top_all & set(nidx)                                           # truly critical but not observed
        m = int(math.ceil(0.2 * len(nidx)))
        top_new = set(t.sort_values(ascending=False).index[:m])
        for name, x in sc.items():
            sel = set(x.sort_values(ascending=False).index[:m])
            selh = set(x.sort_values(ascending=False).index[:max(len(hid), 1)])
            rows.append(dict(k=k, sid=sid, m=name, n_new=len(nidx), n_hidden_crit=len(hid),
                             rho_new=stats.spearmanr(x, t)[0], p20_new=len(sel & top_new) / m,
                             reg20_new=1 - t[list(sel)].sum() / t[list(top_new)].sum(),
                             hid_in_top20new=len(hid & sel) / len(hid) if hid else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv("report/paper/T11_new_suppliers.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.groupby("k")[["n_new", "n_hidden_crit"]].mean().round(1).T.to_string())
    for col in ["rho_new", "p20_new", "reg20_new", "hid_in_top20new"]:
        tab = R.groupby(["m", "k"])[col].mean().unstack("k").round(3)
        for other in ["surrogate without generated networks", "load rule"]:
            ps, ds = [], []
            for k, g in R.groupby("k"):
                a = g[g.m == "proposed"].set_index("sid")[col]; b = g[g.m == other].set_index("sid")[col].reindex(a.index)
                d = (a - b).dropna(); ds.append(d.mean()); ps.append(stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0)
            tab.loc["proposed - " + other] = [f"{d:+.3f}{'*' if p < .05 else ''}" for d, p in zip(ds, holm(ps))]
        print("==", col); print(tab.to_string())
