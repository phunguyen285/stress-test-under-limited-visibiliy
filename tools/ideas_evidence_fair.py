import sys, math; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy import stats
from multiprocessing import Pool
import netgen as ng, experiments as ex, surrogate as sg, mrp_sim as ms
pd.set_option("display.width", 250)
slots, links = ng.load_data("data")
S = pd.read_csv("report/experiment/scores.csv.gz")
GT = pd.read_csv("report/ground_truth/impacts.csv")
T = GT[GT.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean()
def load(arg):
    k, j = arg
    prods = sorted(slots["product"].unique()) if k == 86 else ex.sample_products(slots, k, j)
    net = ng.to_mrp(ng.build_network(slots, links, prods)[0])[0]
    d = net.qT @ ms.Demand.equal(net.shape[0]).mean()
    w = np.bincount(net.link_s[net.active_link], weights=d, minlength=net.shape[2])
    return (k, j), pd.Series(w / w.sum(), index=net.suppliers)
if __name__ == "__main__":
    keys = sorted({(int(k), int(j)) for k, j in S[["k", "j"]].drop_duplicates().itertuples(index=False)}) + [(86, 0)]
    with Pool() as p: W = dict(p.map(load, keys))
    full = W[(86, 0)]
    rows, rows2 = [], []
    for sid, h in S.groupby("sample_id"):
        h = h.set_index("supplier"); k, j = int(h.k.iloc[0]), int(h.j.iloc[0]); n = len(h)
        t = T.reindex(h.index)
        rt, rb, ro = t.rank(ascending=False), h.benchmark.rank(ascending=False), h.procedure.rank(ascending=False)
        # hidden dependence: share of the supplier's full-network load that comes from products not observed (structure only)
        ratio = full.reindex(h.index) / W[(k, j)].reindex(h.index)
        hid = ratio >= ratio.quantile(0.8)
        lowd = ratio <= ratio.quantile(0.2)
        for lab, mk in (("most hidden-dependent 20%", hid), ("least hidden-dependent 20%", lowd), ("middle", ~(hid | lowd))):
            rows.append(dict(k=k, group=lab, err_bench=((rb - rt).abs() / n)[mk].mean(), err_ours=((ro - rt).abs() / n)[mk].mean()))
        # who is right when the two rankings disagree most
        dis = (rb - ro).abs() / n; q = dis >= dis.quantile(0.8)
        rows2.append(dict(k=k, err_bench_dis=((rb - rt).abs() / n)[q].mean(), err_ours_dis=((ro - rt).abs() / n)[q].mean(),
                          ours_closer=float((((ro - rt).abs() < (rb - rt).abs())[q]).mean())))
    H = pd.DataFrame(rows)
    print("### fair grouping: rank error (share of the list) by hidden dependence of the supplier's load")
    print(H.groupby(["k", "group"])[["err_bench", "err_ours"]].mean().round(3).unstack("group").to_string())
    # paired test per k for the most hidden-dependent group
    P = H[H.group == "most hidden-dependent 20%"]
    print("p (paired, most hidden-dependent):", {k: round(stats.wilcoxon(g.err_ours - g.err_bench).pvalue, 4) for k, g in P.groupby("k")})
    print("\n### when the two rankings disagree most (top 20% disagreement): whose rank is closer to the truth")
    print(pd.DataFrame(rows2).groupby("k").mean().round(3).to_string())
    L = H[H.group == "least hidden-dependent 20%"]
    print("\np (paired, least hidden-dependent = concentrated in the mapped products):", {k: round(stats.wilcoxon(g.err_ours - g.err_bench).pvalue, 4) for k, g in L.groupby("k")})
    print("relative reduction of rank error:", {k: f"{100*(1-g.err_ours.mean()/g.err_bench.mean()):.0f}%" for k, g in L.groupby("k")})
    # reliability: is the spread across samples smaller? Levene test on the samples' Spearman, and the worst sample
    rows = []
    for sid, h in S.groupby("sample_id"):
        t = T.reindex(h.supplier).values
        rows.append(dict(k=h.k.iloc[0], b=stats.spearmanr(h.benchmark, t)[0], o=stats.spearmanr(h.procedure, t)[0]))
    Z = pd.DataFrame(rows)
    print("\nreliability: worst sample and Levene p (equal spread) of the samples' Spearman")
    for k, g in Z.groupby("k"):
        print(k, f"worst bench {g.b.min():.2f} ours {g.o.min():.2f} | sd {g.b.std():.3f} vs {g.o.std():.3f} | Levene p {stats.levene(g.b, g.o).pvalue:.3f}")
