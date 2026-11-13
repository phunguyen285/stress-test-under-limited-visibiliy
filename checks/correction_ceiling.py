"""Can what the firm sees tell which observed suppliers are overrated?  Ceiling test, not a feasible method:
a model of the needed correction log(full breadth share / observed breadth share) is trained on the true values of
OTHER suppliers (5-fold by supplier) from features visible in the observed subnetwork, and the benchmark is rescaled
by its prediction.  Run after partial_map_bias.py and generated_shares.py:  python checks/correction_ceiling.py
"""
import math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold

slots = pd.read_csv("data/slots.csv").dropna(subset=["supplier"])
SMP = pd.read_csv("data/generated/stage1/samples.csv").set_index("sample_id")
GS = pd.read_csv("report/bias/generated_shares.csv.gz")
SC = pd.read_csv("report/experiment/scores.csv.gz")[["sample_id", "supplier", "benchmark", "procedure"]]
GT = pd.read_csv("report/ground_truth/impacts.csv")
TRUTH = GT[GT.scenario_l1.isin([f"T53_D{d:02d}" for d in range(4, 13)])].groupby("supplier")["mean"].mean()
slots["category"] = ["c" + str(c) for c in slots.category]
CATS = sorted(set(slots.category))

parts = []
for sid, g in GS.groupby("sample_id"):
    so = slots[slots["product"].isin(SMP.loc[sid, "products"].split(";"))]
    u = so.groupby("material")["product"].nunique()                   # products using each material, observed
    f = so.drop_duplicates(["supplier", "material"]).assign(u=lambda d: d.material.map(u))
    a = f.groupby("supplier").agg(n_mat=("material", "size"), u_mean=("u", "mean"), u_max=("u", "max"))
    c = pd.crosstab(f.supplier, f.category).reindex(columns=CATS, fill_value=0)
    parts.append(g.set_index("supplier").join(a).join(c).reset_index())
D = pd.concat(parts, ignore_index=True).merge(SC, on=["sample_id", "supplier"])
D["x"] = (D.b_obs * D.k).round()
D["need"] = np.log(D.b_full / D.b_obs)
FEAT = ["k", "x", "b_obs", "w_obs", "n_mat", "u_mean", "u_max"] + CATS
_sp = pd.read_csv("data/supplier_span.csv")                          # external: Mouser catalogue span of the maker
D["span"] = D.supplier.map(_sp[_sp.span_source.str.contains("mouser_catalogue")].groupby("supplier").size()).fillna(0)
for col, feat in (("pred", FEAT), ("pred_ext", FEAT + ["span"])):
    D[col] = np.nan
    for tr, te in GroupKFold(5).split(D, groups=D.supplier):
        m = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
        m.fit(D.iloc[tr][feat], D.iloc[tr].need)
        D.loc[D.index[te], col] = m.predict(D.iloc[te][feat])
D["truth"] = D.supplier.map(TRUTH)
rows = []
for (k, sid), h in D.groupby(["k", "sample_id"]):
    t = h.truth.values
    def top(x, q=.1):
        m = int(math.ceil(q * len(t)))
        return len(set(np.argsort(-x, kind="stable")[:m]) & set(np.argsort(-t, kind="stable")[:m])) / m
    for name, x in (("benchmark", h.benchmark.values), ("proposed", h.procedure.values),
                    ("visible-feature correction (ceiling)", (h.benchmark * np.exp(h.pred)).values),
                    ("visible + external span (ceiling)", (h.benchmark * np.exp(h.pred_ext)).values),
                    ("oracle breadth", (h.benchmark * np.exp(h.need)).values)):
        rows.append(dict(k=k, sample_id=sid, method=name, spearman=stats.spearmanr(x, t)[0], top10=top(x)))
E = pd.DataFrame(rows)
E.to_csv("report/bias/correction_ceiling.csv.gz", index=False)
pd.set_option("display.width", 200)
print("out-of-supplier R2 of the needed correction:", round(1 - ((D.need - D.pred) ** 2).sum() / ((D.need - D.need.mean()) ** 2).sum(), 3))
print(D.groupby("k").apply(lambda h: pd.Series(dict(visible=np.corrcoef(h.need, h.pred)[0, 1],
                                                    with_span=np.corrcoef(h.need, h.pred_ext)[0, 1]))).round(3).to_string())
for c in ("spearman", "top10"):
    print(c); print(E.pivot_table(index="method", columns="k", values=c).round(3).to_string())
W = E.pivot_table(index=["k", "sample_id"], columns="method", values="spearman")
print("Wilcoxon p, ceiling vs benchmark by k:",
      [round(stats.wilcoxon(g["visible-feature correction (ceiling)"] - g["benchmark"]).pvalue, 4) for _, g in W.groupby("k")])
