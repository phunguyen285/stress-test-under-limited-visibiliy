"""(6) Rankings averaged over outage durations, scored against the truth of each single duration.
(8) Natural experiment on mapping order: samples skewed toward large products, from the 50 random samples per k."""
import sys, math; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy import stats
import netgen as ng, experiments as ex
pd.set_option("display.width", 250)
S = pd.read_csv("report/experiment/scores.csv.gz"); NEW = pd.read_csv("report/experiment/new_suppliers.csv.gz")
GT = pd.read_csv("report/ground_truth/impacts.csv"); G53 = GT[GT.t0 == 53]
TD = {d: G53[G53.duration == d].set_index("supplier")["mean"] for d in range(4, 13)}
TAVG = G53.groupby("supplier")["mean"].mean()
def prec(x, t, q=0.2):
    m = math.ceil(q * len(t)); return len(set(np.argsort(-x, kind="stable")[:m]) & set(np.argsort(-t, kind="stable")[:m])) / m

print("### (6) top-20% precision of the duration-averaged rankings, scored against the truth of each outage duration")
rows = []
for sid, h in S.groupby("sample_id"):
    h = h.set_index("supplier"); k = int(h.k.iloc[0])
    new = NEW[(NEW.sample_id == sid) & (NEW.k_prime == 86)].set_index("supplier").pred
    idx = h.index.append(new.index)
    full = {"benchmark": pd.concat([h.benchmark, pd.Series(-1e9, index=new.index)]), "proposed": pd.concat([h.procedure, new])}
    for d, T in TD.items():
        t = T.reindex(h.index).values
        for m in ("benchmark", "procedure"):
            rows.append(dict(view="observed", k=k, d=d, method=m.replace("procedure", "proposed"), p20=prec(h[m].values, t), rho=stats.spearmanr(h[m], t)[0]))
        tf = T.reindex(idx).values
        for m, x in full.items():
            rows.append(dict(view="all 139", k=k, d=d, method=m, p20=prec(x.reindex(idx).values, tf), rho=stats.spearmanr(x.reindex(idx), tf)[0]))
R = pd.DataFrame(rows)
for v in ("observed", "all 139"):
    print(f"-- {v}: top-20% precision, worst and best outage duration (mean over samples)")
    g = R[R.view == v].groupby(["k", "method", "d"]).p20.mean().unstack("d")
    print(pd.DataFrame({"worst": g.min(1), "best": g.max(1), "worst_duration": g.idxmin(1)}).astype(float).round(2).unstack("method").to_string())
# reference: the ground truth for one duration used as the ranking for another (knowing the wrong duration)
m = math.ceil(0.2 * len(TAVG))
print("\nreference, full network: ranking for 8 weeks applied to other durations: top-20% overlap",
      {d: f"{prec(TD[8].reindex(TAVG.index).values, TD[d].reindex(TAVG.index).values):.2f}" for d in (4, 6, 10, 12)})
print("reference, full network: duration-averaged truth vs each duration:",
      {d: f"{prec(TAVG.values, TD[d].reindex(TAVG.index).values):.2f}" for d in (4, 8, 12)})

print("\n### (8) mapping order: samples skewed toward large products (natural experiment, 50 random samples per k)")
slots, links = ng.load_data("data")
size = slots.groupby("product").size(); mean_all = size.mean()
smp = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv").set_index("sample_id")
skew = {sid: size.reindex(smp.loc[sid, "products"].split(";")).mean() / mean_all for sid in smp.index}
rows = []
for sid, h in S.groupby("sample_id"):
    h = h.set_index("supplier"); k = int(h.k.iloc[0]); t = TAVG.reindex(h.index).values
    new = NEW[(NEW.sample_id == sid) & (NEW.k_prime == 86)].set_index("supplier").pred
    idx = h.index.append(new.index); tf = TAVG.reindex(idx).values
    rows.append(dict(k=k, sz=skew[sid], rho_b=stats.spearmanr(h.benchmark, t)[0], rho_o=stats.spearmanr(h.procedure, t)[0],
                     p20_b=prec(h.benchmark.values, t), p20_o=prec(h.procedure.values, t),
                     full_b=stats.spearmanr(pd.concat([h.benchmark, pd.Series(-1e9, index=new.index)]).reindex(idx), tf)[0],
                     full_o=stats.spearmanr(pd.concat([h.procedure, new]).reindex(idx), tf)[0]))
O = pd.DataFrame(rows)
O["grp"] = O.groupby("k").sz.transform(lambda s: pd.qcut(s, 3, labels=["small products", "middle", "large products"]))
print("size of the mapped products relative to the portfolio: range per k",
      O.groupby("k").sz.agg(["min", "max"]).round(2).T.to_dict())
for col in ("rho", "p20", "full"):
    t = O.groupby(["k", "grp"], observed=True)[[f"{col}_b", f"{col}_o"]].mean().round(3).unstack("grp")
    print(f"-- {col} (b = benchmark, o = proposed) by size tercile of the mapped products"); print(t.to_string())
print("-- correlation with the size skew over all 400 samples (partial out k by ranking within k)")
O["skew_r"] = O.groupby("k").sz.rank(pct=True)
for col in ("rho_b", "rho_o", "p20_b", "p20_o", "full_b", "full_o"):
    O[col + "_r"] = O.groupby("k")[col].rank(pct=True)
    r, p = stats.spearmanr(O.skew_r, O[col + "_r"]); print(f"{col}: rho {r:+.2f}, p {p:.3f}")
gap = O.assign(g=O.rho_o - O.rho_b); r, p = stats.spearmanr(gap.skew_r, gap.groupby("k").g.rank(pct=True)); print(f"gain (proposed - benchmark, observed Spearman) vs skew: rho {r:+.2f}, p {p:.3f}")
