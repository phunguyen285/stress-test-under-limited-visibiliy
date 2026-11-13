"""Does information about the supplier from OUTSIDE the firm's map predict its breadth?
External covariate: catalogue span = number of HS categories the manufacturer makes according to a Mouser keyword
search by its name (data/supplier_span.csv, source mouser_catalogue; collected in notebook 2, independent of which
products are mapped).  Visible covariate: share of the supplier's observed materials that are passives (8532, 8533).
Feasible correction: zero-truncated beta-binomial regression of the observed breadth counts on the covariates, fitted
on the observed suppliers of each sample only; the benchmark is rescaled by posterior mean share / observed share.
"""
import math
import numpy as np
import pandas as pd
from scipy import optimize, stats, special

slots = pd.read_csv("data/slots.csv").dropna(subset=["supplier"])
slots["category"] = slots.category.astype(str)
SMP = pd.read_csv("data/generated/stage1/samples.csv").set_index("sample_id")
GS = pd.read_csv("report/bias/generated_shares.csv.gz")
SC = pd.read_csv("report/experiment/scores.csv.gz")[["sample_id", "supplier", "benchmark", "procedure"]]
GT = pd.read_csv("report/ground_truth/impacts.csv")
TRUTH = GT[GT.scenario_l1.isin([f"T53_D{d:02d}" for d in range(4, 13)])].groupby("supplier")["mean"].mean()
sp = pd.read_csv("data/supplier_span.csv")
SPAN = sp[sp.span_source.str.contains("mouser_catalogue")].groupby("supplier").size()
P = slots["product"].nunique()
B = slots.drop_duplicates(["product", "supplier"]).groupby("supplier").size()
z_all = SPAN.reindex(B.index).fillna(0)
print("suppliers with a Mouser catalogue span:", int((z_all > 0).sum()), "of", len(B))
print("Spearman(catalogue span, true breadth) over the 139 suppliers:", round(stats.spearmanr(z_all, B)[0], 3))
print(pd.DataFrame(dict(span=z_all, b=B)).groupby("span").b.agg(["size", "median", "mean"]).round(1).to_string())


def fit(x, k, Z):
    def unpack(th):
        m = special.expit(np.clip(Z @ th[:-1], -12, 12))
        phi = np.clip(np.exp(th[-1]), 0.2, 200)
        return np.clip(m * phi, 1e-4, None), np.clip((1 - m) * phi, 1e-4, None)
    def nll(th):
        a, b = unpack(th)
        return -(stats.betabinom.logpmf(x, k, a, b) - np.log1p(-np.exp(stats.betabinom.logpmf(0, k, a, b)) + 1e-12)).sum() \
               + 0.05 * (th[1:-1] ** 2).sum()
    th0 = np.r_[-2.0, np.zeros(Z.shape[1] - 1), 0.5]
    r = optimize.minimize(nll, th0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-3, fatol=1e-4))
    return unpack(r.x)


rows = []
for sid, g in GS.groupby("sample_id"):
    k = int(g.k.iloc[0])
    g = g.merge(SC, on=["sample_id", "supplier"]).set_index("supplier")
    so = slots[slots["product"].isin(SMP.loc[sid, "products"].split(";"))].drop_duplicates(["supplier", "material"])
    pas = so.assign(p=so.category.isin(["8532", "8533"])).groupby("supplier").p.mean().reindex(g.index)
    x = (g.b_obs * k).round().astype(int).values
    t = TRUTH.reindex(g.index).values
    sets = {"external span": np.column_stack([np.ones(len(g)), np.log1p(SPAN.reindex(g.index).fillna(0))]),
            "passive share (visible)": np.column_stack([np.ones(len(g)), pas]),
            "span + passive share": np.column_stack([np.ones(len(g)), np.log1p(SPAN.reindex(g.index).fillna(0)), pas])}
    meth = {"benchmark": g.benchmark.values, "proposed": g.procedure.values,
            "oracle breadth": (g.benchmark * g.b_full / g.b_obs).values}
    for name, Z in sets.items():
        a, b = fit(x, k, Z)
        p_hat = (a + x) / (a + b + k)
        meth["prior: " + name] = g.benchmark.values * p_hat / (x / k)
        if name == "span + passive share":
            rows.append(dict(k=k, sample_id=sid, method="_corr", spearman=np.corrcoef(np.log(p_hat / (x / k)), np.log(g.b_full / g.b_obs))[0, 1], top10=np.nan, regret10=np.nan))
    for m, v in meth.items():
        n = int(math.ceil(.1 * len(t)))
        top_t, top_v = np.argsort(-t, kind="stable")[:n], np.argsort(-v, kind="stable")[:n]
        rows.append(dict(k=k, sample_id=sid, method=m, spearman=stats.spearmanr(v, t)[0],
                         top10=len(set(top_t) & set(top_v)) / n, regret10=100 * (t[top_t].sum() - t[top_v].sum()) / t[top_t].sum()))
E = pd.DataFrame(rows)
E.to_csv("report/bias/external_prior.csv.gz", index=False)
pd.set_option("display.width", 220)
for c in ("spearman", "top10", "regret10"):
    print(c); print(E[E.method != "_corr"].pivot_table(index="method", columns="k", values=c).round(3).to_string())
print("correlation of the supplied with the needed correction (span + passive share):")
print(E[E.method == "_corr"].groupby("k").spearman.mean().round(3).to_string())
W = E[E.method != "_corr"].pivot_table(index=["k", "sample_id"], columns="method", values="spearman")
for m in [c for c in W.columns if c.startswith("prior")]:
    print(m, "Wilcoxon p vs benchmark by k:", [round(stats.wilcoxon(g[m] - g["benchmark"]).pvalue, 4) for _, g in W.groupby("k")],
          "vs proposed:", [round(stats.wilcoxon(g[m] - g["proposed"]).pvalue, 4) for _, g in W.groupby("k")])
