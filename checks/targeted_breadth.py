"""Targeted verification: the true breadth is revealed for a share of the observed suppliers only.
Queried suppliers: benchmark impact rescaled by true breadth share / observed breadth share.
Other suppliers: rescaled by the correction predicted from their observed breadth count, with a line
log(correction) ~ log(observed share) fitted on the queried suppliers of the same sample (feasible).
Selection rules: random; disputed (largest rank difference benchmark vs proposed); top (largest benchmark impact).
Reads saved results only.  Writes report/bias/targeted_breadth.csv.gz and tab_targeted_*.csv.
"""
import math
import numpy as np
import pandas as pd
from scipy import stats

GS = pd.read_csv("report/bias/generated_shares.csv.gz")
SC = pd.read_csv("report/experiment/scores.csv.gz")[["sample_id", "supplier", "benchmark", "procedure"]]
GT = pd.read_csv("report/ground_truth/impacts.csv")
TRUTH = GT[GT.scenario_l1.isin([f"T53_D{d:02d}" for d in range(4, 13)])].groupby("supplier")["mean"].mean()
SHARES = (0.1, 0.2, 0.3, 0.5, 1.0)
rng = np.random.default_rng(2026)


def measures(v, t):
    out = dict(spearman=stats.spearmanr(v, t)[0])
    for q in (.1, .2):
        n = int(math.ceil(q * len(t)))
        tt, tv = np.argsort(-t, kind="stable")[:n], np.argsort(-v, kind="stable")[:n]
        out[f"top{int(q*100)}"] = len(set(tt) & set(tv)) / n
        out[f"regret{int(q*100)}"] = 100 * (t[tt].sum() - t[tv].sum()) / t[tt].sum()
    return out


rows = []
for sid, g in GS.merge(SC, on=["sample_id", "supplier"]).groupby("sample_id"):
    k, n = int(g.k.iloc[0]), len(g)
    t = TRUTH.reindex(g.supplier).values
    bench, prop = g.benchmark.values, g.procedure.values
    need = np.log(g.b_full / g.b_obs).values
    lx = np.log(g.b_obs.values)
    rows.append(dict(sample_id=sid, k=k, rule="benchmark", share=0.0, **measures(bench, t)))
    rows.append(dict(sample_id=sid, k=k, rule="proposed", share=0.0, **measures(prop, t)))
    order = {"random": rng.permutation(n),
             "disputed": np.argsort(-np.abs(stats.rankdata(bench) - stats.rankdata(prop)), kind="stable"),
             "top": np.argsort(-bench, kind="stable")}
    for rule, o in order.items():
        for sh in SHARES:
            q = o[:int(math.ceil(sh * n))]
            corr = np.empty(n)
            corr[q] = need[q]
            rest = np.setdiff1d(np.arange(n), q)
            if len(rest):
                if len(q) >= 5 and np.ptp(lx[q]) > 0:
                    sl = stats.linregress(lx[q], need[q])
                    corr[rest] = sl.intercept + sl.slope * lx[rest]
                else:
                    corr[rest] = need[q].mean()
            rows.append(dict(sample_id=sid, k=k, rule=rule, share=sh, **measures(bench * np.exp(corr), t)))
E = pd.DataFrame(rows)
E.to_csv("report/bias/targeted_breadth.csv.gz", index=False)
E["method"] = np.where(E.share == 0, E.rule, E.rule + " " + (E.share * 100).round().astype(int).astype(str) + "%")
pd.set_option("display.width", 220)
for c in ("spearman", "top10", "regret10", "regret20"):
    tb = E.pivot_table(index="method", columns="k", values=c)
    tb.to_csv(f"report/bias/tab_targeted_{c}.csv")
    print(c); print(tb.round(3).to_string(), "\n")
W = E.pivot_table(index=["k", "sample_id"], columns="method", values=["spearman", "regret10"])
def holm(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); a = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o])); r = np.empty(m); r[o] = a; return r
print("k (of 8) significantly better / worse than the benchmark (Wilcoxon, Holm over k)")
for c, sign in (("spearman", 1), ("regret10", -1)):
    for m in [x for x in W[c].columns if x not in ("benchmark",)]:
        ps, ds = [], []
        for _, h in W[c].groupby("k"):
            d = h[m] - h["benchmark"]; ps.append(stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0); ds.append(d.mean())
        ph = holm(ps)
        print(f"  {c:9s} {m:14s} better {sum((p < .05) and sign * d > 0 for p, d in zip(ph, ds))}  worse {sum((p < .05) and sign * d < 0 for p, d in zip(ph, ds))}")
