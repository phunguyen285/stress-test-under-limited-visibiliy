"""Scores of checks/generator_pilot.py against the ground truth, observed suppliers."""
import math
import numpy as np
import pandas as pd
from scipy import stats

D = pd.read_csv("report/bias/pilot_scores.csv.gz")
SC = pd.read_csv("report/experiment/scores.csv.gz")[["sample_id", "supplier", "benchmark", "procedure"]]
GT = pd.read_csv("report/ground_truth/impacts.csv")
TRUTH = GT[GT.scenario_l1.isin([f"T53_D{d:02d}" for d in range(4, 13)])].groupby("supplier")["mean"].mean()


def meas(v, t):
    o = dict(spearman=stats.spearmanr(v, t)[0])
    for q in (.1, .2):
        n = int(math.ceil(q * len(t)))
        tt, tv = np.argsort(-t, kind="stable")[:n], np.argsort(-v, kind="stable")[:n]
        o[f"top{int(q * 100)}"] = len(set(tt) & set(tv)) / n
        o[f"regret{int(q * 100)}"] = 100 * (t[tt].sum() - t[tv].sum()) / t[tt].sum()
    return o


done = D.groupby("sample_id").arm.nunique()
full = done[done == D.arm.nunique()].index           # samples with every arm finished
rows = []
for sid in full:
    h = D[D.sample_id == sid]
    k = int(h.k.iloc[0])
    W = h.groupby(["supplier", "arm"]).y.mean().unstack("arm")
    s = SC[SC.sample_id == sid].set_index("supplier").reindex(W.index)
    t = TRUTH.reindex(W.index).values
    for arm in W.columns:
        rows.append(dict(sample_id=sid, k=k, method=arm, **meas(W[arm].values, t)))
    rows.append(dict(sample_id=sid, k=k, method="benchmark (main run)", **meas(s.benchmark.values, t)))
    rows.append(dict(sample_id=sid, k=k, method="proposed (main run)", **meas(s.procedure.values, t)))
    r = lambda v: stats.rankdata(v) / len(v)          # noqa: E731
    for arm in W.columns:
        rows.append(dict(sample_id=sid, k=k, method=f"benchmark + {arm}", **meas(r(s.benchmark.values) + r(W[arm].values), t)))
E = pd.DataFrame(rows)
E.to_csv("report/bias/pilot_eval.csv", index=False)
pd.set_option("display.width", 200)
print("samples per k:", E[E.method == "benchmark (main run)"].groupby("k").size().to_dict())
for c in ("spearman", "top10", "regret10", "regret20"):
    print(c); print(E.pivot_table(index="method", columns="k", values=c).round(3).to_string())
W = E.pivot_table(index="sample_id", columns="method", values="spearman")
for a, b in (("current@86", "current@P*"), ("supplier-first@86", "current@86"), ("supplier-first@86", "current@P*"),
             ("supplier-first@86", "benchmark (main run)"), ("benchmark + supplier-first@86", "benchmark (main run)")):
    if a in W and b in W:
        d = (W[a] - W[b]).dropna()
        print(f"Spearman {a} minus {b}: mean {d.mean():+.3f}, better in {(d > 0).sum()} of {len(d)}, Wilcoxon p {stats.wilcoxon(d).pvalue:.3f}")
