"""Scores of checks/generator_pilot2.py: all 139 suppliers ranked by the surrogate from the full network's features.
References on the same samples: the proposed approach and the benchmark of the main run."""
import math
import numpy as np
import pandas as pd
from scipy import stats

D = pd.read_csv("report/bias/pilot2_pred.csv.gz")
SC = pd.read_csv("report/experiment/scores.csv.gz")[["sample_id", "supplier", "benchmark", "procedure"]]
NEW = pd.read_csv("report/experiment/new_suppliers.csv.gz")
NEW = NEW[NEW.k_prime == 86]
GT = pd.read_csv("report/ground_truth/impacts.csv")
TRUTH = GT[GT.scenario_l1.isin([f"T53_D{d:02d}" for d in range(4, 13)])].groupby("supplier")["mean"].mean()


def meas(v, t):
    o = dict(spearman=stats.spearmanr(v, t)[0])
    for q in (.1, .2):
        n = int(math.ceil(q * len(t)))
        tt, tv = np.argsort(-t, kind="stable")[:n], np.argsort(-v, kind="stable")[:n]
        o[f"regret{int(q * 100)}"] = 100 * (t[tt].sum() - t[tv].sum()) / t[tt].sum()
    return o


def on_scale(order_score, scale):
    """The values of scale, reordered so that their ranking follows order_score."""
    out = np.empty(len(scale))
    out[np.argsort(order_score, kind="stable")] = np.sort(scale)
    return out


rows = []
for (sid, arm), h in D.groupby(["sample_id", "arm"]):
    h = h.set_index("supplier")
    k = int(h.k.iloc[0])
    t = TRUTH.reindex(h.index).values
    ob = h.observed.values
    rows.append(dict(sample_id=sid, k=k, method=f"surrogate, {arm}", view="all 139", **meas(h.pred.values, t)))
    rows.append(dict(sample_id=sid, k=k, method=f"surrogate, {arm}", view="newly visible", spearman=stats.spearmanr(h.pred.values[~ob], t[~ob])[0]))
    rows.append(dict(sample_id=sid, k=k, method=f"surrogate, {arm}", view="observed", spearman=stats.spearmanr(h.pred.values[ob], t[ob])[0]))
    s = SC[SC.sample_id == sid].set_index("supplier")
    bench = s.benchmark.reindex(h.index[ob]).values
    r = lambda v: stats.rankdata(v)                     # noqa: E731
    for name, order in (("benchmark order", bench), ("benchmark + surrogate order", r(bench) + r(h.pred.values[ob]))):
        v = h.pred.values.copy()
        v[ob] = on_scale(order, h.pred.values[ob])
        rows.append(dict(sample_id=sid, k=k, method=f"{name}, scale of {arm}", view="all 139", **meas(v, t)))
        rows.append(dict(sample_id=sid, k=k, method=f"{name}, scale of {arm}", view="observed", spearman=stats.spearmanr(v[ob], t[ob])[0]))
    if arm == D.arm.iloc[0]:
        new = NEW[NEW.sample_id == sid].set_index("supplier").pred
        v = pd.concat([s.procedure, new]).reindex(h.index).values
        rows.append(dict(sample_id=sid, k=k, method="proposed (main run)", view="all 139", **meas(v, t)))
        rows.append(dict(sample_id=sid, k=k, method="proposed (main run)", view="newly visible", spearman=stats.spearmanr(v[~ob], t[~ob])[0]))
        rows.append(dict(sample_id=sid, k=k, method="proposed (main run)", view="observed", spearman=stats.spearmanr(v[ob], t[ob])[0]))
        b = s.benchmark.reindex(h.index).fillna(-1).values
        rows.append(dict(sample_id=sid, k=k, method="benchmark (main run)", view="all 139", **meas(b, t)))
        rows.append(dict(sample_id=sid, k=k, method="benchmark (main run)", view="observed", spearman=stats.spearmanr(b[ob], t[ob])[0]))
E = pd.DataFrame(rows)
E.to_csv("report/bias/pilot2_eval.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
print("samples:", D.groupby(["k", "arm"]).sample_id.nunique().unstack().to_string())
for view in ("all 139", "newly visible", "observed"):
    print(f"\n{view}: Spearman"); print(E[E.view == view].pivot_table(index="method", columns="k", values="spearman").round(3).to_string())
for c in ("regret10", "regret20"):
    print(f"\nall 139: {c}"); print(E[E.view == "all 139"].pivot_table(index="method", columns="k", values=c).round(2).to_string())
W = E[E.view == "all 139"].pivot_table(index="sample_id", columns="method", values=["spearman", "regret10", "regret20"])
for c in ("spearman", "regret10", "regret20"):
    for a in [m for m in W[c].columns if "supplier-first@86" in m]:
        for b in ("proposed (main run)", "benchmark (main run)"):
            d = (W[c][a] - W[c][b]).dropna()
            if len(d) > 1 and (d != 0).any():
                print(f"{c}: {a} minus {b}: mean {d.mean():+.3f}, {'higher' if d.mean() > 0 else 'lower'} in {(d > 0).sum() if d.mean() > 0 else (d < 0).sum()} of {len(d)}, Wilcoxon p {stats.wilcoxon(d).pvalue:.3f}")
