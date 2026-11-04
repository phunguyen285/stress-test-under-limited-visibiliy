"""Paired tests of the proposed approach against the benchmark at the top of the ranking (Results, tab:regret and
fig:precision): regret of protecting the top 10% and 20% (T5) and precision of the top 5%, 10%, 20% (T6), per view and
k, paired Wilcoxon over the 50 samples of each k, Holm-adjusted over the 8 values of k.
Writes report/paper/T9_top_tests.csv.  Run: python tools/top_tests.py
"""
import numpy as np
import pandas as pd
from scipy import stats


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(ps) - i) * ps[j]); adj[j] = min(1.0, run)
    return adj


out = []
R = pd.read_csv("report/paper/T5_regret.csv")
for (view, share), G in R[R.method.isin(["benchmark", "proposed"])].groupby(["view", "share"]):
    rows, ps = [], []
    for k, h in G.groupby("k"):
        a = h[h.method == "proposed"].set_index("sample_id"); b = h[h.method == "benchmark"].set_index("sample_id").reindex(a.index)
        ps.append(stats.wilcoxon(a.regret - b.regret).pvalue)
        rows.append(dict(view=view, measure=f"regret top {int(share * 100)}%", k=k, proposed=a.regret.mean(), benchmark=b.regret.mean(),
                         proposed_lost=a.missed.mean(), benchmark_lost=b.missed.mean()))
    for r, p, ph in zip(rows, ps, holm(ps)):
        out.append({**r, "p": p, "p_holm": ph})
P = pd.read_csv("report/paper/T6_precision_q.csv")
for view in P.view.unique():
    for q in ("top5", "top10", "top20"):
        rows, ps = [], []
        for k, h in P[P.view == view].groupby("k"):
            a = h[h.method == "Proposed approach"].set_index("sample_id")[q]; b = h[h.method == "Benchmark"].set_index("sample_id")[q].reindex(a.index)
            d = a - b; ps.append(stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0)
            rows.append(dict(view=view, measure=f"precision {q}", k=k, proposed=a.mean(), benchmark=b.mean()))
        for r, p, ph in zip(rows, ps, holm(ps)):
            out.append({**r, "p": p, "p_holm": ph})
T = pd.DataFrame(out); T.to_csv("report/paper/T9_top_tests.csv", index=False)
print(T.round(3).to_string(index=False))

# share of the true top 5% and 10% of all 139 suppliers that are observed in a sample (mean over the 50 samples per k)
import sys; sys.path.insert(0, ".")
import experiments as ex
S = pd.read_csv("report/experiment/scores.csv.gz")
GT = pd.read_csv("report/ground_truth/impacts.csv")
truth = GT[GT.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean().sort_values(ascending=False)
rows = []
for sid, h in S.groupby("sample_id"):
    obs = set(h.supplier)
    rows.append({"k": h.k.iloc[0], **{f"top{q}%": len(obs & set(truth.index[:int(np.ceil(q / 100 * len(truth)))])) / np.ceil(q / 100 * len(truth))
                                       for q in (5, 10, 20)}})
V = pd.DataFrame(rows).groupby("k").mean()
V.to_csv("report/paper/T10_top_visible.csv")
print("\nshare of the true top suppliers that are observed\n", V.round(2).to_string())
