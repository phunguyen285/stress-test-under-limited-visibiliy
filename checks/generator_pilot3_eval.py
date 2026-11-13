"""Scores of checks/generator_pilot3.py: the visible suppliers at k' ranked with no simulation after k.
Next to the main run on the same samples: the proposed approach (scores of the observed suppliers kept, newly visible
ones predicted), the benchmark simulated again on the k' products, and the benchmark of k kept."""
import math
import numpy as np
import pandas as pd
from scipy import stats

D = pd.read_csv("report/bias/pilot3_pred.csv.gz")
C = pd.read_csv("report/experiment/rq1_combined.csv.gz").set_index(["sample_id", "k_prime"])
GT = pd.read_csv("report/ground_truth/impacts.csv")
TRUTH = GT[GT.scenario_l1.isin([f"T53_D{d:02d}" for d in range(4, 13)])].groupby("supplier")["mean"].mean()


def top(v, t, q=.2):
    n = int(math.ceil(q * len(t)))
    return len(set(np.argsort(-t, kind="stable")[:n]) & set(np.argsort(-v, kind="stable")[:n])) / n


NAMES = {"pred_b": "re-predicted, generated networks (features: generated networks of k')",
         "pred_a": "re-predicted, generated networks (features: observed subnetwork of k')",
         "nogen_b": "re-predicted, no generated networks (features: generated networks of k')",
         "nogen_a": "re-predicted, no generated networks (features: observed subnetwork of k')"}
rows = []
for (sid, k2), h in D.groupby(["sample_id", "k_prime"]):
    t = TRUTH.reindex(h.supplier).values
    k = int(h.k.iloc[0])
    for c, name in NAMES.items():
        rows.append(dict(sample_id=sid, k=k, k_prime=k2, method=name, spearman=stats.spearmanr(h[c].values, t)[0],
                         top20=top(h[c].values, t), runs_after_k=0))
    if (sid, k2) in C.index:
        r = C.loc[(sid, k2)]
        rows.append(dict(sample_id=sid, k=k, k_prime=k2, method="proposed (main run): observed scores kept",
                         spearman=r["proposed|spearman"], top20=r["proposed|top20"], runs_after_k=0))
        rows.append(dict(sample_id=sid, k=k, k_prime=k2, method="benchmark of k kept",
                         spearman=r["old benchmark|spearman"], top20=r["old benchmark|top20"], runs_after_k=0))
        rows.append(dict(sample_id=sid, k=k, k_prime=k2, method="benchmark simulated again at k' (needs runs)",
                         spearman=r["re-simulated benchmark|spearman"], top20=r["re-simulated benchmark|top20"],
                         runs_after_k=r["extra_runs_resimulated"]))
E = pd.DataFrame(rows)
E.to_csv("report/bias/pilot3_eval.csv", index=False)
pd.set_option("display.width", 220)
print("samples per k:", D.groupby("k").sample_id.nunique().to_dict())
for k, h in E.groupby("k"):
    for c in ("spearman", "top20"):
        print(f"\nfirst simulation at k = {k}: {c} over the suppliers visible at k'")
        print(h.pivot_table(index="method", columns="k_prime", values=c).round(3).to_string())
    print("runs after k:", h[h.method.str.startswith("benchmark simulated")].groupby("k_prime").runs_after_k.mean().round(0).to_dict())
W = E.pivot_table(index=["sample_id", "k_prime"], columns="method", values="spearman")
a = NAMES["pred_b"]
for b in ("proposed (main run): observed scores kept", "benchmark simulated again at k' (needs runs)", NAMES["nogen_b"], NAMES["pred_a"]):
    for sel, lab in ((W.index.get_level_values(1) == 86, "k' = 86"), ((W.index.get_level_values(1) < 86) & W[b].notna() & (W.index.get_level_values(1) > 0), "k' < 86")):
        d = (W[a] - W[b])[sel].dropna()
        d = d[[i for i in d.index if int(i[0][1:3]) != i[1]]]          # k' > k only
        if len(d) > 5:
            m = d.groupby(level=0).mean()                               # one value per sample
            print(f"Spearman {lab}: [{a[:42]}...] minus [{b[:45]}]: mean {m.mean():+.3f}, higher in {(m > 0).sum()} of {len(m)} samples, Wilcoxon p {stats.wilcoxon(m).pvalue:.4f}")
