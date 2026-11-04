"""Value of the generated networks in mapped products (abstract, Results).

Full-network Spearman (all 139 suppliers, k' = 86) of the proposed approach at k visible products, and the number of
visible products k_eq at which the same surrogate trained on the visible network only (no generated networks) reaches
the same mean Spearman (linear interpolation between the k of the design). Paired Wilcoxon test of the difference at
each k. Means over the 50 draws per k.

Writes report/paper/T7_mapping_equivalent.csv.
Run: python tools/mapping_equivalent.py
"""
import numpy as np
import pandas as pd
from scipy import stats

C = pd.read_csv("report/experiment/comparisons.csv.gz")
F = C[C.k_prime == 86]
P, S = "proposed|spearman", "observed-network surrogate|spearman"
g = F.groupby("k")[[P, S]].mean()
ks, s = g.index.to_numpy(), g[S].to_numpy()
rows = []
for k, h in F.groupby("k"):
    v = g.loc[k, P]
    k_eq = float(np.interp(v, s, ks)) if v <= s.max() else np.nan
    d = h[P] - h[S]
    rows.append(dict(k=k, samples=len(h), proposed=v, without_generated=g.loc[k, S], diff=d.mean(),
                     p=stats.wilcoxon(d).pvalue, k_eq=k_eq, extra_products=k_eq - k, ratio=k_eq / k))
T = pd.DataFrame(rows)
T.to_csv("report/paper/T7_mapping_equivalent.csv", index=False)
print(T.round(3).to_string(index=False))
