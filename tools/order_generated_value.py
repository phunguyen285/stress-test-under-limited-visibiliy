"""Does the value of the generated networks depend on which products are mapped? (Results, 'which products are mapped')
The random samples of each k differ by chance in the size of the mapped products (mean number of materials of the
mapped products relative to the portfolio mean, as in tools/duration_and_order.py). For each sample: the gain of the
proposed approach over the surrogate without generated networks (all 139 suppliers, k' = 86, from comparisons.csv.gz;
newly visible suppliers only, from T11) and over the benchmark (observed suppliers). Reported by thirds of the samples of
each k, and as the rank correlation of the gain with the size over all 400 samples, within k (both ranked within k).
Writes report/paper/T13_order_generated_value.csv.  Run: python tools/order_generated_value.py
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from scipy import stats
import netgen as ng
import experiments as ex

slots, links = ng.load_data("data")
size = slots.groupby("product").size(); mean_all = size.mean()
smp = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv").set_index("sample_id")
C = pd.read_csv("report/experiment/comparisons.csv.gz")
F = C[C.k_prime == 86].set_index("sample_id"); O = C[C.k_prime == C.k].set_index("sample_id")
N = pd.read_csv("report/paper/T11_new_suppliers.csv").pivot(index="sid", columns="m", values="rho_new")
D = pd.DataFrame(index=F.index)
D["k"] = F.k
D["size"] = [size.reindex(smp.loc[s, "products"].split(";")).mean() / mean_all for s in D.index]
D["gain_all139_vs_without_generated"] = F["proposed|spearman"] - F["observed-network surrogate|spearman"]
D["gain_new_vs_without_generated"] = (N["proposed"] - N["surrogate without generated networks"]).reindex(D.index)
D["gain_observed_vs_benchmark"] = O["proposed|spearman"] - O["old benchmark|spearman"]
D["third"] = D.groupby("k")["size"].transform(lambda s: pd.qcut(s, 3, labels=["small", "middle", "large"]))
D.to_csv("report/paper/T13_order_generated_value.csv")
pd.set_option("display.width", 250)
cols = ["gain_all139_vs_without_generated", "gain_new_vs_without_generated", "gain_observed_vs_benchmark"]
print(D.groupby(["k", "third"], observed=True)[cols].mean().round(3).unstack("third").to_string())
r_size = D.groupby("k")["size"].rank(pct=True)
for c in cols:
    r, p = stats.spearmanr(r_size, D.groupby("k")[c].rank(pct=True)); print(f"{c}: rank correlation with size {r:+.2f}, p {p:.4f}")
print("size range per k:", D.groupby("k")["size"].agg(["min", "max"]).round(2).T.to_dict())
