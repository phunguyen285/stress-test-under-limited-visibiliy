"""Why the benchmark finds the most critical suppliers better (Results, Section 'The most critical suppliers').
1. Composition of the proposed ranking's top 10% and 20% of all 139 suppliers (k' = 86): how many places go to newly
   visible suppliers, and how many of these are truly in the top set.
2. Scale of the scores against the ground truth: median log(score / true impact) for the observed suppliers' procedure
   and benchmark scores and for the predictions of the newly visible suppliers.
3. Panasonic: rank among the observed suppliers by k, and its materials without a backup with lead times of 33 weeks or
   more, with the number of products that use each and how many are observed per sample.
Writes report/paper/T12_top_composition.csv.  Run: python tools/top_composition.py
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import netgen as ng
import experiments as ex

S = pd.read_csv("report/experiment/scores.csv.gz"); NEW = pd.read_csv("report/experiment/new_suppliers.csv.gz")
GT = pd.read_csv("report/ground_truth/impacts.csv")
T = GT[GT.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean().sort_values(ascending=False)
N = NEW[NEW.k_prime == 86]
rows = []
for sid, h in S.groupby("sample_id"):
    h = h.set_index("supplier"); k = int(h.k.iloc[0]); new = N[N.sample_id == sid].set_index("supplier")
    sc = pd.concat([h.procedure, new.pred]).sort_values(ascending=False)
    r = dict(sample_id=sid, k=k)
    for M in (14, 28):
        top = set(T.index[:M]); sel = list(sc.index[:M]); nsel = [s for s in sel if s in new.index]
        r[f"top{M}_new_places"] = len(nsel); r[f"top{M}_new_correct"] = len(set(nsel) & top)
        r[f"top{M}_new_truly_critical"] = len(set(new.index) & top)
    to, tn = T.reindex(h.index).clip(lower=1), T.reindex(new.index).clip(lower=1)
    r["logratio_observed_procedure"] = np.median(np.log(h.procedure.clip(lower=1) / to))
    r["logratio_observed_benchmark"] = np.median(np.log(h.benchmark.clip(lower=1) / to))
    r["logratio_new_prediction"] = np.median(np.log(new.pred.clip(lower=1) / tn))
    if "Panasonic" in h.index:
        r["panasonic_rank_benchmark"] = h.benchmark.rank(ascending=False)["Panasonic"]
        r["panasonic_rank_proposed"] = h.procedure.rank(ascending=False)["Panasonic"]
    rows.append(r)
D = pd.DataFrame(rows)
D.to_csv("report/paper/T12_top_composition.csv", index=False)
pd.set_option("display.width", 250)
print(D.drop(columns="sample_id").groupby("k").mean().round(2).T.to_string())
print("Panasonic, mean rank over all samples: benchmark", round(D.panasonic_rank_benchmark.mean(), 1),
      "proposed", round(D.panasonic_rank_proposed.mean(), 1), "| true rank among all 139:", int(T.rank(ascending=False)["Panasonic"]))
slots, links = ng.load_data("data")
pm = slots[slots.supplier == "Panasonic"].material.unique()
nob = sorted(set(pm) - set(links[(links.material.isin(pm)) & (links.role == "backup")].material))
lt = links[(links.material.isin(nob)) & (links.supplier == "Panasonic")].set_index("material").lead_time_weeks
long = lt[lt >= 33]
users = slots[slots.material.isin(long.index)].groupby("material")["product"].nunique()
print(f"Panasonic: {len(pm)} active materials, {len(nob)} without a backup, {len(long)} of them with lead times of "
      f"{long.min():.0f}-{long.max():.0f} weeks, used by {users.min()}-{users.max()} of the 86 products (median {users.median():.0f})")
obs = {}
for k in sorted(S.k.unique()):
    c = [len(set(long.index) & set(slots[slots["product"].isin(ex.sample_products(slots, k, j))].material)) for j in sorted(S[S.k == k].j.unique())]
    obs[int(k)] = (round(float(np.mean(c)), 2), int(sum(x == 0 for x in c)))
print("long-lead materials without a backup observed per sample (mean, samples with none):", obs)
