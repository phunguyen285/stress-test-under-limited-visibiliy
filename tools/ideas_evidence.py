import sys, math; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy import stats
import experiments as ex
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
S = pd.read_csv("report/experiment/scores.csv.gz"); NEW = pd.read_csv("report/experiment/new_suppliers.csv.gz")
GT = pd.read_csv("report/ground_truth/impacts.csv")
T = GT[GT.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean()
SMP = pd.read_csv("data/generated/stage1/samples.csv").set_index("sample_id")
S["truth"] = S.supplier.map(T)

print("### 1. reliability across samples (observed suppliers): Spearman and top-20% precision, mean / 10th percentile / SD")
rows = []
for sid, h in S.groupby("sample_id"):
    k = h.k.iloc[0]; t = h.truth.values; m = math.ceil(0.2 * len(h))
    tt = set(np.argsort(-t)[:m])
    for meth in ("benchmark", "procedure"):
        x = h[meth].values
        rows.append(dict(k=k, method=meth, rho=stats.spearmanr(x, t)[0], p20=len(set(np.argsort(-x)[:m]) & tt) / m))
R = pd.DataFrame(rows)
print(R.groupby(["k", "method"]).agg(rho_mean=("rho", "mean"), rho_p10=("rho", lambda v: v.quantile(.1)), rho_sd=("rho", "std"),
                                     p20_mean=("p20", "mean"), p20_p10=("p20", lambda v: v.quantile(.1)), p20_sd=("p20", "std")).round(3).unstack("method").to_string())

print("\n### 2. suppliers the visible network underrates: rank errors among observed suppliers")
rows = []
for sid, h in S.groupby("sample_id"):
    k = h.k.iloc[0]; n = len(h)
    rt = h.truth.rank(ascending=False); rb = h.benchmark.rank(ascending=False); ro = h.procedure.rank(ascending=False)
    under = (rb - rt) / n >= 0.15            # benchmark places it >= 15% of the list lower than its true position
    over = (rt - rb) / n >= 0.15
    for lab, mask in (("underrated", under), ("overrated", over), ("rest", ~(under | over))):
        if mask.sum():
            rows.append(dict(k=k, group=lab, n=int(mask.sum()), err_bench=((rb - rt).abs() / n)[mask].mean(), err_ours=((ro - rt).abs() / n)[mask].mean()))
U = pd.DataFrame(rows)
print(U.groupby(["group", "k"])[["n", "err_bench", "err_ours"]].mean().round(3).unstack("group").to_string())

print("\n### 3. disagreement between the two rankings as a signal of the benchmark's error (observed suppliers)")
rows = []
for sid, h in S.groupby("sample_id"):
    n = len(h); rt = h.truth.rank(ascending=False); rb = h.benchmark.rank(ascending=False); ro = h.procedure.rank(ascending=False)
    dis = (rb - ro).abs() / n; eb = (rb - rt).abs() / n
    q = dis >= dis.quantile(0.8)
    rows.append(dict(k=h.k.iloc[0], rho=stats.spearmanr(dis, eb)[0], err_top_dis=eb[q].mean(), err_rest=eb[~q].mean()))
D = pd.DataFrame(rows); print(D.groupby("k").mean().round(3).to_string())

print("\n### 4. magnitude: total impact of the observed suppliers, estimate / truth (median over samples)")
rows = []
for sid, h in S.groupby("sample_id"):
    k = int(h.k.iloc[0]); Ps = int(SMP.loc[sid, "P_star"])
    tot = h.truth.sum()
    rows.append(dict(k=k, bench=h.benchmark.sum() / tot, ours=h.procedure.sum() / tot,
                     bench_scaled=h.benchmark.sum() * 86 / k / tot, ours_scaled=h.procedure.sum() * 86 / Ps / tot,
                     logerr_bench=np.median(np.abs(np.log((h.benchmark.clip(lower=1) * 86 / k) / h.truth.clip(lower=1)))),
                     logerr_ours=np.median(np.abs(np.log((h.procedure.clip(lower=1) * 86 / Ps) / h.truth.clip(lower=1))))))
M = pd.DataFrame(rows); print(M.groupby("k").median().round(2).to_string())

print("\n### 5. trust flag: accuracy of accepted vs not accepted predictions of newly visible suppliers (full network, k'=86)")
rows = []
for sid, h in NEW[NEW.k_prime == 86].groupby("sample_id"):
    h = h.set_index("supplier"); t = T.reindex(h.index); n = len(h)
    rp = h.pred.rank(ascending=False); rt = t.rank(ascending=False)
    e = (rp - rt).abs() / n
    acc = h.accepted >= 0.5
    rows.append(dict(k=h.k.iloc[0], share_acc=acc.mean(), err_acc=e[acc].mean() if acc.any() else np.nan, err_rej=e[~acc].mean() if (~acc).any() else np.nan,
                     logerr_acc=np.median(np.abs(np.log(h.pred[acc].clip(lower=1) / t[acc].clip(lower=1)))) if acc.any() else np.nan,
                     logerr_rej=np.median(np.abs(np.log(h.pred[~acc].clip(lower=1) / t[~acc].clip(lower=1)))) if (~acc).any() else np.nan))
A = pd.DataFrame(rows); print(A.groupby("k").mean().round(3).to_string())

print("\n### 6. value of stage 1 in mapping units: full-network Spearman, proposed vs surrogate trained on the observed subnetwork")
C = pd.read_csv("report/experiment/comparisons.csv.gz"); F = C[C.k_prime == 86]
print(F.groupby("k")[["proposed|spearman", "observed-network surrogate|spearman", "old benchmark|spearman"]].mean().round(3).to_string())

print("\n### 7. one training, many updates: Spearman of all visible suppliers at each k', surrogate trained at k=5/10 vs re-running the benchmark at k'")
RC = pd.read_csv("report/experiment/rq1_combined.csv.gz")
for k0 in (5, 10):
    g = RC[(RC.k == k0)].groupby("k_prime")[["proposed|spearman", "re-simulated benchmark|spearman", "old benchmark|spearman", "extra_runs_resimulated", "suppliers"]].mean().round(3)
    print(f"trained at k={k0}"); print(g.to_string())

print("\n### 8. does the critical set depend on the outage length? (ground truth)")
P = GT[GT.t0 == 53].pivot(index="supplier", columns="duration", values="mean")
m = math.ceil(0.2 * len(P)); top = lambda c: set(P[c].sort_values(ascending=False).index[:m])
for d in (4, 8):
    print(f"D{d} vs D12: Spearman {stats.spearmanr(P[d], P[12])[0]:.3f}, top-20% overlap {len(top(d) & top(12))}/{m}")
print("suppliers in the top 20% for 12-week but not 4-week outages:", sorted(top(12) - top(4)))
