"""Tables of checks/exchangeable_generator.py.  Usage: python checks/exchangeable_generator_eval.py [tag]"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

tag = "_" + sys.argv[1] if len(sys.argv) > 1 else ""
S = pd.read_csv(f"report/bias/exch_samples{tag}.csv")
U = pd.read_csv(f"report/bias/exch_suppliers{tag}.csv.gz")
P = 86
pd.set_option("display.width", 230)
print("A. added products against the true unmapped products (mean over samples)")
for c in ("audit_reuse_obs_mat", "audit_spp_obs", "audit_spp_new", "audit_spp"):
    print(c); print(S.pivot_table(index="variant", columns="k", values=c).round(3).rename(index={"observed only": "TRUE unmapped"}).to_string())
print("\nB. structural statistics at 86 products: relative error, median over samples (Table 1 of the paper)")
for c in ("n_suppliers", "n_materials", "repetition", "sup_per_product", "backup_share"):
    print(c); print((100 * S[S.variant != "observed only"].pivot_table(index="variant", columns="k", values=f"rel_{c}", aggfunc="median")).round(1).to_string())
print("\nC. feature-percentile error of the observed suppliers, percentile points (mean over samples)")
print("at the stopping size P*"); print((100 * S.pivot_table(index="variant", columns="k", values="errPs")).round(1).to_string())
print("at 86 products"); print((100 * S[S.variant != "observed only"].pivot_table(index="variant", columns="k", values="err86")).round(1).to_string())
U["true"] = (U.b_full - U.x) / (P - U.k)
U["gen"] = (U.b_gen86 - U.x) / (P - U.k)
U["frac"] = U.x / U.k
U["bin"] = pd.cut(U.frac, [0, .1, .2, .3, .45, .6, .8, .99, 1.0])
print("\nD. share of the unmapped / added products that an observed supplier serves, by its observed share x/k")
print(pd.concat([U[U.variant == U.variant.iloc[0]].groupby("bin").true.mean().rename("TRUE")]
                + [U[U.variant == v].groupby("bin").gen.mean().rename(v) for v in U.variant.unique()], axis=1).round(3).to_string())
out = []
for (v, k), h in U.groupby(["variant", "k"]):
    out.append(dict(variant=v, k=k, mae=(h.gen - h.true).abs().mean(), bias=(h.gen - h.true).mean(),
                    rank=np.mean([stats.spearmanr(g.gen, g.true)[0] for _, g in h.groupby("sample_id")]),
                    rank_naive=np.mean([stats.spearmanr(g.frac, g.true)[0] for _, g in h.groupby("sample_id")]),
                    corr_need=np.mean([np.corrcoef(np.log(g.b_gen86 / P / g.frac), np.log(g.b_full / P / g.frac))[0, 1]
                                       for _, g in h.groupby("sample_id")])))
O = pd.DataFrame(out)
for c in ("mae", "bias", "rank", "corr_need"):
    print(c); print(O.pivot_table(index="variant", columns="k", values=c).round(3).to_string())
print("rank agreement of the observed share x/k itself"); print(O[O.variant == O.variant.iloc[0]].set_index("k").rank_naive.round(3).to_frame().T.to_string())
# paired comparison of the two generators on the feature-percentile error
V = [v for v in S.variant.unique() if v != "observed only"]
if len(V) >= 2:
    for col in ("errPs", "err86"):
        W = S[S.variant.isin(V)].pivot_table(index=["k", "sample_id"], columns="variant", values=col)
        d = W[V[-1]] - W[V[0]]
        print(f"{col}: {V[-1]} minus {V[0]}: mean {100 * d.mean():.2f} points, better in {(d < 0).sum()} of {len(d)} samples, "
              f"Wilcoxon p {stats.wilcoxon(d).pvalue:.4f}; by k better in", d.groupby("k").apply(lambda x: int((x < 0).sum())).tolist(), "of", N_ := int(len(d) / d.index.get_level_values(0).nunique()))
