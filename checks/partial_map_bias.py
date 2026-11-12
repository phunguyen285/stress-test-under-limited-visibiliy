"""Partial-map bias: test of the inclusion-conditioning proposition and of simulation-free corrections.

Reads the saved results only (no simulation):
  report/experiment/scores.csv.gz, new_suppliers.csv.gz, report/ground_truth/impacts.csv,
  data/slots.csv, data/generated/stage1/samples.csv
Writes report/bias/*.csv.   Run from the repository root:  python checks/partial_map_bias.py
"""
import math, os
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

OUT = "report/bias"
os.makedirs(OUT, exist_ok=True)
SCEN = [f"T53_D{d:02d}" for d in range(4, 13)]          # experiments.EXP_SCENARIOS

slots = pd.read_csv("data/slots.csv").dropna(subset=["supplier"])
SMP = pd.read_csv("data/generated/stage1/samples.csv").set_index("sample_id")
SC = pd.read_csv("report/experiment/scores.csv.gz")
NEW = pd.read_csv("report/experiment/new_suppliers.csv.gz")
GT = pd.read_csv("report/ground_truth/impacts.csv")
TRUTH = GT[GT.scenario_l1.isin(SCEN)].groupby("supplier")["mean"].mean()
P = slots["product"].nunique()
NEW = NEW[NEW.k_prime == P]
GS = pd.read_csv("report/bias/generated_shares.csv.gz") if os.path.exists("report/bias/generated_shares.csv.gz") else None
PS = slots.drop_duplicates(["product", "supplier"])
B_FULL = PS.groupby("supplier").size()                    # breadth in the full network
W_FULL = slots.groupby("supplier").q.sum()               # load in the full network (equal demand)


def incl(b, k):                                           # Pr(supplier with breadth b is observed), k of P products
    return 1 - np.exp(special.gammaln(P - b + 1) + special.gammaln(P - k + 1)
                      - special.gammaln(P - b - k + 1) - special.gammaln(P + 1)) if b + k <= P else 1.0


def fit_beta(x, k):
    """Beta prior of a supplier's product share p, zero-truncated beta-binomial likelihood of observed breadths x."""
    def nll(th):
        a, b = np.clip(np.exp(th), 1e-3, 1e3)
        lp = stats.betabinom.logpmf(x, k, a, b)
        l0 = stats.betabinom.logpmf(0, k, a, b)
        return -(lp - np.log1p(-np.exp(l0))).sum()
    best = min((optimize.minimize(nll, s, method="Nelder-Mead") for s in ([-1, 1], [0, 2], [-3, 0])), key=lambda r: r.fun)
    return np.clip(np.exp(best.x), 1e-3, 1e3)


def trunc_mle(x, k):                                      # zero-truncated binomial MLE of p, per supplier
    out = np.zeros(len(x))
    for i, xi in enumerate(x):
        if xi >= k:
            out[i] = 1.0
        elif xi > 1:
            out[i] = optimize.brentq(lambda p: p / (1 - (1 - p) ** k) - xi / k, 1e-9, 1 - 1e-9)
    return out


def prec(x, t, share):
    m = int(math.ceil(share * len(t)))
    return len(set(np.argsort(-x, kind="stable")[:m]) & set(np.argsort(-t, kind="stable")[:m])) / m


def regret(x, t, share):
    m = int(math.ceil(share * len(t)))
    best = np.sort(t)[::-1][:m].sum()
    return (best - t[np.argsort(-x, kind="stable")[:m]].sum()) / best


def measures(x, t):
    return dict(spearman=stats.spearmanr(x, t)[0], top10=prec(x, t, .1), top20=prec(x, t, .2),
                regret10=regret(x, t, .1), regret20=regret(x, t, .2))


def pct_in(ref, x):
    ref = np.sort(np.asarray(ref, float))
    return np.searchsorted(ref, np.asarray(x, float), side="right") / len(ref)


rows, sup_rows = [], []
for sid, o in SC.groupby("sample_id"):
    o = o.set_index("supplier")
    k = int(o.k.iloc[0])
    prods = SMP.loc[sid, "products"].split(";")
    assert len(prods) == k
    so = slots[slots["product"].isin(prods)]
    b_obs = so.drop_duplicates(["product", "supplier"]).groupby("supplier").size().reindex(o.index)
    assert b_obs.notna().all(), sid
    w_obs = so.groupby("supplier").q.sum().reindex(o.index)
    b = B_FULL.reindex(o.index)
    t = TRUTH.reindex(o.index).values
    pi = np.array([incl(int(v), k) for v in b])
    x = b_obs.values.astype(int)
    a_, b_ = fit_beta(x, k)
    p_eb = (a_ + x) / (a_ + b_ + k)
    bench, proc = o.benchmark.values, o.procedure.values
    meth = {
        "benchmark": bench,
        "proposed": proc,
        "oracle breadth": bench * (b.values / P) / (x / k),          # true breadth: upper bound, not feasible
        "oracle inclusion": bench * pi,                              # true inclusion probability: not feasible
        "truncated MLE": bench * trunc_mle(x, k) / (x / k),
        "EB breadth": bench * p_eb / (x / k),                        # feasible: observed breadths only
    }
    if GS is not None:                                               # shares in the generated networks at P*
        g = GS[GS.sample_id == sid].set_index("supplier").reindex(o.index)
        assert g.b_obs.notna().all(), sid
        meth["generator-scaled (breadth)"] = bench * (g.b_gen / g.b_obs).values   # feasible
        meth["generator-scaled (load)"] = bench * (g.w_gen / g.w_obs).values      # feasible
        meth["oracle load"] = bench * (g.w_full / g.w_obs).values                 # not feasible
    r = lambda v: stats.rankdata(v) / len(v)
    meth["combined (bench+prop)"] = (r(bench) + r(proc)) / 2
    meth["combined (EB+prop)"] = (r(meth["EB breadth"]) + r(proc)) / 2
    conc = (w_obs / w_obs.sum()) / (W_FULL.reindex(o.index) / W_FULL.sum())
    top_c = (conc.rank(ascending=False, method="first") <= math.ceil(.2 * len(o))).values
    rt = stats.rankdata(-t)
    for m, v in meth.items():
        err = np.abs(stats.rankdata(-v) - rt) / len(t)
        rows.append(dict(view="observed", method=m, sample_id=sid, k=k, **measures(np.asarray(v, float), t),
                         err_conc=err[top_c].mean(), err_rest=err[~top_c].mean()))
    # all 139 suppliers: newly visible ones by the frozen surrogate (benchmark: last)
    new = NEW[NEW.sample_id == sid].set_index("supplier").pred
    idx = o.index.append(new.index)
    tt = TRUTH.reindex(idx).values
    ref = np.sort(proc)
    full = {"benchmark": np.r_[bench, np.full(len(new), -1.0)],
            "proposed": np.r_[proc, new.values]}
    for m in ("combined (bench+prop)", "combined (EB+prop)", "EB breadth", "oracle breadth") + (
            ("generator-scaled (breadth)", "generator-scaled (load)") if GS is not None else ()):
        own = meth[m] if m.startswith("combined") else r(meth[m])     # percentile scale; new: percentile of the prediction
        full[m + (" + surrogate" if not m.startswith("combined") else "")] = np.r_[own, pct_in(ref, new.values)]
    for m, v in full.items():
        rows.append(dict(view="all", method=m, sample_id=sid, k=k, **measures(np.asarray(v, float), tt)))
    sup_rows.append(pd.DataFrame(dict(sample_id=sid, k=k, supplier=o.index, b=b.values, b_obs=x, pi=pi, truth=t,
                                      benchmark=bench, procedure=proc, a=a_, bb=b_)))

EV = pd.DataFrame(rows)
SUP = pd.concat(sup_rows, ignore_index=True)
EV.to_csv(f"{OUT}/corrections_eval.csv.gz", index=False)

# ---- A. the proposition: E[observed impact | observed] = (k/P) * true impact / pi
SUP["ratio"] = SUP.benchmark * P / SUP.k / SUP.truth
agg = SUP[SUP.truth > 1].groupby(["k", "supplier"]).agg(ratio=("ratio", "mean"), pi=("pi", "first"), b=("b", "first"),
                                                         n=("ratio", "size")).reset_index()
agg = agg[agg.n >= 5]
agg["pred"] = 1 / agg.pi
A = []
for k, h in agg.groupby("k"):
    sl = stats.linregress(np.log(h.pred), np.log(h.ratio))
    A.append(dict(k=k, suppliers=len(h), slope=sl.slope, se=sl.stderr, intercept=sl.intercept, r2=sl.rvalue ** 2,
                  median_ratio_b1=h[h.b == 1].ratio.median(), pred_b1=P / k,
                  median_ratio_broad=h[h.b >= 20].ratio.median()))
A = pd.DataFrame(A)
A.to_csv(f"{OUT}/proposition_check.csv", index=False)
sl = stats.linregress(np.log(agg.pred), np.log(agg.ratio))
print("A. log(observed/true impact, scaled by P/k) on log(1/pi), supplier means by k")
print(A.round(3).to_string(index=False))
print(f"pooled slope {sl.slope:.3f} (se {sl.stderr:.3f}), intercept {sl.intercept:.3f}, R2 {sl.rvalue**2:.3f}\n")
# unconditional: the observed impact (0 when unobserved) is proportional to the true impact
unc = SUP.groupby(["k", "supplier"]).benchmark.sum().div(50).reset_index()
unc["scaled"] = unc.benchmark * P / unc.k
unc["truth"] = unc.supplier.map(TRUTH)
print("unconditional: sum over suppliers of scaled observed impact / truth, by k")
print(unc.groupby("k").apply(lambda h: h.scaled.sum() / TRUTH.sum()).round(3).to_string(), "\n")

# ---- B. corrections
def table(view, cols):
    h = EV[EV.view == view]
    out = h.groupby(["method", "k"])[cols].mean().unstack("k")
    return out

pd.set_option("display.width", 250)
for view in ("observed", "all"):
    for c in ("spearman", "top10", "regret10", "regret20") + (("err_conc",) if view == "observed" else ()):
        tb = EV[EV.view == view].pivot_table(index="method", columns="k", values=c)
        if c.startswith(("regret", "err")):
            tb = tb * 100
        print(f"{view}: {c}"); print(tb.round(3).to_string(), "\n")
        tb.to_csv(f"{OUT}/tab_{view}_{c}.csv")

# paired tests against the benchmark and the proposed approach (Wilcoxon, Holm over k)
def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o])); r = np.empty(m); r[o] = adj
    return r

T = []
for view in ("observed", "all"):
    h = EV[EV.view == view]
    for c in ("spearman", "top10", "regret10", "regret20"):
        W = h.pivot_table(index=["k", "sample_id"], columns="method", values=c)
        for m in W.columns:
            for ref in ("benchmark", "proposed"):
                if m == ref:
                    continue
                ps, ds = [], []
                for k, g in W.groupby("k"):
                    d = (g[m] - g[ref]).dropna()
                    ps.append(stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0); ds.append(d.mean())
                ph = holm(ps)
                sign = -1 if c.startswith("regret") else 1
                T.append(dict(view=view, measure=c, method=m, against=ref, mean_diff=np.mean(ds),
                              better=int(sum((p < .05) and sign * d > 0 for p, d in zip(ph, ds))),
                              worse=int(sum((p < .05) and sign * d < 0 for p, d in zip(ph, ds)))))
T = pd.DataFrame(T)
T.to_csv(f"{OUT}/tests.csv", index=False)
print("number of k (of 8) at which the method is significantly better / worse (Holm)")
print(T.to_string(index=False))
print("\nEB prior (a, b), median by k"); print(SUP.groupby("k")[["a", "bb"]].median().round(3).to_string())

if GS is not None:
    # how much of the needed correction the generated networks supply: log(full/observed share) on log(generated/observed)
    print("\nC. correction supplied by the generated networks (breadth share of the observed suppliers)")
    C = []
    for k, h in GS.groupby("k"):
        need, got = np.log(h.b_full / h.b_obs), np.log(h.b_gen / h.b_obs)
        sl = stats.linregress(got, need)
        C.append(dict(k=k, mean_needed=need.mean(), mean_supplied=got.mean(), share_supplied=got.mean() / need.mean(),
                      corr=np.corrcoef(got, need)[0, 1], slope=sl.slope,
                      needed_b1=need[h.b_obs * k < 1.5].mean(), supplied_b1=got[h.b_obs * k < 1.5].mean()))
    C = pd.DataFrame(C); C.to_csv(f"{OUT}/generator_correction.csv", index=False)
    print(C.round(3).to_string(index=False))
