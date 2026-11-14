"""The partial-map bias (Section 3.6, Appendix G): what a partial map can and cannot identify, checked on the
experiment's stored results (no simulation).

Model (assumptions A1-A3 of Section 3.6): N products, supplier s serves b_s of them (its breadth) and its impact is the
sum of its per-product losses, y_s = sum_{p in P_s} l_ps (A1); the observed products are a uniform random k-subset
(A2); a supplier's per-product losses are exchangeable across its products (A3). The benchmark scores an observed
supplier by the losses of its x_s observed products.
  Proposition 1: E[benchmark_s | s observed] = (k/N) y_s / pi_s,  pi_s = 1 - C(N - b_s, k) / C(N, k).
  Proposition 2: the observed data inform b_s only through x_s; the best score from the map is
                 (benchmark_s / x_s) E[b_s | x_s], with E[b | x] from the hypergeometric likelihood and a breadth prior.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import comb


def p_observed(b, k, N):
    """pi: probability that a supplier serving b of N products serves at least one of k products drawn at random."""
    return 1.0 - comb(N - np.asarray(b), k) / comb(N, k)


def posterior_breadth(x, k, N, prior):
    """E[b | x]: posterior mean breadth of a supplier with x of its products among k observed (hypergeometric
    likelihood), prior: Series breadth -> probability."""
    bs, w0 = prior.index.to_numpy(), prior.to_numpy()
    w = w0 * comb(bs, x) * comb(N - bs, k - x)
    return float((bs * w).sum() / w.sum())


def inputs(cfg):
    """True breadth and impact of every supplier, the experiment's scores with each supplier's observed count x."""
    from stresstest import experiments as ex, netgen as ng
    slots, _ = ng.load_data(cfg.data)
    N = slots["product"].nunique()
    sl = slots[slots.supplier.fillna("") != ""]
    b = sl.groupby("supplier")["product"].nunique()
    G = pd.read_csv(f"{ex.GT_OUT}/impacts.csv")
    y = G[G.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean()
    S = pd.read_csv(f"{ex.EXP_OUT}/scores.csv.gz")
    SM = pd.read_csv(f"{ex.STAGE1_OUT}/samples.csv").set_index("sample_id")
    parts = []
    for sid, h in S.groupby("sample_id"):
        prods = set(SM.loc[sid, "products"].split(";"))
        x = sl[sl["product"].isin(prods)].groupby("supplier")["product"].nunique()
        parts.append(h.assign(x=h.supplier.map(x)))
    S = pd.concat(parts, ignore_index=True)
    S = S[S.supplier.isin(y.index) & S.supplier.isin(b.index)].assign(b=lambda d: d.supplier.map(b),
                                                                       y=lambda d: d.supplier.map(y))
    return S, b, y, N


def proposition1(S, N):
    """Per k: the benchmark's mean score of each supplier over the samples in which it is observed, against the
    prediction (k/N) y / pi; and the inflation by breadth class."""
    S = S.assign(pi=p_observed(S.b, S.k, N))
    A = (S.groupby(["k", "supplier"]).agg(bench=("benchmark", "mean"), y=("y", "first"), b=("b", "first"),
                                          pi=("pi", "first"), samples=("benchmark", "size")).reset_index())
    A = A[A.y > 1].assign(pred=lambda d: d.y * (d.k / N) / d.pi)
    fit = []
    for k, h in A.groupby("k"):
        r = stats.linregress(np.log(h.pred), np.log(h.bench.clip(lower=1e-3)))
        fit.append(dict(k=k, suppliers=len(h), slope=r.slope, r2=r.rvalue ** 2,
                        level=float(np.exp(np.median(np.log(h.bench.clip(lower=1e-3) / h.pred)))),
                        spearman=stats.spearmanr(h.bench, h.pred)[0]))
    A = A.assign(inflation=lambda d: d.bench / (d.y * d.k / N), predicted=lambda d: 1 / d.pi,
                 breadth=lambda d: pd.cut(d.b, [0, 1, 3, 10, 1000], labels=["1", "2-3", "4-10", "11+"]))
    infl = A.groupby("breadth", observed=True).agg(cases=("inflation", "size"), observed=("inflation", "median"),
                                                  predicted=("predicted", "median"))
    return pd.DataFrame(fit).set_index("k"), infl


def proposition2(S, b, y, N):
    """Per k: Spearman correlation with the truth of the benchmark, of the best correction from the map
    (benchmark / x * E[b | x], breadth prior = the full network's breadth distribution: an upper bound on what the
    map identifies), of the oracle (benchmark / x * true b) and of the proposed approach."""
    prior = b.value_counts(normalize=True).sort_index()
    cache = {}
    rows = []
    for sid, h in S.groupby("sample_id"):
        k = int(h.k.iloc[0])
        eb = h.x.map(lambda v: cache.setdefault((int(v), k), posterior_breadth(int(v), k, N, prior)))
        t = h.y
        rows.append(dict(k=k, benchmark=stats.spearmanr(h.benchmark, t)[0],
                         best_from_map=stats.spearmanr(h.benchmark / h.x * eb, t)[0],
                         oracle_breadth=stats.spearmanr(h.benchmark / h.x * h.b, t)[0],
                         proposed=stats.spearmanr(h.procedure, t)[0]))
    R = pd.DataFrame(rows).groupby("k").mean()
    R["recoverable"] = R.best_from_map - R.benchmark
    R["cost_of_bias"] = R.oracle_breadth - R.benchmark
    return R
