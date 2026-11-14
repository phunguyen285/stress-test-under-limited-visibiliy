"""Analysis of run_repredict.py (simulates nothing). Written before the run; it works on the samples finished so far.

Every method ranks the suppliers visible at k' (the first k' products of draw j; 86 = the full network) after one
simulation at k, and is scored against the ground truth on those suppliers.

  method                              suppliers observed at k           newly visible suppliers     runs after k
  scores kept (current)               procedure's scores                frozen surrogate            0
  re-predicted (generated features)   frozen surrogate, features in the generated networks of k'    0
  re-predicted (observed features)    frozen surrogate, features in the observed subnetwork of k'   0
  no generated networks, re-predicted surrogate trained on the benchmark at k, all suppliers        0
  no generated networks, scores kept  benchmark at k                    that surrogate              0
  benchmark kept                      benchmark at k                    ranked last                 0
  benchmark simulated again           benchmark of the k' products (k' <= 40)                       benchmark at k'

Primary comparison: re-predicted (generated features) against scores kept, Spearman, k' > k.
Tests: paired Wilcoxon over the samples of one (k, k'), two-sided; Holm over the 8 k of one view and measure.
Decision rule (fixed before the run): adopt re-prediction for k' > k if it is significantly better than scores kept
on Spearman at 6 or more of the 8 k in the views k' = k + 10 and k' = 86, and not significantly worse on the regret of
the top 20% at any k of these views.

  python repredict_eval.py [paper | supplier_first]
"""
import math, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import stats

from stresstest.stats_tests import zeroed
from sklearn.ensemble import GradientBoostingRegressor

from stresstest import netgen as ng
from stresstest import experiments as ex
from stresstest import mrp_sim as ms
from stresstest import surrogate as sg

GEN, OUT = "paper", None          # set by evaluate()
N_ALL = None                      # products of the full network; set by evaluate()
PRIMARY, CURRENT = "re-predicted (generated features)", "scores kept (current)"
MEASURES = ("spearman", "top10", "top20", "regret10", "regret20")
HIGHER = {"spearman": 1, "top10": 1, "top20": 1, "regret10": -1, "regret20": -1}


def visible_features(arg):
    k2, j = arg
    slots, links = ng.load_data(ex.DATA_DIR)
    prods = sorted(slots["product"].unique()) if k2 == N_ALL else ex.sample_products(slots, k2, j)
    net = ng.to_mrp(ng.build_network(slots, links, prods)[0])[0]
    F = sg.supplier_features(net, ms.Demand.equal(net.shape[0]), ex.scenario_settings(net), ex.active_suppliers(net))
    return (k2, j), pd.DataFrame(sg.percentiles(F), index=F.supplier.to_numpy())


def measures(x, t):
    o = dict(spearman=stats.spearmanr(x, t)[0])
    for q in (0.1, 0.2):
        m = int(math.ceil(q * len(t)))
        tt, tx = np.argsort(-t, kind="stable")[:m], np.argsort(-x, kind="stable")[:m]
        o[f"top{round(100 * q)}"] = len(set(tt) & set(tx)) / m
        o[f"regret{round(100 * q)}"] = 100 * (t[tt].sum() - t[tx].sum()) / t[tt].sum()
    return o


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    res = np.empty(m)
    res[order] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * pv[order]))
    out[ok] = res
    return out


def evaluate(generator="paper"):
    """The analysis of update.run(): every table of the update, the tests and the decision rule."""
    global GEN, OUT, N_ALL
    GEN, OUT = generator, f"{ex.REP_OUT}/{generator}"
    N_ALL = ng.load_data(ex.DATA_DIR)[0]["product"].nunique()
    FULL = f"k' = {N_ALL}"
    A = pd.read_csv(f"{OUT}/all_suppliers.csv.gz")
    PR = pd.read_csv(f"{OUT}/procedure.csv.gz")
    SC = pd.read_csv(f"{ex.EXP_OUT}/scores.csv.gz")[["sample_id", "supplier", "benchmark", "benchmark_runs"]]
    GT = pd.read_csv(f"{ex.GT_OUT}/impacts.csv")
    TRUTH = GT[GT.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean()
    keys = sorted({(int(r.k_prime), int(r.j)) for r in A[["k_prime", "j"]].drop_duplicates().itertuples()}
                  | {(int(r.k), int(r.j)) for r in A[["k", "j"]].drop_duplicates().itertuples()})
    with Pool(ex.n_jobs()) as pool:
        FEAT = dict(pool.map(visible_features, keys))
    BENCH = {sid: h.set_index("supplier") for sid, h in SC.groupby("sample_id")}
    PROC = {sid: h.set_index("supplier").procedure for sid, h in PR.groupby("sample_id")}
    GBT = sg.ProcSettings().gbt
    rows = []
    for sid, h in A.groupby("sample_id"):
        k, j = int(h.k.iloc[0]), int(h.j.iloc[0])
        b, p = BENCH[sid].benchmark, PROC[sid]
        Fk = FEAT[(k, j)].reindex(b.index)
        nogen = GradientBoostingRegressor(loss="squared_error", random_state=ex._seed(7, k, j), **GBT).fit(
            Fk.to_numpy(), np.log1p(np.maximum(b.to_numpy(), 0)))
        for k2, g in h.groupby("k_prime"):
            g = g.set_index("supplier")
            t = TRUTH.reindex(g.index).to_numpy()
            ob = g.observed_at_k.to_numpy(bool)
            ng_pred = np.expm1(nogen.predict(FEAT[(int(k2), j)].reindex(g.index).to_numpy()))
            kept = g.pred_gen.to_numpy().copy()
            kept[ob] = p.reindex(g.index[ob]).to_numpy()
            bk = np.full(len(g), -1.0)
            bk[ob] = b.reindex(g.index[ob]).to_numpy()
            ngk = ng_pred.copy()
            ngk[ob] = bk[ob]
            ranks = {CURRENT: kept, PRIMARY: g.pred_gen.to_numpy(), "re-predicted (observed features)": g.pred_obs.to_numpy(),
                     "no generated networks, re-predicted": ng_pred, "no generated networks, scores kept": ngk,
                     "benchmark kept": bk}
            runs = {m: 0 for m in ranks}
            tid = ex.sample_id(int(k2), j)
            if k < k2 <= max(ex.STOP_K) and tid in BENCH and set(g.index) <= set(BENCH[tid].index):
                ranks["benchmark simulated again"] = BENCH[tid].benchmark.reindex(g.index).to_numpy()
                runs["benchmark simulated again"] = int(BENCH[tid].benchmark_runs.sum())
            if k2 == k:                               # no growth: the rank average of the benchmark and the procedure
                r = lambda v: stats.rankdata(v)       # noqa: E731
                ranks["benchmark + procedure (rank average)"] = r(bk) + r(kept)
                runs["benchmark + procedure (rank average)"] = 0
            for m, x in ranks.items():
                rows.append(dict(sample_id=sid, k=k, j=j, k_prime=int(k2), suppliers=len(g), new=int((~ob).sum()),
                                 method=m, runs_after_k=runs[m], **measures(np.asarray(x, float), t)))
    E = pd.DataFrame(rows)
    E.to_csv(f"{OUT}/eval.csv.gz", index=False)
    pd.set_option("display.width", 230); pd.set_option("display.max_rows", 200)
    print(f"{GEN}: {E.sample_id.nunique()} samples; samples per k: {E.groupby('k').sample_id.nunique().to_dict()}")

    # tests of the primary method against every other method, by view
    VIEWS = {"k' = k": E[E.k_prime == E.k], "k' = k + 10": E[E.k_prime == E.k + 10], FULL: E[E.k_prime == N_ALL]}
    T = []
    for view, sel in VIEWS.items():
        for meas in MEASURES:
            W = sel.pivot_table(index=["k", "sample_id"], columns="method", values=meas)
            for m in W.columns:
                for k, g in W.groupby("k"):
                    o = dict(view=view, measure=meas, method=m, k=k, samples=int(g[m].notna().sum()), mean=g[m].mean())
                    if m != PRIMARY and PRIMARY in g:
                        d = (g[PRIMARY] - g[m]).dropna()
                        o.update(diff=d.mean(), p=stats.wilcoxon(zeroed(d)).pvalue if len(d) > 5 and (zeroed(d) != 0).any() else np.nan)
                    T.append(o)
    T = pd.DataFrame(T)
    T["p_holm"] = T.groupby(["view", "measure", "method"], group_keys=False)["p"].transform(
        lambda s: pd.Series(holm(s.to_numpy()), index=s.index)) if "p" in T else np.nan
    T["sig"] = np.where(T.p_holm < 0.05, np.where(T["diff"] * T.measure.map(HIGHER) > 0, "primary better", "primary worse"), "n.s.")
    T.loc[T.method == PRIMARY, "sig"] = ""
    T.to_csv(f"{OUT}/tab_tests.csv", index=False)
    for view in VIEWS:
        for meas in ("spearman", "top20", "regret10", "regret20"):
            t = T[(T.view == view) & (T.measure == meas)]
            if t.empty:
                continue
            mark = t.assign(cell=t["mean"].map("{:.3f}".format) + t.sig.map({"primary better": " +", "primary worse": " -"}).fillna(""))
            print(f"\n{view}: {meas}   (+ / -: the primary method is significantly better / worse, Holm over k)")
            print(mark.pivot(index="method", columns="k", values="cell").to_string())
    G = E[E.method.isin([CURRENT, PRIMARY, "no generated networks, re-predicted", "benchmark simulated again"])]
    G.pivot_table(index=["method", "k"], columns="k_prime", values="spearman").to_csv(f"{OUT}/tab_grid_spearman.csv")
    print("\nSpearman, every (k, k'), mean over the samples")
    print(G.pivot_table(index=["k", "method"], columns="k_prime", values="spearman").round(3).to_string())
    print("\nruns of the benchmark simulated again at k' (mean):",
          E[E.method == "benchmark simulated again"].groupby("k_prime").runs_after_k.mean().round(0).to_dict())

    # the two generators on the samples they share
    other = f"{ex.REP_OUT}/{'paper' if GEN != 'paper' else 'supplier_first'}/eval.csv.gz"
    if os.path.exists(other):
        O = pd.read_csv(other)
        M = E.merge(O, on=["sample_id", "k", "k_prime", "method"], suffixes=("", "_other"))
        M = M[M.method.isin([CURRENT, PRIMARY])]
        print(f"\n{GEN} minus the other generator, the {M.sample_id.nunique()} samples they share (paired Wilcoxon over the samples)")
        for view, sel in (("k' = k", M[M.k_prime == M.k]), ("k' = k + 10", M[M.k_prime == M.k + 10]), (FULL, M[M.k_prime == N_ALL])):
            for m, g in sel.groupby("method"):
                for meas in ("spearman", "regret20"):
                    d = g[meas] - g[f"{meas}_other"]
                    p = stats.wilcoxon(zeroed(d)).pvalue if len(d) > 5 and (zeroed(d) != 0).any() else np.nan
                    print(f"  {view:12s} {m:36s} {meas:9s} {d.mean():+.3f}  (p = {p:.3f}, {len(d)} samples)")

    # the decision rule
    def count(view, meas, kind):
        t = T[(T.view == view) & (T.measure == meas) & (T.method == CURRENT)]
        return int((t.sig == kind).sum()), int(t.k.nunique())
    print("\nDecision rule: re-predicted (generated features) against scores kept")
    ok = True
    for view in ("k' = k + 10", FULL):
        b, n = count(view, "spearman", "primary better")
        w, _ = count(view, "regret20", "primary worse")
        print(f"  {view}: Spearman significantly better at {b} of {n} k; regret of the top 20% significantly worse at {w} k")
        ok &= b >= 6 and w == 0
    print("  -> " + ("ADOPT re-prediction for k' > k" if ok and E.k.nunique() == 8 else
                     "do not adopt (or the run is incomplete)"))
