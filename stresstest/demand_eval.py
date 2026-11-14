"""Analysis of the unequal-demand runs (run_demand.py), fixed before the run.

Every measure is computed WITHIN a demand scenario: the rankings of a sample under scenario c70-a3 are scored against
the ground truth of c70-a3 (the full network simulated with the same demand levels), never against another scenario's
truth or a pooled one. Equal demand is a scenario of its own (the main run and its ground truth).

Per scenario and sample (observed suppliers of the sample): Spearman with the truth, precision and regret of the top
10% and 20%, for the benchmark, the proposed approach and their rank average. Tests: paired Wilcoxon over the samples
of each k, Holm over the 8 k.

Questions and rules
  Q1 (each scenario)  proposed vs benchmark: at which k is the proposed approach significantly better / worse?
  Q2 (does demand matter?)  gain = Spearman(proposed) - Spearman(benchmark); gain under the scenario minus gain under
     equal demand, paired by sample id. Design 1 (a0..a9, draws 0-4): demand counts as a reason if this difference is
     significantly positive at 5 or more of the 8 k (samples of all ten assignments pooled, one test per k), and the
     per-assignment means are reported to show the spread. Design 2 (typical, unusual): reported as they come.

  python demand_eval.py            # every tag in results/<network>/demand
Output: results/<network>/demand/eval_samples.csv.gz (one row per scenario x sample x method), eval_suppliers.csv.gz (one row
per scenario x sample x supplier: truth and the three scores), eval_tables.txt, eval_tests.csv.
"""
import glob, math, os
import numpy as np
import pandas as pd
from scipy import stats

from stresstest.stats_tests import zeroed

from stresstest import experiments as ex



def measures(v, t):
    out = dict(spearman=stats.spearmanr(v, t)[0])
    for qq in (.1, .2):
        n = int(math.ceil(qq * len(t)))
        tt, tv = np.argsort(-t, kind="stable")[:n], np.argsort(-v, kind="stable")[:n]
        out[f"top{int(qq * 100)}"] = len(set(tt) & set(tv)) / n
        out[f"regret{int(qq * 100)}"] = 100 * (t[tt].sum() - t[tv].sum()) / t[tt].sum()
    return out


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def score_scenario(tag, sc, truth):
    rows, sup = [], []
    for sid, h in sc.groupby("sample_id"):
        h = h[h.supplier.isin(truth.index)]
        t = truth.reindex(h.supplier).to_numpy()
        r = lambda v: stats.rankdata(v) / len(v)                                         # noqa: E731
        meth = {"benchmark": h.benchmark.to_numpy(), "proposed": h.procedure.to_numpy()}
        meth["rank average"] = (r(meth["benchmark"]) + r(meth["proposed"])) / 2
        for m, v in meth.items():
            rows.append(dict(scenario=tag, sample_id=sid, k=int(h.k.iat[0]), j=int(h.j.iat[0]), method=m,
                             suppliers=len(h), **measures(np.asarray(v, float), t)))
        sup.append(h[["sample_id", "k", "j", "supplier", "benchmark", "procedure"]].assign(scenario=tag, truth=t))
    return pd.DataFrame(rows), pd.concat(sup, ignore_index=True)


def load():
    E, U = [], []
    gt = pd.read_csv(f"{ex.GT_OUT}/impacts.csv")
    truth_eq = gt[gt.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean()
    e, u = score_scenario("equal", pd.read_csv(f"{ex.EXP_OUT}/scores.csv.gz"), truth_eq)
    E.append(e), U.append(u)
    for d in sorted(glob.glob(f"{ex.DEM_OUT}/c*-*")):
        tag = os.path.basename(d)
        if not (os.path.exists(f"{d}/truth.csv") and os.path.exists(f"{d}/scores.csv.gz")):
            continue
        tr = pd.read_csv(f"{d}/truth.csv").set_index("supplier")["mean"]
        e, u = score_scenario(tag, pd.read_csv(f"{d}/scores.csv.gz"), tr)
        E.append(e), U.append(u)
    return pd.concat(E, ignore_index=True), pd.concat(U, ignore_index=True)


def tests_vs_benchmark(E, tag, measure="spearman"):
    h = E[E.scenario == tag].pivot_table(index=["k", "sample_id"], columns="method", values=measure)
    res = []
    for k, g in h.groupby(level="k"):
        for m in ("proposed", "rank average"):
            d = g[m] - g["benchmark"]
            p = stats.wilcoxon(zeroed(d)).pvalue if (zeroed(d) != 0).any() and len(d) >= 5 else 1.0
            res.append(dict(scenario=tag, measure=measure, method=m, k=k, samples=len(d), diff=d.mean(), p=p))
    R = pd.DataFrame(res)
    for m, g in R.groupby("method"):
        R.loc[g.index, "p_holm"] = holm(g.p.values)
    lower_better = measure.startswith("regret")
    sig = R.p_holm < 0.05
    better = (R["diff"] < 0) if lower_better else (R["diff"] > 0)
    R["sig"] = np.where(~sig, "n.s.", np.where(better, "better than benchmark", "worse than benchmark"))
    return R


def gain_vs_equal(E, tags):
    S = E[E.method.isin(["proposed", "benchmark"])].pivot_table(index=["scenario", "sample_id", "k"], columns="method",
                                                                values="spearman")
    G = (S.proposed - S.benchmark).rename("gain").reset_index()
    eq = G[G.scenario == "equal"].set_index("sample_id").gain
    D = G[G.scenario.isin(tags)].assign(gain_equal=lambda d: d.sample_id.map(eq))
    D["diff"] = D.gain - D.gain_equal
    res = []
    for k, g in D.groupby("k"):
        p = stats.wilcoxon(zeroed(g["diff"])).pvalue if len(g) >= 5 else 1.0
        res.append(dict(k=k, samples=len(g), gain=g.gain.mean(), gain_equal=g.gain_equal.mean(), diff=g["diff"].mean(),
                        p=p))
    R = pd.DataFrame(res)
    R["p_holm"] = holm(R.p.values)
    R["sig"] = np.where(R.p_holm >= 0.05, "n.s.", np.where(R["diff"] > 0, "larger gain", "smaller gain"))
    return R, D


def main():
    E, U = load()
    E.to_csv(f"{ex.DEM_OUT}/eval_samples.csv.gz", index=False)
    U.to_csv(f"{ex.DEM_OUT}/eval_suppliers.csv.gz", index=False)
    lines, T = [], []
    pd.set_option("display.width", 220)
    tags = list(dict.fromkeys(E.scenario))
    lines.append("Every number is computed within its demand scenario, against that scenario's own ground truth.\n")
    for tag in tags:
        h = E[E.scenario == tag]
        lines.append(f"=== scenario {tag}: {h.sample_id.nunique()} samples")
        for meas in ("spearman", "regret20"):
            tb = h.pivot_table(index="method", columns="k", values=meas).round(3)
            lines.append(f"{meas} (mean over samples)\n{tb.to_string()}")
            R = tests_vs_benchmark(E, tag, meas)
            T.append(R)
            lines.append(R.pivot_table(index="method", columns="k", values="sig", aggfunc="first").to_string() + "\n")
    rand = [t for t in tags if t.startswith("c70-a")]
    if rand:
        # design 1: the draws every assignment has (0-4), pooled; per-assignment means for the spread
        D1 = E[(E.scenario.isin(rand)) & (E.j <= 4)]
        lines.append("=== design 1: random assignments, draws 0-4")
        per = D1[D1.method.isin(["proposed", "benchmark"])].pivot_table(index=["scenario", "k"], columns="method",
                                                                          values="spearman")
        per = (per.proposed - per.benchmark).unstack("k").round(3)
        lines.append("gain (proposed - benchmark, Spearman) per assignment\n" + per.to_string())
        lines.append("mean over assignments " + per.mean().round(3).to_string().replace("\n", "  "))
        lines.append("min / max over assignments " + per.min().round(3).to_string().replace("\n", "  ") + " / "
                     + per.max().round(3).to_string().replace("\n", "  "))
        R, _ = gain_vs_equal(D1.assign(scenario=D1.scenario).pipe(lambda d: pd.concat([d, E[E.scenario == "equal"]])),
                             rand)
        n_pos = int((R.sig == "larger gain").sum())
        lines.append("gain under unequal demand minus gain under equal demand (paired by sample)\n"
                     + R.round(4).to_string(index=False))
        lines.append(f"rule: larger gain significant at {n_pos} of 8 k -> "
                     f"{'demand IS a reason the proposed approach gains' if n_pos >= 5 else 'demand is NOT shown to be a reason'}\n")
    for tag in ("c70-typical", "c70-unusual"):
        if tag in tags:
            R, _ = gain_vs_equal(E, [tag])
            lines.append(f"=== design 2: {tag}, gain minus gain under equal demand\n" + R.round(4).to_string(index=False) + "\n")
    pd.concat(T, ignore_index=True).to_csv(f"{ex.DEM_OUT}/eval_tests.csv", index=False)
    open(f"{ex.DEM_OUT}/eval_tables.txt", "w").write("\n".join(lines))
    print("\n".join(lines))


