"""LaTeX bodies of the Results tables (paper/design_results.tex), built from the saved results so that no number is
typed by hand: tab:accuracy (T1, T7, T11, comparisons.csv.gz), tab:gain (T8), tab:regret (T9, T10, T12, load rule),
tab:order (comparisons.csv.gz with the thirds of T13), tab:robust (T4). Run: python tools/results_tables.py > out.tex
"""
import sys; sys.path.insert(0, ".")
import math
import numpy as np
import pandas as pd
from scipy import stats
import netgen as ng, experiments as ex, surrogate as sg, mrp_sim as ms

K = [5, 10, 15, 20, 25, 30, 35, 40]
P = "report/paper/"
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(ps) - i) * ps[j]); adj[j] = min(1.0, run)
    return adj
def mk(m):   # marker hanging to the right, so that the numbers stay aligned
    return {"+": r"\rlap{$^{+}$}", "-": r"\rlap{$^{-}$}", "*": r"\rlap{$^{*}$}"}.get(m, "")
def row(label, vals, d, marks=None, pct=False):
    marks = marks or [""] * len(vals)
    cells = ["--" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:.{d}f}" + mk(m) for v, m in zip(vals, marks)]
    return f"    {label} & " + " & ".join(cells) + r" \\"
def head(n, title):
    return rf"    \multicolumn{{{n}}}{{@{{}}l}}{{\textit{{{title}}}}} \\"
def kheader(extra=""):
    return (r"    \toprule" "\n" rf"     {extra}& \multicolumn{{8}}{{c}}{{Observed products $k$}} \\" "\n"
            rf"    \cmidrule(l){{{2 + extra.count('&')}-{9 + extra.count('&')}}}" "\n")

# ---------------- tab:accuracy
C = pd.read_csv("report/experiment/comparisons.csv.gz"); O = C[C.k_prime == C.k]; F = C[C.k_prime == 86]
T1 = pd.read_csv(P + "T1_rq1.csv")
def sig1(view, method):
    s = T1[(T1.view == view) & (T1.method == method) & (T1.measure == "spearman")].set_index("k").sig.reindex(K)
    return ["+" if x == "better" else "-" if x == "worse" else "" for x in s]
mean = lambda D, col: D.groupby("k")[col].mean().reindex(K).tolist()
N11 = pd.read_csv(P + "T11_new_suppliers.csv")
def new_stats(other):
    ps, means = [], []
    for k in K:
        g = N11[N11.k == k]; a = g[g.m == "proposed"].set_index("sid").rho_new; b = g[g.m == other].set_index("sid").rho_new.reindex(a.index)
        ps.append(stats.wilcoxon(a - b).pvalue); means.append(b.mean())
    adj = holm(ps); dif = [N11[(N11.k == k) & (N11.m == "proposed")].rho_new.mean() - m for k, m in zip(K, means)]
    return means, ["+" if (p < .05 and d > 0) else "-" if (p < .05 and d < 0) else "" for p, d in zip(adj, dif)]
T7 = pd.read_csv(P + "T7_mapping_equivalent.csv").set_index("k")
vo, vf = "observed (k' = k)", "full network (k' = 86)"
L = [r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{8}{r}@{}}", kheader().rstrip("\n"),
     "    Method & " + " & ".join(map(str, K)) + r" \\", r"    \midrule", head(9, "Observed suppliers"),
     row(r"\quad Proposed approach", mean(O, "proposed|spearman"), 2),
     row(r"\quad Benchmark", mean(O, "old benchmark|spearman"), 2, sig1(vo, "old benchmark")),
     row(r"\quad Load rule", mean(O, "load rule|spearman"), 2, sig1(vo, "load rule")),
     r"    \addlinespace", head(9, "Newly visible suppliers, not simulated"),
     row(r"\quad Proposed approach", N11[N11.m == "proposed"].groupby("k").rho_new.mean().reindex(K).tolist(), 2)]
for name, lab in (("surrogate without generated networks", "Surrogate without generated networks"), ("load rule", "Load rule")):
    m, s = new_stats(name); L.append(row(rf"\quad {lab}", m, 2, s))
L += [r"    \addlinespace", head(9, "All 139 suppliers"),
      row(r"\quad Proposed approach", mean(F, "proposed|spearman"), 2),
      row(r"\quad Surrogate without generated networks", mean(F, "observed-network surrogate|spearman"), 2, sig1(vf, "observed-network surrogate")),
      row(r"\quad Load rule", mean(F, "load rule|spearman"), 2, sig1(vf, "load rule")),
      row(r"\quad Benchmark", mean(F, "old benchmark|spearman"), 2, sig1(vf, "old benchmark")),
      r"    \addlinespace", head(9, "Value of the generated networks"),
      row(r"\quad Products needed without generated networks", [T7.k_eq.get(k) for k in K], 0),
      r"    \bottomrule", r"  \end{tabular*}"]
print("%% tab:accuracy\n" + "\n".join(L))

# ---------------- tab:gain (rank error in % of the list)
T8 = pd.read_csv(P + "T8_gain.csv")
def g8(grp, col): return (T8[T8.group == grp].set_index("k")[col].reindex(K) * 100).tolist()
def s8(grp): return ["*" if p < .05 else "" for p in T8[T8.group == grp].set_index("k").p_holm.reindex(K)]
c, d = "concentrated in the mapped products", "most disputed"
L = [r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{8}{r}@{}}", kheader().rstrip("\n"),
     "    Method & " + " & ".join(map(str, K)) + r" \\", r"    \midrule",
     head(9, r"Suppliers concentrated in the mapped products (20\%)"),
     row(r"\quad Benchmark", g8(c, "benchmark"), 1), row(r"\quad Proposed approach", g8(c, "proposed"), 1, s8(c)),
     r"    \addlinespace", head(9, r"Suppliers with the largest rank difference between the methods (20\%)"),
     row(r"\quad Benchmark", g8(d, "benchmark"), 1), row(r"\quad Proposed approach", g8(d, "proposed"), 1, s8(d)),
     r"    \addlinespace", head(9, r"Other observed suppliers (80\%)"),
     row(r"\quad Benchmark", g8(d, "benchmark_other_suppliers"), 1), r"    \bottomrule", r"  \end{tabular*}"]
print("%% tab:gain\n" + "\n".join(L))

# ---------------- tab:regret (% of the impact of the true top set)
T9 = pd.read_csv(P + "T9_top_tests.csv"); T9 = T9[T9.view == "full network"]   # regret already in %
def g9(meas, col): return (T9[T9.measure == meas].set_index("k")[col].reindex(K)).tolist()
def s9(meas): return ["*" if p < .05 else "" for p in T9[T9.measure == meas].set_index("k").p_holm.reindex(K)]
slots, links = ng.load_data("data")
GT = pd.read_csv("report/ground_truth/impacts.csv"); TR = GT[GT.scenario_l1.isin(ex.EXP_SCENARIOS)].groupby("supplier")["mean"].mean()
full, _ = ng.build_network(slots, links, sorted(slots["product"].unique())); fm = ng.to_mrp(full)[0]
W = sg.supplier_features(fm, ms.Demand.equal(fm.shape[0]), ex.scenario_settings(fm), ex.active_suppliers(fm)).set_index("supplier").w_rel.reindex(TR.index)
def load_regret(q):
    m = math.ceil(q * len(TR)); ts = TR.sort_values(ascending=False); return 100 * (1 - TR[W.sort_values(ascending=False).index[:m]].sum() / ts.iloc[:m].sum())
T10 = pd.read_csv(P + "T10_top_visible.csv").set_index("k"); T12 = pd.read_csv(P + "T12_top_composition.csv").groupby("k").mean(numeric_only=True)
L = [r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{8}{r}@{}}", kheader().rstrip("\n"),
     "    Method & " + " & ".join(map(str, K)) + r" \\", r"    \midrule",
     head(9, r"Regret, top 10\% of all 139 suppliers"),
     row(r"\quad Benchmark", g9("regret top 10%", "benchmark"), 1),
     row(r"\quad Proposed approach", g9("regret top 10%", "proposed"), 1, s9("regret top 10%")),
     row(r"\quad Load rule, full network", [load_regret(0.10)] * 8, 1),
     r"    \addlinespace", head(9, r"Regret, top 20\% of all 139 suppliers"),
     row(r"\quad Benchmark", g9("regret top 20%", "benchmark"), 1),
     row(r"\quad Proposed approach", g9("regret top 20%", "proposed"), 1, s9("regret top 20%")),
     row(r"\quad Load rule, full network", [load_regret(0.20)] * 8, 1),
     r"    \addlinespace", head(9, r"Visibility of the critical suppliers"),
     row(r"\quad True top 10\% that are observed (\%)", (T10["top10%"].reindex(K) * 100).tolist(), 0),
     row(r"\quad Newly visible suppliers in the proposed top 20\%", T12.top28_new_places.reindex(K).tolist(), 1),
     row(r"\quad \quad of which truly critical", T12.top28_new_correct.reindex(K).tolist(), 1),
     r"    \bottomrule", r"  \end{tabular*}"]
print("%% tab:regret\n" + "\n".join(L))
print("%% benchmark lost units, top 20%:", [round(x) for x in g9("regret top 20%", "benchmark_lost")])

# ---------------- tab:order (Spearman by thirds of the size of the mapped products)
T13 = pd.read_csv(P + "T13_order_generated_value.csv").set_index("sample_id")
Fi, Oi = F.set_index("sample_id").reindex(T13.index), O.set_index("sample_id").reindex(T13.index)
def third(D, col, t): return D[col][T13.third == t].groupby(T13.k[T13.third == t]).mean().reindex(K).tolist()
L = [r"  \setlength{\tabcolsep}{4pt}", r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll*{8}{r}@{}}", kheader("& ").rstrip("\n"),
     "    Method & Mapped products & " + " & ".join(map(str, K)) + r" \\", r"    \midrule", head(10, "All 139 suppliers")]
for lab, D, col in ((r"\quad Proposed approach", Fi, "proposed|spearman"), (r"\quad Surrogate without generated networks", Fi, "observed-network surrogate|spearman")):
    L += [row(lab + " & Small", third(D, col, "small"), 2), row(" & Large", third(D, col, "large"), 2)]
L += [r"    \addlinespace", head(10, "Observed suppliers")]
for lab, D, col in ((r"\quad Proposed approach", Oi, "proposed|spearman"), (r"\quad Benchmark", Oi, "old benchmark|spearman")):
    L += [row(lab + " & Small", third(D, col, "small"), 2), row(" & Large", third(D, col, "large"), 2)]
L += [r"    \bottomrule", r"  \end{tabular*}"]
print("%% tab:order\n" + "\n".join(L))

# ---------------- tab:robust (T4: change from the main run, 80 samples)
T4 = pd.read_csv(P + "T4_variants.csv")
def cell(method, view, meas):
    r = T4[(T4.method == method) & (T4.view == view) & (T4.measure == meas)]
    if r.empty: return "--"
    d = r["diff"].iloc[0]; v = f"${d:+.3f}$".replace("+0.000", "0.000").replace("-0.000", "0.000")
    return v + (mk("*") if r.p_holm.iloc[0] < .05 else "")
lvl = lambda view, meas: f"{T4[(T4.view == view) & (T4.measure == meas)]['main'].iloc[0]:.3f}"
L = [r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrr@{}}", r"    \toprule",
     r"     & \multicolumn{2}{c}{Spearman correlation} & Top-10\% precision \\", r"    \cmidrule(lr){2-3}\cmidrule(l){4-4}",
     r"    Change & Observed & All 139 & Observed \\", r"    \midrule",
     f"    Main run, level & {lvl('observed','spearman')} & {lvl('full network','spearman')} & {lvl('observed','top10')} \\\\", r"    \addlinespace"]
for m, lab in (("seed2", "Another random seed"), ("start58", "Start week 58 instead of 53"), ("budget2.5", r"Budget 2.5\% instead of 5\%"),
               ("budget10", r"Budget 10\% instead of 5\%"), ("R10", "10 generated networks instead of 20"),
               ("top", r"Simulate every supplier that may be in the top 20\%"), ("even", "No surrogate, same budget spread evenly")):
    L.append(f"    {lab} & {cell(m,'observed','spearman')} & {cell(m,'full network','spearman')} & {cell(m,'observed','top10')} \\\\")
L += [r"    \bottomrule", r"  \end{tabular*}"]
print("%% tab:robust\n" + "\n".join(L))
