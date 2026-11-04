"""Figure: precision of the top q% against q, by visibility k, for the observed suppliers and the full network."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = pd.read_csv("report/paper/T6_precision_q.csv")
Q = [5, 10, 15, 20, 25]
KS = (5, 20, 40)
STY = {"Benchmark": dict(color="#1a1a1a", lw=2.0, marker="o"),
       "Proposed approach": dict(color="#2a78d6", lw=2.0, marker="s"),
       "Combined": dict(color="#eb6834", lw=2.0, marker="^"),
       "Load rule": dict(color="#8f8e8a", lw=1.4, ls="--", marker="")}
fig, axes = plt.subplots(2, len(KS), figsize=(12, 6.4), sharey=True)
for r, (view, title) in enumerate((("observed", "Observed suppliers"), ("full network", "All 139 suppliers"))):
    for c, k in enumerate(KS):
        ax = axes[r, c]
        h = R[(R.view == view) & (R.k == k)].groupby("method")[[f"top{q}" for q in Q]].mean()
        for m, st in STY.items():
            ax.plot(Q, h.loc[m].values, ms=5, label=m, **st)
        ax.set_title(f"{title}, $k$ = {k}", fontsize=11)
        ax.set_xticks(Q); ax.set_ylim(0.4, 1.0); ax.grid(color="#e6e5e0", lw=0.6)
        if c == 0: ax.set_ylabel("Precision of the top $q$%", fontsize=11)
        if r == 1: ax.set_xlabel("Top share $q$ (%)", fontsize=11)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=11)
plt.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig("report/paper/fig_precision_q.png", dpi=200); fig.savefig("report/paper/fig_precision_q.pdf")
