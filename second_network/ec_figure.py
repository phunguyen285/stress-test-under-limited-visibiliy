"""Figure of the Electronic Cats network as screened (products x parts, LCSC numbers), beside the Antmicro network.
Suppliers are not shown yet: they come from the LCSC lookup on the VM (stage A).
  python second_network/ec_figure.py   ->  second_network/ec_network.png"""
import os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e4e3de"
S = pd.read_csv(f"{HERE}/data_ec/repo_screening.csv", keep_default_na=False)
ok = set(S[(S.decision == "included") & (S.licence_ok == "yes")].repo)
P = pd.read_csv(f"{HERE}/data_ec/bom_parts_raw.csv", keep_default_na=False, dtype=str)
P = P[P.repo.isin(ok) & P.lcsc.str.strip().str.upper().str.fullmatch(r"C\d+")]
E = P.assign(material=P.lcsc.str.strip().str.upper())[["product", "material"]].drop_duplicates()
A = pd.read_csv("data/slots.csv")[["product", "material"]]
A = A[~A.material.str.startswith("PCB|")].drop_duplicates()
badge = lambda p: bool(re.search(r"badge|bsides|recon|ekoparty|hackgdl|pwnterrey|tropicon|villa|con-20|con20|_8\.8", p, re.I))

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(11, 7.2), dpi=200)
gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], hspace=0.45, wspace=0.28)

# (a) incidence matrix: products x parts used by two or more products
ax = fig.add_subplot(gs[:, 0])
use = E.groupby("material")["product"].nunique()
shared = use[use >= 2].sort_values(ascending=False).index
prods = E.groupby("product").material.nunique().sort_values(ascending=False).index
prods = sorted(prods, key=lambda p: (badge(p), list(prods).index(p)))
M = E[E.material.isin(shared)].assign(x=lambda d: d.material.map({m: i for i, m in enumerate(shared)}),
                                      y=lambda d: d["product"].map({p: i for i, p in enumerate(prods)}))
col = np.where(M["product"].map(badge), ORANGE, BLUE)
ax.scatter(M.x, M.y, s=3.2, c=col, marker="s", linewidths=0)
nb = sum(not badge(p) for p in prods)
ax.axhline(nb - 0.5, color=MUTED, lw=0.6, ls=(0, (3, 3)))
ax.set_ylim(len(prods) - 0.5, -0.5); ax.set_xlim(-2, len(shared) + 1)
ax.set_yticks(range(len(prods))); ax.set_yticklabels([p.split("/")[-1][:30] for p in prods], fontsize=5.2)
ax.set_xlabel(f"Parts used by two or more products ({len(shared)} of {use.size}), most shared first")
ax.set_title("(a) Which product uses which shared part", loc="left", fontsize=10)
ax.text(len(shared) * 0.98, nb - 3, f"Products ({nb})", ha="right", va="center", color=BLUE, fontsize=8.5, bbox=dict(fc="white", ec=BLUE, lw=0.6, pad=3))
ax.text(len(shared) * 0.98, len(prods) - 4, f"Conference badges ({len(prods) - nb})", ha="right", bbox=dict(fc="white", ec=ORANGE, lw=0.6, pad=3),
        va="center", color=ORANGE, fontsize=8.5)

# (b) how many products use each part
ax = fig.add_subplot(gs[0, 1])
bins, lab = [1, 2, 3, 6, 11, 10**6], ["1", "2", "3–5", "6–10", ">10"]
def share(D):
    u = D.groupby("material")["product"].nunique()
    return pd.cut(u, bins, right=False, labels=lab).value_counts(normalize=True).reindex(lab) * 100
x = np.arange(len(lab)); w = 0.38
for i, (D, c, n) in enumerate([(E, BLUE, "Electronic Cats"), (A, MUTED, "Antmicro")]):
    v = share(D)
    ax.bar(x + (i - .5) * w, v, w - 0.04, color=c, label=f"{n} ({D.material.nunique()} parts)")
    for xi, vi in zip(x, v):
        ax.text(xi + (i - .5) * w, vi + 1, f"{vi:.0f}", ha="center", fontsize=7, color=INK)
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel("Products using the part"); ax.set_ylabel("Parts (%)")
ax.set_title("(b) Sharing of parts across products", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=7.5); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)

# (c) parts per product
ax = fig.add_subplot(gs[1, 1])
for i, (D, c, n) in enumerate([(E, BLUE, "Electronic Cats"), (A, MUTED, "Antmicro")]):
    v = D.groupby("product").material.nunique()
    jit = np.random.default_rng(1).uniform(-0.18, 0.18, len(v))
    ax.scatter(v, i + jit, s=9, color=c, alpha=0.75, linewidths=0)
    ax.plot([v.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.4)
    ax.text(v.median(), i + 0.36, f"median {v.median():.0f}", ha="center", fontsize=7.5)
ax.set_yticks([0, 1]); ax.set_yticklabels([f"Electronic Cats\n({E['product'].nunique()} products)",
                                          f"Antmicro\n({A['product'].nunique()} products)"])
ax.set_xscale("log"); ax.set_xlabel("Distinct parts per product (log scale)"); ax.set_ylim(-0.6, 1.6)
ax.set_title("(c) Size of the products", loc="left", fontsize=10); ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
fig.suptitle("Electronic Cats network as screened: 57 products with an open hardware licence (suppliers follow from the LCSC lookup)",
             x=0.01, ha="left", fontsize=10.5)
fig.savefig(f"{HERE}/ec_network.png", bbox_inches="tight")
print(E["product"].nunique(), use.size, len(shared))
