"""Network generator (paper §3.3 and Appendix A) on the collected data, and the statistics it is fitted to and
validated on.

Data: data/slots.csv (product, material, category, supplier, q), data/qualified.csv (material, supplier, role,
lead_time_weeks, mouser_lt_censored) and data/products.csv (product, repo). Products of one repository are one family
(the camera-adapter variants); masks reveal or hide a family together.

Everything the generator uses is estimated from the revealed (observed) products only (estimate()): compositions,
quantity per assembly, category span, F_{k,c} (admissible suppliers per material in the revealed qualified network),
lead times (censored log-normal per category, truncated at the category's longest observed lead time), the
new-material probability nu_c(P) = a_c P^-t_c and the new-supplier probability pi_c(n) = pi0_c (1 + n)^-theta_c
fitted on the observed products' marginal rates (marginal_reuse, marginal_newsup; estimate(reuse="marginal")), and by
simulated method of moments iota_c, gamma and the size preference iota_s. zeta (lead-time preference) is a scenario.

Networks grow until the stopping rule (stop_rule) says that growing further moves the observed suppliers' feature
percentiles less than the generated networks disagree about them; it uses the observed subnetwork and the fitted
generator only, not the size of the full portfolio. grow_ensemble grows to a given size and records the drift of the
observed suppliers' feature percentiles (eq. drift) as a diagnostic.

A generated network is converted to an mrp_sim.Network by to_mrp(): lead times rounded up to whole weeks, materials
without a supplier (bare boards) left out, as in mrp_sim.load_network().
"""
from __future__ import annotations

import copy
import math
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import optimize, stats
from scipy.stats import rankdata

from stresstest import mrp_sim as ms

CATS = ["8542", "8541", "8532", "8533", "8504", "8536", "7318", "Other", "None", "8534"]
NO_SUPPLIER_CATS = frozenset({"8534"})          # bare PCBs: no named supplier
STOP_FEATURES = ["w_rel", "d_out", "n_ss", "r_alt", "b", "e"]   # x_s (eq. features), order of pct_features
K_NN = 5


# ----------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------
def load_data(data_dir="data"):
    """slots (product, material, category, supplier, q, family) and links (material, supplier, role,
    lead_time_weeks, lt_censored) of the collected network."""
    R = dict(keep_default_na=False, na_values=[""], low_memory=False)
    slots = pd.read_csv(f"{data_dir}/slots.csv", dtype={"category": str, "q": int}, **R)
    slots["category"] = slots.category.fillna("None")
    prods = pd.read_csv(f"{data_dir}/products.csv", **R)
    fam = prods.set_index("product").repo if "repo" in prods else pd.Series(dtype=str)
    slots["family"] = slots["product"].map(fam).fillna(slots["product"])
    Q = pd.read_csv(f"{data_dir}/qualified.csv", dtype={"category": str}, **R)
    links = Q[["material", "supplier", "role"]].copy()
    links["lead_time_weeks"] = pd.to_numeric(Q.lead_time_weeks, errors="coerce")
    cen = Q.get("mouser_lt_censored", pd.Series(False, index=Q.index))
    links["lt_censored"] = cen.astype(str).str.lower().eq("true")
    links["price"] = pd.to_numeric(Q.get("price_qty100"), errors="coerce")
    links = links.drop_duplicates(["material", "supplier"])
    return slots, links


def families(slots):
    """Products grouped by family, as a Series family -> list of products, and each product's size (slots)."""
    size = slots.groupby("product").size()
    fam = slots.drop_duplicates("product").groupby("family", sort=True)["product"].apply(sorted)
    return fam, size


def mask_order(slots, rng, pattern="random"):
    """Order in which the families of products are revealed; a mask of k products is a prefix of this order, so the
    masks of one order are nested. pattern 'random': families in random order; 'largest': in order of their largest
    product (number of slots), ties at random; 'diverse': a random first family, then each next family is the one
    adding the most active suppliers not yet revealed (ties: most new materials, then at random)."""
    fam, size = families(slots)
    if pattern == "random":
        return [fam.iloc[i] for i in rng.permutation(len(fam))]
    if pattern == "largest":
        big = np.array([size[f].max() for f in fam])
        return [fam.iloc[i] for i in np.lexsort((rng.random(len(fam)), -big))]
    if pattern != "diverse":
        raise ValueError("pattern is 'random', 'largest' or 'diverse'")
    sup = slots[slots.supplier.notna() & (slots.supplier != "")].groupby("product").supplier.apply(set)
    mat = slots.groupby("product").material.apply(set)
    fs = [set().union(*(sup.get(p, set()) for p in f)) for f in fam]
    fm = [set().union(*(mat[p] for p in f)) for f in fam]
    left = list(range(len(fam)))
    first = left.pop(int(rng.integers(len(left))))
    order, seen_s, seen_m = [first], set(fs[first]), set(fm[first])
    while left:
        noise = rng.random(len(left))
        j = max(range(len(left)), key=lambda t: (len(fs[left[t]] - seen_s), len(fm[left[t]] - seen_m), noise[t]))
        i = left.pop(j)
        order.append(i)
        seen_s |= fs[i]
        seen_m |= fm[i]
    return [fam.iloc[i] for i in order]


def mask_from_order(order, k):
    """The first families of an order, until at least k products are revealed."""
    chosen = []
    for f in order:
        if len(chosen) >= k:
            break
        chosen += list(f)
    return sorted(chosen)


def reveal(slots, k, rng, pattern="random"):
    """Products revealed by a mask of k products; a family is revealed or hidden as a whole, so a mask can hold a few
    more than k (see mask_order for the patterns)."""
    return mask_from_order(mask_order(slots, rng, pattern), k)


# ----------------------------------------------------------------------------------------------------------------
# network (incremental bookkeeping of what the generator and the features need)
# ----------------------------------------------------------------------------------------------------------------
class Network:
    """A[m]: admissible suppliers of material m, A[m][0] active; L[(s, m)] lead time in weeks (float)."""

    def __init__(self):
        self.products, self.slots, self.demand = [], {}, {}
        self.mat_cat, self.mat_idx = {}, {}
        self.cat_mats, self.cat_u = defaultdict(list), defaultdict(list)   # u_m per category
        self.A, self.L = {}, {}
        self.price = {}                      # (s, m) -> unit price of an observed link (generated links: unknown)
        self.sup_cats, self.sup_order, self.cat_sups = {}, [], defaultdict(list)
        self.cat_active, self.active_all = defaultdict(set), set()
        self.cat_qual = defaultdict(set)     # c -> suppliers admissible for >= 1 category-c material (n_c of pi_c)
        self.observed_products, self.observed_sups, self.observed_mats = set(), set(), set()
        self.d_out, self.n_ss = defaultdict(int), defaultdict(int)
        self.w, self.sumD = defaultdict(float), defaultdict(float)
        self.prods = defaultdict(set)
        self.lt_sum, self.lt_n = defaultdict(float), defaultdict(int)
        self.n_cat = defaultdict(int)        # (s, c) -> category-c materials s is admissible for (n_s of eq. select)
        self.counter = defaultdict(int)

    def new_id(self, kind):
        """A fresh id that cannot collide with an observed id."""
        taken = {"P": self.slots, "M": self.mat_cat, "S": self.sup_cats}[kind]
        while True:
            i = self.counter[kind]
            self.counter[kind] += 1
            x = f"g{kind}{i}"
            if x not in taken:
                return x

    def add_material(self, m, c):
        self.mat_cat[m], self.mat_idx[m] = c, len(self.cat_mats[c])
        self.cat_mats[c].append(m)
        self.cat_u[c].append(0)
        self.A[m] = []

    def add_supplier(self, s, cats):
        self.sup_cats[s] = frozenset(cats)
        self.sup_order.append(s)
        for c in cats:
            self.cat_sups[c].append(s)

    def add_qualification(self, s, m, lt):
        """s becomes admissible for m; the first one is active. Called before m is used by a product."""
        A, c = self.A[m], self.mat_cat[m]
        A.append(s)
        self.L[(s, m)] = lt
        self.d_out[s] += 1
        self.cat_qual[c].add(s)
        if len(A) == 1:
            self.n_ss[s] += 1
            self.cat_active[c].add(s)
            self.active_all.add(s)
        elif len(A) == 2:
            self.n_ss[A[0]] -= 1
        self.lt_sum[(s, c)] += math.log(lt)
        self.lt_n[(s, c)] += 1
        self.n_cat[(s, c)] += 1

    def add_product(self, p, demand=1.0):
        self.products.append(p)
        self.slots[p] = []
        self.demand[p] = demand

    def add_slot(self, p, m, q):
        self.slots[p].append((m, q))
        c = self.mat_cat[m]
        self.cat_u[c][self.mat_idx[m]] += 1
        D, A = self.demand[p], self.A[m]
        if A:
            self.w[A[0]] += q * D            # w_s = sum over active materials of d_m
        for s in A:
            if p not in self.prods[s]:
                self.prods[s].add(p)
                self.sumD[s] += D

    def u(self, m):
        return self.cat_u[self.mat_cat[m]][self.mat_idx[m]]


@dataclass
class GenParams:
    cats: list
    comps: list                 # observed compositions, list of {category: number of slots}
    rho: dict                   # reuse probability
    iota: dict                  # reuse smoothing, eq. (reusechoice)
    pi0: dict                   # new-supplier probability, eq. (pidecline)
    theta: dict
    gamma: float = 0.0          # preference for suppliers already serving p
    zeta: float = 0.0           # lead-time preference
    iota_s: float | None = None  # size preference: weight (n_s + iota_s) in eq. (select); None = no size preference
    nb: dict = field(default_factory=dict)     # c -> (r, p) for q - 1 ~ NB, None means q = 1
    span: dict = field(default_factory=dict)   # c -> list of category sets of observed suppliers active in c
    Fk: dict = field(default_factory=dict)     # c -> (ks, probs)
    lt: dict = field(default_factory=dict)     # c -> (mu, sigma) of the log-normal lead time
    lt_max: dict = field(default_factory=dict)  # c -> longest observed lead time (truncation)
    no_sup: frozenset = NO_SUPPLIER_CATS

    sup_ibp: tuple | None = None                   # (alpha, c, sigma): supplier-first growth (grow_supplier_first);
                                                   # None: suppliers follow from the materials (eqs. select, pidecline)
    ibp: dict = field(default_factory=dict)        # c -> (alpha, c, sigma): exchangeable material reuse (fit_ibp);
                                                   # empty: the reuse rule of eqs. (newmat) and (reusechoice)
    nu0: dict = field(default_factory=dict)        # declining new-material probability (see reuse_prob)
    nu_prod: dict = field(default_factory=dict)    # c -> (a, t): new-material probability a P^-t, P products so far
    rho_theta: dict = field(default_factory=dict)

    def pi(self, c, n):
        return min(1.0, self.pi0[c] * (1.0 + n) ** (-self.theta[c]))

    def reuse_prob(self, c, n, P=None):
        """rho_c(n): constant rho_c (eq. reusechoice as written) or, where rho_theta_c is set, 1 - nu_c(n) with the
        new-material probability nu_c(n) = min(1, nu0_c (1 + n)^-rho_theta_c) declining with the number n of
        category-c materials already in the network (as pi_c(n), eq. pidecline)."""
        if c in self.nu_prod and P is not None:          # marginal fit (estimate(reuse="marginal"))
            a, t = self.nu_prod[c]
            return 1.0 - min(1.0, a * max(P, 1) ** (-t))
        th = self.rho_theta.get(c)
        if th is None:
            return self.rho.get(c, 0.0)
        return 1.0 - min(1.0, self.nu0[c] * (1.0 + n) ** (-th))


def _choose(weights, rng):
    cs = np.cumsum(weights)
    i = np.searchsorted(cs, rng.random() * cs[-1], side="right")
    return int(min(i, len(cs) - 1))


def _lt_rel(net, prm, s, c):
    n = net.lt_n[(s, c)]
    return math.exp(net.lt_sum[(s, c)] / n - prm.lt[c][0]) if n else 1.0


def _draw_k(prm, c, rng):
    ks, probs = prm.Fk.get(c, ([1], [1.0]))
    return int(ks[_choose(probs, rng)])


def _draw_q(prm, c, rng):
    nb = prm.nb.get(c)
    return 1 if nb is None else 1 + int(rng.negative_binomial(nb[0], nb[1]))


def _draw_lt(prm, c, rng):
    """Lead time from the category log-normal, truncated at the longest observed one (redrawn above it)."""
    mu, sg = prm.lt[c]
    hi = prm.lt_max.get(c, np.inf)
    for _ in range(50):
        x = float(rng.lognormal(mu, sg))
        if x <= hi:
            return max(x, 1.0)
    return float(min(max(math.exp(mu), 1.0), hi))


def _assign_supplier(net, prm, rng, m, c, serving, log, tilt=None, allow_new=True):
    A, pool = net.A[m], net.cat_sups[c]
    elig = [s for s in pool if s not in A] if A else pool
    n_c = len(net.cat_qual[c])
    forced = len(elig) == 0
    new = forced or (allow_new and rng.random() < prm.pi(c, n_c))
    tw = None
    if tilt is not None and not new:                 # supplier tilts (verified breadths): weight multiplied by phi_s
        tw = np.array([tilt.get(x, 1.0) for x in elig], float)
        new = tw.sum() <= 0
    if new:
        s = net.new_id("S")
        spans = prm.span.get(c) or [frozenset([c])]
        net.add_supplier(s, spans[rng.integers(len(spans))] | {c})
    elif prm.gamma == 0 and prm.zeta == 0 and prm.iota_s is None and tw is None:
        s = elig[rng.integers(len(elig))]
    else:   # eq. (select), with the size preference (n_s + iota_s) when iota_s is set
        score = np.array([prm.gamma * (x in serving) - prm.zeta * _lt_rel(net, prm, x, c) for x in elig])
        wts = np.exp(score - score.max())
        if prm.iota_s is not None:
            wts = wts * (np.array([net.n_cat[(x, c)] for x in elig], float) + prm.iota_s)
        if tw is not None:
            wts = wts * tw
        s = elig[_choose(wts, rng)]
    if log is not None:
        log.append(("assign", c, n_c, forced, new))
    net.add_qualification(s, m, _draw_lt(prm, c, rng))


def supplier_bundles(net):
    """{supplier: [bundle, ...]}: one bundle per product in which the supplier is active, bundle = {category: number
    of the product's slots whose active supplier it is}."""
    out = defaultdict(list)
    for p in net.products:
        b = defaultdict(lambda: defaultdict(int))
        for m, _ in net.slots[p]:
            if net.A[m]:
                b[net.A[m][0]][net.mat_cat[m]] += 1
        for s_, d in b.items():
            out[s_].append(dict(d))
    return out


def grow_supplier_first(net, prm, rng, comp=None, demand=1.0):
    """One product, suppliers first (prm.sup_ibp = (alpha, c, sigma)). Returns the new product id.
    1. Supplier set. Every supplier that is active in x_s of the P products so far joins with probability
       (x_s - sigma) / (P + c); Poisson(alpha h(P + 1)) new suppliers are created (three-parameter Indian buffet
       process on the product-supplier incidence: the products are exchangeable, so a generated product uses a
       supplier seen in x of the mapped products as often as a held-out mapped product would, and rarely seen
       suppliers are discounted by sigma).
    2. Bundles. Each supplier of the set brings a bundle of slots (how many, in which categories), drawn from its
       own bundles in the mapped products; a new supplier draws from the bundles of the suppliers seen in one
       mapped product. The product's bill of materials is the union of the bundles.
    3. Materials. Each slot reuses one of the supplier's materials of that category or introduces a new one
       (exchangeable reuse where prm.ibp has the category, the reuse rule of the paper elsewhere).
    Categories without supplier (bare boards) follow the composition of a mapped product."""
    if getattr(net, "act_x", None) is None:
        net.act_x = active_incidence(net)
        net.bundles = supplier_bundles(net)
        net.pool1 = [b for s_, bs in net.bundles.items() if net.act_x[s_] == 1 for b in bs] or \
                    [b for bs in net.bundles.values() for b in bs]
    P = len(net.products)
    al, cc, sg = prm.sup_ibp
    p = net.new_id("P")
    net.add_product(p, demand)
    if comp is None:
        comp = prm.comps[rng.integers(len(prm.comps))]
    by_sc = defaultdict(list)                                  # (active supplier, category) -> its materials
    for m, A in net.A.items():
        if A:
            by_sc[(A[0], net.mat_cat[m])].append(m)
    in_p, reuse_p = set(), {}

    def p_reuse(c):
        if c not in reuse_p:
            reuse_p[c] = ibp_reuse_prob(net.cat_u[c], P, *prm.ibp[c]) if c in prm.ibp else \
                prm.reuse_prob(c, len(net.cat_u[c]), P)
        return reuse_p[c]

    def place(s, c, force_new=False):
        """One category-c slot of p to supplier s: one of its materials (reuse) or a new one."""
        cand = [m for m in by_sc[(s, c)] if m not in in_p]
        m = None
        if cand and not force_new and rng.random() < p_reuse(c):
            w = np.array([max(net.u(x) - prm.ibp[c][2], 0.0) if c in prm.ibp else net.u(x) + prm.iota[c] for x in cand])
            if w.sum() > 0:
                m = cand[_choose(w, rng)]
        if m is None:
            m = net.new_id("M")
            net.add_material(m, c)
            if c not in net.sup_cats[s]:
                net.sup_cats[s] = net.sup_cats[s] | {c}
                net.cat_sups[c].append(s)
            net.add_qualification(s, m, _draw_lt(prm, c, rng))
            for _ in range(_draw_k(prm, c, rng) - 1):          # backups: existing suppliers, as in the paper
                _assign_supplier(net, prm, rng, m, c, set(), None, allow_new=False)
            by_sc[(s, c)].append(m)
        net.add_slot(p, m, _draw_q(prm, c, rng))
        in_p.add(m)

    old = [s for s, x in net.act_x.items() if x > 0]
    pr = np.array([max(net.act_x[s] - sg, 0.0) / (P + cc) for s in old]) if P > 0 else np.zeros(len(old))
    keep = rng.random(len(old)) < pr
    for s in [s for s, k_ in zip(old, keep) if k_]:
        bs = net.bundles[s]
        for c, n in bs[rng.integers(len(bs))].items():
            for _ in range(n):
                place(s, c)
    for _ in range(int(rng.poisson(al * _ibp_h(P + 1, cc, sg)))):
        b = net.pool1[rng.integers(len(net.pool1))]
        s = net.new_id("S")
        net.add_supplier(s, frozenset(b))
        net.bundles[s] = [b]
        for c, n in b.items():
            for _ in range(n):
                place(s, c, force_new=True)
    for c in prm.cats:                                         # categories without supplier (bare boards)
        if c in prm.no_sup:
            for _ in range(comp.get(c, 0)):
                m = net.new_id("M")
                net.add_material(m, c)
                net.add_slot(p, m, _draw_q(prm, c, rng))
    for s in {net.A[m][0] for m, _ in net.slots[p] if net.A[m]}:
        net.act_x[s] = net.act_x.get(s, 0) + 1
    return p


def grow_one_product(net, prm, rng, comp=None, use_backups=True, skip_suppliers=False, log=None, demand=1.0,
                     tilt=None):
    """Appendix A, step 2. Returns the new product id. tilt: {supplier: phi_s} multiplies the reuse weight of the
    supplier's active materials and its weight in the supplier choice (suppliers not listed: 1); None: no tilt."""
    if prm.sup_ibp is not None:
        return grow_supplier_first(net, prm, rng, comp, demand)
    p = net.new_id("P")
    net.add_product(p, demand)
    if comp is None:                                   # step 2(a)
        comp = prm.comps[rng.integers(len(prm.comps))]
    serving = set()
    for c in prm.cats:
        ibp = prm.ibp.get(c) if comp.get(c, 0) else None
        if ibp is not None:                            # exchangeable reuse: state before this product
            p_reuse = ibp_reuse_prob(net.cat_u[c], len(net.products) - 1, *ibp)
        for _ in range(comp.get(c, 0)):                # step 2(b)
            u = net.cat_u[c]
            used = [net.mat_idx[m] for m, _q in net.slots[p] if net.mat_cat[m] == c]
            elig = len(u) > len(used)
            m = None
            if (rng.random() < (p_reuse if ibp is not None else prm.reuse_prob(c, len(u), len(net.products) - 1))
                    and elig):                         # 2(b)i reuse, eq. (reusechoice)
                wts = (np.maximum(np.asarray(u, float) - ibp[2], 0.0) if ibp is not None
                       else np.asarray(u, float) + prm.iota[c])
                if tilt is not None:
                    wts = wts * np.fromiter((tilt.get(net.A[x][0], 1.0) if net.A[x] else 1.0 for x in net.cat_mats[c]),
                                            float, len(u))
                if used:
                    wts[used] = 0.0
                if (tilt is None and ibp is None) or wts.sum() > 0:
                    m = net.cat_mats[c][_choose(wts, rng)]
            if log is not None:
                log.append(("slot", c, elig, m is not None))
            if m is None:                                         # 2(b)ii new material
                m = net.new_id("M")
                net.add_material(m, c)
                if c not in prm.no_sup and not skip_suppliers:
                    for _ in range(_draw_k(prm, c, rng) if use_backups else 1):
                        _assign_supplier(net, prm, rng, m, c, serving, log, tilt)
            net.add_slot(p, m, _draw_q(prm, c, rng))              # 2(b)iii
            if net.A[m]:
                serving.add(net.A[m][0])
    return p


# ----------------------------------------------------------------------------------------------------------------
# exchangeable material reuse (three-parameter Indian buffet process, Teh and Gorur 2009)
#   product P + 1 uses an existing category-c material m with probability (u_m - sigma) / (P + c) and brings
#   Poisson(alpha h(P + 1)) new ones, h(i) = G(1 + c) G(i - 1 + c + sigma) / (G(i + c) G(c + sigma)).
#   The sequence of products is exchangeable: a generated product overlaps with the mapped products as a held-out
#   mapped product does, whatever its position. Here the number of slots is fixed by the product's composition, so
#   each slot reuses with probability E_old / (E_old + E_new) and then picks m with weight (u_m - sigma).
# ----------------------------------------------------------------------------------------------------------------
def _ibp_h(i, c, sg):
    return np.exp(math.lgamma(1 + c) + math.lgamma(i - 1 + c + sg) - math.lgamma(i + c) - math.lgamma(c + sg))


def ibp_reuse_prob(u, P, alpha, c, sg):
    """Probability that a slot of product P + 1 reuses an existing material (u: uses of the existing materials)."""
    if P <= 0 or not len(u):
        return 0.0
    e_old = float(np.maximum(np.asarray(u, float) - sg, 0.0).sum()) / (P + c)
    e_new = alpha * _ibp_h(P + 1, c, sg)
    return e_old / (e_old + e_new) if e_old + e_new > 0 else 0.0


def ibp_mle(m, N, ridge=0.01):
    """(alpha, c, sigma) of a three-parameter Indian buffet process by maximum likelihood: m = number of customers
    (products) holding each feature (material or supplier), N customers. alpha is profiled out."""
    from scipy.special import gammaln
    m = np.asarray(m, float)
    K = len(m)

    def unpack(th):
        sg = 0.95 / (1 + math.exp(-th[0]))
        return -sg + math.exp(min(th[1], 6.0)) + 1e-6, sg

    def nll(th):
        cc, sg = unpack(th)
        H = sum(_ibp_h(i, cc, sg) for i in range(1, N + 1))
        ll = K * math.log(K / H) - K + float((gammaln(m - sg) + gammaln(N - m + cc + sg)).sum()) \
            + K * (gammaln(1 + cc) - gammaln(1 - sg) - gammaln(cc + sg) - gammaln(N + cc))
        return -ll + ridge * (th[0] ** 2 + th[1] ** 2)

    best = min((optimize.minimize(nll, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5))
                for x0 in ([0.0, 0.0], [-2.0, 1.0], [1.0, -1.0])), key=lambda r: r.fun)
    cc, sg = unpack(best.x)
    return K / sum(_ibp_h(i, cc, sg) for i in range(1, N + 1)), cc, sg


def active_incidence(net):
    """{supplier: number of products in which it is the active supplier of at least one material}."""
    x = defaultdict(int)
    for p in net.products:
        for s in {net.A[m][0] for m, _ in net.slots[p] if net.A[m]}:
            x[s] += 1
    return x


def fit_ibp(net, cats=CATS, no_sup=NO_SUPPLIER_CATS, min_materials=5):
    """(alpha, c, sigma) of every category by maximum likelihood on the observed products (the exchangeable feature
    probability function; alpha profiled out). Categories with fewer than min_materials materials and the
    categories without supplier (bare boards: always a new board) keep the reuse rule of the paper."""
    from scipy.special import gammaln
    N = len(net.products)
    out = {}
    for c in cats:
        m = np.array([x for x in net.cat_u[c] if x > 0], float)
        K = len(m)
        if c in no_sup or K < min_materials or N < 2:
            continue

        def unpack(th):
            sg = 0.95 / (1 + math.exp(-th[0]))
            return -sg + math.exp(min(th[1], 6.0)) + 1e-6, sg

        def nll(th):
            cc, sg = unpack(th)
            H = sum(_ibp_h(i, cc, sg) for i in range(1, N + 1))
            ll = K * math.log(K / H) - K + float((gammaln(m - sg) + gammaln(N - m + cc + sg)).sum()) \
                + K * (gammaln(1 + cc) - gammaln(1 - sg) - gammaln(cc + sg) - gammaln(N + cc))
            return -ll + 0.01 * (th[0] ** 2 + th[1] ** 2)

        best = min((optimize.minimize(nll, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5))
                    for x0 in ([0.0, 0.0], [-2.0, 1.0], [1.0, -1.0])), key=lambda r: r.fun)
        cc, sg = unpack(best.x)
        out[c] = (K / sum(_ibp_h(i, cc, sg) for i in range(1, N + 1)), cc, sg)
    return out


def grow(net_obs, prm, n_add, seed, log=None):
    net = copy.deepcopy(net_obs)
    rng = np.random.default_rng(seed)
    for _ in range(n_add):
        grow_one_product(net, prm, rng, log=log)
    return net


# ----------------------------------------------------------------------------------------------------------------
# the observed subnetwork
# ----------------------------------------------------------------------------------------------------------------
def build_network(slots, links, products):
    """The observed subnetwork of `products`: their slots, the materials they use with all admissible suppliers
    (active first), observed lead times; a missing lead time takes the median of the known lead times of its category
    among these products' links (as mrp_sim.load_network does over the whole network). Returns (Network, links of
    these materials)."""
    d = slots[slots["product"].isin(products)]
    d = d.groupby(["product", "material"], as_index=False, sort=False).agg(
        category=("category", "first"), supplier=("supplier", "first"), q=("q", "sum"))
    mats = d.drop_duplicates("material")[["material", "category"]]
    lk = links[links.material.isin(set(mats.material))].merge(mats, on="material")
    order = {"active": 0, "backup": 1}
    lk = lk.sort_values(["material", "role"], key=lambda c: c.map(order) if c.name == "role" else c, kind="stable")
    med = lk[lk.role == "active"].groupby("category").lead_time_weeks.median()   # as mrp_sim.load_network
    lt = lk.lead_time_weeks.fillna(lk.category.map(med))
    lt = lt.fillna(lt.median()).fillna(12.0)
    lk = lk.assign(lt=np.ceil(lt.to_numpy(float) - 1e-9).clip(min=1))
    net = Network()
    for m, c in mats.itertuples(index=False):
        net.add_material(m, c)
    for s, cats in lk.groupby("supplier", sort=False)["category"].apply(lambda x: sorted(set(x))).items():
        net.add_supplier(s, cats)
    for row in lk.itertuples(index=False):
        if row.category not in NO_SUPPLIER_CATS:
            net.add_qualification(row.supplier, row.material, float(row.lt))
            net.price[(row.supplier, row.material)] = float(getattr(row, "price", np.nan))
    for p, g in d.groupby("product", sort=False):
        net.add_product(p, 1.0)
        for m, q in g[["material", "q"]].itertuples(index=False):
            net.add_slot(p, m, int(q))
    net.observed_products, net.observed_sups = set(net.products), set(net.sup_order)
    net.observed_mats = set(net.mat_cat)
    return net, lk



# ----------------------------------------------------------------------------------------------------------------
# a network as tables (the stage-1 data on disk) and back
# ----------------------------------------------------------------------------------------------------------------
def network_tables(net, network_id):
    """Three tables that hold a network exactly (network_from_tables rebuilds it): slots (products in order, their
    materials and quantities), links (materials in order with their category and admissible suppliers, rank 0
    active; materials without a supplier have rank -1) and suppliers (in order, with their categories)."""
    slots = pd.DataFrame([(network_id, p, p in net.observed_products, net.demand[p], m, q)
                          for p in net.products for m, q in net.slots[p]],
                         columns=["network_id", "product", "product_observed", "demand", "material", "q"])
    rows = []
    for m, c in net.mat_cat.items():
        if not net.A[m]:
            rows.append((network_id, m, c, m in net.observed_mats, -1, "", np.nan, np.nan))
        for j, s in enumerate(net.A[m]):
            rows.append((network_id, m, c, m in net.observed_mats, j, s, net.L[(s, m)],
                         net.price.get((s, m), np.nan)))
    links = pd.DataFrame(rows, columns=["network_id", "material", "category", "material_observed", "rank", "supplier",
                                        "lead_time", "price"])
    sups = pd.DataFrame([(network_id, s, s in net.observed_sups, ";".join(sorted(net.sup_cats[s])))
                         for s in net.sup_order], columns=["network_id", "supplier", "supplier_observed", "categories"])
    return dict(slots=slots, links=links, suppliers=sups)


NETWORK_TABLES = ("slots", "links", "suppliers")
CSV_FLOAT = "%.17g"                      # writes every float exactly (lead times are drawn, not rounded)


def write_network_tables(nets, prefix):
    """Write {network_id: Network} as prefix.slots.csv.gz, prefix.links.csv.gz, prefix.suppliers.csv.gz."""
    tabs = [network_tables(n, nid) for nid, n in nets.items()]
    for t in NETWORK_TABLES:
        pd.concat([x[t] for x in tabs], ignore_index=True).to_csv(          # mtime 0: the same bytes on every run
            f"{prefix}.{t}.csv.gz", index=False, float_format=CSV_FLOAT, compression={"method": "gzip", "mtime": 0})


def read_network_tables(prefix, network_ids=None):
    """The networks written by write_network_tables, as {network_id: Network}; floats are read back exactly."""
    t = {k: pd.read_csv(f"{prefix}.{k}.csv.gz", keep_default_na=False, na_values=[""], float_precision="round_trip",
                        dtype={"category": str, "categories": str})
         for k in NETWORK_TABLES}
    ids = list(dict.fromkeys(t["slots"].network_id)) if network_ids is None else list(network_ids)
    g = {k: dict(tuple(d.groupby("network_id", sort=False))) for k, d in t.items()}
    return {nid: network_from_tables(g["slots"][nid], g["links"][nid], g["suppliers"][nid]) for nid in ids}


def same_network(a, b):
    """True when two networks hold the same products, slots, materials, suppliers, lead times and prices, in the
    same order."""
    def eq(x, y):
        return x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
    return (a.products == b.products and a.slots == b.slots and a.demand == b.demand
            and list(a.mat_cat.items()) == list(b.mat_cat.items()) and a.A == b.A and a.sup_order == b.sup_order
            and a.L.keys() == b.L.keys() and all(a.L[k] == b.L[k] for k in a.L)
            and a.price.keys() == b.price.keys() and all(eq(a.price[k], b.price[k]) for k in a.price)
            and a.observed_products == b.observed_products and a.observed_sups == b.observed_sups
            and a.observed_mats == b.observed_mats)


def network_from_tables(slots, links, suppliers):
    """The network held by network_tables (one network_id), in the same order, so that its features and
    statistics are identical."""
    net = Network()
    for s, cats in suppliers[["supplier", "categories"]].itertuples(index=False):
        net.add_supplier(s, [c for c in str(cats).split(";") if c and c != "nan"])
    for m, g in links.groupby("material", sort=False):
        net.add_material(m, g.category.iat[0])
        for s, lt, pr in g[g["rank"] >= 0].sort_values("rank")[["supplier", "lead_time", "price"]].itertuples(index=False):
            net.add_qualification(s, m, float(lt))
            if g.material_observed.iat[0]:              # observed links carry a price, possibly unknown (NaN)
                net.price[(s, m)] = float(pr)
    for p, g in slots.groupby("product", sort=False):
        net.add_product(p, float(g.demand.iat[0]))
        for m, q in g[["material", "q"]].itertuples(index=False):
            net.add_slot(p, m, int(q))
    net.observed_products = set(slots.loc[slots.product_observed, "product"])
    net.observed_sups = set(suppliers.loc[suppliers.supplier_observed, "supplier"])
    net.observed_mats = set(links.loc[links.material_observed, "material"])
    return net

def to_mrp(net, backup_rule="not_slower"):
    """mrp_sim.Network of a generator network: lead times rounded up to whole weeks; materials without a supplier
    (bare boards) left out. Returns (mrp_sim.Network, names of the observed suppliers in it)."""
    mats = [m for m in net.mat_cat if net.A[m]]
    used = set()
    rows = []
    for m in mats:
        for j, s in enumerate(net.A[m]):
            rows.append((m, s, "active" if j == 0 else "backup", int(math.ceil(net.L[(s, m)] - 1e-9)),
                         net.price.get((s, m), np.nan)))
            used.add(s)
    sups = [s for s in net.sup_order if s in used]
    mi = {m: i for i, m in enumerate(mats)}
    r, c, v = [], [], []
    for i, p in enumerate(net.products):
        for m, q in net.slots[p]:
            if m in mi:
                r.append(i), c.append(mi[m]), v.append(float(q))
    q = sp.csr_matrix((v, (r, c)), shape=(len(net.products), len(mats)))
    links = pd.DataFrame(rows, columns=["material", "supplier", "role", "lead_time_weeks", "price"])
    mnet = ms.Network.from_links(q, list(net.products), mats, sups, links, backup_rule=backup_rule)
    return mnet, [s for s in sups if s in net.observed_sups]


# ----------------------------------------------------------------------------------------------------------------
# supplier features (eq. features) and novelty (eq. novelty)
# ----------------------------------------------------------------------------------------------------------------
def raw_features(net):
    S = net.sup_order
    w = np.array([net.w[s] for s in S])
    d = np.array([net.d_out[s] for s in S], float)
    nss = np.array([net.n_ss[s] for s in S], float)
    b = np.array([len(net.prods[s]) for s in S], float)
    e = np.array([net.sumD[s] for s in S]) / sum(net.demand.values())
    return np.column_stack([w / (w.mean() or 1.0), d, nss, (d - nss) / np.maximum(d, 1), b, e])


def raw_features_from_scratch(net):
    """Same as raw_features, recomputed from the graph (tests the bookkeeping)."""
    S = net.sup_order
    d_m, users = defaultdict(float), defaultdict(set)
    for p in net.products:
        for m, q in net.slots[p]:
            d_m[m] += q * net.demand[p]
            users[m].add(p)
    w, d, nss, prods = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(set)
    for m, A in net.A.items():
        if A:
            w[A[0]] += d_m[m]
        for s in A:
            d[s] += 1
            prods[s] |= users[m]
            if len(A) == 1:
                nss[s] += 1
    W = np.array([w[s] for s in S])
    D = np.array([d[s] for s in S], float)
    N = np.array([nss[s] for s in S], float)
    B = np.array([len(prods[s]) for s in S], float)
    E = np.array([sum(net.demand[p] for p in prods[s]) for s in S]) / sum(net.demand.values())
    return np.column_stack([W / (W.mean() or 1.0), D, N, (D - N) / np.maximum(D, 1), B, E])


def pct_features(net):
    X = raw_features(net)
    return np.column_stack([rankdata(X[:, j], "average") / len(X) for j in range(X.shape[1])])


def novelty(Xq, Xref, k=K_NN):
    kk = min(k, len(Xref))
    D = np.sqrt(((Xq[:, None, :] - Xref[None, :, :]) ** 2).sum(-1))
    return np.sort(D, axis=1)[:, :kk].mean(1)


def loo_novelty(X, k=K_NN):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    kk = min(k, len(X) - 1)
    return np.sort(D, axis=1)[:, :kk].mean(1)


# ----------------------------------------------------------------------------------------------------------------
# statistics (fitting targets and validation)
# ----------------------------------------------------------------------------------------------------------------
def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if n and x.sum() else 0.0


VAL_STATS = ["n_materials", "n_suppliers", "n_suppliers_qualified", "repetition", "share_mat_2plus", "sup_per_product",
             "breadth_median", "share_sup_2plus", "gini_breadth", "h_cont", "hhi_slots", "backup_share"]
FITTED = {"repetition", "share_mat_2plus", "sup_per_product", "n_suppliers"}


def network_stats(net, cats=CATS, no_sup=NO_SUPPLIER_CATS):
    st = {}
    I_all = D_all = two_all = 0
    for c in cats:
        u = np.array(net.cat_u[c])
        u = u[u > 0]
        I, D = int(u.sum()), len(u)
        st[f"r_{c}"] = 1 - D / I if I else np.nan
        st[f"share2_{c}"] = float((u >= 2).mean()) if D else np.nan
        st[f"S_{c}"] = len(net.cat_active[c])
        if c not in no_sup:
            I_all, D_all, two_all = I_all + I, D_all + D, two_all + int((u >= 2).sum())
    act = {p: {net.A[m][0] for m, _ in net.slots[p] if net.A[m]} for p in net.products}
    breadth, slots_by = defaultdict(int), defaultdict(int)
    for p in net.products:
        for s in act[p]:
            breadth[s] += 1
        for m, _ in net.slots[p]:
            if net.A[m]:
                slots_by[net.A[m][0]] += 1
    b = np.array(list(breadth.values()), float)
    P = len(net.products)
    sh = np.array(list(slots_by.values()), float)
    sh = sh / sh.sum() if sh.sum() else sh
    has_b = len(b) > 0 and P > 1
    used = [m for m in net.mat_cat if net.A[m] and net.u(m) > 0]
    st.update(
        n_products=P,
        n_materials=sum(int((np.array(net.cat_u[c]) > 0).sum()) for c in cats),
        n_suppliers=len(breadth),
        n_suppliers_qualified=len({s for m in used for s in net.A[m]}),
        repetition=1 - D_all / I_all if I_all else np.nan,
        share_mat_2plus=two_all / D_all if D_all else np.nan,
        sup_per_product=float(np.mean([len(v) for v in act.values()])) if act else np.nan,
        breadth_median=float(np.median(b)) if has_b else np.nan,
        share_sup_2plus=float((b >= 2).mean()) if has_b else np.nan,
        gini_breadth=gini(b),
        h_cont=float((np.minimum(b, P) - 1).sum() / np.minimum(b, P - 1).sum()) if has_b else np.nan,
        hhi_slots=float((sh ** 2).sum() * 1e4),
        backup_share=float(np.mean([len(net.A[m]) >= 2 for m in used])) if used else np.nan,
    )
    return st


def accumulation_observed(net, cats, P_grid, n_orders, rng, materials=False):
    """Mean number of active category-c suppliers (and, with materials=True, of category-c materials) after P
    products, over random orders."""
    pc = {p: {c: set() for c in cats} for p in net.products}
    pm = {p: {c: set() for c in cats} for p in net.products}
    for p in net.products:
        for m, _ in net.slots[p]:
            pm[p][net.mat_cat[m]].add(m)
            if net.A[m]:
                pc[p][net.mat_cat[m]].add(net.A[m][0])
    out = np.zeros((len(P_grid), len(cats)))
    mout = np.zeros((len(P_grid), len(cats)))
    tot = np.zeros(len(P_grid))
    for _ in range(n_orders):
        order = rng.permutation(net.products)
        seen = {c: set() for c in cats}
        mseen = {c: set() for c in cats}
        allseen = set()
        gi = 0
        for i, p in enumerate(order, 1):
            for c in cats:
                seen[c] |= pc[p][c]
                mseen[c] |= pm[p][c]
                allseen |= pc[p][c]
            if gi < len(P_grid) and i == P_grid[gi]:
                out[gi] += [len(seen[c]) for c in cats]
                mout[gi] += [len(mseen[c]) for c in cats]
                tot[gi] += len(allseen)
                gi += 1
    if materials:
        return out / n_orders, tot / n_orders, mout / n_orders
    return out / n_orders, tot / n_orders


# ----------------------------------------------------------------------------------------------------------------
# estimation from the observed subnetwork only
# ----------------------------------------------------------------------------------------------------------------
def fit_nb(y):
    y = np.asarray(y, float)
    if len(y) == 0 or y.sum() == 0:
        return None
    ybar = y.mean()

    def nll(lr):
        r = math.exp(lr)
        return -stats.nbinom.logpmf(y, r, r / (r + ybar)).sum()

    r = math.exp(optimize.minimize_scalar(nll, bounds=(-6, 6), method="bounded").x)
    return (r, r / (r + ybar))


def fit_lognormal_censored(x, censored=None):
    """Log-normal MLE, right-censored where a record holds a placeholder, eq. (censored)."""
    x = np.asarray(x, float)
    cen = np.zeros(len(x), bool) if censored is None else np.asarray(censored, bool)
    lx = np.log(x)
    if cen.sum() == 0:
        return float(lx.mean()), float(max(lx.std(ddof=0), 1e-3))

    def nll(th):
        mu, s = th[0], math.exp(th[1])
        return -(stats.norm.logpdf(lx[~cen], mu, s).sum() - lx[~cen].sum()
                 + stats.norm.logsf((lx[cen] - mu) / s).sum())

    res = optimize.minimize(nll, [lx.mean(), math.log(max(lx.std(), 0.1))], method="Nelder-Mead")
    return float(res.x[0]), float(math.exp(res.x[1]))


def fit_leadtimes(links_obs, cats=CATS, default=(math.log(12.0), 0.7), min_n=5):
    """Censored log-normal per category from the observed links with a known lead time (the category's pooled fit
    where it has fewer than min_n), and the category's longest observed lead time."""
    k = links_obs.dropna(subset=["lead_time_weeks"])
    pooled = fit_lognormal_censored(k.lead_time_weeks, k.lt_censored) if len(k) >= min_n else default
    out, hi = {}, {}
    top = float(k.lead_time_weeks.max()) if len(k) else 52.0
    for c in cats:
        d = k[k.category == c]
        out[c] = fit_lognormal_censored(d.lead_time_weeks, d.lt_censored) if len(d) >= min_n else pooled
        hi[c] = float(d.lead_time_weeks.max()) if len(d) else top
    return out, hi


def estimate_direct(net, links_obs, cats=CATS):
    comps = []
    for p in net.products:
        comp = defaultdict(int)
        for m, _ in net.slots[p]:
            comp[net.mat_cat[m]] += 1
        comps.append(dict(comp))
    nb = {c: fit_nb([q - 1 for p in net.products for m, q in net.slots[p] if net.mat_cat[m] == c]) for c in cats}
    span = {c: [net.sup_cats[s] for s in net.sup_order if c in net.sup_cats[s] and s in net.cat_active[c]]
            for c in cats}
    Fk = {}
    for c in cats:
        k = np.array([len(net.A[m]) for m in net.cat_mats[c] if net.A[m]])
        if len(k):
            ks, n = np.unique(k, return_counts=True)
            Fk[c] = (ks, n / n.sum())
    lt, lt_max = fit_leadtimes(links_obs, cats)
    return dict(comps=comps, nb=nb, span=span, Fk=Fk, lt=lt, lt_max=lt_max)


def subset_stats(net, prods, cats, P_grid, rng):
    """Fitting targets computed on the products `prods` of a larger network."""
    uses = defaultdict(int)
    pc = {}
    for p in prods:
        pc[p] = defaultdict(set)
        for m, _ in net.slots[p]:
            uses[m] += 1
            if net.A[m]:
                pc[p][net.mat_cat[m]].add(net.A[m][0])
    st = {}
    for c in cats:
        u = np.array([k for m, k in uses.items() if net.mat_cat[m] == c])
        st[f"r_{c}"] = 1 - len(u) / u.sum() if len(u) else np.nan
        st[f"share2_{c}"] = float((u >= 2).mean()) if len(u) else np.nan
    seen, acc, Pset = {c: set() for c in cats}, [], set(P_grid)
    mseen, macc = {c: set() for c in cats}, []
    for i, p in enumerate(rng.permutation(prods), 1):
        for c in cats:
            seen[c] |= pc[p][c]
        for m, _ in net.slots[p]:
            mseen[net.mat_cat[m]].add(m)
        if i in Pset:
            acc.append([len(seen[c]) for c in cats])
            macc.append([len(mseen[c]) for c in cats])
    st["acc"], st["macc"] = np.array(acc), np.array(macc)
    st["spp"] = float(np.mean([len(set().union(*pc[p].values())) for p in prods]))
    b = defaultdict(int)
    for p in prods:
        for s_ in set().union(*pc[p].values()):
            b[s_] += 1
    b = np.array(list(b.values()), float)
    st["gini_b"], st["share2b"] = gini(b), float((b >= 2).mean()) if len(b) else np.nan
    return st


def _nanmeans(out):
    """Means over replications, NaN where a statistic is undefined in every replication (a category never used)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {k: np.nanmean(v, axis=0) for k, v in out.items()}


def simulate_from_empty(prm, n_rep, seed, P_grid, N_total=None):
    """Fitting targets of simulated networks. N_total None (Appendix A as written): networks of the observed size
    built from empty, observed compositions in random order. N_total = N (sample-aware): N-product networks (the
    observed compositions plus N - n drawn from them), targets computed on the n products standing for the observed
    ones, which is how the observed products sit in a portfolio of N."""
    comps = prm.comps
    out = defaultdict(list)
    Pset = set(P_grid)
    n = len(comps)
    if N_total is not None and N_total > n:
        for rep in range(n_rep):
            rng = np.random.default_rng([seed, rep])
            allc = list(comps) + [comps[i] for i in rng.integers(0, n, N_total - n)]
            net = Network()
            ids = [(j, grow_one_product(net, prm, rng, comp=allc[j])) for j in rng.permutation(N_total)]
            st = subset_stats(net, [p for j, p in ids if j < n], prm.cats, P_grid, rng)
            for k, v in st.items():
                out[k].append(v)
        return _nanmeans(out)
    for rep in range(n_rep):
        rng = np.random.default_rng([seed, rep])
        net = Network()
        acc, macc = [], []
        for i, j in enumerate(rng.permutation(len(comps)), 1):
            grow_one_product(net, prm, rng, comp=comps[j])
            if i in Pset:
                acc.append([len(net.cat_active[c]) for c in prm.cats])
                macc.append([len(net.cat_mats[c]) for c in prm.cats])
        st = network_stats(net)
        for c in prm.cats:
            out[f"r_{c}"].append(st[f"r_{c}"])
            out[f"share2_{c}"].append(st[f"share2_{c}"])
        out["acc"].append(np.array(acc))
        out["macc"].append(np.array(macc))
        out["spp"].append(st["sup_per_product"])
        out["gini_b"].append(st["gini_breadth"])
        out["share2b"].append(st["share_sup_2plus"])
    return _nanmeans(out)


def _rel(a, b, floor):
    return ((a - b) / max(abs(b), floor)) ** 2


def _loss_reuse(sim, tg, c):
    if np.isnan(tg[f"r_{c}"]):
        return 0.0
    j = CATS.index(c)
    curve = float(np.mean(((sim["macc"][:, j] - tg["macc"][:, j]) / np.maximum(tg["macc"][:, j], 1.0)) ** 2))
    return _rel(sim[f"r_{c}"], tg[f"r_{c}"], 0.05) + _rel(sim[f"share2_{c}"], tg[f"share2_{c}"], 0.05) + curve


def _loss_sup(sim, tg, j):
    S_sim, S_obs = sim["acc"][:, j], tg["acc"][:, j]
    return float(np.mean(((S_sim - S_obs) / np.maximum(S_obs, 1.0)) ** 2))


def _grid(base, tg, points, setter, loss, n_rep, seed, N_total=None):
    L = np.zeros((len(points), len(base.cats)))
    for g, pt in enumerate(points):
        sim = simulate_from_empty(setter(base, pt), n_rep, seed, tg["P_grid"], N_total)
        L[g] = [loss(sim, tg, j) for j in range(len(base.cats))]
    return L


def _loglog_rate(x, a, b):
    """Rate b/a = A x^-t fitted on counts summed by x (a: trials, b: events), log-log least squares weighted by the
    trials; summing before taking logs avoids flooring the zeros of single observations. Returns (A, t >= 0)."""
    d = pd.DataFrame(dict(x=x, a=a, b=b)).groupby("x", as_index=False).sum()
    d = d[(d.a > 0) & (d.b > 0)]
    if len(d) < 2:
        tot_a = float(np.sum(a))
        return (float(np.sum(b)) / tot_a if tot_a else 0.0), 0.0
    w = np.sqrt(d.a.to_numpy(float))
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(d)), np.log(d.x.to_numpy(float))]) * w[:, None],
                           np.log(d.b.to_numpy(float) / d.a.to_numpy(float)) * w, rcond=None)[0]
    return float(math.exp(beta[0])), float(max(-beta[1], 0.0))


def marginal_reuse(net, n_orders=200, seed=2026, cats=CATS, min_slots=30, j_from=0.5):
    """New-material probability by category as a function of the number of products already in the network,
    nu_c(P) = a_c P^-t_c, fitted on the observed products themselves: over random orders, the share of the j-th
    product's category-c slots whose material none of the first j - 1 products uses, summed by j - 1 and regressed
    log-log on j - 1 (_loglog_rate), over the later positions only (j - 1 >= j_from x observed products): the curve
    steepens as products accumulate, and its end is what the next product sees. This is the rate the next product sees, not the average over building the observed network.
    Categories with fewer than min_slots slots per order take the fit pooled over categories."""
    rng = np.random.default_rng([seed, 7])
    X, A, Bn, C = [], [], [], []
    for _ in range(n_orders):
        seen = defaultdict(set)
        for j, p in enumerate(rng.permutation(net.products)):
            by = defaultdict(list)
            for m, _q in net.slots[p]:
                if net.mat_cat[m] not in NO_SUPPLIER_CATS:
                    by[net.mat_cat[m]].append(m)
            for c, ms in by.items():
                if j >= max(1, j_from * len(net.products)):
                    X.append(j)
                    A.append(len(ms))
                    Bn.append(sum(m not in seen[c] for m in ms))
                    C.append(c)
                seen[c].update(ms)
    d = pd.DataFrame(dict(x=X, a=A, b=Bn, c=C))
    pooled = _loglog_rate(d.x, d.a, d.b) if len(d) else (1.0, 0.0)
    return {c: (_loglog_rate(g.x, g.a, g.b) if g.a.sum() / n_orders >= min_slots else pooled)
            for c in cats if c not in NO_SUPPLIER_CATS for g in [d[d.c == c]]}


def marginal_newsup(net, n_orders=200, seed=2026, cats=CATS, min_assign=5):
    """New-supplier probability by category, pi_c(n) = pi0_c (1 + n)^-theta_c (eq. pidecline), fitted on the observed
    products themselves: over random orders, each supplier of a material the j-th product brings new is an assignment;
    it is new if no earlier product uses that supplier, and n is the number of category-c suppliers so far. New
    suppliers and assignments are summed by 1 + n and regressed log-log (_loglog_rate). Categories with fewer than min_assign
    assignments per order take the pooled fit."""
    rng = np.random.default_rng([seed, 8])
    X, A, Bn, C = [], [], [], []
    for _ in range(n_orders):
        seen_m, seen_s, cat_s = set(), set(), defaultdict(set)
        for j, p in enumerate(rng.permutation(net.products)):
            tally = defaultdict(lambda: [0, 0])
            for m, _q in net.slots[p]:
                c = net.mat_cat[m]
                if c in NO_SUPPLIER_CATS or m in seen_m:
                    continue
                seen_m.add(m)
                for s_ in net.A[m]:
                    tally[c][0] += 1
                    tally[c][1] += s_ not in seen_s
            if j > 0:
                for c, (a, b) in tally.items():
                    X.append(1 + len(cat_s[c]))
                    A.append(a)
                    Bn.append(b)
                    C.append(c)
            for m, _q in net.slots[p]:
                for s_ in net.A[m]:
                    seen_s.add(s_)
                    cat_s[net.mat_cat[m]].add(s_)
    d = pd.DataFrame(dict(x=X, a=A, b=Bn, c=C))
    pooled = _loglog_rate(d.x, d.a, d.b) if len(d) else (0.0, 0.0)
    return {c: (_loglog_rate(g.x, g.a, g.b) if g.a.sum() / n_orders >= min_assign else pooled)
            for c in cats if c not in NO_SUPPLIER_CATS for g in [d[d.c == c]]}


def estimate(net, links_obs, zeta=0.0, n_rep=20, n_orders=200, seed=2026, N_total=None, reuse_decline=False,
             reuse="marginal", verbose=False):
    """All generator parameters from the observed subnetwork (Table tab:estimation). Simulated method of moments on
    a grid followed by a finer local grid (robust to the step-function objective of a discrete simulation; the paper
    says grid then Nelder-Mead). N_total: see simulate_from_empty (None: Appendix A as written).
    reuse: "smm" fits the reuse probability by simulated moments (constant, or declining with reuse_decline);
    "marginal" fits it directly on the observed products (marginal_reuse) and only iota_c by simulated moments.
    Returns (GenParams, targets)."""
    t0 = time.time()
    d = estimate_direct(net, links_obs)
    cats = CATS
    n = len(net.products)
    P_grid = sorted(set(np.unique(np.linspace(1, n, min(n, 10)).round().astype(int))))
    acc, _tot, macc = accumulation_observed(net, cats, P_grid, n_orders, np.random.default_rng(seed), materials=True)
    st = network_stats(net)
    tg = {**st, "acc": acc, "macc": macc, "P_grid": P_grid, "spp": st["sup_per_product"], "gini_b": st["gini_breadth"],
          "share2b": st["share_sup_2plus"]}
    base = GenParams(cats=cats, comps=d["comps"], rho={c: 0.5 for c in cats}, iota={c: 1.0 for c in cats},
                     pi0={c: 0.5 for c in cats}, theta={c: 0.5 for c in cats}, gamma=0.0, zeta=zeta,
                     nb=d["nb"], span=d["span"], Fk=d["Fk"], lt=d["lt"], lt_max=d["lt_max"])
    # 1. reuse; targets: repetition, share of materials used by 2+ products and the material accumulation curve
    lr = lambda sim, tg_, j: _loss_reuse(sim, tg_, cats[j])                      # noqa: E731
    if reuse == "marginal":
        base = replace(base, nu_prod=marginal_reuse(net, n_orders, seed, cats))
        base.nu_prod.update({c: (1.0, 0.0) for c in NO_SUPPLIER_CATS})   # bare boards: always a new board
        set_reuse = lambda b, pt: replace(b, iota={c: pt[c] for c in cats})     # noqa: E731
        grid = [0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
        L = _grid(base, tg, [{c: g for c in cats} for g in grid], set_reuse, lr, n_rep, seed, N_total)
        best = {c: grid[int(np.argmin(L[:, j]))] for j, c in enumerate(cats)}
        pts = [{c: best[c] * f for c in cats} for f in (0.6, 0.8, 1.0, 1.25, 1.6)]
    elif reuse_decline:
        set_reuse = lambda b, pt: replace(b, nu0={c: pt[c][0] for c in cats}, rho_theta={c: pt[c][1] for c in cats},
                                          iota={c: pt[c][2] for c in cats})        # noqa: E731
        grid = [(v, t, i) for v in [0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.5, 2.5, 4.0]
                for t in [0.0, 0.2, 0.4, 0.6, 0.9] for i in [0.05, 0.3, 2.0]]
        L = _grid(base, tg, [{c: g for c in cats} for g in grid], set_reuse, lr, n_rep, seed, N_total)
        best = {c: grid[int(np.argmin(L[:, j]))] for j, c in enumerate(cats)}
        offs = [(fv, dt, fi) for fv in (0.8, 1.0, 1.25) for dt in (-0.1, 0.0, 0.1) for fi in (0.5, 1.0, 2.0)]
        pts = [{c: (best[c][0] * fv, max(best[c][1] + dt, 0.0), best[c][2] * fi) for c in cats} for fv, dt, fi in offs]
    else:
        set_reuse = lambda b, pt: replace(b, rho={c: pt[c][0] for c in cats}, iota={c: pt[c][1] for c in cats})  # noqa
        grid = [(r, i) for r in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] for i in [0.05, 0.2, 1.0, 5.0]]
        L = _grid(base, tg, [{c: g for c in cats} for g in grid], set_reuse, lr, n_rep, seed, N_total)
        best = {c: grid[int(np.argmin(L[:, j]))] for j, c in enumerate(cats)}
        offs = [(dr, fi) for dr in (-0.06, -0.03, 0.0, 0.03, 0.06) for fi in (0.5, 1.0, 2.0)]
        pts = [{c: (min(max(best[c][0] + dr, 0.0), 0.98), best[c][1] * fi) for c in cats} for dr, fi in offs]
    L = _grid(base, tg, pts, set_reuse, lr, n_rep, seed, N_total)
    base = set_reuse(base, {c: pts[int(np.argmin(L[:, j]))][c] for j, c in enumerate(cats)})
    if verbose:
        print(f"  reuse fitted ({time.time() - t0:.0f}s)")
    # 2. new-supplier probability; pi0 may exceed 1: pi_c(n) = min(1, pi0 (1 + n)^-theta)
    set_pi = lambda b, pt: replace(b, pi0={c: pt[c][0] for c in cats}, theta={c: pt[c][1] for c in cats})  # noqa
    if reuse == "marginal":                              # fitted directly, like the reuse probability
        best = {c: (0.0, 0.0) for c in cats} | marginal_newsup(net, n_orders, seed, cats)
    else:
        grid = [(a, t) for a in [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0]
                for t in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]]
        L = _grid(base, tg, [{c: g for c in cats} for g in grid], set_pi, _loss_sup, max(n_rep // 2, 5), seed,
                  N_total)
        best = {c: grid[int(np.argmin(L[:, j]))] for j, c in enumerate(cats)}
    base = set_pi(base, best)
    # 3. gamma and the size preference iota_s, jointly: suppliers per product, Gini of supplier breadth and the share
    # of suppliers serving two or more products
    pairs = [(g, i) for g in [0.0, 0.5, 1.0, 2.0, 3.0] for i in [0.1, 0.3, 1.0, 3.0, 10.0, None]]
    lg = []
    for g, i in pairs:
        sim = simulate_from_empty(replace(base, gamma=g, iota_s=i), max(n_rep // 2, 5), seed, P_grid, N_total)
        lg.append(_rel(sim["spp"], tg["spp"], 1.0) + _rel(sim["gini_b"], tg["gini_b"], 0.05)
                  + _rel(sim["share2b"], tg["share2b"], 0.05))
    g, i = pairs[int(np.argmin(lg))]
    base = replace(base, gamma=g, iota_s=i)
    # 2'. refine pi given gamma and iota_s, twice
    for _round in range(0 if reuse == "marginal" else 2):
        offs = [(fa, dt) for fa in (0.7, 0.85, 1.0, 1.2, 1.4) for dt in (-0.15, 0.0, 0.15)]
        pts = [{c: (best[c][0] * fa, max(best[c][1] + dt, 0.0)) for c in cats} for fa, dt in offs]
        L = _grid(base, tg, pts, set_pi, _loss_sup, n_rep, seed, N_total)
        best = {c: pts[int(np.argmin(L[:, j]))][c] for j, c in enumerate(cats)}
        base = set_pi(base, best)
    for c in NO_SUPPLIER_CATS:
        base.pi0[c], base.theta[c] = 0.0, 0.0
    if verbose:
        print(f"  estimation done ({time.time() - t0:.0f}s)")
    return base, tg


def param_table(prm):
    rows = []
    for c in prm.cats:
        k = prm.Fk.get(c)
        nup = prm.nu_prod.get(c)
        rows.append(dict(category=c, rho=prm.rho.get(c), nu0=prm.nu0.get(c), rho_theta=prm.rho_theta.get(c),
                         nu_a=nup[0] if nup else None, nu_t=nup[1] if nup else None,
                         iota=prm.iota[c], pi0=prm.pi0[c], theta=prm.theta[c],
                         nb_r=prm.nb[c][0] if prm.nb.get(c) else None, nb_p=prm.nb[c][1] if prm.nb.get(c) else None,
                         mean_k=float(k[0] @ k[1]) if k else None, lt_median=math.exp(prm.lt[c][0]),
                         lt_sigma=prm.lt[c][1], lt_max=prm.lt_max.get(c)))
    return pd.DataFrame(rows).set_index("category")


# ----------------------------------------------------------------------------------------------------------------
# growth to a known size and to the stopping size P* (drift of the observed suppliers' features, §3.3.3)
# ----------------------------------------------------------------------------------------------------------------
def grow_ensemble(net_obs, prm, R, seed, P_known=None, coverage=True, eps=0.01, B=5, p_max=400, b_boot=1000):
    """Grow R networks from the observed subnetwork together, one product at a time (independent random numbers).

    Drift diagnostic (eq. drift; the stopping rule is stop_rule): after each product, the drift of network g is the
    mean over the observed suppliers of the largest change of any of their feature percentiles over the last B
    products, Delta_g(P) = mean_s || x_s(P) - x_s(P - B) ||_inf; P_star is the first size at which the upper 95 %
    bound of the mean drift over the R networks (bootstrap over networks) falls below eps. Growth stops there and/or at
    the known size P_known, whichever is later, and at p_max (P^max) at the latest. eps < 0 records the drift without
    stopping on it. Returns dict(P_star, capped, at_known, at_star, hist, B); capped is True when the drift did not
    settle by p_max, in which case P_star = p_max and at_star holds the networks at p_max."""
    n_obs = len(net_obs.sup_order)                     # the observed suppliers are the first rows of pct_features
    nets = [copy.deepcopy(net_obs) for _ in range(R)]
    rngs = [np.random.default_rng([seed, 99, r]) for r in range(R)]
    boot = np.random.default_rng([seed, 100])
    X0 = pct_features(net_obs)[:n_obs]
    past = [[X0] for _ in range(R)]                    # observed suppliers' percentiles after each product
    hist = []
    P_star, at_star, at_known, capped = None, None, None, False
    P = len(net_obs.products)
    if P_known is not None and P >= P_known:
        at_known = [copy.deepcopy(n) for n in nets]
    while True:
        if (not coverage or P_star is not None) and (P_known is None or at_known is not None):
            break
        if P >= p_max:
            if coverage and P_star is None:
                P_star, at_star, capped = P, [copy.deepcopy(n) for n in nets], True
            break
        P += 1
        drift = np.full(R, np.nan)
        for r, net in enumerate(nets):
            grow_one_product(net, prm, rngs[r])
            if coverage and P_star is None:
                past[r].append(pct_features(net)[:n_obs])
                past[r] = past[r][-(B + 1):]
                if len(past[r]) == B + 1:
                    drift[r] = float(np.abs(past[r][-1] - past[r][0]).max(axis=1).mean())
        row = dict(P=P, suppliers=np.mean([len(n.sup_order) for n in nets]),
                   active=np.mean([len(n.active_all) for n in nets]))
        if coverage and P_star is None and not np.isnan(drift).any():
            bi = boot.integers(0, R, size=(b_boot, R))
            row.update(drift=float(drift.mean()), ub=float(np.quantile(drift[bi].mean(1), 0.95)))
            if row["ub"] < eps:
                P_star, at_star = P, [copy.deepcopy(n) for n in nets]
        if P_known is not None and P == P_known:
            at_known = [copy.deepcopy(n) for n in nets]
        hist.append(row)
    return dict(P_star=P_star, capped=capped, at_known=at_known, at_star=at_star, hist=pd.DataFrame(hist), B=B)


def network_rng(seed, r):
    """Random numbers of generated network r of a sample whose seed is `seed` (stop_rule, grow_network)."""
    return np.random.default_rng([seed, 99, r])


def grow_network(net_obs, prm, seed, r, P, tilt=None):
    """Generated network r of a sample (seed `seed`) grown to P products: the network stop_rule holds at size P.
    tilt: supplier tilts phi_s (grow_one_product); None reproduces the stage-1 networks."""
    net, rng = copy.deepcopy(net_obs), network_rng(seed, r)
    for _ in range(P - len(net_obs.products)):
        grow_one_product(net, prm, rng, tilt=tilt)
    return net


def hidden_rate(nets, net_obs, names):
    """Share of the generated products that each supplier in names serves, mean over the networks."""
    obs = set(net_obs.products)
    return np.mean([[len(n.prods[s] - obs) / max(len(n.products) - len(obs), 1) for s in names] for n in nets], axis=0)


# ----------------------------------------------------------------------------------------------------------------
# held-out calibration: an added product must relate to the mapped products as a held-out mapped product does
# ----------------------------------------------------------------------------------------------------------------
def _product_suppliers(net, p):
    return {s for m, _ in net.slots[p] for s in net.A[m]}


def heldout_targets(net, cats=CATS, floor=0.02):
    """Leave-one-product-out statistics of the mapped products (no hidden data):
      reuse[c]  share of a product's category-c slots whose material another mapped product uses
      rate[s]   probability that a product uses supplier s: the share of held-out products that use a supplier seen
                in x' of the other k - 1 products (isotonic in x'), read at the supplier's own share of products
      unseen    suppliers of a product that no other mapped product uses (Good-Turing: N_1 / k)"""
    from sklearn.isotonic import IsotonicRegression
    prods, k = list(net.products), len(net.products)
    hit, tot = defaultdict(int), defaultdict(int)
    for p in prods:
        for m, _ in net.slots[p]:
            c = net.mat_cat[m]
            tot[c] += 1
            hit[c] += net.u(m) >= 2
    reuse = {c: hit[c] / tot[c] for c in cats if tot[c]}
    sup = {p: _product_suppliers(net, p) for p in prods}
    x = defaultdict(int)
    for p in prods:
        for s in sup[p]:
            x[s] += 1
    num, den = np.zeros(k), np.zeros(k)
    for p in prods:
        for s, xs in x.items():
            xo = xs - (s in sup[p])
            if 1 <= xo <= k - 1:
                den[xo] += 1
                num[xo] += s in sup[p]
    xs_ = np.arange(1, k)
    ok = den[1:] > 0
    iso = IsotonicRegression(y_min=0.0, y_max=1.0).fit(xs_[ok], num[1:][ok] / den[1:][ok], sample_weight=den[1:][ok])
    rate = {}
    for s, v in x.items():
        xp = min(max(v * (k - 1) / k, 1.0), k - 1.0)
        lo, hi = math.floor(xp), math.ceil(xp)
        w = xp - lo
        rate[s] = max(float((1 - w) * iso.predict([lo])[0] + w * iso.predict([hi])[0]), floor)
    unseen = sum(1 for v in x.values() if v == 1) / k
    return dict(reuse=reuse, rate=rate, unseen=unseen)


def added_stats(nets, net_obs, cats=CATS):
    """The same three statistics for the products added to net_obs, mean over the networks."""
    obs_p, obs_m = set(net_obs.products), set(net_obs.mat_cat)
    obs_s = {s for p in net_obs.products for s in _product_suppliers(net_obs, p)}
    hit, tot, cnt, unseen, n_add = defaultdict(int), defaultdict(int), defaultdict(int), 0, 0
    for n in nets:
        for p in n.products:
            if p in obs_p:
                continue
            n_add += 1
            for m, _ in n.slots[p]:
                c = n.mat_cat[m]
                tot[c] += 1
                hit[c] += m in obs_m
            sp_ = _product_suppliers(n, p)
            unseen += len(sp_ - obs_s)
            for s in sp_ & obs_s:
                cnt[s] += 1
    return dict(reuse={c: hit[c] / tot[c] for c in cats if tot[c]}, rate={s: cnt[s] / max(n_add, 1) for s in obs_s},
                unseen=unseen / max(n_add, 1))


def calibrate_heldout(net_obs, prm, seed, P, n_nets=2, n_iter=8, step=0.8, eps=0.01, parts=("reuse", "rate", "unseen")):
    """Tunes the generator until the products it adds reproduce the held-out statistics of the mapped products:
    reuse  -> the rate of new materials of each category (alpha_c of the exchangeable reuse, prm.ibp)
    rate   -> a tilt phi_s of every observed supplier (grow_one_product)
    unseen -> one factor on the new-supplier probabilities pi0_c
    Calibration networks use their own random numbers (r = 2000, ...). Returns (GenParams, tilt, trace)."""
    tg = heldout_targets(net_obs)
    tilt = {s: 1.0 for s in tg["rate"]}
    a = {c: 1.0 for c in prm.ibp}
    b = 1.0
    base = prm
    trace = []

    def current():
        return replace(base, ibp={c: (v[0] * a[c], v[1], v[2]) for c, v in base.ibp.items()},
                       pi0={c: v * b for c, v in base.pi0.items()})

    odds = lambda q: min(max(q, 1e-3), 1 - 1e-3) / (1 - min(max(q, 1e-3), 1 - 1e-3))        # noqa: E731
    for it in range(n_iter):
        nets = [grow_network(net_obs, current(), seed, 2000 + it * n_nets + q, P, tilt) for q in range(n_nets)]
        g = added_stats(nets, net_obs)
        trace.append(dict(it=it, unseen=g["unseen"], unseen_target=tg["unseen"],
                          rate_mae=float(np.mean([abs(g["rate"][s] - tg["rate"][s]) for s in tilt])),
                          reuse_mae=float(np.mean([abs(g["reuse"].get(c, 0) - tg["reuse"][c]) for c in a if c in tg["reuse"]] or [0]))))
        if "reuse" in parts:
            for c in a:
                if c in tg["reuse"] and c in g["reuse"]:
                    a[c] = float(np.clip(a[c] * (odds(g["reuse"][c]) / odds(tg["reuse"][c])) ** step, 1e-2, 1e2))
        if "rate" in parts:
            for s in tilt:
                tilt[s] = float(np.clip(tilt[s] * ((tg["rate"][s] + eps) / (g["rate"][s] + eps)) ** step, 1e-3, 1e3))
        if "unseen" in parts:
            b = float(np.clip(b * ((tg["unseen"] + 0.1) / (g["unseen"] + 0.1)) ** step, 1e-2, 1e2))
    return current(), tilt, trace


def calibrate_tilts(net_obs, prm, seed, P, verified, extend=False, n_nets=3, n_iter=6, n_iter2=2, step=0.8, eps=0.01):
    """Supplier tilts phi_s from verified breadths (stage 1 with partial verification).
    verified: {supplier: breadth in the whole portfolio of P products}. A verified supplier is tilted until the share
    of the generated products it serves matches its verified share of the unmapped products,
    (b_s - x_s) / (P - k). The other suppliers keep 1. extend=True (only when the verified suppliers are a random
    sample of the observed ones): the other observed suppliers get the tilt predicted from their observed breadth
    x_s by a line log(phi) ~ log(x) fitted on the verified suppliers, x_s clipped to the verified range.
    Calibration networks use their own random numbers (r = 1000, 1001, ...). Returns {supplier: phi_s}."""
    k = len(net_obs.products)
    names = sorted(net_obs.active_all)
    x = {s: len(net_obs.prods[s]) for s in names}
    ver = [s for s in names if s in verified]
    target = np.array([max(verified[s] - x[s], 0) / (P - k) for s in ver])
    tilt = {s: (1.0 if t > 0 else 0.0) for s, t in zip(ver, target)}

    def iterate(n):
        for it in range(n):
            nets = [grow_network(net_obs, prm, seed, 1000 + it * n_nets + q, P, tilt) for q in range(n_nets)]
            got = hidden_rate(nets, net_obs, ver)
            for s, t, g in zip(ver, target, got):
                if t > 0:
                    tilt[s] = float(np.clip(tilt[s] * ((t + eps) / (g + eps)) ** step, 1e-3, 1e3))

    iterate(n_iter)
    pos = [s for s in ver if tilt[s] > 0]
    rest = [s for s in names if s not in verified]
    if extend and len(pos) >= 5 and len({x[s] for s in pos}) > 1:
        lx, lp = np.log([x[s] for s in pos]), np.log([tilt[s] for s in pos])
        b1 = np.cov(lx, lp, bias=True)[0, 1] / lx.var()
        b0 = lp.mean() - b1 * lx.mean()
        share0 = 1 - len(pos) / max(len(ver), 1)                      # verified suppliers with no further product
        for s in rest:
            tilt[s] = float(np.clip((1 - share0) * math.exp(b0 + b1 * float(np.clip(math.log(x[s]), lx.min(), lx.max()))),
                                    1e-3, 1e3))
        iterate(n_iter2)
    return tilt


def stop_rule(net_obs, prm, R, seed, lam=2.0, p_max=400, curve_to=None):
    """Stopping rule (§3.3.3, eq. stop): uses the observed subnetwork and the fitted generator only.

    R networks grow from the observed subnetwork one product at a time (network r at size lam*P extends network r at
    size P). x_s^r(P) are the feature percentiles of observed supplier s in network r of size P (pct_features) and
    xbar_s(P) their mean over the networks. With the norm ||.||_inf over the features and the mean over the observed
    suppliers,
        U(P)     = mean_s mean_r || x_s^r(P) - xbar_s(P) ||      (the networks disagree about the observed suppliers)
        Delta(P) = mean_s || xbar_s(ceil(lam P)) - xbar_s(P) ||  (growing lam-fold moves their mean position),
    and growth stops at P* = min{P > P_obs : Delta(P) <= U(P)}; if no P with ceil(lam P) <= p_max qualifies, at the
    largest P evaluated (capped). curve_to: keep evaluating up to this P after P* (for figures; P* is unchanged).
    Returns dict(P_star, capped, nets (the R networks at P*), curve (P, U, shift, ratio, suppliers, active),
    xbar (P_obs.. last grown size, n_obs, d), sups (the observed suppliers))."""
    k = len(net_obs.products)
    n_obs = len(net_obs.sup_order)                     # the observed suppliers are the first rows of pct_features
    nets = [copy.deepcopy(net_obs) for _ in range(R)]
    rngs = [network_rng(seed, r) for r in range(R)]
    X = [np.repeat(pct_features(net_obs)[None, :n_obs], R, axis=0)]
    size = [(float(len(net_obs.sup_order)), float(len(net_obs.active_all)))]
    curve, P_star, P, Q = [], None, k + 1, k
    while True:
        while math.ceil(lam * P - 1e-9) <= Q and (P_star is None or (curve_to is not None and P <= curve_to)):
            Xp, xq = X[P - k], X[math.ceil(lam * P - 1e-9) - k].mean(0)
            xb = Xp.mean(0)
            U = float(np.abs(Xp - xb).max(-1).mean())
            D = float(np.abs(xq - xb).max(-1).mean())
            curve.append(dict(P=P, U=U, shift=D, ratio=D / U if U > 0 else np.inf,
                              suppliers=size[P - k][0], active=size[P - k][1]))
            if P_star is None and U > 0 and D <= U:
                P_star = P
            P += 1
        done = P_star is not None and (curve_to is None or P > curve_to)
        if done or Q >= p_max:
            break
        Q += 1
        for r, net in enumerate(nets):
            grow_one_product(net, prm, rngs[r])
        X.append(np.stack([pct_features(net)[:n_obs] for net in nets]))
        size.append((np.mean([len(n.sup_order) for n in nets]), np.mean([len(n.active_all) for n in nets])))
    capped = P_star is None
    if capped:
        P_star = P - 1
    at_star = [grow_network(net_obs, prm, seed, r, P_star) for r in range(R)]   # the same random numbers, at P*
    return dict(P_star=P_star, capped=capped, nets=at_star, curve=pd.DataFrame(curve),
                xbar=np.stack([x.mean(0) for x in X]), sups=list(net_obs.sup_order[:n_obs]))


def run_stop(job):
    """Fit the generator on one mask and apply the stopping rule (one notebook 04 job, picklable).
    job: dict(slots, links, prods, R, seed, n_rep, reuse_decline, reuse, lam, p_max, curve_to, out_prefix).
    out_prefix (optional): write the R networks at P* there (write_network_tables), network r as <sample>_rNN.
    Returns P*, capped, the rule's curve, the mean percentiles xbar by size, the observed suppliers, the
    statistics (network_stats) of the R networks at P* and the fitted parameters."""
    t0 = time.time()
    net, lk = build_network(job["slots"], job["links"], job["prods"])
    prm, _ = estimate(net, lk, n_rep=job["n_rep"], seed=job["seed"], reuse_decline=job["reuse_decline"],
                      reuse=job.get("reuse", "smm"))
    out = stop_rule(net, prm, job["R"], seed=job["seed"], lam=job["lam"], p_max=job["p_max"],
                    curve_to=job.get("curve_to"))
    if job.get("out_prefix"):                          # the stage-1 data: the R networks at P*, network ids prefix_rNN
        write_network_tables({f"{job['out_prefix'].rsplit('/', 1)[-1]}_r{r:02d}": n for r, n in enumerate(out["nets"])},
                             job["out_prefix"])
    return dict(P_star=out["P_star"], capped=out["capped"], curve=out["curve"], xbar=out["xbar"], sups=out["sups"],
                stats=pd.DataFrame([network_stats(n) for n in out["nets"]]),
                params=param_table(prm).assign(gamma=prm.gamma, zeta=prm.zeta, iota_s=prm.iota_s),
                n_revealed=len(job["prods"]), n_sup_obs=len(net.active_all), seconds=time.time() - t0)


def run_mask(job):
    """Fit the generator on one mask and grow it to P_full products in R networks (one notebook 04 job, picklable for
    multiprocessing). job: dict(slots, links, prods, P_full, R, seed, n_rep, reuse_decline, reuse, eps, B).
    Returns the summaries only: parameter table, growth history (with the drift), the statistics of each grown
    network."""
    t0 = time.time()
    net, lk = build_network(job["slots"], job["links"], job["prods"])
    prm, _ = estimate(net, lk, n_rep=job["n_rep"], seed=job["seed"], reuse_decline=job["reuse_decline"],
                      reuse=job.get("reuse", "smm"))
    out = grow_ensemble(net, prm, job["R"], seed=job["seed"], P_known=job["P_full"], coverage=True, eps=job["eps"],
                        B=job["B"], p_max=job["P_full"])
    return dict(params=param_table(prm), hist=out["hist"],
                stats=pd.DataFrame([network_stats(n) for n in (out["at_known"] or [])]),
                n_revealed=len(job["prods"]), n_sup_obs=len(net.active_all), seconds=time.time() - t0)
