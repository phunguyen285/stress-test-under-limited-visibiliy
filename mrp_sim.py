"""Weekly MRP simulation of a supply network under a supplier disruption (paper, Appendix B).

One run simulates weeks t = 0 .. T-1:

1. receipts      shipments whose transit ends this week enter on-hand stock;
2. production    each product's due demand is produced as far as every material allows (a short material is
                 shared over its products in proportion to their requirements); unmet demand is lost;
3. planning      time-phased MRP, lot-for-lot: for every material, the order released this week covers the safety
                 stock plus all requirements up to the week it would arrive, net of the inventory position
                 (on hand + in transit + backlog at suppliers). Requirements use the orders already received for
                 the next T_dl weeks (demand visibility) and the mean demand beyond;
4. supply        each supplier ships what its weekly capacity allows, shared over its materials in proportion to
                 (priority-weighted) requirements; the rest stays in backlog. A shipment arrives after a transit of
                 max(1, round(N(L, (cv*L)^2))) weeks, L the lead time of that material at that supplier;
5. disruption    from t0 for `duration` weeks the disrupted supplier keeps (1 - severity) of its capacity. From
                 `switch_delay` weeks after t0 until the disruption ends, NEW orders of a material whose active
                 supplier is disrupted go to its backups in equal shares; a material without backups waits.

Random numbers (demand and transit noise) are drawn before the run from the seed, so a disrupted run and its
undisrupted twin with the same seed see the same demand and the same transit noise (common random numbers): the
difference in lost sales is the disruption's impact, eq. (sim-impact).

Units: weeks and pieces. Lead times must be whole weeks >= 1 (notebook 2 rounds them up).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

__all__ = ["Network", "Demand", "Settings", "Disruption", "simulate", "paired", "impacts", "load_network"]


# ----------------------------------------------------------------------------------------------------------------
# network
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Network:
    """Products x materials (q) and the supply links material -> supplier (active first, then backups).

    products, materials, suppliers : names, in index order
    q            : P x M sparse matrix, quantity per assembly
    link_m       : material of each link;  link_s: supplier of each link;  link_L: lead time in whole weeks (>= 1)
    active_link  : for each material, the index of its active link
    backup_ptr   : backups of material m are links backup_idx[backup_ptr[m]:backup_ptr[m+1]]
    phi          : priority weight of each material in capacity allocation (eq. sim-alloc); default 1
    """
    products: list
    materials: list
    suppliers: list
    q: sp.csr_matrix
    link_m: np.ndarray
    link_s: np.ndarray
    link_L: np.ndarray
    active_link: np.ndarray
    backup_ptr: np.ndarray
    backup_idx: np.ndarray
    phi: np.ndarray = None

    def __post_init__(self):
        self.q = sp.csr_matrix(self.q, dtype=float)
        self.q.sum_duplicates()
        self.q.sort_indices()
        P, M = self.q.shape
        self.link_m, self.link_s = np.asarray(self.link_m, int), np.asarray(self.link_s, int)
        self.link_L = np.asarray(self.link_L, int)
        self.active_link = np.asarray(self.active_link, int)
        self.backup_ptr, self.backup_idx = np.asarray(self.backup_ptr, int), np.asarray(self.backup_idx, int)
        self.phi = np.ones(M) if self.phi is None else np.asarray(self.phi, float)
        assert len(self.products) == P and len(self.materials) == M, "names do not match q"
        assert (self.link_L >= 1).all(), "lead times must be whole weeks >= 1"
        assert len(self.active_link) == M and (self.link_m[self.active_link] == np.arange(M)).all(), \
            "active_link must point to a link of the same material"
        assert len(self.backup_ptr) == M + 1 and (self.link_m[self.backup_idx] ==
                                                   np.repeat(np.arange(M), np.diff(self.backup_ptr))).all(), \
            "backup links must belong to their material"
        assert not np.isin(self.active_link, self.backup_idx).any(), "a link is both active and backup"
        self.qT = self.q.T.tocsr()

    @property
    def shape(self):
        P, M = self.q.shape
        return P, M, len(self.suppliers), len(self.link_m)

    @classmethod
    def from_links(cls, q, products, materials, suppliers, links):
        """Build from a P x M matrix q and a table of links with columns material, supplier (indices or names),
        role ('active' / 'backup') and lead_time_weeks."""
        L = links.copy()
        mi = {m: i for i, m in enumerate(materials)}
        si = {s: i for i, s in enumerate(suppliers)}
        num = pd.api.types.is_numeric_dtype
        L["m"] = L.material if num(L.material) else L.material.map(mi)
        L["s"] = L.supplier if num(L.supplier) else L.supplier.map(si)
        assert L[["m", "s"]].notna().all().all(), "a link names an unknown material or supplier"
        L = L.sort_values(["m", "role"], key=lambda c: c.map({"active": 0, "backup": 1}) if c.name == "role" else c,
                          kind="stable").reset_index(drop=True)
        act = L.index[L.role == "active"]
        assert L.loc[act, "m"].is_unique and len(act) == len(materials), "every material needs exactly one active link"
        active_link = np.empty(len(materials), int)
        active_link[L.loc[act, "m"].to_numpy(int)] = act
        bk = L[L.role == "backup"]
        counts = np.bincount(bk.m.to_numpy(int), minlength=len(materials))
        return cls(products, materials, suppliers, q, L.m.to_numpy(int), L.s.to_numpy(int),
                   L.lead_time_weeks.to_numpy(int), active_link, np.r_[0, np.cumsum(counts)], bk.index.to_numpy(int))


# ----------------------------------------------------------------------------------------------------------------
# demand
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Demand:
    """Orders of each product (eq. sim-demand): in a week, product p receives orders with probability p[p]; their
    number is 1 + Poisson(mu[p] - 1); each has size ceil(Gamma(shape=alpha[p], scale=beta[p])).
    An order received in week t is due in week t + T_dl (Settings.T_dl)."""
    p: np.ndarray
    mu: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    constant: np.ndarray = None      # if given: every week exactly this quantity is received (for tests)

    @classmethod
    def equal(cls, P, p=0.6, mu=2.0, alpha=2.0, beta=5.0):
        """The same demand process for every product (the paper's base scenario)."""
        f = lambda v: np.full(P, float(v))       # noqa: E731
        return cls(f(p), f(mu), f(alpha), f(beta))

    @classmethod
    def fixed(cls, quantities):
        q = np.asarray(quantities, float)
        return cls(np.ones_like(q), np.ones_like(q), np.ones_like(q), np.ones_like(q), constant=q)

    def mean_order(self):
        """E[ceil(G)] = sum_{k>=0} P(G > k), exact up to the tail (computed once, then cached)."""
        if getattr(self, "_mean_order", None) is not None:
            return self._mean_order
        out = np.empty(len(self.p))
        for i, (a, b) in enumerate(zip(self.alpha, self.beta)):
            kmax = int(stats.gamma.ppf(1 - 1e-12, a, scale=b)) + 2
            out[i] = stats.gamma.sf(np.arange(kmax + 1), a, scale=b).sum()
        self._mean_order = out
        return out

    def var(self):
        """Variance of weekly demand: E[N] Var(Q) + Var(N) E[Q]^2, with N the number of orders and Q an order size."""
        if self.constant is not None:
            return np.zeros_like(self.constant)
        if getattr(self, "_var", None) is not None:
            return self._var
        eq = self.mean_order()
        eq2 = np.empty(len(self.p))
        for i, (a, b) in enumerate(zip(self.alpha, self.beta)):
            kmax = int(stats.gamma.ppf(1 - 1e-12, a, scale=b)) + 2
            k = np.arange(kmax + 1)
            eq2[i] = ((2 * k + 1) * stats.gamma.sf(k, a, scale=b)).sum()      # E[ceil(G)^2]
        lam = np.maximum(self.mu - 1, 0)
        en = self.p * self.mu
        en2 = self.p * (1 + 3 * lam + lam ** 2)
        self._var = en * (eq2 - eq ** 2) + (en2 - en ** 2) * eq ** 2
        return self._var

    def mean(self):
        """Mean weekly demand of each product."""
        if self.constant is not None:
            return self.constant.copy()
        return self.p * self.mu * self.mean_order()

    def sample(self, weeks, rng):
        """Quantity received by each product in each of `weeks` weeks: array P x weeks."""
        P = len(self.p)
        if self.constant is not None:
            return np.repeat(self.constant[:, None], weeks, axis=1)
        has = rng.random((P, weeks)) < self.p[:, None]
        n = np.where(has, 1 + rng.poisson(np.maximum(self.mu - 1, 0)[:, None], (P, weeks)), 0)
        cell = np.repeat(np.arange(P * weeks), n.ravel())
        shape = np.repeat(self.alpha, weeks)[cell]
        scale = np.repeat(self.beta, weeks)[cell]
        size = np.ceil(rng.gamma(shape, scale))
        return np.bincount(cell, weights=size, minlength=P * weeks).reshape(P, weeks)


# ----------------------------------------------------------------------------------------------------------------
# settings and disruption
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Settings:
    T: int = 208               # simulated weeks (T^sim)
    warmup: int = 52           # t_w: weeks excluded from all measures
    T_dl: int = 4              # demand visibility: an order received in week t is due in week t + T_dl
    ss_rule: str = "weeks"     # "weeks": SS_m = w d_m (paper);  "service": SS_m = z sigma_m (see safety_stock())
    w: float = 4.0             # safety stock in weeks of average demand (ss_rule "weeks")
    z: float = 2.33            # safety factor (ss_rule "service"); 2.33 = 99% cycle service level per material
    cap_factor: float = 1.25   # supplier capacity C0_s = cap_factor x mean weekly load (see capacities())
    lt_cv: float = 0.1         # transit time ~ N(L, (lt_cv L)^2), rounded, at least 1 week
    switch_delay: int = 2      # weeks after t0 before new orders go to backups
    theta: float = 0.95        # fill-rate target of FTA, TTS, FRT
    n_recover: int = 4         # FRT: weeks in a row at or above theta
    prod_cap: float = math.inf  # product capacity O_p as a multiple of mean demand (inf = not binding)


@dataclass
class Disruption:
    supplier: int              # index into Network.suppliers
    t0: int = 60               # first disrupted week
    duration: int = 12         # T^d, weeks
    severity: float = 1.0      # psi in (0, 1]: share of capacity lost


def safety_stock(net, demand, st, d):
    """'weeks': SS_m = w d_m. 'service': SS_m = z sigma_m, with sigma_m^2 the variance of material m's requirements
    over the weeks of its lead time beyond the demand visibility (max(1, L_m - T_dl) weeks; products independent)
    plus the transit-time noise (lt_cv L_m d_m)^2."""
    if st.ss_rule == "weeks":
        return st.w * d
    L = net.link_L[net.active_link].astype(float)
    var_week = (net.q.multiply(net.q)).T @ demand.var()
    sig = np.sqrt(np.maximum(1, L - st.T_dl) * var_week + (st.lt_cv * L * d) ** 2)
    return st.z * sig


def capacities(net, d, cap_factor):
    """C0_s = cap_factor x the supplier's mean weekly load as active supplier. A supplier that is only a backup
    gets cap_factor x the mean weekly load of the materials it backs up, divided by their number of backups."""
    P, M, S, K = net.shape
    load = np.bincount(net.link_s[net.active_link], weights=d, minlength=S)
    nb = np.diff(net.backup_ptr)
    bm = net.link_m[net.backup_idx]
    backed = np.bincount(net.link_s[net.backup_idx], weights=d[bm] / np.maximum(nb[bm], 1), minlength=S)
    return cap_factor * np.where(load > 0, load, backed)


# ----------------------------------------------------------------------------------------------------------------
# one run
# ----------------------------------------------------------------------------------------------------------------
def _draws(net, demand, settings, seed):
    """All random numbers of a run, from the seed alone (common random numbers)."""
    ss = np.random.SeedSequence(seed)
    rd, rt = (np.random.default_rng(s) for s in ss.spawn(2))
    received = demand.sample(settings.T + settings.T_dl, rd)          # weeks -T_dl .. T-1
    z = np.clip(rt.standard_normal((settings.T, net.shape[3])), -3, 3)
    return received, z


def simulate(net, demand, settings=None, disruption=None, seed=0, trace=False, draws=None):
    """Simulate one run. Returns a dict with lost sales LS, fill rates FR(t), FTA, TTS, FRT (and traces)."""
    st = settings or Settings()
    P, M, S, K = net.shape
    T, Tdl = st.T, st.T_dl
    received, z = draws if draws is not None else _draws(net, demand, st, seed)
    due = received[:, :T]                     # due in week t: received in week t - T_dl (column t of `received`)
    Dbar = demand.mean()
    d = net.qT @ Dbar                         # mean weekly requirement of each material
    SS = safety_stock(net, demand, st, d)
    Lplan = net.link_L[net.active_link]       # planned lead time: the active link's lead time
    sigma = st.lt_cv * net.link_L
    C0 = capacities(net, d, st.cap_factor)
    Oprod = np.full(P, np.inf) if math.isinf(st.prod_cap) else st.prod_cap * Dbar
    H = int(net.link_L.max() + np.ceil(3 * sigma.max()) + 2)
    arrive = np.zeros((H, M))
    arrive_flat = arrive.reshape(-1)
    # start in steady state: one mean shipment in transit for every week of the active lead time
    for j in range(int(Lplan.max())):
        arrive[j % H] += np.where(j < Lplan, d, 0.0)
    oh = SS + d
    intransit = d * Lplan
    backlog = np.zeros(K)
    act_s = net.link_s[net.active_link]
    nb = np.diff(net.backup_ptr)
    bk_m = net.link_m[net.backup_idx]
    rows_nz = np.flatnonzero(np.diff(net.q.indptr) > 0)
    starts = net.q.indptr[rows_nz]

    FR = np.ones(T)
    Y_all = np.zeros((P, T)) if trace else None
    tr = dict(oh=np.zeros((T, M)), order=np.zeros((T, M)), ship=np.zeros((T, K)), backlog=np.zeros((T, K))) \
        if trace else None
    lost = np.zeros(P)
    for t in range(T):
        # 1. receipts
        rc = arrive[t % H].copy()
        arrive[t % H] = 0.0
        oh += rc
        intransit -= rc
        # 2. production: due demand, limited by every material (short material shared pro rata) and capacity
        D = due[:, t]
        need = net.qT @ D
        f = np.ones(M)
        short = need > oh + 1e-9
        f[short] = np.maximum(oh[short], 0) / need[short]
        pf = np.ones(P)
        if len(rows_nz):
            pf[rows_nz] = np.minimum.reduceat(f[net.q.indices], starts)
        Y = np.minimum(np.floor(D * pf + 1e-9), Oprod)
        oh -= net.qT @ Y
        sold, dem = Y.sum(), D.sum()
        FR[t] = sold / dem if dem > 0 else 1.0
        if t >= st.warmup:
            lost += D - Y
        if trace:
            Y_all[:, t] = Y
        # 3. planning: order up to SS + requirements until arrival, net of the inventory position
        # requirements of production weeks t+1 .. t+L: the orders already received for the first k = T_dl weeks
        # (due in week u = column u of `received`), the mean demand beyond
        k = min(Tdl, int(Lplan.max()))
        G = Lplan * d
        if k > 0:
            cum = np.cumsum(net.qT @ received[:, t + 1:t + 1 + k], axis=1)      # M x k
            kk = np.minimum(Lplan, k)
            G = cum[np.arange(M), kk - 1] + (Lplan - kk) * d
        ip = oh + intransit + np.bincount(net.link_m, weights=backlog, minlength=M)
        order = np.maximum(0.0, np.ceil(SS + G - ip - 1e-9))
        # route the order: active link, or the backups while the active supplier is disrupted
        new = np.zeros(K)
        new[net.active_link] = order
        cap = C0.copy()
        if disruption is not None and disruption.t0 <= t < disruption.t0 + disruption.duration:
            cap[disruption.supplier] *= 1.0 - disruption.severity
            if t >= disruption.t0 + st.switch_delay:
                moved = (act_s == disruption.supplier) & (nb > 0)
                if moved.any():
                    new[net.active_link[moved]] = 0.0
                    sel = moved[bk_m]
                    new[net.backup_idx[sel]] = order[bk_m[sel]] / nb[bk_m[sel]]
        # 4. supply: capacity shared in proportion to priority-weighted requirements (eq. sim-alloc)
        req = backlog + new
        wreq = net.phi[net.link_m] * req
        W = np.bincount(net.link_s, weights=wreq, minlength=S)
        over = (W > cap)[net.link_s]
        ship = np.where(over, np.minimum(req, cap[net.link_s] * wreq / np.maximum(W[net.link_s], 1e-12)), req)
        backlog = req - ship
        transit = np.maximum(1, np.rint(net.link_L + sigma * z[t])).astype(int)
        go = ship > 0
        np.add.at(arrive_flat, ((t + transit[go]) % H) * M + net.link_m[go], ship[go])
        intransit += np.bincount(net.link_m, weights=ship, minlength=M)
        if trace:
            tr["oh"][t], tr["order"][t], tr["ship"][t], tr["backlog"][t] = oh, order, ship, backlog

    out = dict(LS=float(lost.sum()), LS_product=lost, FR=FR, FTA=float((FR[st.warmup:] >= st.theta).mean()),
               SS_weeks=float(SS.sum() / max(d.sum(), 1e-12)))
    t0 = disruption.t0 if disruption is not None else st.warmup
    out.update(_tts_frt(FR, t0, st.theta, st.n_recover))
    if trace:
        out.update(Y=Y_all, due=due, **tr)
    return out


def _tts_frt(FR, t0, theta, n):
    """TTS: weeks from t0 until FR first falls below theta; FRT: weeks from t0 until FR is back at or above theta
    for n weeks in a row. Censored (NaN, flag True) if the event does not happen within the horizon."""
    below = np.flatnonzero(FR[t0:] < theta)
    if not len(below):
        return dict(TTS=np.nan, TTS_censored=True, FRT=0.0, FRT_censored=False)
    tts = int(below[0])
    ok = FR[t0 + tts:] >= theta
    run = np.convolve(ok.astype(int), np.ones(n, int), "valid") == n
    hit = np.flatnonzero(run)
    if not len(hit):
        return dict(TTS=float(tts), TTS_censored=False, FRT=np.nan, FRT_censored=True)
    return dict(TTS=float(tts), TTS_censored=False, FRT=float(tts + hit[0]), FRT_censored=False)


# ----------------------------------------------------------------------------------------------------------------
# paired runs and impacts
# ----------------------------------------------------------------------------------------------------------------
def paired(net, demand, settings, disruption, seed):
    """Disrupted run and its undisrupted twin with the same random numbers; impact y = LS_s - LS_0."""
    draws = _draws(net, demand, settings, seed)
    base = simulate(net, demand, settings, None, seed, draws=draws)
    dis = simulate(net, demand, settings, disruption, seed, draws=draws)
    return dis["LS"] - base["LS"], base, dis


def impacts(net, demand, settings, suppliers, seeds, t0=60, duration=12, severity=1.0):
    """Impact of disrupting each supplier in each replication. One undisrupted run per seed serves all suppliers.
    Returns one row per (supplier, seed): LS0, LS, y, FTA, TTS, FRT (+ censoring flags)."""
    rows = []
    for seed in seeds:
        draws = _draws(net, demand, settings, seed)
        base = simulate(net, demand, settings, None, seed, draws=draws)
        for s in suppliers:
            r = simulate(net, demand, settings, Disruption(s, t0, duration, severity), seed, draws=draws)
            rows.append(dict(supplier=net.suppliers[s], seed=seed, LS0=base["LS"], LS=r["LS"], y=r["LS"] - base["LS"],
                             FTA=r["FTA"], TTS=r["TTS"], TTS_censored=r["TTS_censored"], FRT=r["FRT"],
                             FRT_censored=r["FRT_censored"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# the collected network
# ----------------------------------------------------------------------------------------------------------------
def load_network(data_dir="data", missing_lead_time="category_median"):
    """The collected network from notebook 2's files: data/slots.csv (product, material, category, supplier, q) and
    data/qualified.csv (material, supplier, role, lead_time_weeks). Bare boards (no supplier) are left out: they are
    assumed always available. A missing lead time takes the median of the category's known lead times (whole weeks).
    Returns (Network, info) where info lists the materials whose lead time was filled."""
    R = dict(keep_default_na=False, na_values=[""])
    slots = pd.read_csv(f"{data_dir}/slots.csv", dtype={"q": int}, **R)
    Q = pd.read_csv(f"{data_dir}/qualified.csv", **R)
    slots = slots[slots.supplier.fillna("") != ""]
    products = sorted(slots["product"].unique())
    materials = sorted(slots.material.unique())
    Q = Q[Q.material.isin(materials)].copy()
    Q["lead_time_weeks"] = pd.to_numeric(Q.lead_time_weeks, errors="coerce")
    filled = Q.lead_time_weeks.isna()
    if missing_lead_time == "category_median":
        med = Q[Q.role == "active"].groupby("category").lead_time_weeks.median()
        Q.loc[filled, "lead_time_weeks"] = Q.loc[filled, "category"].map(med)
        Q["lead_time_weeks"] = Q.lead_time_weeks.fillna(Q.lead_time_weeks.median())
    Q["lead_time_weeks"] = np.ceil(Q.lead_time_weeks).clip(lower=1).astype(int)
    suppliers = sorted(Q.supplier.unique())
    pi = {p: i for i, p in enumerate(products)}
    mi = {m: i for i, m in enumerate(materials)}
    q = sp.csr_matrix((slots.q.to_numpy(float), (slots["product"].map(pi), slots.material.map(mi))),
                      shape=(len(products), len(materials)))
    net = Network.from_links(q, products, materials, suppliers, Q[["material", "supplier", "role", "lead_time_weeks"]])
    info = dict(products=len(products), materials=len(materials), suppliers=len(suppliers),
                backup_links=int((Q.role == "backup").sum()), lead_times_filled=int(filled.sum()))
    return net, info
