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
                 (priority-weighted) requirements; the rest stays in backlog. A shipment arrives on time, after L
                 weeks (L the lead time of that material at that supplier), with probability on_time; otherwise
                 it is late by 1 .. max(1, ceil(late_max*L)) weeks, uniformly;
5. disruption    from t0 for `duration` weeks the disrupted supplier keeps (1 - severity) of its capacity. From
                 `switch_delay` weeks after t0 until the disruption ends (if severity > 0), NEW orders of a material
                 whose active supplier is disrupted go to its backup: the backup with the shortest lead time among
                 those not slower than the active supplier (ties: the lower price; backup_rule "not_slower"), or
                 among all backups (backup_rule "fastest"). A material without such a backup waits. Orders already
                 placed stay with the active supplier. A backup ships backup orders from a capacity reserved for
                 them, cap_factor x the mean load it backs up, so they do not compete with its own customers.

The run starts in steady state: on-hand stock at the safety stock, one mean shipment arriving in each of the next
L weeks, no backlog. The disruption must start after the warm-up (t0 >= warmup); detect_warmup() finds the warm-up
from the fill rate of the undisrupted run.

Random numbers (demand and late deliveries) are drawn before the run from the seed, so a disrupted run and its
undisrupted twin with the same seed see the same demand and the same late deliveries (common random numbers). The
disruption's impact has two parts, reported separately and then added (measures()):

  lost sales     y = LS_s - LS_0, in units of finished product, and its value sum_p (LS_s,p - LS_0,p) v_p, with v_p
                 the product's value (material cost at the active suppliers' prices x markup);
  backup cost    sum over units ordered from a backup of (price at the backup - price at the active supplier), the
                 price gap (floored at gap_floor; unknown when either price is missing, then 0);
  total          lost-sales value + backup cost.

Units: weeks, pieces and the price currency (EUR at quantity 100, from notebook 2). Lead times are whole weeks >= 1.
"""
from __future__ import annotations

import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

__all__ = ["Network", "Demand", "Settings", "Disruption", "simulate", "measures", "paired", "impacts", "start_of",
           "detect_warmup", "load_network", "pool"]


def pool(n_jobs):
    """A process pool whose workers are started with 'spawn': safe after numerical libraries have started threads
    in this process (forking such a process can crash it), and the same on Linux, macOS and Windows."""
    return ProcessPoolExecutor(max_workers=n_jobs, mp_context=multiprocessing.get_context("spawn"))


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
    link_price   : unit price of each link (NaN = unknown); default all unknown
    value        : value of one unit of each product (lost-sales value); default 1
    backup_rule  : "not_slower" (default): a material switches only to a backup whose lead time is at most the active
                   one; "fastest": to the fastest backup whatever its lead time
    Derived: fast_backup[m] = the backup link a material switches to: the shortest lead time at a supplier other than
    the active one, within backup_rule (ties: lower price, then link order), -1 if none; link_pool[k] = the capacity
    pool of link k (supplier s for active links, S + s for backup links); gap[k] = price of backup link k - price of
    its material's active link (0 where either price is unknown), gap_known[k] whether both prices are known.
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
    link_price: np.ndarray = None
    value: np.ndarray = None
    backup_rule: str = "not_slower"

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
        K = len(self.link_m)
        self.link_price = np.full(K, np.nan) if self.link_price is None else np.asarray(self.link_price, float)
        self.value = np.ones(P) if self.value is None else np.asarray(self.value, float)
        assert len(self.products) == P and len(self.materials) == M, "names do not match q"
        assert len(self.link_price) == K and len(self.value) == P, "link_price / value have the wrong length"
        assert (self.link_L >= 1).all(), "lead times must be whole weeks >= 1"
        assert len(self.active_link) == M and (self.link_m[self.active_link] == np.arange(M)).all(), \
            "active_link must point to a link of the same material"
        assert len(self.backup_ptr) == M + 1 and (self.link_m[self.backup_idx] ==
                                                   np.repeat(np.arange(M), np.diff(self.backup_ptr))).all(), \
            "backup links must belong to their material"
        assert not np.isin(self.active_link, self.backup_idx).any(), "a link is both active and backup"
        assert self.backup_rule in ("not_slower", "fastest"), "backup_rule is 'not_slower' or 'fastest'"
        self.qT = self.q.T.tocsr()
        # the backup each material switches to, and the price gap of every backup link
        self.fast_backup = np.full(M, -1)
        act_s = self.link_s[self.active_link]
        for m in np.flatnonzero(np.diff(self.backup_ptr)):
            b = self.backup_idx[self.backup_ptr[m]:self.backup_ptr[m + 1]]
            b = b[self.link_s[b] != act_s[m]]
            if self.backup_rule == "not_slower":
                b = b[self.link_L[b] <= self.link_L[self.active_link[m]]]
            if len(b):
                price = np.where(np.isnan(self.link_price[b]), np.inf, self.link_price[b])
                self.fast_backup[m] = b[np.lexsort((b, price, self.link_L[b]))[0]]
        self.link_pool = self.link_s.copy()
        self.link_pool[self.backup_idx] += len(self.suppliers)
        pa = self.link_price[self.active_link][self.link_m]
        self.gap_known = ~np.isnan(self.link_price) & ~np.isnan(pa)
        self.gap_known[self.active_link] = False
        self.gap = np.where(self.gap_known, self.link_price - pa, 0.0)

    @property
    def shape(self):
        P, M = self.q.shape
        return P, M, len(self.suppliers), len(self.link_m)

    @classmethod
    def from_links(cls, q, products, materials, suppliers, links, value=None, backup_rule="not_slower"):
        """Build from a P x M matrix q and a table of links with columns material, supplier (indices or names),
        role ('active' / 'backup'), lead_time_weeks and optionally price."""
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
        price = pd.to_numeric(L.price, errors="coerce").to_numpy(float) if "price" in L else None
        return cls(products, materials, suppliers, q, L.m.to_numpy(int), L.s.to_numpy(int),
                   L.lead_time_weeks.to_numpy(int), active_link, np.r_[0, np.cumsum(counts)], bk.index.to_numpy(int),
                   link_price=price, value=value, backup_rule=backup_rule)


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
    warmup: int = 52           # t_w: weeks excluded from all measures; a disruption must start at t0 >= warmup
    T_dl: int = 4              # demand visibility: an order received in week t is due in week t + T_dl
    ss_rule: str = "weeks"     # "weeks": SS_m = w d_m (paper);  "service": SS_m = z sigma_m (see safety_stock())
    w: float = 4.0             # safety stock in weeks of average demand (ss_rule "weeks")
    z: float = 2.33            # safety factor (ss_rule "service"); 2.33 = 99% cycle service level per material
    cap_factor: float = 1.25   # supplier capacity C0_s = cap_factor x mean weekly load (see capacities())
    on_time: float = 0.95      # share of shipments that arrive after exactly L weeks
    late_max: float = 0.25     # a late shipment arrives 1 .. max(1, ceil(late_max L)) weeks late, uniformly
    switch_delay: int = 2      # weeks after t0 before new orders go to the backup
    theta: float = 0.95        # fill-rate target of FTA (share of weeks with FR >= theta)
    frt_share: float = 0.99    # FRT: weeks from t0 until this share of the lost sales y has occurred
    tail: int = 10             # a run is cut short if t0 + FRT is within the last `tail` weeks
    prod_cap: float = math.inf  # product capacity O_p as a multiple of mean demand (inf = not binding)
    markup: float = 1.0        # product value = markup x material cost (lost-sales value)
    gap_floor: float = 0.0     # backup price gap floored at this value per unit (None: keep the signed gap)


@dataclass
class Disruption:
    supplier: int              # index into Network.suppliers
    t0: int = 60               # first disrupted week, >= Settings.warmup
    duration: int = 12         # T^d, weeks
    severity: float = 1.0      # psi in (0, 1]: share of capacity lost


def safety_stock(net, demand, st, d):
    """'weeks': SS_m = w d_m. 'service': SS_m = z sigma_m, with sigma_m^2 the variance of material m's requirements
    over the weeks of its lead time beyond the demand visibility (max(1, L_m - T_dl) weeks; products independent)
    plus the late deliveries (d_m sd(X_m))^2, X_m the delay of a shipment (late_delay_var)."""
    if st.ss_rule == "weeks":
        return st.w * d
    L = net.link_L[net.active_link].astype(float)
    var_week = (net.q.multiply(net.q)).T @ demand.var()
    sig = np.sqrt(np.maximum(1, L - st.T_dl) * var_week + late_delay_var(L, st) * d ** 2)
    return st.z * sig


def capacities(net, d, cap_factor):
    """Weekly capacity of each pool (Network.link_pool): pool s = cap_factor x supplier s's mean weekly load as active
    supplier (C0_s); pool S + s = cap_factor x the mean weekly load of the materials for which s is the backup
    switched to (fast_backup), reserved for backup orders. Returns an array of length 2S."""
    P, M, S, K = net.shape
    load = np.bincount(net.link_s[net.active_link], weights=d, minlength=S)
    has = net.fast_backup >= 0
    backed = np.bincount(net.link_s[net.fast_backup[has]], weights=d[has], minlength=S)
    return cap_factor * np.r_[load, backed]


# ----------------------------------------------------------------------------------------------------------------
# one run
# ----------------------------------------------------------------------------------------------------------------
def late_weeks_max(L, st):
    """Longest delay of a late shipment on a link of lead time L: max(1, ceil(late_max L)) weeks."""
    return np.maximum(1, np.ceil(st.late_max * np.asarray(L, float) - 1e-9)).astype(int)


def late_delay_var(L, st):
    """Variance of a shipment's delay X: 0 with probability on_time, else uniform on 1 .. k (k = late_weeks_max)."""
    k = late_weeks_max(L, st)
    q = 1.0 - st.on_time
    m1, m2 = q * (k + 1) / 2, q * (k + 1) * (2 * k + 1) / 6
    return m2 - m1 ** 2


def delays(u, k, on_time):
    """Delay in weeks of shipments with uniform draws u: late if u < 1 - on_time, then 1 + floor(k u / (1 - on_time))
    (u / (1 - on_time) is again uniform), else 0."""
    q = 1.0 - on_time
    if q <= 0:
        return np.zeros(np.shape(u), int)
    return np.where(u < q, 1 + np.minimum(np.floor(k * u / q), k - 1), 0).astype(int)


def _draws(net, demand, settings, seed):
    """All random numbers of a run, from the seed alone (common random numbers)."""
    ss = np.random.SeedSequence(seed)
    rd, rt = (np.random.default_rng(s) for s in ss.spawn(2))
    received = demand.sample(settings.T + settings.T_dl, rd)          # weeks -T_dl .. T-1
    u = rt.random((settings.T, net.shape[3]))                         # late deliveries (delays())
    return received, u


def simulate(net, demand, settings=None, disruption=None, seed=0, trace=False, draws=None):
    """Simulate one run. Returns a dict with lost sales LS (weeks >= warmup), LS_product, LS_t (every week), fill
    rates FR(t), FTA, the units ordered from backups and their price-gap cost (and traces if trace=True)."""
    st = settings or Settings()
    P, M, S, K = net.shape
    T, Tdl = st.T, st.T_dl
    if disruption is not None:
        if disruption.t0 < st.warmup:
            raise ValueError(f"the disruption starts in week {disruption.t0}, before the end of the warm-up "
                             f"({st.warmup}): it must start at t0 >= warmup")
        if disruption.t0 + disruption.duration > T:
            raise ValueError("the disruption ends after the horizon T")
    received, u = draws if draws is not None else _draws(net, demand, st, seed)
    due = received[:, :T]                     # due in week t: received in week t - T_dl (column t of `received`)
    Dbar = demand.mean()
    d = net.qT @ Dbar                         # mean weekly requirement of each material
    SS = safety_stock(net, demand, st, d)
    Lplan = net.link_L[net.active_link]       # planned lead time: the active link's lead time
    k_late = late_weeks_max(net.link_L, st)
    C0 = capacities(net, d, st.cap_factor)
    Oprod = np.full(P, np.inf) if math.isinf(st.prod_cap) else st.prod_cap * Dbar
    H = int((net.link_L + k_late).max() + 2)
    arrive = np.zeros((H, M))
    arrive_flat = arrive.reshape(-1)
    # start in steady state: stock at the safety stock, one mean shipment arriving in each of the next L weeks
    for j in range(int(Lplan.max())):
        arrive[j % H] += np.where(j < Lplan, d, 0.0)
    oh = SS.copy()
    intransit = d * Lplan
    backlog = np.zeros(K)
    act_s = net.link_s[net.active_link]
    has_bk = net.fast_backup >= 0
    rows_nz = np.flatnonzero(np.diff(net.q.indptr) > 0)
    starts = net.q.indptr[rows_nz]

    FR = np.ones(T)
    LS_t = np.zeros(T)
    ordered = np.zeros(K)                     # units ordered on each link over the run
    Y_all = np.zeros((P, T)) if trace else None
    tr = dict(oh=np.zeros((T, M)), order=np.zeros((T, M)), new=np.zeros((T, K)), ship=np.zeros((T, K)),
              backlog=np.zeros((T, K))) if trace else None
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
        LS_t[t] = dem - sold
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
        # route the order: active link, or the fastest backup while the active supplier is disrupted
        new = np.zeros(K)
        new[net.active_link] = order
        cap = C0.copy()
        if disruption is not None and disruption.t0 <= t < disruption.t0 + disruption.duration:
            cap[[disruption.supplier, S + disruption.supplier]] *= 1.0 - disruption.severity
            if disruption.severity > 0 and t >= disruption.t0 + st.switch_delay:
                moved = (act_s == disruption.supplier) & has_bk
                if moved.any():
                    new[net.active_link[moved]] = 0.0
                    new[net.fast_backup[moved]] = order[moved]
        ordered += new
        # 4. supply: capacity shared in proportion to priority-weighted requirements (eq. sim-alloc)
        req = backlog + new
        wreq = net.phi[net.link_m] * req
        pool = net.link_pool
        W = np.bincount(pool, weights=wreq, minlength=2 * S)
        over = (W > cap)[pool]
        ship = np.where(over, np.minimum(req, cap[pool] * wreq / np.maximum(W[pool], 1e-12)), req)
        backlog = req - ship
        transit = net.link_L.astype(int) + delays(u[t], k_late, st.on_time)
        go = ship > 0
        np.add.at(arrive_flat, ((t + transit[go]) % H) * M + net.link_m[go], ship[go])
        intransit += np.bincount(net.link_m, weights=ship, minlength=M)
        if trace:
            tr["oh"][t], tr["order"][t], tr["new"][t], tr["ship"][t], tr["backlog"][t] = oh, order, new, ship, backlog

    gap = net.gap if st.gap_floor is None else np.maximum(net.gap, st.gap_floor)
    bk = np.zeros(K, bool)
    bk[net.backup_idx] = True
    out = dict(LS=float(lost.sum()), LS_product=lost, LS_t=LS_t, FR=FR,
               FTA=float((FR[st.warmup:] >= st.theta).mean()), SS_weeks=float(SS.sum() / max(d.sum(), 1e-12)),
               backup_units=float(ordered[bk].sum()), backup_cost=float((ordered * gap)[bk].sum()),
               backup_units_gap_unknown=float(ordered[bk & ~net.gap_known].sum()), ordered=ordered)
    if trace:
        out.update(Y=Y_all, due=due, **tr)
    return out


# ----------------------------------------------------------------------------------------------------------------
# impact of a disruption: paired runs
# ----------------------------------------------------------------------------------------------------------------
def measures(net, settings, disruption, base, dis):
    """Impact of a disruption from a disrupted run and its undisrupted twin (same seed).

    Lost sales:  y (units), y_value = sum_p (LS_s,p - LS_0,p) x v_p x markup
    Backups:     backup_units ordered from backups, backup_cost = their price gap (gap_unknown: units without a gap)
    Combined:    total = y_value + backup_cost
    Timing, from the weekly extra lost sales e(t) = LS_s(t) - LS_0(t):
      TTS  weeks from t0 to the first week with e(t) > 0 (NaN, TTS_censored, if there is none)
      FRT  weeks from t0 until frt_share of y has occurred (0 if y <= 0); cut_short if t0 + FRT > T - tail
    """
    st = settings
    t0 = disruption.t0
    e = dis["LS_t"][t0:] - base["LS_t"][t0:]
    y = dis["LS"] - base["LS"]
    y_value = float(((dis["LS_product"] - base["LS_product"]) * net.value).sum() * st.markup)
    bu = dis["backup_units"] - base["backup_units"]
    bc = dis["backup_cost"] - base["backup_cost"]
    pos = np.flatnonzero(e > 1e-9)
    tts = float(pos[0]) if len(pos) else np.nan
    if y > 1e-9:
        below = np.flatnonzero(np.cumsum(e) < st.frt_share * y - 1e-9)
        frt = float(below[-1] + 2) if len(below) else 1.0
    else:
        frt = 0.0
    return dict(y=float(y), y_value=y_value, backup_units=float(bu), backup_cost=float(bc),
                gap_unknown_units=float(dis["backup_units_gap_unknown"] - base["backup_units_gap_unknown"]),
                total=y_value + float(bc), TTS=tts, TTS_censored=not len(pos), FRT=frt,
                cut_short=bool(t0 + frt > st.T - st.tail))


def paired(net, demand, settings, disruption, seed, trace=False):
    """Disrupted run and its undisrupted twin with the same random numbers. Returns (measures, base, disrupted)."""
    draws = _draws(net, demand, settings, seed)
    base = simulate(net, demand, settings, None, seed, trace=trace, draws=draws)
    dis = simulate(net, demand, settings, disruption, seed, trace=trace, draws=draws)
    return measures(net, settings, disruption, base, dis), base, dis


def start_of(seed, starts):
    """The start week of a replication when each replication draws one start (start_mode 'random'): uniform over
    `starts`, from the seed alone, so it is the same for every supplier and duration (common random numbers)."""
    return int(np.random.default_rng([int(seed), 7919]).choice(np.asarray(starts, int)))


def _impacts_seed(seed, net, demand, settings, suppliers, durations, starts, severity, series, pre):
    draws = _draws(net, demand, settings, seed)
    base = simulate(net, demand, settings, None, seed, draws=draws)
    H = settings.T - max(starts) + pre
    rows = []
    bser = np.array([base["LS_t"][t0 - pre:t0 - pre + H] for t0 in starts]) if series else None
    extra = np.zeros((len(suppliers), len(durations), len(starts), H), np.float32) if series else None
    for i, s in enumerate(suppliers):
        for j, Td in enumerate(durations):
            for k, t0 in enumerate(starts):
                dis_ = Disruption(s, t0, Td, severity)
                r = simulate(net, demand, settings, dis_, seed, draws=draws)
                rows.append(dict(supplier=net.suppliers[s], duration=Td, t0=t0, seed=seed, LS0=base["LS"], LS=r["LS"],
                                 **measures(net, settings, dis_, base, r)))
                if series:
                    extra[i, j, k] = (r["LS_t"] - base["LS_t"])[t0 - pre:t0 - pre + H]
    return rows, bser, extra


def impacts(net, demand, settings, suppliers, seeds, durations=(12,), t0=None, starts=None, start_mode="all",
            severity=1.0, n_jobs=1, series=False, pre=12):
    """Impact of disrupting each supplier, for each duration and start week, in each replication. One undisrupted
    run per seed serves all suppliers, durations and starts.

    Start weeks: `t0` (default: the end of the warm-up), or a list `starts`; with start_mode 'all' every replication
    runs every start (factorial), with 'random' each replication runs one start drawn by start_of(seed, starts).
    Returns a DataFrame, one row per (supplier, duration, start, seed) with t0, LS0, LS and measures(). With
    series=True also a dict of weekly series aligned on the start of the disruption, weeks -pre .. :
      weeks  (H,) weeks since t0;  base  (replications x H) lost sales of the undisrupted runs;
      extra  (suppliers x durations x replications x H) extra lost sales, replications = seeds x starts per seed.
    n_jobs > 1 runs the seeds in parallel processes."""
    starts = [settings.warmup if t0 is None else t0] if starts is None else [int(s) for s in starts]
    if start_mode not in ("all", "random"):
        raise ValueError("start_mode is 'all' or 'random'")
    if min(starts) < settings.warmup or min(starts) < pre:
        raise ValueError("every start must be >= the warm-up and >= pre")
    seeds = list(seeds)
    plan = [(s, [start_of(s, starts)] if start_mode == "random" else starts) for s in seeds]
    common = dict(net=net, demand=demand, settings=settings, suppliers=list(suppliers), durations=list(durations),
                  severity=severity, series=series, pre=pre)
    H = settings.T - max(starts) + pre
    if n_jobs > 1:
        with pool(n_jobs) as ex:
            futs = [ex.submit(_impacts_seed, s, starts=st_, **common) for s, st_ in plan]
            out = [f.result() for f in futs]
    else:
        out = [_impacts_seed(s, starts=st_, **common) for s, st_ in plan]
    df = pd.DataFrame([r for rows, _, _ in out for r in rows])
    if not series:
        return df
    # aligned on each run's own start: a replication with an earlier start has a longer series; cut all to H
    base = np.concatenate([b[:, :H] for _, b, _ in out], axis=0)
    extra = np.concatenate([x[..., :H] for _, _, x in out], axis=2)
    return df, dict(weeks=np.arange(-pre, H - pre), base=base, extra=extra)


# ----------------------------------------------------------------------------------------------------------------
# warm-up
# ----------------------------------------------------------------------------------------------------------------
def _fr_seed(seed, net, demand, settings):
    return simulate(net, demand, settings, None, seed)["FR"]


def detect_warmup(net, demand, settings, seeds, batch=5, n_jobs=1):
    """Warm-up from the fill rate of the undisrupted run (MSER-5): average FR(t) over the seeds, form batch means of
    `batch` weeks, and truncate the d batches that minimise sum_{i>d} (b_i - mean)^2 / (n - d)^2, d <= n/2.
    Returns dict(warmup = d x batch weeks, FR = mean fill rate per week, batch_means, mser)."""
    st = replace(settings, warmup=0)
    work = partial(_fr_seed, net=net, demand=demand, settings=st)
    if n_jobs > 1:
        with pool(n_jobs) as ex:
            FR = np.mean(list(ex.map(work, seeds)), axis=0)
    else:
        FR = np.mean([work(s) for s in seeds], axis=0)
    n = len(FR) // batch
    b = FR[:n * batch].reshape(n, batch).mean(1)
    mser = np.array([((b[k:] - b[k:].mean()) ** 2).sum() / (n - k) ** 2 for k in range(n // 2 + 1)])
    k = int(np.argmin(mser))
    return dict(warmup=k * batch, FR=FR, batch_means=b, mser=mser)


# ----------------------------------------------------------------------------------------------------------------
# the collected network
# ----------------------------------------------------------------------------------------------------------------
def load_network(data_dir="data", missing_lead_time="category_median", backup_rule="not_slower"):
    """The collected network from notebook 2's files: data/slots.csv (product, material, category, supplier, q) and
    data/qualified.csv (material, supplier, role, lead_time_weeks, price_qty100). Bare boards (no supplier) are left
    out: they are assumed always available. A missing lead time takes the median of the category's known lead times
    (whole weeks). Prices: the unit price at quantity 100. A product's value is its material cost at the active
    suppliers' prices; a missing active price takes the median active price of the material's category for this
    value only (a backup's price gap stays unknown when either price is missing). backup_rule: see Network.
    Returns (Network, info); info counts materials_with_backup (any backup) and materials_switching (a backup that
    the backup rule lets them switch to)."""
    R = dict(keep_default_na=False, na_values=[""])
    slots = pd.read_csv(f"{data_dir}/slots.csv", dtype={"q": int}, **R)
    Q = pd.read_csv(f"{data_dir}/qualified.csv", low_memory=False, **R)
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
    Q["lead_time_weeks"] = np.ceil(Q.lead_time_weeks - 1e-9).clip(lower=1).astype(int)
    Q["price"] = pd.to_numeric(Q.price_qty100, errors="coerce")
    suppliers = sorted(Q.supplier.unique())
    pi = {p: i for i, p in enumerate(products)}
    mi = {m: i for i, m in enumerate(materials)}
    q = sp.csr_matrix((slots.q.to_numpy(float), (slots["product"].map(pi), slots.material.map(mi))),
                      shape=(len(products), len(materials)))
    A = Q[Q.role == "active"].set_index("material")
    pa = A.price.reindex(materials)
    cat = A.category.reindex(materials)
    pa_filled = pa.fillna(cat.map(A.groupby("category").price.median())).fillna(A.price.median())
    value = q @ pa_filled.to_numpy(float)
    net = Network.from_links(q, products, materials, suppliers,
                             Q[["material", "supplier", "role", "lead_time_weeks", "price"]], value=value,
                             backup_rule=backup_rule)
    bk = net.backup_idx
    info = dict(products=len(products), materials=len(materials), suppliers=len(suppliers),
                backup_links=int((Q.role == "backup").sum()),
                materials_with_backup=int((np.diff(net.backup_ptr) > 0).sum()),
                materials_switching=int((net.fast_backup >= 0).sum()), backup_rule=backup_rule,
                lead_times_filled=int(filled.sum()), active_prices_filled=int(pa.isna().sum()),
                backup_gaps_known=int(net.gap_known[bk].sum()),
                switch_gaps_known=int(net.gap_known[net.fast_backup[net.fast_backup >= 0]].sum()))
    return net, info
