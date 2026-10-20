"""Adaptive simulation-surrogate procedure (paper §3.3) and the ranking methods it is compared with (Experiment 2).

Terms
  item       a supplier in one network, (g, s). With R generated networks an observed supplier is R items, one per
             network; in the reference network (Experiment 2) every supplier is one item.
  observed   items whose supplier is ranked (the output); the others serve only as training data.
  oracle     fn(g, s, j) -> impact of disrupting supplier s of network g in replication j (one paired run). Every
             distinct (g, s, j) a method asks for counts one replication against its budget (Budget).

The procedure (run_procedure):
  1. features x_s (eq. features) as percentiles within each network; groups by k-means on the pooled items;
  2. initial set: a random sample of each group, n_min replications each;
  3. rounds until the training budget is spent: fit a mean and two quantile regressors (gradient-boosted trees, on
     log(1 + impact)); add new items, a fixed share at random and the rest by the percentile ranks of interval width,
     closeness to the top-M boundary (eq. boundary) and novelty (eq. novelty); spread extra replications over the
     simulated items, a share uniformly and the rest by a_s = max(sigma^2, sigma_min^2) / max(delta, eps)^2
     (eq. allocation);
  4. freeze the models; accept an unevaluated item if its raw interval is at most tau wide and its novelty at most
     kappa of its group (eq. acceptance);
  5. calibration: accepted observed items drawn at random within groups, n_eval replications each; conformalized
     quantile regression per group (eqs. conformity, cqr);
  6. rejected observed items: simulated with n_eval replications, closest to the boundary first, within the reserved
     budget; the rest stay unresolved with a provisional (predicted) score. Budget a phase leaves unused (nothing to
     calibrate, reject or audit) is spent on replications by eq. (allocation) over the simulated observed items, so
     every method uses its whole budget;
  7. ranking: simulated items score their mean, the others their prediction; an observed supplier's score is the
     mean over networks (eq. rankscore); selection frequency f_s and Kendall's W over networks;
  8. audit: a random sample of accepted predicted observed items is simulated after the ranking is frozen (prediction
     error and interval coverage; it does not change the ranking).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor

import mrp_sim as ms

FEATURES = ["w_rel", "d_out", "n_ss", "r_alt", "breadth", "exposure", "r_switch", "lead_time", "cover"]


# ----------------------------------------------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------------------------------------------
def supplier_features(net, demand, settings, suppliers=None):
    """Raw features of suppliers (default: every active supplier) of one network (eq. features plus operating
    features): w_rel load / mean load; d_out materials it can supply; n_ss materials for which it is the only admissible
    supplier; r_alt share of its materials with another admissible supplier; breadth products using its materials;
    exposure their share of mean demand; r_switch share of its active materials with a backup the backup rule allows;
    lead_time and cover (weeks of safety stock) of its active materials, weighted by their mean requirement."""
    P, M, S, K = net.shape
    Dbar = demand.mean()
    d = net.qT @ Dbar
    act_s = net.link_s[net.active_link]
    load = np.bincount(act_s, weights=d, minlength=S)
    suppliers = np.flatnonzero(load > 0) if suppliers is None else np.asarray(suppliers, int)
    sup = sp.csr_matrix((np.ones(K), (net.link_s, net.link_m)), shape=(S, M))
    sup.data[:] = 1.0
    sup.sum_duplicates()
    sup.data[:] = 1.0                                   # supplier x material: s can supply m
    n_sup = np.asarray(sup.sum(axis=0)).ravel()         # admissible suppliers of each material
    d_out = np.asarray(sup.sum(axis=1)).ravel()
    n_ss = sup @ (n_sup == 1).astype(float)
    uses = ((sup @ (net.q.T > 0).astype(float)) > 0).astype(float)   # supplier x product: uses one of its materials
    breadth = np.asarray(uses.sum(axis=1)).ravel()
    exposure = np.asarray(uses @ Dbar).ravel() / Dbar.sum()
    SS = ms.safety_stock(net, demand, settings, d)
    cover = SS / np.maximum(d, 1e-12)
    L = net.link_L[net.active_link].astype(float)
    sw = (net.fast_backup >= 0).astype(float)
    wsum = np.maximum(load, 1e-12)
    F = pd.DataFrame(dict(
        w_rel=load / load[load > 0].mean(), d_out=d_out, n_ss=n_ss, r_alt=1 - n_ss / np.maximum(d_out, 1),
        breadth=breadth, exposure=exposure,
        r_switch=np.bincount(act_s, weights=sw * d, minlength=S) / wsum,
        lead_time=np.bincount(act_s, weights=L * d, minlength=S) / wsum,
        cover=np.bincount(act_s, weights=cover * d, minlength=S) / wsum))
    F.insert(0, "supplier", net.suppliers)
    return F.iloc[suppliers].copy()


def percentiles(F, cols=FEATURES):
    """Each feature replaced by its percentile among the suppliers of the same network (average ranks / n)."""
    X = F[cols].to_numpy(float)
    return np.column_stack([stats.rankdata(X[:, j]) / len(X) for j in range(X.shape[1])])


def novelty(Xq, Xref, k=5):
    """nu_s(X) (eq. novelty): mean distance from each row of Xq to its k nearest rows of Xref."""
    if len(Xref) == 0:
        return np.full(len(Xq), np.inf)
    k = min(k, len(Xref))
    D = cdist(Xq, Xref)
    return np.sort(D, axis=1)[:, :k].mean(axis=1)


def loo_novelty(X, k=5):
    """Novelty of each row of X among the other rows."""
    if len(X) < 2:
        return np.zeros(len(X))
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    k = min(k, len(X) - 1)
    return np.sort(D, axis=1)[:, :k].mean(axis=1)


def kendall_w(ranks):
    """Kendall's coefficient of concordance W of an m x n array of rankings (rows: raters, columns: objects)."""
    m, n = ranks.shape
    if m < 2 or n < 2:
        return np.nan
    Rj = ranks.sum(axis=0)
    Sw = ((Rj - Rj.mean()) ** 2).sum()
    return float(12 * Sw / (m ** 2 * (n ** 3 - n)))


# ----------------------------------------------------------------------------------------------------------------
# budget
# ----------------------------------------------------------------------------------------------------------------
class Budget:
    """Replications asked of an oracle by one method. ask() counts each distinct (g, s, j) once, against the phase
    it was asked in; the oracle itself may cache results shared by several methods."""

    def __init__(self, oracle, total):
        self.oracle, self.total = oracle, int(total)
        self.seen = {}
        self.by_phase = {}

    @property
    def used(self):
        return len(self.seen)

    @property
    def left(self):
        return self.total - self.used

    def copy(self):
        b = Budget(self.oracle, self.total)
        b.seen, b.by_phase = dict(self.seen), dict(self.by_phase)
        return b

    def ask(self, g, s, j, phase):
        key = (int(g), int(s), int(j))
        if key not in self.seen:
            if self.used >= self.total:
                raise RuntimeError("budget exhausted")
            self.seen[key] = float(self.oracle(*key))
            self.by_phase[phase] = self.by_phase.get(phase, 0) + 1
        return self.seen[key]


class Items:
    """Simulation results of the items: replications asked so far, their mean and variance."""

    def __init__(self, n):
        self.reps = [[] for _ in range(n)]

    def add(self, i, y):
        self.reps[i].append(y)

    def n(self, i=None):
        return np.array([len(r) for r in self.reps]) if i is None else len(self.reps[i])

    def mean(self):
        return np.array([np.mean(r) if r else np.nan for r in self.reps])

    def var(self):
        return np.array([np.var(r, ddof=1) if len(r) > 1 else np.nan for r in self.reps])


def _simulate(items, budget, i, g, s, n_target, phase):
    """Bring item i to n_target replications (replication j = 0, 1, ...). Returns False if the budget ran out."""
    while items.n(i) < n_target:
        if budget.left <= 0:
            return False
        items.add(i, budget.ask(g, s, items.n(i), phase))
    return True


def top_boundary(scores, M):
    """mu-dagger (eq. boundary): midpoint of the M-th and (M+1)-th largest scores."""
    v = np.sort(np.asarray(scores, float)[np.isfinite(scores)])[::-1]
    if len(v) == 0:
        return 0.0
    if len(v) <= M:
        return float(v[-1])
    return float((v[M - 1] + v[M]) / 2)


def allocation_weights(mean, var, boundary, sigma2_min, eps_mu):
    """a_s = max(sigma_s^2, sigma_min^2) / max(delta_s, eps_mu)^2 (eq. allocation)."""
    v = np.where(np.isfinite(var), var, sigma2_min)
    return np.maximum(v, sigma2_min) / np.maximum(np.abs(mean - boundary), eps_mu) ** 2


def _spread(items, budget, ids, gs, ss, n_extra, weights, uniform_frac, rng, phase):
    """Spread n_extra replications over items ids: uniform_frac of them uniformly, the rest by weights."""
    if len(ids) == 0 or n_extra <= 0:
        return
    n_uni = int(round(uniform_frac * n_extra))
    pick = list(rng.choice(ids, n_uni, replace=True))
    w = np.asarray(weights, float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(ids), 1 / len(ids))
    pick += list(rng.choice(ids, n_extra - n_uni, replace=True, p=w))
    for i in pick:
        if budget.left <= 0:
            return
        _simulate(items, budget, i, gs[i], ss[i], items.n(i) + 1, phase)


# ----------------------------------------------------------------------------------------------------------------
# ranking methods without a surrogate (one network, every supplier observed)
# ----------------------------------------------------------------------------------------------------------------
def rank_uniform(oracle, suppliers, B, priority=None, seed=0):
    """Uniform allocation: B // N replications per supplier, the remainder to suppliers drawn at random. If B < N, one
    replication each to the first B suppliers of `priority` (e.g. by load; default the given order).
    Returns (mean impact per supplier index, NaN if not simulated; Budget)."""
    rng = np.random.default_rng(seed)
    suppliers = np.asarray(suppliers, int)
    N = len(suppliers)
    pos = {s: i for i, s in enumerate(suppliers)}
    order = np.array([pos[s] for s in (suppliers if priority is None else priority)])
    budget = Budget(oracle, B)
    items = Items(N)
    n_each = np.zeros(N, int)
    if B >= N:
        n_each[:] = B // N
        n_each[rng.choice(N, B - n_each.sum(), replace=False)] += 1
    else:
        n_each[order[:B]] = 1
    for i in order:
        _simulate(items, budget, i, 0, suppliers[i], n_each[i], "uniform")
    return pd.Series(items.mean(), index=suppliers), budget


def rank_adaptive(oracle, suppliers, B, M, priority=None, n_min=2, round_size=None, uniform_frac=0.25, sigma2_min=1.0,
                  eps_mu=1.0, seed=0):
    """Adaptive allocation without a surrogate: n_min replications for every supplier (in `priority` order, as far as
    the budget goes), then rounds that spread replications by eq. (allocation), a share uniformly.
    Returns (mean impact per supplier index, NaN if not simulated; Budget)."""
    rng = np.random.default_rng(seed)
    suppliers = np.asarray(suppliers, int)
    N = len(suppliers)
    pos = {s: i for i, s in enumerate(suppliers)}
    order = np.array([pos[s] for s in (suppliers if priority is None else priority)])
    budget = Budget(oracle, B)
    items = Items(N)
    ids = np.arange(N)
    gs = np.zeros(N, int)
    for i in order:
        if budget.left <= 0:
            break
        _simulate(items, budget, i, 0, suppliers[i], n_min, "initial")
    round_size = round_size or max(10, N // 4)
    while budget.left > 0:
        mean, var = items.mean(), items.var()
        mu_b = top_boundary(mean, M)
        w = allocation_weights(mean, var, mu_b, sigma2_min, eps_mu)
        _spread(items, budget, ids, gs, suppliers, min(round_size, budget.left), w, uniform_frac, rng, "allocation")
    return pd.Series(items.mean(), index=suppliers), budget


def ranking(scores, priority):
    """Suppliers ordered by score (largest first); those without a score (not simulated) follow in `priority` order."""
    sim = list(scores.dropna().sort_values(ascending=False, kind="stable").index)
    done = set(sim)
    return sim + [s for s in priority if s not in done]


class _EnsembleDraws:
    """Replications of observed suppliers over R networks: a supplier's r-th replication goes to the next network in a
    random order of the networks it is in (cycling), with replication index = how often that network was used."""

    def __init__(self, items_df, rng):
        o = items_df[items_df.observed]
        self.names = sorted(o.name.unique())
        self.items = {nm: list(zip(d.g.to_numpy(int), d.s.to_numpy(int))) for nm, d in o.groupby("name")}
        self.order = {nm: rng.permutation(len(self.items[nm])) for nm in self.names}
        self.vals = {nm: [] for nm in self.names}

    def next(self, nm):
        r = len(self.vals[nm])
        L = len(self.items[nm])
        g, s = self.items[nm][self.order[nm][r % L]]
        return g, s, r // L

    def add(self, nm, budget, phase):
        if budget.left <= 0:
            return False
        g, s, j = self.next(nm)
        self.vals[nm].append(budget.ask(g, s, j, phase))
        return True

    def mean(self):
        return pd.Series({nm: np.mean(v) if v else np.nan for nm, v in self.vals.items()})

    def var(self):
        return pd.Series({nm: np.var(v, ddof=1) if len(v) > 1 else np.nan for nm, v in self.vals.items()})


def rank_uniform_ensemble(oracle, items_df, B, priority=None, seed=0):
    """Uniform allocation over the observed suppliers of R networks (each replication in another network, see
    _EnsembleDraws): B // N replications per supplier, the remainder at random; if B < N, one replication each to the
    first B suppliers of `priority`. Score: mean of a supplier's replications. Returns (Series by name, Budget)."""
    rng = np.random.default_rng(seed)
    ed = _EnsembleDraws(items_df, rng)
    N = len(ed.names)
    order = list(priority) if priority is not None else ed.names
    budget = Budget(oracle, B)
    n_each = dict.fromkeys(ed.names, 0)
    if B >= N:
        for nm in ed.names:
            n_each[nm] = B // N
        for nm in rng.choice(ed.names, B - N * (B // N), replace=False):
            n_each[nm] += 1
    else:
        for nm in order[:B]:
            n_each[nm] = 1
    for nm in order:
        for _ in range(n_each[nm]):
            ed.add(nm, budget, "uniform")
    return ed.mean(), budget


def rank_adaptive_ensemble(oracle, items_df, B, M, priority=None, n_min=2, round_size=None, uniform_frac=0.25,
                           sigma2_min=1.0, eps_mu=1.0, seed=0):
    """Adaptive allocation over the observed suppliers of R networks: n_min replications each (in `priority` order as
    far as the budget goes), then rounds by eq. (allocation), a share uniformly. Returns (Series by name, Budget)."""
    rng = np.random.default_rng(seed)
    ed = _EnsembleDraws(items_df, rng)
    order = list(priority) if priority is not None else ed.names
    budget = Budget(oracle, B)
    for nm in order:
        for _ in range(n_min):
            ed.add(nm, budget, "initial")
    round_size = round_size or max(10, len(ed.names) // 4)
    names = np.array(ed.names)
    while budget.left > 0:
        mean, var = ed.mean().reindex(names).to_numpy(), ed.var().reindex(names).to_numpy()
        w = allocation_weights(mean, var, top_boundary(mean, M), sigma2_min, eps_mu)
        w = w / w.sum()
        n = min(round_size, budget.left)
        n_uni = int(round(uniform_frac * n))
        pick = list(rng.choice(names, n_uni)) + list(rng.choice(names, n - n_uni, p=w))
        for nm in pick:
            if not ed.add(nm, budget, "allocation"):
                break
    return ed.mean(), budget


# ----------------------------------------------------------------------------------------------------------------
# the full procedure
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class ProcSettings:
    M: int = 10
    n_min: int = 2               # replications of a newly simulated item
    n_eval: int = 4              # replications of a calibration, rejected or audited item
    n_groups: int = 6            # k-means groups of the pooled items
    init_per_group: int = 3      # initial sample per group
    batch: int = 8               # new items per round
    random_frac: float = 0.25    # share of a round's new items drawn at random
    score_weights: tuple = (1 / 3, 1 / 3, 1 / 3)   # interval width, closeness to the boundary, novelty
    uniform_frac: float = 0.25   # share of a round's extra replications spread uniformly
    sigma2_min: float = 1.0
    eps_mu: float = 1.0
    alpha: float = 0.1           # 1 - alpha: interval coverage
    tau: float = 4.0             # acceptance: raw interval width on log(1 + impact); set on development runs
    k_nn: int = 5
    shares: tuple = (0.65, 0.15, 0.15, 0.05)       # training, calibration, rejected, audit (of the budget)
    gbt: dict = field(default_factory=lambda: dict(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
                                                   min_samples_leaf=3))


class _Models:
    """Mean and quantile regressors on z = log(1 + max(impact, 0))."""

    def __init__(self, X, z, cfg, seed):
        self.const = len(X) < 8
        if self.const:
            self.mu, self.lo, self.hi = float(np.mean(z)), float(np.min(z)), float(np.max(z))
            return
        kw = dict(cfg.gbt, random_state=seed)
        self.m = GradientBoostingRegressor(loss="squared_error", **kw).fit(X, z)
        self.ql = GradientBoostingRegressor(loss="quantile", alpha=cfg.alpha / 2, **kw).fit(X, z)
        self.qh = GradientBoostingRegressor(loss="quantile", alpha=1 - cfg.alpha / 2, **kw).fit(X, z)

    def predict(self, X):
        if self.const:
            n = len(X)
            return np.full(n, self.mu), np.full(n, self.lo), np.full(n, self.hi)
        mu, lo, hi = self.m.predict(X), self.ql.predict(X), self.qh.predict(X)
        return mu, np.minimum(lo, hi), np.maximum(lo, hi)


def zt(y):
    return np.log1p(np.maximum(np.asarray(y, float), 0.0))


def run_procedure(oracle, items_df, X, B, cfg=None, seed=0, taus=None):
    """The full procedure on items_df (columns g, s, name, observed; one row per item) with percentile features X
    (rows aligned with items_df) and budget B replications. Returns a dict with the observed suppliers' scores and
    ranking, selection frequencies, Kendall's W, the item table, the replications used by phase and the frozen model
    (predict_frozen). With taus (a list of acceptance thresholds) training runs once and the later phases run for each
    tau from a copy of its state: returns {tau: result}."""
    cfg = cfg or ProcSettings()
    rng = np.random.default_rng(seed)
    n = len(items_df)
    gs, ss = items_df.g.to_numpy(int), items_df.s.to_numpy(int)
    names, obs = items_df.name.to_numpy(), items_df.observed.to_numpy(bool)
    budget = Budget(oracle, B)
    b_train = int(cfg.shares[0] * B)
    b_cal = int(cfg.shares[1] * B)
    items = Items(n)
    km = KMeans(n_clusters=min(cfg.n_groups, n), n_init=10, random_state=seed).fit(X)
    grp = km.labels_

    def scores_now(mu_pred):
        sim = items.n() > 0
        sc = np.where(sim, items.mean(), np.expm1(mu_pred))
        agg = pd.Series(sc[obs]).groupby(names[obs]).mean()
        return sc, agg

    # 2. initial sample of each group
    for h in range(grp.max() + 1):
        ids = np.flatnonzero(grp == h)
        for i in rng.choice(ids, min(cfg.init_per_group, len(ids)), replace=False):
            if budget.used + cfg.n_min > b_train:
                break
            _simulate(items, budget, i, gs[i], ss[i], cfg.n_min, "training")
    # 3. rounds
    rnd = 0
    while budget.used < b_train:
        rnd += 1
        sim = np.flatnonzero(items.n() > 0)
        cand = np.flatnonzero(items.n() == 0)
        room = b_train - budget.used
        if len(cand):
            models = _Models(X[sim], zt(items.mean()[sim]), cfg, seed + rnd)
            mu, lo, hi = models.predict(X)
        else:                                       # every item simulated: no model needed this round
            mu = zt(items.mean())
        sc, agg = scores_now(mu)
        mu_b = top_boundary(agg.to_numpy(), cfg.M)
        n_new = min(cfg.batch, len(cand), room // (2 * cfg.n_min)) if len(cand) else 0
        if n_new > 0:
            n_rand = int(round(cfg.random_frac * n_new))
            chosen = list(rng.choice(cand, n_rand, replace=False)) if n_rand else []
            rest = np.setdiff1d(cand, chosen)
            if n_new - n_rand > 0 and len(rest):
                width = hi[rest] - lo[rest]
                close = -np.abs(np.expm1(mu[rest]) - mu_b)
                nov = novelty(X[rest], X[sim], cfg.k_nn)
                pr = [stats.rankdata(v) / len(v) for v in (width, close, nov)]
                score = sum(w * p for w, p in zip(cfg.score_weights, pr))
                chosen += list(rest[np.argsort(-score)[:n_new - n_rand]])
            for i in chosen:
                _simulate(items, budget, i, gs[i], ss[i], cfg.n_min, "training")
        # extra replications on the simulated items
        sim = np.flatnonzero(items.n() > 0)
        n_extra = max(n_new, cfg.batch // 2) * cfg.n_min if len(cand) else max(10, len(sim) // 4)
        n_extra = min(n_extra, b_train - budget.used)
        if n_extra <= 0:
            break
        mean, var = items.mean()[sim], items.var()[sim]
        w = allocation_weights(mean, var, mu_b, cfg.sigma2_min, cfg.eps_mu)
        before = budget.used
        _spread(items, budget, sim, gs, ss, n_extra, w, cfg.uniform_frac, rng, "training")
        if budget.used == before and n_new == 0:
            break
    # 4. freeze
    trained = items.n() > 0
    sim = np.flatnonzero(trained)
    models = _Models(X[sim], zt(items.mean()[sim]), cfg, seed + 10_000)
    mu, lo, hi = models.predict(X)
    nov = novelty(X, X[sim], cfg.k_nn)
    loo = loo_novelty(X[sim], cfg.k_nn)
    kappa = np.full(grp.max() + 1, -np.inf)
    for h in range(grp.max() + 1):
        in_h = grp[sim] == h
        if in_h.any():
            kappa[h] = loo[in_h].max()
    frozen = dict(models=models, km=km, X_train=X[sim], kappa=kappa)
    st = dict(items=items, budget=budget, rng=rng, trained=trained, mu=mu, lo=lo, hi=hi, nov=nov, kappa=kappa,
              grp=grp, gs=gs, ss=ss, names=names, obs=obs, n=n, b_cal=b_cal, rnd=rnd, frozen=frozen)
    if taus is None:
        return _finish(st, cfg, cfg.tau, B, items_df)
    out = {}
    for tau in taus:                      # the phases after training, from a copy of the state, for each tau
        st_t = dict(st, items=copy.deepcopy(items), rng=copy.deepcopy(rng), budget=budget.copy())
        out[tau] = _finish(st_t, cfg, tau, B, items_df)
    return out


def _finish(st, cfg, tau, B, items_df):
    """Steps 5-8 of the procedure for acceptance threshold tau, on the training state st (modified in place)."""
    items, budget, rng = st["items"], st["budget"], st["rng"]
    trained, mu, lo, hi, nov, kappa, grp = (st[k] for k in ("trained", "mu", "lo", "hi", "nov", "kappa", "grp"))
    gs, ss, names, obs, n = (st[k] for k in ("gs", "ss", "names", "obs", "n"))

    def scores_now(mu_pred):
        sim_ = items.n() > 0
        sc_ = np.where(sim_, items.mean(), np.expm1(mu_pred))
        return sc_, pd.Series(sc_[obs]).groupby(names[obs]).mean()

    unevaluated = ~trained
    accepted = unevaluated & (hi - lo <= tau) & (nov <= kappa[grp])
    rejected = unevaluated & ~accepted
    # 5. calibration: accepted observed items at random within groups
    pool = np.flatnonzero(accepted & obs)
    n_cal = min(len(pool), st["b_cal"] // cfg.n_eval)
    cal = []
    if n_cal > 0:
        share = pd.Series(grp[pool]).value_counts()
        quota = np.maximum(1, np.floor(share / share.sum() * n_cal)).astype(int)
        for h, qn in quota.items():
            ids = pool[grp[pool] == h]
            cal += list(rng.choice(ids, min(qn, len(ids)), replace=False))
        cal = cal[:n_cal]
    for i in cal:
        _simulate(items, budget, i, gs[i], ss[i], cfg.n_eval, "calibration")
    qplus = np.full(grp.max() + 1, np.inf)
    if cal:
        cal = np.array(cal)
        Zc = zt(items.mean()[cal])
        chi = np.maximum(lo[cal] - Zc, Zc - hi[cal])
        for h in range(grp.max() + 1):
            ch = np.sort(chi[grp[cal] == h])
            r = math.ceil((len(ch) + 1) * (1 - cfg.alpha))
            if 0 < r <= len(ch):
                qplus[h] = max(ch[r - 1], 0.0)
    # the audit keeps its share only if there are accepted predictions to audit
    n_pred = int((accepted & obs & (items.n() == 0)).sum())
    audit_need = min(int(cfg.shares[3] * B) // cfg.n_eval, n_pred) * cfg.n_eval
    # 6. rejected observed items, closest to the boundary first (unused calibration budget is available to them)
    sc, agg = scores_now(mu)
    mu_b = top_boundary(agg.to_numpy(), cfg.M)
    rej = np.flatnonzero(rejected & obs)
    rej = rej[np.argsort(np.abs(np.expm1(mu[rej]) - mu_b))]
    for i in rej:
        if budget.left - audit_need < cfg.n_eval:
            break
        _simulate(items, budget, i, gs[i], ss[i], cfg.n_eval, "rejected")
    # 6b. budget still unused (a phase had nothing to do): replications by eq. (allocation), simulated observed items
    simo = np.flatnonzero((items.n() > 0) & obs)
    while budget.left > audit_need and len(simo):
        sc, agg = scores_now(mu)
        mu_b = top_boundary(agg.to_numpy(), cfg.M)
        mean, var = items.mean()[simo], items.var()[simo]
        w = allocation_weights(mean, var, mu_b, cfg.sigma2_min, cfg.eps_mu)
        n_extra = min(max(10, len(simo) // 4), budget.left - audit_need)
        _spread(items, budget, simo, gs, ss, n_extra, w, cfg.uniform_frac, rng, "leftover")
    # 7. ranking
    simulated = items.n() > 0
    sc, agg = scores_now(mu)
    status = np.where(trained, "trained", np.where(simulated, np.where(rejected, "rejected_simulated", "calibration"),
                                                   np.where(accepted, "accepted", "unresolved")))
    top = agg.sort_values(ascending=False).index[:cfg.M]
    f_s, W = None, np.nan
    if len(np.unique(gs[obs])) > 1:
        tab = pd.DataFrame(dict(g=gs[obs], name=names[obs], score=sc[obs]))
        tab["rank"] = tab.groupby("g").score.rank(ascending=False, method="first")
        f_s = (tab.assign(top=tab["rank"] <= cfg.M).groupby("name").top.mean()).reindex(agg.index)
        R = tab.pivot(index="g", columns="name", values="rank").dropna(axis=1)
        W = kendall_w(R.to_numpy())
    # 8. audit: accepted predicted observed items, after the ranking is frozen
    pred = np.flatnonzero(accepted & obs & ~simulated)
    n_aud = min(len(pred), budget.left // cfg.n_eval)
    aud = rng.choice(pred, n_aud, replace=False) if n_aud else np.array([], int)
    audit = []
    for i in aud:
        if not _simulate(items, budget, i, gs[i], ss[i], cfg.n_eval, "audit"):
            break
        Z = np.mean(items.reps[i][:cfg.n_eval])
        audit.append(dict(name=names[i], g=gs[i], Z=Z, pred=np.expm1(mu[i]),
                          covered=lo[i] - qplus[grp[i]] <= zt(Z) <= hi[i] + qplus[grp[i]]))
    tab = items_df.assign(group=grp, status=status, n_rep=[len(items.reps[i]) for i in range(n)],
                          score=sc, pred=np.expm1(mu), lo=np.expm1(lo - qplus[grp]), hi=np.expm1(hi + qplus[grp]),
                          width=hi - lo, novelty=nov, kappa=kappa[grp])
    return dict(scores=agg.sort_values(ascending=False), top=list(top), f_s=f_s, W=W, items=tab, tau=tau,
                audit=pd.DataFrame(audit), used=budget.used, by_phase=dict(budget.by_phase), rounds=st["rnd"],
                n_accepted=int(accepted.sum()), n_rejected=int(rejected.sum()),
                n_unresolved=int((status == "unresolved").sum()), qplus=qplus, frozen=dict(st["frozen"], qplus=qplus,
                                                                                          tau=tau))


def predict_frozen(frozen, X, cfg):
    """Scores of new items from a frozen procedure, without simulation: prediction, calibrated interval, and whether
    the acceptance rule (eq. acceptance) accepts it. X: percentile features of the new items."""
    mu, lo, hi = frozen["models"].predict(X)
    h = frozen["km"].predict(X)
    nov = novelty(X, frozen["X_train"], cfg.k_nn)
    qp = frozen["qplus"][h]
    return pd.DataFrame(dict(pred=np.expm1(mu), lo=np.expm1(lo - qp), hi=np.expm1(hi + qp),
                             accepted=(hi - lo <= frozen["tau"]) & (nov <= frozen["kappa"][h])))


# ----------------------------------------------------------------------------------------------------------------
# oracle on simulated networks
# ----------------------------------------------------------------------------------------------------------------
class SimOracle:
    """Impact of disrupting supplier s of network g in replication j: one paired run with seed base + j, start week
    drawn by mrp_sim.start_of(seed, starts) (the same for every supplier). Impacts and the undisrupted runs' lost
    sales are cached (the random numbers are drawn again from the seed, which is cheaper than keeping them).
    runs counts the simulations actually executed (disrupted and undisrupted)."""

    def __init__(self, nets, demands, settings, base, starts, duration, severity=1.0):
        self.nets, self.demands, self.settings = nets, demands, settings
        self.base, self.starts, self.duration, self.severity = base, list(starts), duration, severity
        self._base, self._y = {}, {}
        self.runs = 0

    def __call__(self, g, s, j):
        key = (g, s, j)
        if key not in self._y:
            seed = self.base + j
            net, dem, st = self.nets[g], self.demands[g], self.settings[g]
            draws = ms._draws(net, dem, st, seed)
            if (g, j) not in self._base:
                self._base[(g, j)] = ms.simulate(net, dem, st, None, seed, draws=draws)["LS"]
                self.runs += 1
            dis = ms.Disruption(s, ms.start_of(seed, self.starts), self.duration, self.severity)
            self._y[key] = ms.simulate(net, dem, st, dis, seed, draws=draws)["LS"] - self._base[(g, j)]
            self.runs += 1
        return self._y[key]
