"""The store of simulation runs: every run of the collected network in one file, so that the base case and the
surrogate experiments read their impacts from it instead of simulating again.

For each seed: one undisrupted run (the baseline), then every active supplier disrupted for every duration, each
paired with that baseline (same seed: same demand, same late deliveries). The start week is drawn from the seed
(ms.start_of over ex.STARTS), the same for every supplier and duration of the seed. One row per run:

  kind            "baseline" or "disrupted"
  seed            replication seed
  supplier        disrupted supplier ("" for the baseline); supplier_idx its index in the network
  duration, severity, t0   the disruption (0, 0, 0 for the baseline)
  LS, FTA         lost sales (units, weeks >= warm-up) and share of weeks with fill rate >= theta, of this run
  LS0, FTA0       the same for the seed's baseline
  y ... cut_short impact against the baseline, as ms.measures() (empty for the baseline)
  sim_seconds     wall time of this one simulation (a disrupted run: without its baseline)
  settings_id     the scenario the run belongs to (settings, network, demand, start weeks; see SETTINGS_FILE)
  code_version    git commit of the code that ran it;  created_at  when

The store only grows: run() simulates only the (seed, supplier, duration) not yet in it for the current settings_id
and appends them, so more seeds (31, 32, ...) or durations can be added later. Runs of another settings_id stay in
the file and are told apart by that column.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import experiments as ex
import mrp_sim as ms

STORE = "report/sim_runs.csv"
SETTINGS_FILE = "report/sim_runs_settings.json"
DURATIONS = tuple(range(1, 11))          # T_d = 1 ... 10 weeks
COLUMNS = ["kind", "seed", "supplier", "supplier_idx", "duration", "severity", "t0", "LS", "FTA", "LS0", "FTA0",
           "y", "y_value", "backup_units", "backup_cost", "gap_unknown_units", "total", "TTS", "TTS_censored", "FRT",
           "cut_short", "sim_seconds", "settings_id", "code_version", "created_at"]
KEY = ["seed", "supplier", "duration"]


def scenario(data_dir="data", durations=DURATIONS):
    """The collected network, its demand, the settings (horizon for the longest duration), the start weeks and the
    suppliers disrupted (every supplier with an active load)."""
    net, _info = ms.load_network(data_dir)
    demand = ms.Demand.equal(net.shape[0])
    st = ex.settings_for(net, td=max(durations))
    load = np.bincount(net.link_s[net.active_link], weights=net.qT @ demand.mean(), minlength=net.shape[2])
    return dict(net=net, demand=demand, settings=st, starts=list(ex.STARTS), severity=ex.SEVERITY,
                suppliers=[int(s) for s in np.flatnonzero(load > 0)])


def describe(sc):
    """Everything a run depends on besides its seed, supplier and duration (stored in SETTINGS_FILE)."""
    net, dem = sc["net"], sc["demand"]
    return dict(settings=dataclasses.asdict(sc["settings"]), starts=sc["starts"], severity=sc["severity"],
                demand={k: np.asarray(getattr(dem, k)).tolist()[:1] for k in ("p", "mu", "alpha", "beta")},
                network=dict(shape=list(net.shape), lead_time_sum=int(net.link_L.sum()),
                             suppliers=hashlib.sha1("|".join(net.suppliers).encode()).hexdigest()[:12],
                             materials=hashlib.sha1("|".join(net.materials).encode()).hexdigest()[:12]))


def settings_id(sc):
    return hashlib.sha1(json.dumps(describe(sc), sort_keys=True, default=str).encode()).hexdigest()[:10]


def code_version():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def load(path=STORE, sid=None):
    """The store (an empty frame if there is none), optionally only one settings_id."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df["supplier"] = df.supplier.fillna("")
    return df if sid is None else df[df.settings_id == sid].reset_index(drop=True)


def _seed_runs(seed, net, demand, settings, starts, severity, todo, sid, version):
    """The baseline of one seed and its pending disrupted runs (todo: list of (supplier_idx, duration))."""
    stamp = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")      # noqa: E731
    draws = ms._draws(net, demand, settings, seed)
    t = time.perf_counter()
    base = ms.simulate(net, demand, settings, None, seed, draws=draws)
    rows = [dict(kind="baseline", seed=seed, supplier="", supplier_idx=-1, duration=0, severity=0.0, t0=0,
                 LS=base["LS"], FTA=base["FTA"], LS0=base["LS"], FTA0=base["FTA"],
                 sim_seconds=time.perf_counter() - t, settings_id=sid, code_version=version, created_at=stamp())]
    t0 = ms.start_of(seed, starts)
    for s, Td in todo:
        dis = ms.Disruption(s, t0, Td, severity)
        t = time.perf_counter()
        r = ms.simulate(net, demand, settings, dis, seed, draws=draws)
        sec = time.perf_counter() - t
        rows.append(dict(kind="disrupted", seed=seed, supplier=net.suppliers[s], supplier_idx=s, duration=Td,
                         severity=severity, t0=t0, LS=r["LS"], FTA=r["FTA"], LS0=base["LS"], FTA0=base["FTA"],
                         **ms.measures(net, settings, dis, base, r), sim_seconds=sec, settings_id=sid,
                         code_version=version, created_at=stamp()))
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def run(seeds, durations=DURATIONS, n_jobs=1, path=STORE, data_dir="data", sc=None, verbose=True):
    """Simulate what the store lacks for these seeds and durations (current settings) and append it, one seed at a
    time as it finishes (an interrupted call keeps the seeds already written). Returns the store of this
    settings_id."""
    sc = sc or scenario(data_dir)            # horizon of DURATIONS whatever is run now: one settings_id
    if sc["settings"].T < ex.settings_for(sc["net"], max(durations)).T:
        raise ValueError("the horizon is too short for these durations: pass sc=scenario(durations=...)")
    sid = settings_id(sc)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    known = json.load(open(SETTINGS_FILE)) if os.path.exists(SETTINGS_FILE) else {}
    if sid not in known:
        known[sid] = dict(describe(sc), first_used=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        with open(SETTINGS_FILE, "w") as fh:
            json.dump(known, fh, indent=1, default=str)
    have = load(path, sid)
    done = set(map(tuple, have[have.kind == "disrupted"][KEY].astype({"seed": int, "duration": int})
                   .itertuples(index=False)))
    base_done = set(have[have.kind == "baseline"].seed.astype(int))
    names = sc["net"].suppliers
    plan = []
    for seed in seeds:
        todo = [(s, Td) for s in sc["suppliers"] for Td in durations if (int(seed), names[s], Td) not in done]
        if todo or int(seed) not in base_done:
            plan.append((int(seed), todo))
    if verbose:
        n = sum(len(t) for _, t in plan)
        print(f"settings_id {sid}: {len(plan)} seed(s) to run, {n:,} disrupted runs "
              f"({len(sc['suppliers'])} suppliers x {len(durations)} durations); {len(have):,} rows already stored")
    if not plan:
        return have
    common = dict(net=sc["net"], demand=sc["demand"], settings=sc["settings"], starts=sc["starts"],
                  severity=sc["severity"], sid=sid, version=code_version())

    def write(df, seed):
        df = df[~((df.kind == "baseline") & (seed in base_done))]          # one baseline row per seed
        df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        if verbose:
            print(f"  seed {seed}: {len(df)} rows, {df.sim_seconds.sum():.0f} s simulated", flush=True)

    t = time.perf_counter()
    if n_jobs > 1:
        with ms.pool(n_jobs) as exe:
            futs = {exe.submit(_seed_runs, s, todo=todo, **common): s for s, todo in plan}
            from concurrent.futures import as_completed
            for f in as_completed(futs):
                write(f.result(), futs[f])
    else:
        for s, todo in plan:
            write(_seed_runs(s, todo=todo, **common), s)
    if verbose:
        print(f"done in {(time.perf_counter() - t) / 60:.1f} min")
    return load(path, sid)


def trace_pair(sc, seed, supplier, duration):
    """The baseline and disrupted run of one stored (seed, supplier, duration) again, with weekly series (the runs are
    deterministic given the seed, so they reproduce the stored numbers)."""
    s = sc["net"].suppliers.index(supplier) if isinstance(supplier, str) else int(supplier)
    dis = ms.Disruption(s, ms.start_of(seed, sc["starts"]), duration, sc["severity"])
    m, base, d = ms.paired(sc["net"], sc["demand"], sc["settings"], dis, seed)
    return m, base, d, dis
