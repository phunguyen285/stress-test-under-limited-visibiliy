"""Unequal demand across products: run on the VM (or any machine), resumable.

Question. In the paper every product has the same demand (Appendix D). Does the proposed approach gain on the
benchmark when demand is unequal, as in a real portfolio, and the firm knows the demand of all its products?

Demand. Each real product gets a fixed demand level (experiments.demand_levels): 86 evenly spaced quantiles of a
lognormal whose top 20% of products carry 70% of the volume, floored at 0.1, mean 1. The level scales the order size,
so orders stay whole units and the weekly orders stay random as before. Which product gets which level:
  a0 .. a9   ten random assignments (design 1: the average over who the best-sellers are)
  typical    highest levels to the products built from widely shared suppliers   (design 2: the two extremes,
  unusual    highest levels to the products with many rarely shared suppliers     fixed by a rule from the data)
A product the generator adds gets the level of an unmapped real product (the firm knows the demand of every product).
Everything else is the main run's: networks, seeds, benchmark and procedure settings, sample ids.

Steps per tag (c70-<assignment>):
  1. ground truth: the full network, every active supplier, the 9 durations from week 53 (the scenarios the truth
     of the paper uses), 100 replications; split-half check (even vs odd replications), 100 more if below 0.98;
  2. the experiment (benchmark + procedure + newly visible suppliers) for the chosen draws and every k.

  python run_demand.py --check-equal                       # all levels 1 must reproduce the main run's benchmark
  python run_demand.py --assign a0 --draws 0-19            # pilot: one random assignment, 160 samples
  python run_demand.py --assign a1-a9 --draws 0-4          # design 1, the other nine assignments
  python run_demand.py --assign typical,unusual --draws 0-19   # design 2
  python run_demand.py --collect                           # collect every finished tag

Output. data/generated/demand/<tag>/... (not pushed); report/demand/<tag>/{truth.csv, scores.csv.gz, new.csv.gz,
checks.csv} (pushed). The analysis is demand_eval.py.
"""
import argparse, glob, os, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import stats

import netgen as ng
import experiments as ex

SHARE = 0.70
SPLIT_MIN = 0.98


def tag_of(assign, share=SHARE):
    return f"c{int(round(share * 100))}-{assign}"


def configure(tag, weights):
    """Point the experiment at one demand scenario (called in the parent and in every worker)."""
    ex.DEMAND = dict(tag=tag, weights=weights)
    ex.GT_DIR = f"{ex.DEM_DIR}/{tag}/ground_truth"
    ex.EXP_DIR = f"{ex.DEM_DIR}/{tag}/experiment"
    ex.SCENARIOS_L1 = ex.SCENARIOS_L1[ex.SCENARIOS_L1.t0 == 53].reset_index(drop=True)


def _init(tag, weights):
    configure(tag, weights)


def parse_assign(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        if b:
            out += [f"a{i}" for i in range(int(a[1:]), int(b[1:]) + 1)]
        else:
            out.append(a)
    return out


def parse_draws(s):
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


def truth(tag, weights, slots, links):
    full = ex.full_network(slots, links)
    out = f"{ex.DEM_OUT}/{tag}"
    os.makedirs(out, exist_ok=True)
    reps = ex.GT_REPS
    while True:
        jobs = [dict(net=full, nid=ex.GT_NETWORK, q=q) for q in range(reps)
                if not all(map(os.path.exists, ex.gt_paths(ex.GT_NETWORK, q)))]
        t0 = time.time()
        if jobs:
            with Pool(min(ex.n_jobs(), len(jobs)), initializer=_init, initargs=(tag, weights)) as pool:
                for i, (_, q, sec) in enumerate(pool.imap_unordered(ex.replication, jobs, chunksize=1), 1):
                    if i % 20 == 0 or i == len(jobs):
                        print(f"  truth {tag}: {i}/{len(jobs)}; {(time.time() - t0) / 60:.0f} min", flush=True)
        R = pd.concat([pd.read_csv(ex.gt_paths(ex.GT_NETWORK, q)[0]) for q in range(reps)], ignore_index=True)
        per = R.groupby(["supplier", "scenario_l1"]).y.mean().groupby("supplier").mean()
        h = [R[R.q % 2 == r].groupby(["supplier", "scenario_l1"]).y.mean().groupby("supplier").mean() for r in (0, 1)]
        split = stats.spearmanr(h[0], h[1].reindex(h[0].index))[0]
        print(f"  truth {tag}: {reps} replications, split-half Spearman {split:.4f}", flush=True)
        if split >= SPLIT_MIN or reps >= 2 * ex.GT_REPS:
            break
        reps = 2 * ex.GT_REPS
    T = pd.DataFrame(dict(supplier=per.index, mean=per.values, h0=h[0].reindex(per.index).values,
                          h1=h[1].reindex(per.index).values, reps=reps, split_half=split))
    T.to_csv(f"{out}/truth.csv", index=False)
    W = pd.DataFrame(dict(product=weights.index, level=weights.values))
    W.to_csv(f"{out}/levels.csv", index=False)
    return split


def demand_table(sid, nets):
    """Demand level of every product of every network of a sample (network id, product, real or generated, level)."""
    rows = []
    for nid, net in nets.items():
        m = ng.to_mrp(net)[0]
        lv = ex.exp_demand(m, nid).beta / ms_beta()
        for p, l in zip(m.products, lv):
            rows.append(dict(sample_id=sid, network_id=nid, product=p, generated=p not in ex.DEMAND["weights"].index,
                             level=l))
    return pd.DataFrame(rows)


def ms_beta():
    import mrp_sim as ms
    return ms.Demand.equal(1).beta[0]


def sample_job(job):
    """The experiment of one sample plus its demand table <sample_id>.demand.csv.gz (picklable)."""
    sid, sec = ex.experiment_sample(job)
    path = f"{ex.EXP_DIR}/{sid}.demand.csv.gz"
    if not os.path.exists(path):
        obs, gen = ex.experiment_networks(job["slots"], job["links"], job["k"], job["j"], job["P_star"])
        nets = {ex.observed_network_id(sid): obs, **gen}
        ex._write_gz(demand_table(sid, nets), path)
    return sid, sec


def experiment(tag, weights, slots, links, draws, ks=None):
    S = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv")
    sel = S[S.j.isin(list(draws))]
    if ks:
        sel = sel[sel.k.isin(ks)]
    jobs = [dict(slots=slots, links=links, k=int(r.k), j=int(r.j), P_star=int(r.P_star), samples=S)
            for r in sel.itertuples()]
    jobs.sort(key=lambda jb: -jb["k"])
    todo = [jb for jb in jobs if not all(map(os.path.exists, list(ex.exp_paths(ex.sample_id(jb["k"], jb["j"])).values())
                                                 + [f"{ex.EXP_DIR}/{ex.sample_id(jb['k'], jb['j'])}.demand.csv.gz"]))]
    print(f"  experiment {tag}: {len(jobs) - len(todo)} done, {len(todo)} to run; {ex.n_jobs()} processes", flush=True)
    t0 = time.time()
    if todo:
        with Pool(min(ex.n_jobs(), len(todo)), initializer=_init, initargs=(tag, weights)) as pool:
            for i, (sid, sec) in enumerate(pool.imap_unordered(sample_job, todo, chunksize=1), 1):
                print(f"  {tag} {i}/{len(todo)}: {sid} in {sec / 60:.1f} min; {(time.time() - t0) / 60:.0f} min so far",
                      flush=True)


def collect():
    """Per tag. Every single run is kept: the truth's runs (one row per replication x scenario x supplier) and the
    experiment's runs (one row per benchmark or procedure run: network, supplier, scenario, replication, seed, lost
    sales with and without the disruption, impact y, phase), plus the demand level of every product of every network.
    Consolidated per tag in data/generated/demand/<tag>/all_*.csv.gz (uploaded to the bucket; too large for git);
    report/demand/<tag>/ holds the truth, the scores, the newly visible suppliers, the levels and a run index (git)."""
    for d in sorted(glob.glob(f"{ex.DEM_DIR}/*")):
        tag = os.path.basename(d)
        out = f"{ex.DEM_OUT}/{tag}"
        os.makedirs(out, exist_ok=True)
        idx = []
        g = sorted(glob.glob(f"{d}/ground_truth/*.runs.csv.gz"))
        if g:
            R = pd.concat([pd.read_csv(f) for f in g], ignore_index=True)
            ex._write_gz(R, f"{d}/all_truth_runs.csv.gz")
            idx.append(dict(part="ground truth", files=len(g), runs=len(R), suppliers=R.supplier.nunique(),
                            replications=R.q.nunique()))
        files = sorted(glob.glob(f"{d}/experiment/*.scores.csv.gz"))
        if files:
            sc = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
            new = pd.concat([pd.read_csv(f.replace(".scores.", ".new.")) for f in files], ignore_index=True)
            runs = pd.concat([pd.read_csv(f.replace(".scores.", ".runs.")) for f in files], ignore_index=True)
            dem = pd.concat([pd.read_csv(f.replace(".scores.", ".demand.")) for f in files
                             if os.path.exists(f.replace(".scores.", ".demand."))], ignore_index=True)
            ex._write_gz(runs, f"{d}/all_experiment_runs.csv.gz")
            sc.to_csv(f"{out}/scores.csv.gz", index=False)
            new.to_csv(f"{out}/new.csv.gz", index=False)
            dem.to_csv(f"{out}/demand_levels_networks.csv.gz", index=False)
            for (sid, ph), h in runs.groupby(["sample_id", "phase"], dropna=False):
                idx.append(dict(part=f"experiment {ph or 'procedure'}", sample_id=sid, runs=len(h),
                                suppliers=h.supplier.nunique(), networks=h.network_id.nunique()))
            print(f"{tag}: {sc.sample_id.nunique()} samples, {len(runs)} experiment runs collected")
        if idx:
            pd.DataFrame(idx).to_csv(f"{out}/run_index.csv", index=False)


def check_equal(slots, links):
    """All levels 1: the benchmark of k05_s00 (simulation only, machine independent) must equal the main run's."""
    w = pd.Series(1.0, index=sorted(slots["product"].unique()))
    configure("equal-check", w)
    S = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv").set_index("sample_id")
    sid = "k05_s00"
    k, j = int(S.loc[sid, "k"]), int(S.loc[sid, "j"])
    obs, _ = ng.build_network(slots, links, ex.sample_products(slots, k, j))
    net = ng.to_mrp(obs)[0]
    rows = ex._benchmark_runs(sid, ex.observed_network_id(sid), net, sorted(obs.active_all), ex.EXP_SCENARIOS,
                              ex.EXP_PER_SCENARIO)
    mine = pd.DataFrame(rows).groupby("supplier").y.mean()
    main = pd.read_csv(f"{ex.EXP_OUT}/scores.csv.gz").query("sample_id == @sid").set_index("supplier").benchmark
    d = (mine - main.reindex(mine.index)).abs().max()
    ok = bool(d < 1e-9 and len(mine) == len(main))
    print(f"equal-demand check on {sid}: {len(mine)} suppliers, largest difference {d:.3g} -> {'OK' if ok else 'FAILED'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assign", default=None, help="a0 | a1-a9 | typical,unusual")
    ap.add_argument("--draws", default="0-4")
    ap.add_argument("--k", default=None, help="only these k, comma separated")
    ap.add_argument("--share", type=float, default=SHARE)
    ap.add_argument("--truth-only", action="store_true")
    ap.add_argument("--check-equal", action="store_true")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    slots, links = ng.load_data("data")
    if a.check_equal:
        raise SystemExit(0 if check_equal(slots, links) else 1)
    if a.assign:
        for asg in parse_assign(a.assign):
            tag = tag_of(asg, a.share)
            w = ex.demand_weights(slots, a.share, asg)
            configure(tag, w)
            print(f"=== {tag}: top product {w.idxmax()} ({w.max():.2f}), smallest {w.min():.2f}", flush=True)
            if not os.path.exists(f"{ex.DEM_OUT}/{tag}/truth.csv"):
                truth(tag, w, slots, links)
            if not a.truth_only:
                experiment(tag, w, slots, links, parse_draws(a.draws), [int(x) for x in a.k.split(",")] if a.k else None)
    collect()
