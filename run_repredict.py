"""Re-prediction as the map grows: run on the VM (or any machine), resumable.

Question. When more products are mapped (k -> k'), the main run keeps the scores of the suppliers observed at k and
predicts only the newly visible ones. Does predicting EVERY visible supplier again with the frozen surrogate, from
its features at k' and without simulation, rank the visible suppliers better?

What runs. For every sample (k, j): the procedure of the main run again (same ids, seeds, settings: the same frozen
surrogate), then the prediction of every supplier visible at k' = k, k + 5, ..., 40 and 86 (experiments.
visible_predictions). The procedure's blocks are read from the main run's runs files
(data/generated/experiment/<sample_id>.runs.csv.gz) when they are on disk, so nothing is simulated; a sample whose
file is missing is simulated (about 0.3 to 1.1 CPU-hours per sample).

  python run_repredict.py                                   # generator of the paper, all 400 samples
  python run_repredict.py --generator supplier_first --draws 0-9     # corrected generator, 80 samples (simulated)
  python run_repredict.py --collect                         # only collect the finished samples and check them

Output. data/generated/repredict/<generator>/<sample_id>.{all,check,runs}.csv.gz per sample (not pushed);
report/repredict/<generator>/{all_suppliers.csv.gz, procedure.csv.gz, run_checks.csv} (pushed).
Checks (generator of the paper): the procedure's scores and the predictions of the newly visible suppliers must equal
the main run's (report/experiment/scores.csv.gz, new_suppliers.csv.gz). The analysis is repredict_eval.py.
"""
import argparse, glob, os, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

import netgen as ng
import experiments as ex


def parse_draws(s):
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


def collect(gen):
    out = f"{ex.REP_OUT}/{gen}"
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(f"{ex.REP_DIR}/{gen}/*.all.csv.gz"))
    if not files:
        print("no finished sample")
        return
    A = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    C = pd.concat([pd.read_csv(f.replace(".all.", ".check.")) for f in files], ignore_index=True)
    A.to_csv(f"{out}/all_suppliers.csv.gz", index=False)
    C.to_csv(f"{out}/procedure.csv.gz", index=False)
    per = C.groupby("sample_id").first()
    checks = [("samples finished", len(per), ""),
              ("blocks from the main run's files (share)", round(per.blocks_cached.sum() / max(per.blocks_used.sum(), 1), 4), ""),
              ("blocks simulated", int(per.blocks_simulated.sum()), ""),
              ("predictions finite", bool(np.isfinite(A[["pred_gen", "pred_obs"]].to_numpy()).all()), ""),
              ("every k' of every sample present", bool((A.groupby("sample_id").k_prime.nunique()
                                                         == A.groupby("sample_id").k.first().map(lambda k: (40 - k) // 5 + 2)).all()), "")]
    if gen == "paper" and os.path.exists(f"{ex.EXP_OUT}/scores.csv.gz"):
        M = pd.read_csv(f"{ex.EXP_OUT}/scores.csv.gz")[["sample_id", "supplier", "procedure"]]
        d = C.merge(M, on=["sample_id", "supplier"], suffixes=("", "_main"))
        rel = (d.procedure - d.procedure_main).abs() / d.procedure_main.abs().clip(lower=1e-9)
        bad = d[rel > 1e-9].sample_id.nunique()
        checks.append(("procedure scores equal the main run's", bool(bad == 0 and len(d) == len(C)),
                       f"{bad} of {d.sample_id.nunique()} samples differ; largest relative difference {rel.max():.2e}"))
        N = pd.read_csv(f"{ex.EXP_OUT}/new_suppliers.csv.gz")[["sample_id", "k_prime", "supplier", "pred"]]
        d = A[~A.observed_at_k].merge(N, on=["sample_id", "k_prime", "supplier"])
        rel = (d.pred_gen - d.pred).abs() / d.pred.abs().clip(lower=1e-9)
        bad = d[rel > 1e-9].sample_id.nunique()
        checks.append(("predictions of the newly visible suppliers equal the main run's",
                       bool(bad == 0 and len(d) == int((~A.observed_at_k).sum())),
                       f"{bad} of {d.sample_id.nunique()} samples differ; largest relative difference {rel.max():.2e}"))
    T = pd.DataFrame(checks, columns=["check", "result", "detail"])
    T.to_csv(f"{out}/run_checks.csv", index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="paper", choices=ex.REP_GENERATORS)
    ap.add_argument("--draws", default=None, help="draws j, e.g. 0-49 (default: all for paper, 0-9 for supplier_first)")
    ap.add_argument("--k", default=None, help="only these k, comma separated")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    if not a.collect:
        slots, links = ng.load_data("data")
        S = pd.read_csv(f"{ex.STAGE1_DIR}/samples.csv")
        draws = parse_draws(a.draws or ("0-49" if a.generator == "paper" else "0-9"))
        sel = S[S.j.isin(list(draws))]
        if a.k:
            sel = sel[sel.k.isin([int(x) for x in a.k.split(",")])]
        jobs = [dict(slots=slots, links=links, k=int(r.k), j=int(r.j), samples=S, generator=a.generator)
                for r in sel.itertuples()]
        jobs.sort(key=lambda jb: -jb["k"])
        todo = [jb for jb in jobs if not all(map(os.path.exists, ex.rep_paths(a.generator, ex.sample_id(jb["k"], jb["j"])).values()))]
        have = sum(os.path.exists(ex.exp_paths(ex.sample_id(jb["k"], jb["j"]))["runs"]) for jb in todo)
        print(f"{a.generator}: {len(jobs) - len(todo)} done, {len(todo)} to run ({have} with the main run's runs file); "
              f"{ex.n_jobs()} processes", flush=True)
        t0 = time.time()
        with Pool(min(ex.n_jobs(), max(1, len(todo)))) as pool:
            for i, (g, sid, sec) in enumerate(pool.imap_unordered(ex.repredict_sample, todo, chunksize=1), 1):
                print(f"{i}/{len(todo)}: {sid} in {sec / 60:.1f} min; {(time.time() - t0) / 60:.0f} min so far", flush=True)
    collect(a.generator)
