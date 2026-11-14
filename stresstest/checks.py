"""Checks shared by the notebooks: each notebook collects its checks with Checks.add() and ends with
Checks.save(path), which writes them and stops the notebook if one failed (nothing is saved after a failed check)."""
import numpy as np
import pandas as pd


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=""):
        self.rows.append(dict(check=name, result="PASS" if ok else "FAIL", detail=str(detail)))
        print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail != "" else ""))
        return ok

    def table(self):
        return pd.DataFrame(self.rows, columns=["check", "result", "detail"])

    def save(self, path, stop=True):
        T = self.table()
        T.to_csv(path, index=False)
        bad = T[T.result == "FAIL"]
        print(f"{len(T) - len(bad)} of {len(T)} checks passed; written to {path}")
        if stop and len(bad):
            raise AssertionError("failed checks: " + "; ".join(bad.check))
        return T


def runs_complete(runs, expected_per_supplier):
    """Every (network, supplier) has exactly the expected number of runs, with no duplicate (network, supplier, q)."""
    n = runs.groupby(["network_id", "supplier"]).size()
    dup = int(runs.duplicated(["network_id", "supplier", "q"]).sum())
    return bool((n == expected_per_supplier).all() and dup == 0), f"{len(n)} suppliers, {dup} duplicate runs"


def mean_equals(summary, runs, key, value="y", col="mean", tol=1e-9):
    """A saved summary equals the mean of its runs, for every key."""
    m = runs.groupby(key)[value].mean()
    d = (summary.set_index(key)[col].reindex(m.index) - m).abs().max()
    return bool(d <= tol), f"largest difference {d:.2e}"


def sample_rows(df, n, seed=1):
    """n rows drawn at random with a fixed seed (the same rows every time the notebook runs)."""
    return df.iloc[np.random.default_rng(seed).permutation(len(df))[:n]]
