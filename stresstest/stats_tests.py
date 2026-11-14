"""Paired tests robust to floating-point noise.

A paired difference that is zero in exact arithmetic (e.g. two identical precisions read back from a CSV file) can
come out as 1e-17 when another library version parses the file; the Wilcoxon signed-rank test drops zero differences
but ranks tiny nonzero ones, so its p-value would depend on the machine. zeroed() sets differences below TOL to 0
before every test."""
import numpy as np
import pandas as pd

TOL = 1e-12


def zeroed(d, tol=TOL):
    if isinstance(d, pd.Series):
        return d.where(d.isna() | (d.abs() > tol), 0.0)
    d = np.asarray(d, float)
    return np.where(np.abs(d) > tol, d, 0.0)
