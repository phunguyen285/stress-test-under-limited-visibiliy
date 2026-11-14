"""Paired tests robust to floating-point noise.

A paired difference that is zero in exact arithmetic (e.g. two identical precisions read back from a CSV file) can
come out as 1e-17 when another library version parses the file; the Wilcoxon signed-rank test drops zero differences
but ranks tiny nonzero ones, so its p-value would depend on the machine. zeroed() sets differences below TOL to 0
before every test. For the same reason two differences that are equal in exact arithmetic can differ in the last
digit (0.1 against 0.09999999999999998), which breaks their tie in the signed ranks; the differences are therefore
also rounded to DIGITS decimals, far below any difference the measures can show."""
import numpy as np
import pandas as pd

TOL = 1e-12
DIGITS = 10


def zeroed(d, tol=TOL):
    if isinstance(d, pd.Series):
        return d.where(d.isna() | (d.abs() > tol), 0.0).round(DIGITS)
    d = np.asarray(d, float)
    return np.round(np.where(np.abs(d) > tol, d, 0.0), DIGITS)
