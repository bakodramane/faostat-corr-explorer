from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_MIN_OVERLAP = 30


def _zero_filled(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = (~np.isnan(matrix)).astype(np.float32)
    x = np.where(mask.astype(bool), matrix, 0.0).astype(np.float32)
    return x, mask


def masked_pearson_cross(
    a: np.ndarray, b: np.ndarray, min_overlap: int = DEFAULT_MIN_OVERLAP
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-complete Pearson r and overlap n between every column of `a`
    and every column of `b` (shape (a.shape[1], b.shape[1])), via the masked
    matrix-algebra method in architecture.md §4.2, generalised from one
    matrix to two. masked_pearson (b is a itself) and correlate_one_vs_all
    (a is a single column) are both special cases of this, and so is a
    block-vs-full slice for the blocked top-K builder, so all three share one
    implementation instead of diverging.

    Callers are expected to have standardised `a` and `b` (see
    transform.standardize.standardize_columns) so intermediate sums stay
    close to order one; this is what keeps the whole computation in float32
    without overflow, rather than needing a float64 upcast. Standardising a
    whole column doesn't guarantee every pairwise-complete *subset* of it has
    non-zero variance too - a column can be globally varied but constant
    over the handful of rows it happens to share with some other column - so
    the denominator is still masked out here wherever that subset variance
    is zero (or, from float rounding, fractionally negative), rather than
    left to divide into an inf/-inf that would otherwise slip past the
    min_overlap check and out of the [-1, 1] range.
    """
    xa, ma = _zero_filled(a)
    xb, mb = _zero_filled(b)

    n = ma.T @ mb
    sa = xa.T @ mb
    sb = ma.T @ xb
    saa = (xa * xa).T @ mb
    sbb = ma.T @ (xb * xb)
    sab = xa.T @ xb

    with np.errstate(invalid="ignore", divide="ignore"):
        num = n * sab - sa * sb
        den_sq = (n * saa - sa**2) * (n * sbb - sb**2)
        r = num / np.sqrt(den_sq)

    r[den_sq <= 0] = np.nan
    r[n < min_overlap] = np.nan
    return np.clip(r, -1.0, 1.0).astype(np.float32), n


def masked_pearson(
    matrix: np.ndarray, min_overlap: int = DEFAULT_MIN_OVERLAP
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-complete Pearson r and overlap n for every column pair of a
    wide (observation x variable) matrix, via the masked matrix-algebra
    method in architecture.md §4.2. NaN marks missing values; the result is
    NaN wherever overlap n falls below min_overlap.
    """
    return masked_pearson_cross(matrix, matrix, min_overlap)


def correlate_one_vs_all(
    matrix: np.ndarray, target_index: int, min_overlap: int = DEFAULT_MIN_OVERLAP
) -> tuple[np.ndarray, np.ndarray]:
    """Single-vector fast path of masked_pearson_cross: correlate one column
    against every other column. Powers the correlate-against-one explorer,
    and returns instantly even for very wide matrices, since a is a single
    column so every product below is O(n_vars), not O(n_vars^2).

    No float64 upcast is needed here (unlike the version this replaced):
    with the matrix standardised upstream (architecture.md §4.2), summary
    statistics already stay close to order one in float32.
    """
    r, n = masked_pearson_cross(matrix[:, target_index : target_index + 1], matrix, min_overlap)
    return r[0], n[0]


def one_vs_all_ranked(
    matrix: np.ndarray,
    variables: list,
    labels: dict,
    target_index: int,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
) -> pd.DataFrame:
    """Ranked correlates of one variable, for direct display in the explorer."""
    r, n = correlate_one_vs_all(matrix, target_index, min_overlap=min_overlap)
    df = pd.DataFrame(
        {
            "variable_id": variables,
            "label": [labels.get(v, str(v)) for v in variables],
            "r": r,
            "n": n.astype(int),
        }
    )
    df = df.drop(index=target_index)
    df = df.dropna(subset=["r"]).sort_values("r", key=abs, ascending=False)
    return df.reset_index(drop=True)
