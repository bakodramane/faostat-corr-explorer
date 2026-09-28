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
    close to order one; this is what keeps the six products below from
    *overflowing* float32. It does not, on its own, keep them from *losing
    precision*: standardising fixes each column's own global mean and
    variance, but a specific pair's shared (pairwise-complete) subset can
    still sit far from that global mean - routine after an outlier-heavy
    transform, or just an uneven subset - and n * Sxy - Sx * Sy then
    subtracts two similar-magnitude float32 values with n in the thousands
    (architecture.md §4.3), which is exactly where float32 catastrophic
    cancellation bites (review item C). The six products (n, Sx, Sy, Sxx,
    Syy, Sxy) are therefore accumulated in float64 here, costs only the
    block-vs-full arrays this function itself holds (never the input matrix,
    which stays float32 throughout), and `r` is cast back to float32 - the
    precision the ratio needs, not the precision the subtraction needs -
    once the division is done.

    Standardising a whole column doesn't guarantee every pairwise-complete
    *subset* of it has non-zero variance too - a column can be globally
    varied but constant over the handful of rows it happens to share with
    some other column - so the denominator is still masked out here wherever
    that subset variance is zero (or, from float rounding, fractionally
    negative), rather than left to divide into an inf/-inf that would
    otherwise slip past the min_overlap check and out of the [-1, 1] range.
    """
    xa, ma = _zero_filled(a)
    xb, mb = _zero_filled(b)
    xa, ma, xb, mb = (arr.astype(np.float64) for arr in (xa, ma, xb, mb))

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
    return np.clip(r, -1.0, 1.0).astype(np.float32), n.astype(np.float32)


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

    masked_pearson_cross accumulates its six products in float64 (review
    item C) and returns r as float32; with a single source column this is a
    O(n_vars) array either way, so the float64 phase costs little here even
    at catalogue scale.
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
