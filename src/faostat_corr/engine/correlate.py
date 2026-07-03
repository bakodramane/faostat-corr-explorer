from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_MIN_OVERLAP = 30


def _zero_filled(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = (~np.isnan(matrix)).astype(np.float32)
    x = np.where(mask.astype(bool), matrix, 0.0).astype(np.float32)
    return x, mask


def masked_pearson(
    matrix: np.ndarray, min_overlap: int = DEFAULT_MIN_OVERLAP
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-complete Pearson r and overlap n for every column pair of a
    wide (observation x variable) matrix, via the masked matrix-algebra
    method in architecture.md §4.2. NaN marks missing values; the result is
    NaN wherever overlap n falls below min_overlap.
    """
    x, mask = _zero_filled(matrix)

    n = mask.T @ mask
    sx = mask.T @ x
    sxx = mask.T @ (x * x)
    sxy = x.T @ x

    with np.errstate(invalid="ignore", divide="ignore"):
        num = n * sxy - sx * sx.T
        den = np.sqrt((n * sxx - sx**2) * (n * sxx.T - (sx.T) ** 2))
        r = num / den

    r[n < min_overlap] = np.nan
    return r, n


def correlate_one_vs_all(
    matrix: np.ndarray, target_index: int, min_overlap: int = DEFAULT_MIN_OVERLAP
) -> tuple[np.ndarray, np.ndarray]:
    """Single-vector fast path of masked_pearson: correlate one column
    against every other column. Powers the correlate-against-one explorer,
    and returns instantly even for very wide matrices.

    The summary statistics are promoted to float64 here (cheap: O(n_vars),
    not O(n_vars^2)). Raw FAOSTAT production levels reach 1e8-1e9; the
    denominator multiplies two such sums-of-squares together, which
    overflows float32 well before the final ratio is taken and silently
    yields r=0 instead of the true coefficient.
    """
    x, mask = _zero_filled(matrix)
    target_x = x[:, target_index].astype(np.float64)
    target_mask = mask[:, target_index].astype(np.float64)

    n = target_mask @ mask
    s_other = target_mask @ x  # sum of each other column over the overlap
    s_target = mask.T @ target_x  # sum of the target column over each overlap
    ss_other = target_mask @ (x * x)
    ss_target = mask.T @ (target_x**2)
    sxy = target_x @ x

    with np.errstate(invalid="ignore", divide="ignore"):
        num = n * sxy - s_target * s_other
        den = np.sqrt((n * ss_target - s_target**2) * (n * ss_other - s_other**2))
        r = num / den

    r[n < min_overlap] = np.nan
    return r.astype(np.float32), n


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
