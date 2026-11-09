from __future__ import annotations

import numpy as np
import pandas as pd

from faostat_corr.engine.significance import (
    benjamini_hochberg_flags,
    fisher_z_interval,
    fisher_z_p_value,
)

DEFAULT_MIN_OVERLAP = 30
# Size of each float64 copy masked_pearson_cross makes of a chunk of `b`.
DEFAULT_CHUNK_BYTES = 256 * 2**20


def _zero_filled(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = (~np.isnan(matrix)).astype(np.float32)
    x = np.where(mask.astype(bool), matrix, 0.0).astype(np.float32)
    return x, mask


def masked_pearson_cross(
    a: np.ndarray,
    b: np.ndarray,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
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
    xa, ma = xa.astype(np.float64), ma.astype(np.float64)
    xaa = xa * xa

    # `b` is taken a chunk of columns at a time, so its float64 copies cover
    # one chunk (about chunk_bytes each) rather than the whole matrix: at
    # full-catalogue scale (35,000 rows x 22,000 columns) a whole-matrix
    # float64 copy is 6 GB, and four of them were made for every block.
    # Each output column depends only on its own column of `b`, so chunking
    # changes memory, not the arithmetic.
    n_rows, n_cols = b.shape
    chunk = max(1, int(chunk_bytes // (8 * max(n_rows, 1))))
    r_out = np.empty((a.shape[1], n_cols), dtype=np.float32)
    n_out = np.empty((a.shape[1], n_cols), dtype=np.float32)
    for start in range(0, n_cols, chunk):
        end = min(start + chunk, n_cols)
        xb, mb = _zero_filled(b[:, start:end])
        xb, mb = xb.astype(np.float64), mb.astype(np.float64)

        n = ma.T @ mb
        sa = xa.T @ mb
        sb = ma.T @ xb
        saa = xaa.T @ mb
        sbb = ma.T @ (xb * xb)
        sab = xa.T @ xb

        with np.errstate(invalid="ignore", divide="ignore"):
            num = n * sab - sa * sb
            den_sq = (n * saa - sa**2) * (n * sbb - sb**2)
            r = num / np.sqrt(den_sq)

        r[den_sq <= 0] = np.nan
        r[n < min_overlap] = np.nan
        r_out[:, start:end] = np.clip(r, -1.0, 1.0)
        n_out[:, start:end] = n
    return r_out, n_out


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


def official_share_one_vs_all(
    matrix: np.ndarray,
    official_matrix: np.ndarray,
    target_index: int,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
) -> np.ndarray:
    """For every column, the share of its pairwise-complete overlap with the
    target column (per correlate_one_vs_all's own `n`) where both cells are
    flagged "official" (review item A1) - the masked-matrix-product formula
    (O_a)^T . O_b / n, the same masked-matrix-algebra style as
    masked_pearson_cross: `official_matrix` (transform.wide.build_official_matrix)
    is 1.0/0.0/NaN cell-for-cell aligned with `matrix`, zero-filled here the
    same way `_zero_filled` zero-fills `matrix` in masked_pearson_cross, so a
    NaN (no data, or Flag unavailable) contributes neither "official" nor
    "not official" to the count.

    A low official_share alongside a high r is the diagnostic review item A1
    exists for: the correlation is substantially carried by estimated or
    imputed cells, so part of it may just restate FAO's own derivation rule
    rather than genuine co-movement - `filter_by_flag` with a stricter
    flag_filter is the direct way to check whether it survives.

    NaN wherever `n` (from correlate_one_vs_all under the same min_overlap)
    is below min_overlap or zero, matching r's own NaN pattern there.
    """
    _, n = correlate_one_vs_all(matrix, target_index, min_overlap=min_overlap)
    target_official = np.nan_to_num(official_matrix[:, target_index : target_index + 1], nan=0.0)
    candidate_official = np.nan_to_num(official_matrix, nan=0.0)
    both_official = (target_official.astype(np.float64).T @ candidate_official.astype(np.float64))[0]

    n64 = n.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = both_official / n64
    share[n64 <= 0] = np.nan
    share[n < min_overlap] = np.nan
    return share.astype(np.float32)


def _pairwise_overlap_mask(matrix: np.ndarray, target_index: int) -> np.ndarray:
    """(observations, variables) boolean mask, True wherever the target
    column and that column are both present - the same pairwise-complete
    overlap correlate_one_vs_all itself correlates over, exposed here for
    the group-diagnostic functions below (review item A5)."""
    target_mask = ~np.isnan(matrix[:, target_index])
    matrix_mask = ~np.isnan(matrix)
    return target_mask[:, None] & matrix_mask


def _group_indicator_matrix(groups: list) -> np.ndarray:
    """(n_unique_groups, n_observations) one-hot indicator, via pd.factorize
    rather than a per-row Python loop - groups is typically ~13,000 long
    (architecture.md §4.3), so this stays a couple of vectorised calls
    rather than a Python-level loop of that length."""
    codes, uniques = pd.factorize(np.asarray(groups), sort=True)
    indicator = np.zeros((len(uniques), len(groups)), dtype=np.float32)
    indicator[codes, np.arange(len(groups))] = 1.0
    return indicator


def count_distinct_groups_in_overlap(
    matrix: np.ndarray, target_index: int, groups: list
) -> np.ndarray:
    """For every column, the number of distinct `groups` values (areas or
    years, typically) present in its pairwise-complete overlap with the
    target column (review item A5): a pooled `n` overstates how much
    independent information a coefficient rests on, since FAOSTAT cells are
    clustered by country (a variable's 60 years for one country are 60
    cells, not 60 independent draws about its relationship with another) -
    this is the conservative per-country count used as n_eff elsewhere in
    this module.

    Computed as an indicator-matrix product (architecture.md §4.2's own
    masked-matrix-algebra style): with P the (observations, variables)
    overlap mask and G the (n_groups, observations) group indicator,
    G @ P gives (n_groups, variables) per-group overlap counts, and the
    number of nonzero entries in each column is the distinct-group count.
    """
    overlap = _pairwise_overlap_mask(matrix, target_index).astype(np.float32)
    indicator = _group_indicator_matrix(groups)
    per_group_counts = indicator @ overlap
    return np.count_nonzero(per_group_counts > 0, axis=0)


def overlap_year_range(
    matrix: np.ndarray, target_index: int, years: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """For every column, the earliest and latest year present in its
    pairwise-complete overlap with the target column (review item A5). NaN
    for a column with no overlap with the target at all."""
    overlap = _pairwise_overlap_mask(matrix, target_index)
    years_arr = np.asarray(years, dtype=np.float64)[:, None]

    year_min = np.where(overlap, years_arr, np.inf).min(axis=0)
    year_max = np.where(overlap, years_arr, -np.inf).max(axis=0)

    has_overlap = overlap.any(axis=0)
    return np.where(has_overlap, year_min, np.nan), np.where(has_overlap, year_max, np.nan)


def one_vs_all_ranked(
    matrix: np.ndarray,
    variables: list,
    labels: dict,
    target_index: int,
    observation_keys: list[tuple[str, int]],
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    official_matrix: np.ndarray | None = None,
) -> pd.DataFrame:
    """Ranked correlates of one variable, for direct display in the explorer.

    Alongside r and n, every candidate also carries the overlap diagnostics
    and uncertainty screen from review item A5: n_areas/n_years (the
    pairwise-complete overlap's distinct country/year counts), year_min/
    year_max, a 95% confidence interval for r (Fisher z-transform, using
    n_areas as the conservative effective sample size n_eff - shown by a
    caller only where n_eff > 3, per fisher_z_interval), and a
    Benjamini-Hochberg significance flag at 5% FDR computed across exactly
    the candidates this returns (after the target's own row and any
    below-min_overlap NaN row are dropped) - a screening aid across many
    simultaneous comparisons, not a confirmatory result (README "Caveats").

    `official_matrix` (review item A1, transform.wide.build_official_matrix),
    if given, adds an official_share column via official_share_one_vs_all -
    omitted (no column at all, not a column of NaN) when the caller doesn't
    have one available, e.g. a matrix/official_matrix pair built on different
    variable sets.
    """
    r, n = correlate_one_vs_all(matrix, target_index, min_overlap=min_overlap)
    areas = [key[0] for key in observation_keys]
    years = [key[1] for key in observation_keys]
    n_areas = count_distinct_groups_in_overlap(matrix, target_index, areas)
    n_years = count_distinct_groups_in_overlap(matrix, target_index, years)
    year_min, year_max = overlap_year_range(matrix, target_index, years)
    n_eff = n_areas.astype(np.float64)
    ci_lower, ci_upper = fisher_z_interval(r.astype(np.float64), n_eff)
    p_value = fisher_z_p_value(r.astype(np.float64), n_eff)

    df = pd.DataFrame(
        {
            "variable_id": variables,
            "label": [labels.get(v, str(v)) for v in variables],
            "r": r,
            "n": n.astype(int),
            "n_areas": n_areas,
            "n_years": n_years,
            "year_min": year_min,
            "year_max": year_max,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "p_value": p_value,
        }
    )
    if official_matrix is not None:
        df["official_share"] = official_share_one_vs_all(
            matrix, official_matrix, target_index, min_overlap=min_overlap
        )
    df = df.drop(index=target_index)
    df = df.dropna(subset=["r"]).sort_values("r", key=abs, ascending=False).reset_index(drop=True)
    df["bh_significant"] = benjamini_hochberg_flags(df["p_value"].to_numpy())
    return df
