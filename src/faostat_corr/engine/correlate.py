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
# One-target explorer paths (one_vs_all_ranked, official_share_one_vs_all and
# their overlap diagnostics) work through the candidate columns in batches
# sized so that a float64 copy of a batch is about this many bytes; every
# temporary they make (masks, float casts, where-selections) is at most that
# size per batch rather than the size of the whole matrix, so their transient
# memory no longer grows with the number of candidate columns.
DEFAULT_BATCH_BYTES = 4 * 2**20
MIN_BATCH_COLUMNS = 16


def column_batches(n_rows: int, n_cols: int, batch_bytes: int):
    """(start, stop) column ranges covering n_cols, each about batch_bytes of
    float64 wide, but never fewer than MIN_BATCH_COLUMNS columns, so a very
    tall matrix still gets matrix products wide enough to run efficiently."""
    width = max(MIN_BATCH_COLUMNS, int(batch_bytes // (8 * max(n_rows, 1))))
    for start in range(0, n_cols, width):
        yield start, min(start + width, n_cols)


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


def _joint_official_counts(
    official_matrix: np.ndarray,
    target_official: np.ndarray,
    target_official_rows: np.ndarray,
    start: int,
    stop: int,
) -> np.ndarray:
    """sum over rows of target_official * candidate_official, for candidate
    columns [start, stop), NaN flags counting as 0 - the (O_a)^T . O_b of
    official_share_one_vs_all, taken only over the rows where the target is
    flagged at all (every other row contributes exactly 0), so the float64
    copy is of those rows and one batch of columns, never the whole matrix."""
    candidate = np.nan_to_num(official_matrix[target_official_rows, start:stop], nan=0.0).astype(np.float64)
    return target_official[target_official_rows] @ candidate


def _official_share(both_official: np.ndarray, n: np.ndarray, min_overlap: int) -> np.ndarray:
    n64 = n.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = both_official / n64
    share[n64 <= 0] = np.nan
    share[n < min_overlap] = np.nan
    return share.astype(np.float32)


def official_share_one_vs_all(
    matrix: np.ndarray,
    official_matrix: np.ndarray,
    target_index: int,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    batch_bytes: int = DEFAULT_BATCH_BYTES,
) -> np.ndarray:
    """For every column, the share of its pairwise-complete overlap with the
    target column where both cells are flagged "official" (review item A1):
    sum(O_target * O_candidate) / n, where n is the number of rows at which
    `matrix` holds both the target and that candidate - the same n
    correlate_one_vs_all reports. `official_matrix`
    (transform.wide.build_official_matrix) is 1.0/0.0/NaN cell-for-cell
    aligned with `matrix`; a NaN flag (no data, or Flag unavailable)
    contributes neither "official" nor "not official" to the numerator.

    Both counts are taken straight from the aligned cells, in batches of
    candidate columns: the denominator from `matrix`'s own presence (so it is
    whichever matrix the caller passes - raw levels from the explorer, which
    is what a flag describes - and not a transformed or lagged one), the
    numerator from `official_matrix`. Nothing here correlates anything, so
    this no longer runs a second Pearson calculation for its counts, and no
    temporary exceeds one batch.

    A low official_share alongside a high r is the diagnostic review item A1
    exists for: the correlation is substantially carried by estimated or
    imputed cells, so part of it may just restate FAO's own derivation rule
    rather than genuine co-movement - `filter_by_flag` with a stricter
    flag_filter is the direct way to check whether it survives.

    NaN wherever n is below min_overlap or zero, matching r's own NaN pattern
    there.
    """
    n_rows, n_cols = matrix.shape
    target_rows = np.flatnonzero(~np.isnan(matrix[:, target_index]))
    target_official = np.nan_to_num(official_matrix[:, target_index], nan=0.0).astype(np.float64)
    target_official_rows = np.flatnonzero(target_official != 0.0)

    share = np.empty(n_cols, dtype=np.float32)
    for start, stop in column_batches(n_rows, n_cols, batch_bytes):
        n = np.count_nonzero(~np.isnan(matrix[target_rows, start:stop]), axis=0)
        both_official = _joint_official_counts(
            official_matrix, target_official, target_official_rows, start, stop
        )
        share[start:stop] = _official_share(both_official, n, min_overlap)
    return share


class _Groups:
    """Row groups (areas or years) for the overlap diagnostics.

    `present(overlap)` returns, for a boolean (rows x batch) overlap mask, a
    boolean (n_groups x batch) matrix: whether each group has at least one
    overlapping row in each column. It sorts the rows by group once (a
    permutation, skipped when the rows are already grouped, as an
    area-major matrix's are) and reduces each group's rows with
    logical_or.reduceat - a pass over the mask itself, with no float copy
    of it. `uniques` are the group values in sorted order, so the first and
    last present group of a column are its minimum and maximum."""

    def __init__(self, groups: list):
        codes, uniques = pd.factorize(np.asarray(groups), sort=True)
        self.uniques = np.asarray(uniques)
        order = np.argsort(codes, kind="stable")
        self.order = None if np.array_equal(order, np.arange(len(order))) else order
        sizes = np.bincount(codes, minlength=len(self.uniques))
        self.starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.intp)

    def present(self, overlap: np.ndarray) -> np.ndarray:
        if len(self.uniques) == 0:
            return np.zeros((0, overlap.shape[1]), dtype=bool)
        rows = overlap if self.order is None else overlap[self.order]
        return np.logical_or.reduceat(rows, self.starts, axis=0)

    def distinct(self, overlap: np.ndarray) -> np.ndarray:
        """Distinct groups present in each column of `overlap`."""
        return np.count_nonzero(self.present(overlap), axis=0)

    def value_range(self, overlap: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(distinct groups, smallest group value, largest group value) per
        column of `overlap`, the values NaN for a column with no overlap. One
        pass: the groups are years, and the first and last present year of a
        column are read off the same present() matrix its count comes from."""
        present = self.present(overlap)
        distinct = np.count_nonzero(present, axis=0)
        if len(self.uniques) == 0:
            nan = np.full(overlap.shape[1], np.nan)
            return distinct, nan, nan.copy()
        values = self.uniques.astype(np.float64)
        has_overlap = distinct > 0
        first = present.argmax(axis=0)
        last = len(values) - 1 - present[::-1].argmax(axis=0)
        return (
            distinct,
            np.where(has_overlap, values[first], np.nan),
            np.where(has_overlap, values[last], np.nan),
        )


def _batch_overlap(matrix: np.ndarray, target_present: np.ndarray, start: int, stop: int) -> np.ndarray:
    """(observations, batch) boolean mask, True wherever the target column and
    that column are both present - the pairwise-complete overlap
    correlate_one_vs_all itself correlates over, for one batch of candidates.
    one_vs_all_ranked builds it once per batch and shares it across every
    diagnostic (review item A5)."""
    return target_present[:, None] & ~np.isnan(matrix[:, start:stop])


def count_distinct_groups_in_overlap(
    matrix: np.ndarray, target_index: int, groups: list, batch_bytes: int = DEFAULT_BATCH_BYTES
) -> np.ndarray:
    """For every column, the number of distinct `groups` values (areas or
    years, typically) present in its pairwise-complete overlap with the
    target column (review item A5): a pooled `n` overstates how much
    independent information a coefficient rests on, since FAOSTAT cells are
    clustered by country (a variable's 60 years for one country are 60
    cells, not 60 independent draws about its relationship with another) -
    this is the conservative per-country count used as n_eff elsewhere in
    this module.

    In the masked-matrix-algebra terms of architecture.md §4.2: with P the
    (observations, variables) overlap mask and G the (n_groups, observations)
    group indicator, G @ P gives (n_groups, variables) per-group overlap
    counts, and the
    number of nonzero entries in each column is the distinct-group count.
    Here that is read off a group-wise "any overlapping row" reduction of P
    instead (see _Groups), taken a batch of columns at a time, so P is never
    held for the whole matrix.
    """
    n_rows, n_cols = matrix.shape
    grouping = _Groups(groups)
    target_present = ~np.isnan(matrix[:, target_index])
    counts = np.empty(n_cols, dtype=np.int64)
    for start, stop in column_batches(n_rows, n_cols, batch_bytes):
        counts[start:stop] = grouping.distinct(_batch_overlap(matrix, target_present, start, stop))
    return counts


def overlap_year_range(
    matrix: np.ndarray, target_index: int, years: list[int], batch_bytes: int = DEFAULT_BATCH_BYTES
) -> tuple[np.ndarray, np.ndarray]:
    """For every column, the earliest and latest year present in its
    pairwise-complete overlap with the target column (review item A5). NaN
    for a column with no overlap with the target at all."""
    n_rows, n_cols = matrix.shape
    grouping = _Groups(years)
    target_present = ~np.isnan(matrix[:, target_index])
    year_min = np.empty(n_cols, dtype=np.float64)
    year_max = np.empty(n_cols, dtype=np.float64)
    for start, stop in column_batches(n_rows, n_cols, batch_bytes):
        _, year_min[start:stop], year_max[start:stop] = grouping.value_range(
            _batch_overlap(matrix, target_present, start, stop)
        )
    return year_min, year_max


def one_vs_all_ranked(
    matrix: np.ndarray,
    variables: list,
    labels: dict,
    target_index: int,
    observation_keys: list[tuple[str, int]],
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    official_matrix: np.ndarray | None = None,
    batch_bytes: int = DEFAULT_BATCH_BYTES,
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
    if given, adds an official_share column - the same value
    official_share_one_vs_all gives for this `matrix` - omitted (no column at
    all, not a column of NaN) when the caller doesn't have one available,
    e.g. a matrix/official_matrix pair built on different variable sets.

    Candidates are processed in batches of columns (`batch_bytes`): per batch,
    r and n come from masked_pearson_cross, the overlap mask is built once and
    shared by the area count, the year count and the year range, and (when
    given) the official share reuses that batch's n. Peak temporary memory is
    therefore a function of `batch_bytes` and the number of rows, not of how
    many candidates there are. The Benjamini-Hochberg flags are computed
    afterwards, once, across every eligible candidate, so batching cannot
    change them.
    """
    n_rows, n_cols = matrix.shape
    areas = [key[0] for key in observation_keys]
    years = [key[1] for key in observation_keys]
    area_groups = _Groups(areas)
    year_groups = _Groups(years)

    target = matrix[:, target_index : target_index + 1]
    target_present = ~np.isnan(target[:, 0])
    if official_matrix is not None:
        target_official = np.nan_to_num(official_matrix[:, target_index], nan=0.0).astype(np.float64)
        target_official_rows = np.flatnonzero(target_official != 0.0)

    r = np.empty(n_cols, dtype=np.float32)
    n = np.empty(n_cols, dtype=np.float32)
    n_areas = np.empty(n_cols, dtype=np.int64)
    n_years = np.empty(n_cols, dtype=np.int64)
    year_min = np.empty(n_cols, dtype=np.float64)
    year_max = np.empty(n_cols, dtype=np.float64)
    official_share = np.empty(n_cols, dtype=np.float32) if official_matrix is not None else None

    for start, stop in column_batches(n_rows, n_cols, batch_bytes):
        r_batch, n_batch = masked_pearson_cross(target, matrix[:, start:stop], min_overlap)
        r[start:stop], n[start:stop] = r_batch[0], n_batch[0]

        overlap = _batch_overlap(matrix, target_present, start, stop)
        n_areas[start:stop] = area_groups.distinct(overlap)
        n_years[start:stop], year_min[start:stop], year_max[start:stop] = year_groups.value_range(overlap)
        del overlap

        if official_share is not None:
            both_official = _joint_official_counts(
                official_matrix, target_official, target_official_rows, start, stop
            )
            official_share[start:stop] = _official_share(both_official, n_batch[0], min_overlap)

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
    if official_share is not None:
        df["official_share"] = official_share
    df = df.drop(index=target_index)
    df = df.dropna(subset=["r"]).sort_values("r", key=abs, ascending=False).reset_index(drop=True)
    df["bh_significant"] = benjamini_hochberg_flags(df["p_value"].to_numpy())
    return df
