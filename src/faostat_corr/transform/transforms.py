from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# "levels" through "rank" are the six transforms from the original design
# (architecture.md §3.1); "logdiff" and "within_log" were added afterwards
# (see the September 2026 review, items A2/A3) as more outlier-robust
# alternatives to "growth" and "within" respectively - both of the originals
# stay available rather than being replaced, since a user comparing a pair
# across transforms (README "Consistency across transforms") loses that
# check if an old transform disappears from underneath a stored result.
TRANSFORMS = ("levels", "log", "growth", "diff", "logdiff", "within", "within_log", "rank")

# Winsorisation is applied after the transform (and before ranking, for
# Spearman) rather than being a transform in its own right, so it composes
# with any of the above - most usefully with "growth" and "logdiff", whose
# year-on-year ratio/difference can be dominated by a handful of extreme
# cells at a small prior-year base.
DEFAULT_WINSORIZE_LIMIT = 0.01


def apply_transform(
    matrix: np.ndarray, observation_keys: list[tuple[str, int]], transform: str
) -> np.ndarray:
    """Apply one of the per-variable transforms (architecture.md §3.1) to a
    wide (observation x variable) matrix, ahead of correlation."""
    if transform == "levels":
        return matrix.astype(np.float32)
    if transform == "log":
        return _log(matrix)
    if transform == "growth":
        return _year_over_year(matrix, observation_keys, mode="growth")
    if transform == "diff":
        return _year_over_year(matrix, observation_keys, mode="diff")
    if transform == "logdiff":
        return _log_diff(matrix, observation_keys)
    if transform == "within":
        return _within(matrix, observation_keys)
    if transform == "within_log":
        return _within(_log(matrix), observation_keys)
    if transform == "rank":
        return rank_transform(matrix)
    raise ValueError(f"Unknown transform {transform!r}. Expected one of {TRANSFORMS}.")


def rank_transform(matrix: np.ndarray) -> np.ndarray:
    """Average ranks per column, NaNs preserved. Feeds Spearman: Pearson on
    rank-transformed columns (architecture.md §3.2).

    Each column is ranked once, here, over its own *whole* extent - every
    row where that variable itself is non-missing, regardless of whether any
    other variable is present there - before the masked pairwise-complete
    machinery slices the result down to whichever pair's shared overlap is
    being read. A variable's rank at a given row therefore reflects its
    position among *all* of its own observations, not just those it shares
    with a specific partner (review item C). This is an approximation of
    exact Spearman (which would re-rank fresh within each pair's own
    overlap), traded for speed: it lets Spearman reuse the same
    single-pass-over-the-whole-matrix machinery as Pearson (masked_pearson,
    correlate_one_vs_all, the blocked top-K builder) rather than re-ranking
    per pair, which is what makes Spearman affordable at catalogue scale in
    the first place.

    The two agree closely whenever a pair's overlap is close to each
    variable's own full extent (the common case - most variables are
    missing at the same scattered handful of country-years, not at whole
    disjoint eras), and can diverge when the overlap is a small, unevenly
    distributed subset of either variable's range. app.plotting.exact_spearman
    computes the un-approximated version for a single selected pair, so a
    user can see the gap for that pair rather than assume there is none -
    surfaced in the Leaderboard's detail panel alongside the stored value.
    """
    ranked = pd.DataFrame(matrix).rank(method="average", na_option="keep")
    return ranked.to_numpy(dtype=np.float32)


def _log(matrix: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.log(matrix)
    result[matrix <= 0] = np.nan
    return result.astype(np.float32)


def _previous_year_values(
    matrix: np.ndarray, observation_keys: list[tuple[str, int]], lag: int = 1
) -> np.ndarray:
    """For each row (area, year), the matrix row for (area, year - lag), or
    NaN if that calendar year is absent from the observation index
    entirely. `lag` defaults to 1 for the year-on-year transforms below;
    `lag_matrix` generalises this to an arbitrary lag (review item A7)."""
    row_of_key = {key: i for i, key in enumerate(observation_keys)}
    prev_positions = np.array(
        [row_of_key.get((area, year - lag), -1) for area, year in observation_keys]
    )
    valid = prev_positions >= 0
    prev_values = np.full(matrix.shape, np.nan, dtype=np.float32)
    prev_values[valid] = matrix[prev_positions[valid]]
    return prev_values


def lag_matrix(matrix: np.ndarray, observation_keys: list[tuple[str, int]], lag: int) -> np.ndarray:
    """Every column shifted so row (area, year) holds the original value at
    (area, year - lag) - review item A7's candidate-side lag selector,
    built on the same per-variable previous-year lookup the year-on-year
    transforms use internally (with `lag` generalised from their fixed 1).
    `lag=0` returns `matrix` unchanged (not even copied, matching
    `winsorize_columns`'s own no-op convention at `limit=0`)."""
    if lag == 0:
        return matrix
    if lag < 0:
        raise ValueError(f"lag must be >= 0; got {lag!r}.")
    return _previous_year_values(matrix, observation_keys, lag=lag)


def _year_over_year(
    matrix: np.ndarray, observation_keys: list[tuple[str, int]], mode: str
) -> np.ndarray:
    prev_values = _previous_year_values(matrix, observation_keys)
    with np.errstate(invalid="ignore", divide="ignore"):
        if mode == "growth":
            result = (matrix - prev_values) / prev_values
            result[prev_values == 0] = np.nan
        else:
            result = matrix - prev_values
    return result.astype(np.float32)


def _log_diff(matrix: np.ndarray, observation_keys: list[tuple[str, int]]) -> np.ndarray:
    """Year-on-year log difference: ln(x_t) - ln(x_{t-1}), NaN wherever either
    year's value is missing, non-positive, or the prior calendar year is
    absent from the index entirely (architecture.md §3.1, review item A2).

    Computed as a difference of two already-NaN-safe log columns, rather than
    logging a ratio, so it inherits _log's non-positive handling for free:
    _log(matrix) is NaN at any x_t <= 0, and _previous_year_values propagates
    that NaN forward to the following year's difference, exactly as
    _year_over_year's own prior-value lookup does for growth/diff. Unlike
    growth's (x_t - x_{t-1}) / x_{t-1}, a small prior-year base does not blow
    the result up towards +-infinity - the log difference is symmetric and
    bounded by how many log-points the series moved, which is what makes it
    less prone to a single outlier cell dominating a column's variance after
    standardisation.
    """
    log_matrix = _log(matrix)
    prev_log = _previous_year_values(log_matrix, observation_keys)
    return (log_matrix - prev_log).astype(np.float32)


def winsorize_columns(matrix: np.ndarray, limit: float) -> np.ndarray:
    """Clip each column at its own `limit` and `1 - limit` quantiles, each
    computed from that column's own non-missing values (review item A2).

    Applied after the transform and before ranking (for Spearman), this
    bounds the influence any single extreme cell can have on a column's
    variance once standardize_columns standardises it - most relevant after
    "growth", whose ratio can reach several thousand percent at a small
    prior-year base, but harmless to apply after any transform. `limit = 0`
    disables winsorisation and returns `matrix` unchanged (not even copied,
    since there is nothing to clip). NaNs are left in place: `np.clip` with
    NaN bounds or a NaN element returns NaN, so an all-missing column (whose
    quantiles are themselves NaN) comes back unchanged rather than being
    coerced to some clipped non-NaN value.
    """
    if limit < 0 or limit >= 0.5:
        raise ValueError(f"winsorize limit must be in [0, 0.5); got {limit!r}.")
    if limit == 0:
        return matrix
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        # All-missing columns are an expected input (dropped later by
        # standardize_columns); the "All-NaN slice" warning nanquantile
        # raises for them is noise, not a signal to surface here.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lower = np.nanquantile(matrix, limit, axis=0)
        upper = np.nanquantile(matrix, 1.0 - limit, axis=0)
    return np.clip(matrix, lower, upper).astype(np.float32)


# Bounds for _within's alternating-projections loop (review item A3): stop
# once a full area+year round removes less than this fraction of a column's
# own standard deviation, or after this many rounds regardless - whichever
# comes first. _WITHIN_CONVERGENCE_ATOL is the floor used for a column whose
# standard deviation is itself zero or NaN (constant or all-missing), so the
# relative threshold never degenerates to zero and stalls the loop at the
# iteration cap for no reason.
_WITHIN_MAX_ITERATIONS = 50
_WITHIN_CONVERGENCE_RTOL = 1e-6
_WITHIN_CONVERGENCE_ATOL = 1e-6


def _within(matrix: np.ndarray, observation_keys: list[tuple[str, int]]) -> np.ndarray:
    """Two-way fixed-effects residuals, per column: what remains once both an
    area effect and a year effect are removed, with each mean computed only
    over that column's own non-missing observations.

    Computed by alternating projections - subtract the current area-group
    mean, then the current year-group mean, repeat - rather than the
    textbook closed form x_it - mean_i - mean_t + grand_mean. That closed
    form is exact only for a *balanced* panel (every area-year cell
    present); on an unbalanced one - the normal case for FAOSTAT, where
    countries start and stop reporting in different years - it leaves the
    residual with nonzero area and year means (review item A3). Alternating
    projections is the standard fix for this (the same method behind
    two-way fixed-effects demeaning in econometrics packages such as
    reghdfe/pyfixest): each half-step projects onto one mean-zero subspace,
    and the sequence converges to the residual that is simultaneously
    mean-zero within every area and within every year - the unique two-way
    within-transformed residual, exact for both balanced and unbalanced
    panels. For an already-balanced panel this converges to exactly the
    closed form's answer (tests/test_transforms.py).

    A cell that starts missing stays missing throughout: `residual` is
    seeded from `df` itself, so NaN propagates through every subtraction at
    that position, and the final `.where(df.notna())` is a cheap defensive
    mask rather than the only thing keeping missing cells missing.
    """
    areas = [key[0] for key in observation_keys]
    years = [key[1] for key in observation_keys]
    df = pd.DataFrame(matrix)

    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        # An all-missing or constant column has zero (or NaN) standard
        # deviation and nothing left for alternation to remove; both are
        # expected inputs (standardize_columns drops them later), not a
        # signal to surface as a warning here.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        std = df.std(skipna=True)
        tolerance = (std.fillna(0.0) * _WITHIN_CONVERGENCE_RTOL).clip(
            lower=_WITHIN_CONVERGENCE_ATOL
        )

        residual = df.copy()
        for _ in range(_WITHIN_MAX_ITERATIONS):
            area_delta = residual.groupby(areas).transform("mean")
            residual = residual - area_delta
            year_delta = residual.groupby(years).transform("mean")
            residual = residual - year_delta

            # The largest of this round's two half-steps, per column - once
            # it falls under that column's own tolerance, further rounds
            # would change it by less than float32 can represent anyway. A
            # NaN here (an all-missing column, whose group means are NaN by
            # construction) is treated as already converged: there is
            # nothing further alternation could do to it.
            max_abs_change = pd.concat([area_delta.abs(), year_delta.abs()]).max()
            converged = max_abs_change.isna() | (max_abs_change <= tolerance)
            if converged.all():
                break

    residual = residual.where(df.notna())
    return residual.to_numpy(dtype=np.float32)
