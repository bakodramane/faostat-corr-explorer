from __future__ import annotations

import numpy as np
import pandas as pd

# Candidate columns are counted in batches (engine.correlate.DEFAULT_BATCH_BYTES),
# so the presence masks never cover the whole matrix.
from faostat_corr.engine.correlate import DEFAULT_BATCH_BYTES, column_batches

DEFAULT_RECENT_YEARS = 5


def gap_coverage(
    raw_matrix: np.ndarray,
    target_index: int,
    observation_keys: list[tuple[str, int]],
    recent_years: int = DEFAULT_RECENT_YEARS,
    batch_bytes: int = DEFAULT_BATCH_BYTES,
) -> pd.DataFrame:
    """For every column (candidate) in `raw_matrix`, how much of the
    target's own missing-data gap it could plausibly fill (review item B1):
    the README says a good imputation predictor must be both well
    correlated *and* well populated where the target is missing, but
    nothing measured the second half of that until now.

    Computed on raw presence (NaN vs not), before any transform - an
    imputer needs the candidate's actual level at a missing cell, and a
    transform such as growth/logdiff (NaN at a country's first reported
    year, for lack of a prior value) or log/within_log (NaN at a
    non-positive value) can mark a cell missing that the raw data itself
    has, which would understate a candidate's real coverage. Callers should
    pass the wide matrix from transform.wide.build_wide_matrix directly,
    before transform.transforms.apply_transform.

    The "eligible" grid this measures against is restricted to where
    imputation actually makes sense, not the whole observation index:
    - **Areas**: only those where the target has at least one observation
      anywhere. An area the target never reports for at all is out of
      scope for imputing it, not a gap in it.
    - **Years**: from the target's own first reported year to the grid's
      last year (the latest year *any* variable in scope reports, not just
      the target). A year before the target starts is not a gap either; a
      year after it stops still is, since the series could plausibly
      continue.

    Returns one row per column of `raw_matrix`, in the same order:
    - `target_missing_n` - eligible cells where the target is missing. The
      same value on every row, since it is a property of the target alone,
      not of any particular candidate; kept as a column (rather than
      returned once) so a caller joining this onto a per-candidate table
      doesn't need to track it separately.
    - `gap_fill_n` / `gap_fill_share` - of those, how many, and what share,
      this candidate is present for.
    - `gap_fill_recent_share` - the same share restricted to the grid's
      most recent `recent_years` years (by the grid's own last year, not
      the target's).

    If the target has no observations at all, nothing is eligible: every
    count is 0 and every share is NaN, rather than a spurious 0.
    """
    n_vars = raw_matrix.shape[1]
    areas = np.array([key[0] for key in observation_keys])
    years = np.array([key[1] for key in observation_keys], dtype=np.int64)

    target_present = ~np.isnan(raw_matrix[:, target_index])
    if not target_present.any():
        nan_column = np.full(n_vars, np.nan)
        return pd.DataFrame(
            {
                "target_missing_n": np.zeros(n_vars, dtype=np.int64),
                "gap_fill_n": np.zeros(n_vars, dtype=np.int64),
                "gap_fill_share": nan_column,
                "gap_fill_recent_share": nan_column,
            }
        )

    target_areas = set(areas[target_present])
    target_first_year = int(years[target_present].min())
    grid_last_year = int(years.max())

    in_target_areas = np.isin(areas, list(target_areas))
    in_year_range = (years >= target_first_year) & (years <= grid_last_year)
    eligible = in_target_areas & in_year_range
    target_missing_eligible = eligible & ~target_present
    target_missing_n = int(target_missing_eligible.sum())

    recent_cutoff = grid_last_year - (recent_years - 1)
    recent_missing_eligible = target_missing_eligible & (years >= recent_cutoff)
    recent_missing_n = int(recent_missing_eligible.sum())

    # Only the rows where the target is missing (inside the eligible grid)
    # matter, so presence is read from just those rows, a batch of columns at a
    # time: no full-width mask is built. `recent_in_gap` marks which of those
    # rows fall in the recent window.
    gap_rows = np.flatnonzero(target_missing_eligible)
    recent_in_gap = recent_missing_eligible[gap_rows]
    gap_fill_n = np.empty(n_vars, dtype=np.int64)
    recent_gap_fill_n = np.empty(n_vars, dtype=np.int64)
    for start, stop in column_batches(raw_matrix.shape[0], n_vars, batch_bytes):
        presence = ~np.isnan(raw_matrix[gap_rows, start:stop])
        gap_fill_n[start:stop] = np.count_nonzero(presence, axis=0)
        recent_gap_fill_n[start:stop] = np.count_nonzero(presence[recent_in_gap], axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        gap_fill_share = (
            gap_fill_n / target_missing_n if target_missing_n > 0 else np.full(n_vars, np.nan)
        )
        gap_fill_recent_share = (
            recent_gap_fill_n / recent_missing_n
            if recent_missing_n > 0
            else np.full(n_vars, np.nan)
        )

    return pd.DataFrame(
        {
            "target_missing_n": np.full(n_vars, target_missing_n, dtype=np.int64),
            "gap_fill_n": gap_fill_n.astype(np.int64),
            "gap_fill_share": gap_fill_share,
            "gap_fill_recent_share": gap_fill_recent_share,
        }
    )
