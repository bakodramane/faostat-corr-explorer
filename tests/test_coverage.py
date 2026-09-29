from __future__ import annotations

import numpy as np
import pytest

from faostat_corr.engine.coverage import gap_coverage

_YEARS = list(range(2000, 2010))  # 2000-2009, 10 years
# A: target present only at 2000, 2003, 2006, 2009; missing the other 6.
_TARGET_A_PRESENT_YEARS = {2000, 2003, 2006, 2009}


def _observation_keys() -> list[tuple[str, int]]:
    keys = []
    for area in ("A", "B", "C"):
        for year in _YEARS:
            keys.append((area, year))
    return keys


def _raw_matrix() -> np.ndarray:
    """Hand-verified fixture (see the review session's own numeric check):
    - target: present at A only for {2000,2003,2006,2009} (6 gaps at A's
      other years), and fully present at B (2000-2009). Never present at C,
      so C is out of scope for this target's eligibility regardless of any
      candidate's own data there.
    - candidate 0 ("partial"): present at A:2001,2004,2007 (3 of the 6
      target-missing cells - one each before, within, and at the edge of
      the most recent 5 years) and, irrelevantly, at all of C.
    - candidate 1 ("zero overlap"): present only where the target itself is
      present (A's 4 target-years, all of B) - no help with any gap.
    - candidate 2 ("full coverage"): present at every one of the target's 6
      missing A-years, nowhere else.

    Expected (hand-verified numerically before writing this test):
    target_missing_n=6, recent_missing_n=3 (grid_last_year=2009, so recent
    is 2005-2009; target's missing years there are {2005,2007,2008}).
    partial: gap_fill_n=3 (share 0.5), recent_gap_fill_n=1 (share 1/3).
    zero: gap_fill_n=0 (share 0.0), recent 0 (share 0.0).
    full: gap_fill_n=6 (share 1.0), recent 3 (share 1.0).
    """
    keys = _observation_keys()
    n = len(keys)
    target = np.full(n, np.nan, dtype=np.float32)
    candidate_partial = np.full(n, np.nan, dtype=np.float32)
    candidate_zero = np.full(n, np.nan, dtype=np.float32)
    candidate_full = np.full(n, np.nan, dtype=np.float32)

    for i, (area, year) in enumerate(keys):
        if area == "A":
            if year in _TARGET_A_PRESENT_YEARS:
                target[i] = 1.0
                candidate_zero[i] = 1.0
            else:
                candidate_full[i] = 1.0
            if year in {2001, 2004, 2007}:
                candidate_partial[i] = 1.0
        elif area == "B":
            target[i] = 1.0
            candidate_zero[i] = 1.0
        elif area == "C":
            candidate_partial[i] = 1.0  # present at C too; must not count

    return np.stack([target, candidate_partial, candidate_zero, candidate_full], axis=1)


def test_gap_coverage_matches_hand_verified_synthetic_grid():
    matrix = _raw_matrix()
    keys = _observation_keys()

    result = gap_coverage(matrix, target_index=0, observation_keys=keys)

    assert (result["target_missing_n"] == 6).all()

    partial, zero, full = result.iloc[1], result.iloc[2], result.iloc[3]
    assert partial["gap_fill_n"] == 3
    assert partial["gap_fill_share"] == 0.5
    assert partial["gap_fill_recent_share"] == pytest.approx(1 / 3)

    assert zero["gap_fill_n"] == 0
    assert zero["gap_fill_share"] == 0.0
    assert zero["gap_fill_recent_share"] == 0.0

    assert full["gap_fill_n"] == 6
    assert full["gap_fill_share"] == 1.0
    assert full["gap_fill_recent_share"] == 1.0


def test_gap_coverage_excludes_areas_the_target_never_reports_for():
    # Candidate present only at C, an area the target has no data for at
    # all - must score zero regardless of how well-populated C's own data
    # is, since C is outside the target's eligible scope entirely.
    matrix = _raw_matrix()
    keys = _observation_keys()

    result = gap_coverage(matrix, target_index=0, observation_keys=keys)
    c_only = result.iloc[1]  # candidate_partial also covers all of C

    # Even though candidate_partial is present at every C row, none of that
    # counts towards gap_fill_n - already implicitly checked above (gap_fill_n
    # == 3, matching only the A-year cells), asserted explicitly here too.
    assert c_only["gap_fill_n"] == 3


def test_gap_coverage_returns_zero_counts_and_nan_shares_when_target_has_no_data():
    keys = [("A", 2000), ("A", 2001)]
    matrix = np.array([[np.nan, 1.0], [np.nan, 1.0]], dtype=np.float32)

    result = gap_coverage(matrix, target_index=0, observation_keys=keys)

    assert (result["target_missing_n"] == 0).all()
    assert (result["gap_fill_n"] == 0).all()
    assert np.isnan(result["gap_fill_share"]).all()
    assert np.isnan(result["gap_fill_recent_share"]).all()


def test_gap_coverage_year_restriction_excludes_years_before_targets_first():
    # Target starts reporting only in 2005, even though the grid (and a
    # candidate) has data from 2000 - those earlier years must not count as
    # part of the target's gap.
    keys = [("A", y) for y in range(2000, 2010)]
    target = np.array(
        [np.nan] * 5 + [1.0, np.nan, 1.0, np.nan, 1.0], dtype=np.float32
    )  # present 2005, 2007, 2009; missing 2006, 2008 (both >= first year 2005)
    candidate = np.full(10, 1.0, dtype=np.float32)  # present every year, 2000-2009
    matrix = np.stack([target, candidate], axis=1)

    result = gap_coverage(matrix, target_index=0, observation_keys=keys)

    # Eligible years are 2005-2009 only; missing among those: 2006, 2008.
    assert result.iloc[1]["target_missing_n"] == 2
    assert result.iloc[1]["gap_fill_n"] == 2
    assert result.iloc[1]["gap_fill_share"] == 1.0
