from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faostat_corr.engine.correlate import masked_pearson
from faostat_corr.transform.transforms import (
    apply_transform,
    lag_matrix,
    rank_transform,
    winsorize_columns,
)


def test_growth_and_diff_handle_a_year_gap():
    # Area "A" reports 2018, 2019, then skips to 2021 - a genuine calendar gap.
    observation_keys = [("A", 2018), ("A", 2019), ("A", 2021)]
    matrix = np.array([[100.0], [110.0], [200.0]], dtype=np.float32)

    growth = apply_transform(matrix, observation_keys, "growth")
    diff = apply_transform(matrix, observation_keys, "diff")

    # Row 0: no 2017 in the index -> NaN.
    # Row 1: 2018 present -> (110-100)/100 = 0.10, diff = 10.
    # Row 2: 2020 is missing entirely (the gap) -> NaN, not a spurious 2-year jump.
    np.testing.assert_allclose(growth[:, 0], [np.nan, 0.10, np.nan], atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(diff[:, 0], [np.nan, 10.0, np.nan], atol=1e-5, equal_nan=True)


def test_growth_treats_zero_prior_value_as_undefined():
    observation_keys = [("A", 2000), ("A", 2001)]
    matrix = np.array([[0.0], [5.0]], dtype=np.float32)

    growth = apply_transform(matrix, observation_keys, "growth")

    assert np.isnan(growth[1, 0])


def test_log_transform_maps_nonpositive_and_nan_to_nan():
    observation_keys = [("A", y) for y in range(5)]
    matrix = np.array([[np.e], [1.0], [0.0], [-5.0], [np.nan]], dtype=np.float32)

    result = apply_transform(matrix, observation_keys, "log")

    np.testing.assert_allclose(
        result[:, 0], [1.0, 0.0, np.nan, np.nan, np.nan], atol=1e-5, equal_nan=True
    )


def test_within_residuals_sum_to_zero_within_area_and_within_year():
    rng = np.random.default_rng(3)
    areas = ["A", "B", "C"]
    years = [2000, 2001, 2002, 2003]
    observation_keys = [(a, y) for a in areas for y in years]
    matrix = rng.normal(size=(len(observation_keys), 1)).astype(np.float32)

    residual = apply_transform(matrix, observation_keys, "within")

    frame = pd.DataFrame(
        {
            "area": [k[0] for k in observation_keys],
            "year": [k[1] for k in observation_keys],
            "resid": residual[:, 0],
        }
    )
    area_sums = frame.groupby("area")["resid"].sum().to_numpy()
    year_sums = frame.groupby("year")["resid"].sum().to_numpy()

    np.testing.assert_allclose(area_sums, 0.0, atol=1e-3)
    np.testing.assert_allclose(year_sums, 0.0, atol=1e-3)


def test_within_matches_closed_form_on_a_balanced_panel():
    # On a balanced panel (every area-year cell present) the classical
    # closed-form x_it - mean_i - mean_t + grand_mean is exact, so the new
    # alternating-projections implementation must converge to the same
    # answer here (review item A3) - not just share its zero-sum property,
    # which a wrong-but-symmetric result could also satisfy.
    rng = np.random.default_rng(11)
    areas = ["A", "B", "C", "D"]
    years = [2000, 2001, 2002, 2003, 2004]
    observation_keys = [(a, y) for a in areas for y in years]
    matrix = rng.normal(loc=50.0, scale=10.0, size=(len(observation_keys), 3)).astype(np.float32)

    residual = apply_transform(matrix, observation_keys, "within")

    frame = pd.DataFrame(matrix)
    area_index = pd.Series([k[0] for k in observation_keys])
    year_index = pd.Series([k[1] for k in observation_keys])
    grand_mean = frame.mean()
    area_mean = frame.groupby(area_index).transform("mean")
    year_mean = frame.groupby(year_index).transform("mean")
    closed_form = (frame - area_mean - year_mean + grand_mean).to_numpy(dtype=np.float32)

    np.testing.assert_allclose(residual, closed_form, atol=1e-3)


def test_within_is_exact_on_an_unbalanced_panel():
    # An unbalanced panel: "C" only reports from 2002 onward, and "D" only
    # ever reports in 2000 - the normal FAOSTAT shape (countries start/stop
    # reporting at different years), where the one-shot closed form is only
    # approximate. The alternating-projections residual must be exactly
    # (to float32 precision) mean-zero within every area AND within every
    # year at once, which is the defining property of a two-way
    # within-transformed residual (review item A3).
    rng = np.random.default_rng(13)
    observation_keys = (
        [("A", y) for y in range(2000, 2006)]
        + [("B", y) for y in range(2000, 2006)]
        + [("C", y) for y in range(2002, 2006)]
        + [("D", 2000)]
    )
    matrix = rng.normal(loc=100.0, scale=15.0, size=(len(observation_keys), 2)).astype(np.float32)

    residual = apply_transform(matrix, observation_keys, "within")

    frame = pd.DataFrame(
        {
            "area": [k[0] for k in observation_keys],
            "year": [k[1] for k in observation_keys],
            "r0": residual[:, 0],
            "r1": residual[:, 1],
        }
    )
    area_means = frame.groupby("area")[["r0", "r1"]].mean().to_numpy()
    year_means = frame.groupby("year")[["r0", "r1"]].mean().to_numpy()

    np.testing.assert_allclose(area_means, 0.0, atol=1e-3)
    np.testing.assert_allclose(year_means, 0.0, atol=1e-3)


def test_within_log_matches_within_applied_to_log_of_matrix():
    rng = np.random.default_rng(17)
    areas = ["A", "B", "C"]
    years = [2010, 2011, 2012, 2013]
    observation_keys = [(a, y) for a in areas for y in years]
    matrix = rng.uniform(low=10.0, high=500.0, size=(len(observation_keys), 2)).astype(np.float32)

    within_log_result = apply_transform(matrix, observation_keys, "within_log")
    expected = apply_transform(np.log(matrix).astype(np.float32), observation_keys, "within")

    np.testing.assert_allclose(within_log_result, expected, atol=1e-4, equal_nan=True)


def test_within_log_maps_nonpositive_values_to_nan():
    observation_keys = [("A", 2000), ("A", 2001), ("B", 2000), ("B", 2001)]
    matrix = np.array([[1.0], [2.0], [0.0], [-5.0]], dtype=np.float32)

    result = apply_transform(matrix, observation_keys, "within_log")

    assert np.isnan(result[2, 0])
    assert np.isnan(result[3, 0])


def test_within_preserves_nan_where_original_value_missing():
    observation_keys = [("A", 2000), ("A", 2001), ("B", 2000), ("B", 2001)]
    matrix = np.array([[1.0], [np.nan], [3.0], [4.0]], dtype=np.float32)

    residual = apply_transform(matrix, observation_keys, "within")

    assert np.isnan(residual[1, 0])
    assert not np.isnan(residual[0, 0])


def _balanced_panel_with_tied_residuals():
    """A complete (no-NaN) 3-area x 10-year column whose middle area sits
    exactly on the panel's area-year interaction trend, so its two-way
    residuals are analytically all equal - ties that Spearman's ranking
    then breaks on whatever round-off the demeaning leaves behind."""
    observation_keys = [(area, year) for area in ("A", "B", "C") for year in range(2000, 2010)]
    values = [
        50.0 + 15 * a + 6 * i + 0.8 * a * i + (i % 2) * 3 for a in range(3) for i in range(10)
    ]
    return observation_keys, np.array(values, dtype=np.float32)[:, None]


def test_within_column_is_bit_identical_with_extra_rows_missing_for_it():
    """A column's within residual must not depend on rows where it is
    missing - e.g. observation keys only some other variable has, which the
    full-catalogue matrix carries but app.rebuild.rebuild_pair_series's
    two-variable matrix does not. Under pandas 3.x, groupby-mean on float32
    returns float64 for a NaN-free column but float32 for one with any NaN,
    so these extra rows used to change the demeaning precision and, through
    tie-breaking on round-off, a Spearman r."""
    keys, column = _balanced_panel_with_tied_residuals()
    extra_keys = keys + [("D", year) for year in range(2000, 2010)]
    padded = np.full((len(extra_keys), 2), np.nan, dtype=np.float32)
    padded[: len(keys), 0] = column[:, 0]
    padded[len(keys):, 1] = np.arange(10, dtype=np.float32)

    alone = apply_transform(column, keys, "within")[:, 0]
    with_extra_rows = apply_transform(padded, extra_keys, "within")[: len(keys), 0]

    np.testing.assert_array_equal(with_extra_rows, alone)
    np.testing.assert_array_equal(
        rank_transform(with_extra_rows[:, None]), rank_transform(alone[:, None])
    )


def test_within_rounds_analytically_zero_residuals_to_exact_ties():
    """Area "B" lies exactly on the panel's interaction trend, so its two-way
    residuals are analytically zero. They must come out as exact zeros, not
    round-off around zero, so Spearman ranks them as ties (one shared
    average rank) instead of ordering them by noise."""
    keys, column = _balanced_panel_with_tied_residuals()
    middle_area = [row for row, (area, _) in enumerate(keys) if area == "B"]

    residual = apply_transform(column, keys, "within")
    ranks = rank_transform(residual)

    np.testing.assert_array_equal(residual[middle_area, 0], 0.0)
    assert len(set(ranks[middle_area, 0])) == 1
    # The other areas' genuine residuals are untouched.
    assert np.all(residual[[row for row in range(len(keys)) if row not in middle_area], 0] != 0.0)


def test_within_keeps_genuine_residuals_of_a_small_scale_variable():
    """The rounding threshold is relative to the column's own spread, so a
    variable measured on a tiny scale keeps its residuals - an absolute
    1e-6 threshold would have zeroed this whole column."""
    rng = np.random.default_rng(23)
    keys = [(area, year) for area in ("A", "B", "C") for year in range(2000, 2008)]
    column = (rng.normal(size=(len(keys), 1)) * 1e-7 + 1e-6).astype(np.float32)

    residual = apply_transform(column, keys, "within")

    assert np.count_nonzero(residual) == len(keys)


def test_within_column_is_bit_identical_beside_a_slow_converging_neighbour():
    """Convergence is per column: a neighbouring column that needs many more
    alternating-projection rounds (a staircase-shaped unbalanced panel) must
    not hand this column extra rounds, and so different round-off, than it
    gets when transformed alone."""
    keys, column = _balanced_panel_with_tied_residuals()
    rng = np.random.default_rng(5)
    neighbour = rng.normal(loc=100.0, scale=20.0, size=(len(keys), 1)).astype(np.float32)
    for row, (area, year) in enumerate(keys):
        if (area == "B" and year < 2004) or (area == "C" and year < 2007):
            neighbour[row, 0] = np.nan
    side_by_side = np.hstack([column, neighbour])

    alone = apply_transform(column, keys, "within")[:, 0]
    beside_neighbour = apply_transform(side_by_side, keys, "within")[:, 0]

    np.testing.assert_array_equal(beside_neighbour, alone)


def test_rank_transform_averages_ties_and_preserves_nan():
    matrix = np.array([[10.0], [20.0], [20.0], [5.0], [np.nan]], dtype=np.float32)

    ranked = rank_transform(matrix)

    np.testing.assert_allclose(
        ranked[:, 0], [2.0, 3.5, 3.5, 1.0, np.nan], equal_nan=True
    )


def test_spearman_matches_pandas_corr_spearman_on_dense_matrix():
    rng = np.random.default_rng(5)
    matrix = rng.normal(size=(30, 4)).astype(np.float32)

    ranked = rank_transform(matrix)
    r, n = masked_pearson(ranked, min_overlap=1)

    expected = pd.DataFrame(matrix).corr(method="spearman").to_numpy()

    np.testing.assert_allclose(r, expected, atol=1e-3)
    assert np.all(n == 30)


def test_levels_transform_is_a_passthrough():
    observation_keys = [("A", 2000), ("A", 2001)]
    matrix = np.array([[1.0], [2.0]], dtype=np.float32)

    result = apply_transform(matrix, observation_keys, "levels")

    np.testing.assert_array_equal(result, matrix)


# --- logdiff (review item A2) ----------------------------------------------


def test_logdiff_matches_hand_computation_including_nonpositive_and_gaps():
    # Row 0: no 2017 -> NaN. Row 1: ln(110/100) growth-equivalent. Row 2: a
    # genuine calendar gap (2020 absent) -> NaN, not a spurious 2-year jump.
    # Row 3 ("B"): the *prior* year's value is non-positive -> NaN. Row 4
    # ("B", 2001): this year's value itself is non-positive -> NaN.
    observation_keys = [("A", 2018), ("A", 2019), ("A", 2021), ("B", 2000), ("B", 2001)]
    matrix = np.array([[100.0], [110.0], [200.0], [0.0], [-5.0]], dtype=np.float32)

    result = apply_transform(matrix, observation_keys, "logdiff")

    expected = [np.nan, np.log(110.0) - np.log(100.0), np.nan, np.nan, np.nan]
    np.testing.assert_allclose(result[:, 0], expected, atol=1e-5, equal_nan=True)


def test_logdiff_is_symmetric_unlike_growth_at_a_small_base():
    # growth blows up asymmetrically at a small prior-year base (100 -> 1000
    # is +900%, but 1000 -> 100 is only -90%); logdiff treats the same
    # proportional move symmetrically in both directions.
    observation_keys = [("A", 2000), ("A", 2001), ("B", 2000), ("B", 2001)]
    matrix = np.array([[100.0], [1000.0], [1000.0], [100.0]], dtype=np.float32)

    result = apply_transform(matrix, observation_keys, "logdiff")

    assert result[1, 0] == pytest.approx(-result[3, 0], abs=1e-5)


# --- winsorize_columns (review item A2) ------------------------------------


def test_winsorize_clips_only_tails_and_preserves_nan():
    matrix = np.array(
        [[1.0, np.nan], [2.0, 5.0], [3.0, 6.0], [100.0, np.nan], [np.nan, 7.0]],
        dtype=np.float32,
    )

    result = winsorize_columns(matrix, limit=0.2)

    # The extreme 100.0 is pulled down to the column's 0.8 quantile; ordinary
    # interior values (2.0, 3.0) are untouched; NaNs stay NaN.
    assert result[3, 0] < 100.0
    np.testing.assert_allclose(result[1, 0], 2.0)
    np.testing.assert_allclose(result[2, 0], 3.0)
    assert np.isnan(result[0, 1])
    assert np.isnan(result[3, 1])


def test_winsorize_limit_zero_disables_clipping():
    matrix = np.array([[1.0], [1000.0], [-1000.0]], dtype=np.float32)

    result = winsorize_columns(matrix, limit=0.0)

    np.testing.assert_array_equal(result, matrix)


def test_winsorize_rejects_limit_outside_valid_range():
    matrix = np.array([[1.0], [2.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        winsorize_columns(matrix, limit=0.5)
    with pytest.raises(ValueError):
        winsorize_columns(matrix, limit=-0.1)


def test_winsorize_reduces_outlier_influence_on_pearson_r():
    # Two otherwise-uncorrelated growth-like columns, plus one shared extreme
    # outlier cell that alone drags the correlation to near +1. Winsorizing
    # both columns' tails should pull r back towards the "clean" value.
    rng = np.random.default_rng(7)
    n = 200
    a = rng.normal(size=n).astype(np.float32)
    b = rng.normal(size=n).astype(np.float32)
    a[0], b[0] = 5000.0, 5000.0  # one shared extreme cell

    clean_r = np.corrcoef(a[1:], b[1:])[0, 1]
    raw_r = np.corrcoef(a, b)[0, 1]

    matrix = np.stack([a, b], axis=1)
    winsorized = winsorize_columns(matrix, limit=0.01)
    winsorized_r = np.corrcoef(winsorized[:, 0], winsorized[:, 1])[0, 1]

    assert abs(raw_r) > abs(clean_r) + 0.2  # the outlier really does dominate raw r
    assert abs(winsorized_r - clean_r) < abs(raw_r - clean_r)


# --- lag_matrix (review item A7) --------------------------------------------


def test_lag_matrix_shifts_each_area_by_the_given_lag():
    keys = [("A", y) for y in range(2000, 2005)] + [("B", y) for y in range(2000, 2005)]
    matrix = np.array([[10.0 + i] for i, _ in enumerate(keys)], dtype=np.float32)

    lagged = lag_matrix(matrix, keys, lag=2)

    # Row for ("A", 2004) should hold ("A", 2002)'s original value.
    row_2004_a = keys.index(("A", 2004))
    row_2002_a = keys.index(("A", 2002))
    assert lagged[row_2004_a, 0] == matrix[row_2002_a, 0]

    # Row for ("A", 2001) has no ("A", 1999) to pull from - NaN.
    row_2001_a = keys.index(("A", 2001))
    assert np.isnan(lagged[row_2001_a, 0])


def test_lag_matrix_zero_is_a_noop_returning_the_same_object():
    matrix = np.array([[1.0, 2.0]], dtype=np.float32)
    assert lag_matrix(matrix, [("A", 2000)], lag=0) is matrix


def test_lag_matrix_rejects_negative_lag():
    matrix = np.array([[1.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        lag_matrix(matrix, [("A", 2000)], lag=-1)


def test_lag_matrix_never_crosses_areas():
    """A candidate's lagged value must come from *its own* country's prior
    year, never a different country's row that happens to sit nearby in the
    observation index."""
    keys = [("A", 2000), ("A", 2001), ("B", 2000), ("B", 2001)]
    matrix = np.array([[1.0], [2.0], [100.0], [200.0]], dtype=np.float32)

    lagged = lag_matrix(matrix, keys, lag=1)

    assert lagged[keys.index(("A", 2001)), 0] == 1.0  # from A/2000, not B's 100
    assert lagged[keys.index(("B", 2001)), 0] == 100.0  # from B/2000, not A's 2


def test_lag_candidates_keeps_target_unlagged_and_dtype():
    from faostat_corr.transform.transforms import lag_candidates

    keys = [("A", 2000), ("A", 2001), ("A", 2002), ("B", 2000), ("B", 2001)]
    matrix = np.arange(10, dtype=np.float64).reshape(5, 2) + 0.123456789
    lagged = lag_candidates(matrix, keys, lag=1, target_index=0)
    assert lagged.dtype == np.float64
    np.testing.assert_array_equal(lagged[:, 0], matrix[:, 0])
    assert np.isnan(lagged[0, 1]) and np.isnan(lagged[3, 1])
    assert lagged[1, 1] == matrix[0, 1]
    assert lagged[4, 1] == matrix[3, 1]
    assert lag_candidates(matrix, keys, lag=0, target_index=0) is matrix
    with pytest.raises(ValueError):
        lag_candidates(matrix, keys, lag=-1, target_index=0)
