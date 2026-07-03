from __future__ import annotations

import numpy as np
import pandas as pd

from faostat_corr.engine.correlate import masked_pearson
from faostat_corr.transform.transforms import apply_transform, rank_transform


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


def test_within_preserves_nan_where_original_value_missing():
    observation_keys = [("A", 2000), ("A", 2001), ("B", 2000), ("B", 2001)]
    matrix = np.array([[1.0], [np.nan], [3.0], [4.0]], dtype=np.float32)

    residual = apply_transform(matrix, observation_keys, "within")

    assert np.isnan(residual[1, 0])
    assert not np.isnan(residual[0, 0])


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
