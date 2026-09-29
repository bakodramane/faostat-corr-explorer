from __future__ import annotations

import numpy as np
import pytest

from faostat_corr.engine.country_spread import (
    country_spread_table,
    per_country_correlations,
    summarize_country_spread,
)


def _keys(areas_and_lengths: list[tuple[str, int]]) -> list[tuple[str, int]]:
    keys = []
    for area, n in areas_and_lengths:
        keys.extend((area, 2000 + i) for i in range(n))
    return keys


def test_per_country_correlations_excludes_countries_below_threshold():
    # "thick": 10 shared years, a clean positive relationship.
    # "thin": only 5 shared years (< default min_country_years=8) - excluded
    # regardless of how clean its own relationship is.
    rng = np.random.default_rng(0)
    x_thick = rng.uniform(0, 10, size=10)
    y_thick = x_thick * 2
    x_thin = rng.uniform(0, 10, size=5)
    y_thin = x_thin * 2

    x = np.concatenate([x_thick, x_thin])
    y = np.concatenate([y_thick, y_thin])
    keys = _keys([("thick", 10), ("thin", 5)])

    result = per_country_correlations(x, y, keys)

    assert len(result) == 1
    assert result[0] == pytest.approx(1.0)


def test_per_country_correlations_skips_zero_variance_country():
    x = np.full(10, 5.0)  # constant - correlation undefined
    y = np.arange(10.0)
    keys = _keys([("A", 10)])

    result = per_country_correlations(x, y, keys)

    assert len(result) == 0


def test_per_country_correlations_ignores_nan_rows():
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    keys = _keys([("A", 9)])

    result = per_country_correlations(x, y, keys, min_country_years=8)

    # Only 8 valid (non-NaN) points remain for "A" - right at the threshold.
    assert len(result) == 1
    assert result[0] == pytest.approx(1.0)


def test_summarize_country_spread_reports_median_iqr_and_same_sign_share():
    per_country_r = np.array([0.9, 0.8, -0.1, 0.7, 0.6])
    summary = summarize_country_spread(per_country_r, pooled_r=0.75)

    assert summary["n_countries"] == 5
    assert summary["median_r"] == pytest.approx(0.7)
    q1, q3 = np.percentile(per_country_r, [25, 75])
    assert summary["iqr_r"] == pytest.approx(q3 - q1)
    # 4 of 5 (all but -0.1) share the pooled r's positive sign.
    assert summary["same_sign_share"] == pytest.approx(0.8)


def test_summarize_country_spread_handles_zero_pooled_r():
    summary = summarize_country_spread(np.array([0.1, -0.1]), pooled_r=0.0)
    assert np.isnan(summary["same_sign_share"])


def test_summarize_country_spread_empty_when_no_country_qualifies():
    summary = summarize_country_spread(np.array([]), pooled_r=0.5)
    assert summary["n_countries"] == 0
    assert np.isnan(summary["median_r"])
    assert np.isnan(summary["iqr_r"])
    assert np.isnan(summary["same_sign_share"])


def test_country_spread_table_builds_one_row_per_candidate_in_order():
    rng = np.random.default_rng(1)
    n = 20
    target = rng.uniform(0, 10, size=n)
    candidate_a = target * 2  # perfect positive
    candidate_b = -target * 3  # perfect negative
    matrix = np.column_stack([target, candidate_a, candidate_b])
    keys = _keys([("X", n)])

    table = country_spread_table(
        matrix, target_index=0, candidate_indices=[2, 1], observation_keys=keys,
        pooled_r={1: 1.0, 2: -1.0}, min_country_years=8,
    )

    assert list(table["candidate_index"]) == [2, 1]  # order preserved
    row_b = table.iloc[0]
    assert row_b["median_r"] == pytest.approx(-1.0)
    assert row_b["same_sign_share"] == pytest.approx(1.0)
    row_a = table.iloc[1]
    assert row_a["median_r"] == pytest.approx(1.0)
