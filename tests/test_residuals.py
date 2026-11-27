from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faostat_corr.engine.residuals import MIN_COUNTRY_POINTS_FOR_OWN_FIT, compute_residuals


def _observation_keys(area: str, n: int) -> list[tuple[str, int]]:
    return [(area, 2000 + i) for i in range(n)]


def test_compute_residuals_flags_a_single_injected_outlier():
    """A clean linear relationship (y = 2x) with one deliberately broken
    point must put that point at the top of the ranking."""
    rng = np.random.default_rng(1)
    n = 40
    x = rng.uniform(1, 10, size=n)
    y = 2.0 * x
    outlier_index = 7
    y[outlier_index] += 50.0  # a large, deliberate break from the line
    keys = _observation_keys("A", n)

    result = compute_residuals(x, y, x, y, keys, min_country_points=1000, seed=0)

    assert not result.empty
    assert result.iloc[0]["year"] == keys[outlier_index][1]
    assert result.iloc[0]["flag"] in {"extreme (|z| >= 5)", "high (|z| >= 3)"}
    # Ranked descending by |standardized_residual|.
    assert (result["standardized_residual"].abs().diff().dropna() <= 0).all()


def test_compute_residuals_returns_at_most_top_n():
    rng = np.random.default_rng(2)
    n = 60
    x = rng.uniform(1, 10, size=n)
    y = 2.0 * x + rng.normal(0, 0.1, size=n)
    keys = _observation_keys("A", n)

    result = compute_residuals(x, y, x, y, keys, min_country_points=1000, top_n=10, seed=0)

    assert len(result) <= 10


def test_compute_residuals_uses_pooled_fit_below_country_threshold():
    """A country with fewer than MIN_COUNTRY_POINTS_FOR_OWN_FIT points must
    be fit against the pooled line, not its own (too-thin-to-trust) one -
    same fallback shape as engine.backtest's models."""
    rng = np.random.default_rng(3)
    # Country "thick": clean y = 2x relationship, plenty of points.
    n_thick = 30
    x_thick = rng.uniform(1, 10, size=n_thick)
    y_thick = 2.0 * x_thick
    # Country "thin": only 3 points (< MIN_COUNTRY_POINTS_FOR_OWN_FIT), with
    # a genuinely different slope (y = 5x) - if fit on its own, its
    # residuals from *its own* line would be ~zero; fit against the pooled
    # (2x) line instead, they should be large.
    assert 3 < MIN_COUNTRY_POINTS_FOR_OWN_FIT
    x_thin = np.array([2.0, 4.0, 6.0])
    y_thin = 5.0 * x_thin

    x = np.concatenate([x_thick, x_thin])
    y = np.concatenate([y_thick, y_thin])
    keys = _observation_keys("thick", n_thick) + _observation_keys("thin", 3)

    result = compute_residuals(x, y, x, y, keys, top_n=50, seed=0)

    thin_rows = result[result["area"] == "thin"]
    assert len(thin_rows) == 3
    # All three "thin" points should show up as large residuals against the
    # pooled line, not near-zero as they would against their own.
    assert (thin_rows["standardized_residual"].abs() > 1).all()


def test_compute_residuals_includes_raw_values_alongside_transformed():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 4.0, 6.0, 8.0, 100.0])  # last point a clear outlier
    x_raw = x * 10  # some different raw-level values, for contrast
    y_raw = y * 10
    keys = _observation_keys("A", 5)

    result = compute_residuals(x, y, x_raw, y_raw, keys, min_country_points=1000, seed=0)

    top = result.iloc[0]
    assert top["x"] == pytest.approx(5.0)
    assert top["y"] == pytest.approx(100.0)
    assert top["x_raw"] == pytest.approx(50.0)
    assert top["y_raw"] == pytest.approx(1000.0)


def test_compute_residuals_drops_rows_where_transformed_values_are_nan():
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    keys = _observation_keys("A", 5)

    result = compute_residuals(x, y, x, y, keys, min_country_points=1000, seed=0)

    assert 2001 not in set(result["year"])  # the NaN row's year, dropped


def test_compute_residuals_empty_on_too_few_points():
    result = compute_residuals(
        np.array([1.0]), np.array([2.0]), np.array([1.0]), np.array([2.0]),
        _observation_keys("A", 1), seed=0,
    )
    assert result.empty
    assert list(result.columns) == [
        "area", "year", "x", "y", "x_raw", "y_raw", "fitted", "residual",
        "standardized_residual", "flag", "severity",
    ]


def test_compute_residuals_empty_on_degenerate_zero_mad():
    """A perfect linear relationship gives residual == 0 everywhere -> a
    zero MAD, which can't standardise anything - must return empty rather
    than divide by zero."""
    x = np.arange(1.0, 21.0)
    y = 3.0 * x + 1.0  # exact line, no noise at all
    keys = _observation_keys("A", 20)

    result = compute_residuals(x, y, x, y, keys, min_country_points=1000, seed=0)

    assert result.empty


def test_compute_residuals_deterministic_under_seed_when_sampling_pairs():
    """Above the Theil-Sen pairwise-enumeration cutoff, the fit samples
    pairs randomly - same seed must give identical results."""
    rng = np.random.default_rng(4)
    n = 700  # n*(n-1)/2 > 200_000 default max_pairs, forcing the sampled path
    x = rng.uniform(1, 10, size=n)
    y = 2.0 * x + rng.normal(0, 0.5, size=n)
    keys = _observation_keys("A", n)

    first = compute_residuals(x, y, x, y, keys, min_country_points=10_000, seed=42)
    second = compute_residuals(x, y, x, y, keys, min_country_points=10_000, seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_pooled_theil_sen_recovers_line_despite_outlier():
    from faostat_corr.engine.residuals import pooled_theil_sen

    x = np.arange(20, dtype=float)
    y = 2.0 * x + 1.0
    y[5] = 500.0
    x[3] = np.nan
    slope, intercept = pooled_theil_sen(x, y)
    assert slope == pytest.approx(2.0)
    assert intercept == pytest.approx(1.0)
    assert np.isnan(pooled_theil_sen([1.0], [2.0])[0])
