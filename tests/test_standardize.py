from __future__ import annotations

import numpy as np

from faostat_corr.engine.correlate import correlate_one_vs_all, masked_pearson
from faostat_corr.transform.standardize import standardize_columns

# Real FAOSTAT production levels reach 1e8-1e9; this is the scale that
# originally overflowed float32 in the n*Sxy - Sx*Sy form.
OVERFLOW_SCALE = 5e8


def test_standardization_preserves_pearson_r_at_overflow_scale():
    rng = np.random.default_rng(0)
    variables = ["a", "b", "c"]
    base = rng.normal(size=(2_000, len(variables))).astype(np.float32)
    # Scale each column up to production-level magnitude and add a large
    # positive offset, i.e. a positive affine transform Pearson r must be
    # invariant to.
    raw = (base * OVERFLOW_SCALE + OVERFLOW_SCALE * 3).astype(np.float32)

    expected = np.corrcoef(base, rowvar=False)

    standardized, kept = standardize_columns(raw, variables)
    assert kept == variables

    r, n = masked_pearson(standardized, min_overlap=1)

    assert np.all(np.isfinite(r))
    assert np.all(n == 2_000)
    np.testing.assert_allclose(r, expected, atol=1e-3)


def test_raw_levels_at_overflow_scale_silently_break_without_standardization():
    # Documents the bug this fix addresses: correlating raw levels at
    # production scale, unstandardised, does not raise - it silently returns
    # r=0 (or NaN) instead of the true coefficient.
    rng = np.random.default_rng(1)
    col_a = rng.normal(size=2_000)
    col_b = col_a * 0.8 + rng.normal(size=2_000) * 0.2  # strongly correlated by construction
    base = np.column_stack([col_a, col_b]).astype(np.float32)
    raw = (base * OVERFLOW_SCALE + OVERFLOW_SCALE * 3).astype(np.float32)

    expected = np.corrcoef(base, rowvar=False)[0, 1]

    x, mask = raw.copy(), np.ones_like(raw, dtype=np.float32)
    n = mask.T @ mask
    sx = mask.T @ x
    sxx = mask.T @ (x * x)
    sxy = x.T @ x
    with np.errstate(invalid="ignore", divide="ignore"):
        num = n * sxy - sx * sx.T
        den = np.sqrt((n * sxx - sx**2) * (n * sxx.T - (sx.T) ** 2))
        broken_r = num / den

    assert abs(expected) > 0.5
    assert not np.isclose(broken_r[0, 1], expected, atol=0.2)


def test_zero_variance_column_is_dropped_and_logged(caplog):
    matrix = np.array(
        [[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]], dtype=np.float32
    )
    variables = ["varies", "constant"]

    with caplog.at_level("WARNING", logger="faostat_corr.transform.standardize"):
        standardized, kept = standardize_columns(matrix, variables)

    assert kept == ["varies"]
    assert standardized.shape == (4, 1)
    assert not np.any(np.isnan(standardized))
    assert not np.any(np.isinf(standardized))
    assert any("constant" in record.message for record in caplog.records)


def test_all_missing_column_is_dropped_not_nan_or_inf():
    matrix = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]], dtype=np.float32)
    variables = ["ok", "empty"]

    standardized, kept = standardize_columns(matrix, variables)

    assert kept == ["ok"]
    assert not np.any(np.isnan(standardized))
    assert not np.any(np.isinf(standardized))


def test_correlate_one_vs_all_matches_masked_pearson_at_overflow_scale():
    rng = np.random.default_rng(2)
    variables = list(range(6))
    base = rng.normal(size=(500, len(variables))).astype(np.float32)
    base[rng.random(base.shape) < 0.2] = np.nan
    raw = (base * OVERFLOW_SCALE + OVERFLOW_SCALE * 3).astype(np.float32)

    standardized, kept = standardize_columns(raw, variables)

    r_full, n_full = masked_pearson(standardized, min_overlap=1)
    r_vec, n_vec = correlate_one_vs_all(standardized, target_index=2, min_overlap=1)

    np.testing.assert_allclose(r_vec, r_full[2, :], atol=1e-5)
    np.testing.assert_array_equal(n_vec, n_full[2, :])
    assert np.all(np.isfinite(r_full[n_full >= 1]))
