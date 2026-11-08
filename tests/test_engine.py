from __future__ import annotations

import numpy as np
import pytest

from faostat_corr.engine.correlate import (
    correlate_one_vs_all,
    count_distinct_groups_in_overlap,
    masked_pearson,
    official_share_one_vs_all,
    one_vs_all_ranked,
    overlap_year_range,
)


def _reference_pairwise(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Loop-based pairwise-complete Pearson r and n, used only as a test oracle."""
    n_cols = matrix.shape[1]
    r = np.full((n_cols, n_cols), np.nan, dtype=np.float64)
    n = np.zeros((n_cols, n_cols), dtype=np.int64)
    for i in range(n_cols):
        for j in range(n_cols):
            both = ~np.isnan(matrix[:, i]) & ~np.isnan(matrix[:, j])
            n[i, j] = both.sum()
            if both.sum() >= 2:
                x, y = matrix[both, i], matrix[both, j]
                if x.std() > 0 and y.std() > 0:
                    r[i, j] = np.corrcoef(x, y)[0, 1]
    return r, n


def test_masked_pearson_matches_numpy_corrcoef_on_dense_matrix():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(50, 6)).astype(np.float32)

    r, n = masked_pearson(matrix, min_overlap=1)
    expected = np.corrcoef(matrix, rowvar=False)

    np.testing.assert_allclose(r, expected, atol=1e-4)
    assert np.all(n == 50)


def test_masked_pearson_pairwise_complete_n_and_r_with_injected_nans():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(40, 5)).astype(np.float32)
    matrix[rng.random(matrix.shape) < 0.3] = np.nan

    r, n = masked_pearson(matrix, min_overlap=1)
    expected_r, expected_n = _reference_pairwise(matrix.astype(np.float64))

    np.testing.assert_array_equal(n, expected_n)
    valid = ~np.isnan(expected_r)
    np.testing.assert_allclose(r[valid], expected_r[valid], atol=1e-3)


def test_min_overlap_masks_thin_pairs():
    matrix = np.full((10, 2), np.nan, dtype=np.float32)
    matrix[:5, 0] = np.arange(5)
    matrix[:5, 1] = np.arange(5) * 2

    r, n = masked_pearson(matrix, min_overlap=6)

    assert n[0, 1] == 5
    assert np.isnan(r[0, 1])


def test_float64_accumulation_survives_a_pairwise_subset_far_from_the_global_mean():
    """review item C: standardize_columns fixes each column's *global* mean
    and variance, but a specific pair's pairwise-complete *subset* can still
    sit far from that global mean - here, column B exists only in the half
    of the rows where column A sits near +5000 rather than its own global
    mean of ~0. With n in the thousands, n*Sxy - Sx*Sy then subtracts two
    ~1e14-magnitude float32 sums to recover a signal many orders of
    magnitude smaller, which float32's ~7 significant digits cannot
    represent - float64 accumulation is what keeps this pair's r
    recognisable at all, not just marginally more accurate."""
    rng = np.random.default_rng(42)
    n_overlap = 20_000
    offset = 5000.0

    # Column A: present everywhere. Its two halves sit near +offset and
    # -offset respectively, so its *global* mean is ~0 (as a standardized
    # column's is), but the "shared" half's *local* mean is nowhere near
    # that global mean.
    a_shared = offset + rng.normal(scale=1.0, size=n_overlap).astype(np.float32)
    a_other = -offset + rng.normal(scale=1.0, size=n_overlap).astype(np.float32)
    a = np.concatenate([a_shared, a_other])

    # Column B: present only in the shared half, correlated with A's small
    # residual variation there (never with A's raw level, which is why the
    # true r is modest rather than near +-1).
    b_shared = 0.3 * (a_shared - offset) + rng.normal(scale=1.0, size=n_overlap).astype(np.float32)
    b = np.concatenate([b_shared, np.full(n_overlap, np.nan, dtype=np.float32)])

    matrix = np.stack([a, b], axis=1).astype(np.float32)
    overlap = ~np.isnan(b)
    reference_r = np.corrcoef(a[overlap].astype(np.float64), b[overlap].astype(np.float64))[0, 1]

    r, n = masked_pearson(matrix, min_overlap=1)

    assert n[0, 1] == n_overlap
    assert abs(r[0, 1] - reference_r) < 1e-5


def test_correlate_one_vs_all_matches_full_matrix():
    rng = np.random.default_rng(7)
    matrix = rng.normal(size=(60, 5)).astype(np.float32)
    matrix[rng.random(matrix.shape) < 0.2] = np.nan

    r_full, n_full = masked_pearson(matrix, min_overlap=1)
    r_vec, n_vec = correlate_one_vs_all(matrix, target_index=2, min_overlap=1)

    np.testing.assert_allclose(r_vec, r_full[2, :], atol=1e-4)
    np.testing.assert_array_equal(n_vec, n_full[2, :])


# --- overlap diagnostics (review item A5) -----------------------------------

# target (column 0) present everywhere; candidate (column 1) present only at
# rows 0 (A,2000), 1 (A,2001), 3 (B,2000), 5 (C,2005) - missing at 2 (A,2002)
# and 4 (B,2001). Since the target is present everywhere, the pairwise-
# complete overlap with the candidate is exactly the candidate's own support.
_OBSERVATION_KEYS = [("A", 2000), ("A", 2001), ("A", 2002), ("B", 2000), ("B", 2001), ("C", 2005)]
_TARGET_COLUMN = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
_CANDIDATE_COLUMN = np.array([10.0, 20.0, np.nan, 40.0, np.nan, 60.0], dtype=np.float32)


def test_count_distinct_groups_in_overlap_counts_areas_and_years():
    matrix = np.stack([_TARGET_COLUMN, _CANDIDATE_COLUMN], axis=1)
    areas = [k[0] for k in _OBSERVATION_KEYS]
    years = [k[1] for k in _OBSERVATION_KEYS]

    n_areas = count_distinct_groups_in_overlap(matrix, target_index=0, groups=areas)
    n_years = count_distinct_groups_in_overlap(matrix, target_index=0, groups=years)

    # Candidate column: n_areas = {A, B, C} = 3; n_years = {2000, 2001, 2005} = 3.
    assert n_areas[1] == 3
    assert n_years[1] == 3
    # Target column, against itself: present at all 6 rows, all 3 areas, all
    # 4 distinct years.
    assert n_areas[0] == 3
    assert n_years[0] == 4


def test_count_distinct_groups_in_overlap_is_zero_for_no_overlap():
    matrix = np.array([[1.0, np.nan], [np.nan, 2.0]], dtype=np.float32)
    areas = ["A", "B"]

    n_areas = count_distinct_groups_in_overlap(matrix, target_index=0, groups=areas)

    assert n_areas[1] == 0


def test_overlap_year_range_matches_hand_computation():
    matrix = np.stack([_TARGET_COLUMN, _CANDIDATE_COLUMN], axis=1)
    years = [k[1] for k in _OBSERVATION_KEYS]

    year_min, year_max = overlap_year_range(matrix, target_index=0, years=years)

    assert year_min[1] == 2000
    assert year_max[1] == 2005


def test_overlap_year_range_is_nan_when_no_overlap():
    matrix = np.array([[1.0, np.nan], [np.nan, 2.0]], dtype=np.float32)
    years = [2000, 2001]

    year_min, year_max = overlap_year_range(matrix, target_index=0, years=years)

    assert np.isnan(year_min[1])
    assert np.isnan(year_max[1])


def test_one_vs_all_ranked_includes_overlap_and_significance_columns():
    rng = np.random.default_rng(11)
    n_obs = 200
    matrix = rng.normal(size=(n_obs, 4)).astype(np.float32)
    # Make column 1 genuinely correlated with the target (column 0), so at
    # least one candidate has a real, non-degenerate r for the CI/p-value
    # columns to be meaningfully non-NaN.
    matrix[:, 1] = 0.7 * matrix[:, 0] + rng.normal(scale=0.5, size=n_obs).astype(np.float32)
    areas = [f"A{i % 20}" for i in range(n_obs)]
    years = [2000 + (i % 15) for i in range(n_obs)]
    observation_keys = list(zip(areas, years))
    variables = [0, 1, 2, 3]
    labels = {v: f"var{v}" for v in variables}

    ranked = one_vs_all_ranked(
        matrix, variables, labels, target_index=0, observation_keys=observation_keys, min_overlap=1
    )

    expected_columns = {
        "variable_id", "label", "r", "n", "n_areas", "n_years", "year_min",
        "year_max", "ci_lower", "ci_upper", "p_value", "bh_significant",
    }
    assert expected_columns.issubset(ranked.columns)
    assert 0 not in ranked["variable_id"].to_numpy()  # target's own row dropped
    assert (ranked["n_areas"] <= 20).all()
    assert (ranked["n_years"] <= 15).all()

    # Column 1 (the genuinely correlated one) should have a defined CI and
    # be flagged significant - a real, non-degenerate case, not a vacuous
    # NaN check.
    row = ranked[ranked["variable_id"] == 1].iloc[0]
    assert not np.isnan(row["ci_lower"]) and not np.isnan(row["ci_upper"])
    assert row["ci_lower"] < row["r"] < row["ci_upper"]
    assert bool(row["bh_significant"]) is True


# --- official_share (review item A1) ----------------------------------------


def test_official_share_one_vs_all_all_official_gives_share_one():
    matrix = np.array(
        [[1.0, 2.0, 3.0], [2.0, 3.0, 1.0], [3.0, 1.0, 2.0], [4.0, 4.0, 4.0]], dtype=np.float32
    )
    official = np.ones_like(matrix, dtype=np.float32)

    share = official_share_one_vs_all(matrix, official, target_index=0, min_overlap=1)

    # column 0 is the target itself; columns 1/2 both fully official.
    np.testing.assert_allclose(share[1:], 1.0)


def test_official_share_one_vs_all_reflects_mixed_flags():
    """A candidate column half official, half not (in its overlap with the
    target) should read close to 0.5, not 0 or 1 - the diagnostic review
    item A1 exists for."""
    n = 10
    matrix = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
    official = np.ones_like(matrix, dtype=np.float32)
    # Candidate column (index 1) official for the first half of rows only;
    # target column (index 0) fully official throughout.
    official[n // 2 :, 1] = 0.0

    share = official_share_one_vs_all(matrix, official, target_index=0, min_overlap=1)

    assert share[1] == pytest.approx(0.5)


def test_official_share_one_vs_all_nan_below_min_overlap():
    matrix = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, 5.0]], dtype=np.float32)
    official = np.ones_like(matrix, dtype=np.float32)

    share = official_share_one_vs_all(matrix, official, target_index=0, min_overlap=2)

    assert np.isnan(share[1])  # only 1 shared cell, below min_overlap=2


def test_official_share_one_vs_all_treats_missing_official_data_as_zero():
    """NaN in `official_matrix` (no Flag data for that cell, e.g. a cache
    predating flag tracking) must count as "not official", not be excluded
    from the overlap count entirely - `n` still comes from `matrix`'s own
    presence, unaffected by `official_matrix`."""
    matrix = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]], dtype=np.float32)
    official = np.array([[1.0, np.nan], [1.0, np.nan], [1.0, np.nan]], dtype=np.float32)

    share = official_share_one_vs_all(matrix, official, target_index=0, min_overlap=1)

    assert share[1] == pytest.approx(0.0)


def test_masked_pearson_cross_column_chunking_matches_single_pass():
    """masked_pearson_cross takes `b` a chunk of columns at a time to bound
    memory; the chunk size must not change any coefficient or overlap."""
    import numpy as np

    from faostat_corr.engine.correlate import masked_pearson_cross

    rng = np.random.default_rng(7)
    matrix = rng.standard_normal((400, 37)).astype(np.float32)
    matrix[rng.random(matrix.shape) < 0.4] = np.nan
    block = matrix[:, :5]
    r_whole, n_whole = masked_pearson_cross(block, matrix, min_overlap=10, chunk_bytes=10**9)
    for chunk_columns in (1, 4, 36):
        r, n = masked_pearson_cross(block, matrix, min_overlap=10, chunk_bytes=8 * 400 * chunk_columns)
        np.testing.assert_allclose(r, r_whole, rtol=1e-6, atol=1e-7, equal_nan=True)
        np.testing.assert_array_equal(n, n_whole)
