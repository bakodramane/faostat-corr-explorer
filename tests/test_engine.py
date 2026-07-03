from __future__ import annotations

import numpy as np

from faostat_corr.engine.correlate import correlate_one_vs_all, masked_pearson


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


def test_correlate_one_vs_all_matches_full_matrix():
    rng = np.random.default_rng(7)
    matrix = rng.normal(size=(60, 5)).astype(np.float32)
    matrix[rng.random(matrix.shape) < 0.2] = np.nan

    r_full, n_full = masked_pearson(matrix, min_overlap=1)
    r_vec, n_vec = correlate_one_vs_all(matrix, target_index=2, min_overlap=1)

    np.testing.assert_allclose(r_vec, r_full[2, :], atol=1e-4)
    np.testing.assert_array_equal(n_vec, n_full[2, :])
