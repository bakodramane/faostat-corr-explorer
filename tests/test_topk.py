from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faostat_corr.engine.correlate import correlate_one_vs_all, masked_pearson
from faostat_corr.engine.topk import build_topk_blocks


def _reference_topk(matrix, variables, top_k, min_overlap):
    """Full, small, in-memory pairwise computation's top-K, used as the
    oracle the blocked builder must agree with."""
    r, n = masked_pearson(matrix, min_overlap=min_overlap)
    expected = {}
    for i, source in enumerate(variables):
        row = r[i].copy()
        row[i] = np.nan
        valid = np.flatnonzero(~np.isnan(row))
        ranked = valid[np.argsort(-np.abs(row[valid]))][:top_k]
        expected[source] = {variables[j]: (row[j], n[i, j]) for j in ranked}
    return expected


def test_blocked_topk_matches_full_pairwise_topk_on_reference_matrix():
    rng = np.random.default_rng(11)
    n_vars = 9
    variables = [f"v{i}" for i in range(n_vars)]
    matrix = rng.normal(size=(80, n_vars)).astype(np.float32)
    matrix[rng.random(matrix.shape) < 0.15] = np.nan

    top_k = 3
    block_size = 4  # smaller than n_vars: exercises multiple blocks
    blocks = list(
        build_topk_blocks(
            matrix, variables, top_k=top_k, block_size=block_size, min_overlap=1
        )
    )
    result = pd.concat(blocks, ignore_index=True)

    expected = _reference_topk(matrix, variables, top_k, min_overlap=1)

    for source, correlates in expected.items():
        actual_rows = result[result["var_a"] == source]
        assert set(actual_rows["var_b"]) == set(correlates.keys())
        for _, row in actual_rows.iterrows():
            expected_r, expected_n = correlates[row["var_b"]]
            assert row["n"] == expected_n
            assert abs(row["r"] - expected_r) < 1e-4


def test_blocked_topk_excludes_self_correlation():
    rng = np.random.default_rng(3)
    variables = ["a", "b", "c"]
    matrix = rng.normal(size=(30, 3)).astype(np.float32)

    blocks = list(build_topk_blocks(matrix, variables, top_k=5, block_size=2, min_overlap=1))
    result = pd.concat(blocks, ignore_index=True)

    assert not (result["var_a"] == result["var_b"]).any()


def test_blocked_topk_respects_top_k_limit():
    rng = np.random.default_rng(4)
    n_vars = 20
    variables = list(range(n_vars))
    matrix = rng.normal(size=(60, n_vars)).astype(np.float32)

    blocks = list(build_topk_blocks(matrix, variables, top_k=2, block_size=6, min_overlap=1))
    result = pd.concat(blocks, ignore_index=True)

    counts = result.groupby("var_a").size()
    assert (counts <= 2).all()


def test_correlate_one_vs_all_agrees_with_blocked_topk_for_same_pair():
    # Both paths must agree on r and n for the same variable pair once they
    # share the same (transformed, standardised) matrix, transform, method,
    # and thresholds - this is the property the Home explorer and the
    # leaderboard rely on to be mutually consistent.
    rng = np.random.default_rng(21)
    n_vars = 10
    variables = list(range(n_vars))
    matrix = rng.normal(size=(100, n_vars)).astype(np.float32)
    matrix[rng.random(matrix.shape) < 0.1] = np.nan

    target_index = 3
    r_ova, n_ova = correlate_one_vs_all(matrix, target_index, min_overlap=1)

    blocks = list(
        build_topk_blocks(matrix, variables, top_k=n_vars, block_size=4, min_overlap=1)
    )
    topk_df = pd.concat(blocks, ignore_index=True)
    source_rows = topk_df[topk_df["var_a"] == target_index].set_index("var_b")

    for j in range(n_vars):
        if j == target_index or np.isnan(r_ova[j]):
            continue
        assert j in source_rows.index
        assert source_rows.loc[j, "r"] == pytest.approx(r_ova[j], abs=1e-5)
        assert source_rows.loc[j, "n"] == n_ova[j]
