from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faostat_corr.engine.correlate import correlate_one_vs_all, masked_pearson
from faostat_corr.engine.relationships import build_relationship_lookup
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


# --- mechanical relationships (review item A4) -----------------------------

WHEAT_AREA = ("QCL", "5312", "15")
WHEAT_PRODUCTION = ("QCL", "5510", "15")  # identity pair with WHEAT_AREA
MAIZE_PRODUCTION = ("QCL", "5510", "56")  # unrelated to either wheat variable


def _identity_registry() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "variable_id": WHEAT_AREA,
                "domain_code": "QCL",
                "item_code": "15",
                "item": "Wheat",
                "element": "Area harvested",
            },
            {
                "variable_id": WHEAT_PRODUCTION,
                "domain_code": "QCL",
                "item_code": "15",
                "item": "Wheat",
                "element": "Production",
            },
            {
                "variable_id": MAIZE_PRODUCTION,
                "domain_code": "QCL",
                "item_code": "56",
                "item": "Maize",
                "element": "Production",
            },
        ]
    )


def _identity_matrix() -> np.ndarray:
    # Column 0 (wheat area) and column 1 (wheat production, an identity pair
    # with it) are near-perfectly correlated - the strongest relationship in
    # the matrix by construction. Column 2 (maize production, unrelated) is
    # only moderately correlated with column 0, so it is the clear second
    # choice once the identity pair is out of the running.
    rng = np.random.default_rng(29)
    n = 200
    base = rng.normal(size=n)
    col0 = base
    col1 = base + rng.normal(scale=0.01, size=n)  # near-identical to col0
    col2 = base + rng.normal(scale=1.5, size=n)  # a genuinely weaker relationship
    return np.stack([col0, col1, col2], axis=1).astype(np.float32)


def test_mechanical_exclude_drops_identity_pair_and_backfills_next_best():
    matrix = _identity_matrix()
    variables = [WHEAT_AREA, WHEAT_PRODUCTION, MAIZE_PRODUCTION]
    lookup = build_relationship_lookup(_identity_registry())

    blocks = list(
        build_topk_blocks(
            matrix,
            variables,
            top_k=1,
            block_size=3,
            min_overlap=1,
            mechanical="exclude",
            relationship_lookup=lookup,
        )
    )
    result = pd.concat(blocks, ignore_index=True)

    wheat_area_row = result[result["var_a"] == WHEAT_AREA].iloc[0]
    # Without exclusion the top-1 would be WHEAT_PRODUCTION (near-perfectly
    # correlated); excluded, MAIZE_PRODUCTION takes the one available slot.
    assert wheat_area_row["var_b"] == MAIZE_PRODUCTION
    assert wheat_area_row["relationship"] == "none"
    # Every stored row is "none" under exclude mode - nothing else survives.
    assert (result["relationship"] == "none").all()


def test_mechanical_tag_keeps_identity_pair_and_records_its_class():
    matrix = _identity_matrix()
    variables = [WHEAT_AREA, WHEAT_PRODUCTION, MAIZE_PRODUCTION]
    lookup = build_relationship_lookup(_identity_registry())

    blocks = list(
        build_topk_blocks(
            matrix,
            variables,
            top_k=1,
            block_size=3,
            min_overlap=1,
            mechanical="tag",
            relationship_lookup=lookup,
        )
    )
    result = pd.concat(blocks, ignore_index=True)

    wheat_area_row = result[result["var_a"] == WHEAT_AREA].iloc[0]
    assert wheat_area_row["var_b"] == WHEAT_PRODUCTION
    assert wheat_area_row["relationship"] == "identity"

    maize_row = result[result["var_a"] == MAIZE_PRODUCTION].iloc[0]
    assert maize_row["relationship"] == "none"


def test_mechanical_exclude_drops_near_identical_unrelated_pair():
    """Two variables no label rule links, correlated at |r| >= 0.999: the
    near-identical rule keeps them out of each other's top-K."""
    rng = np.random.default_rng(31)
    n = 200
    base = rng.normal(size=n)
    matrix = np.stack(
        [base, -base + rng.normal(scale=1e-4, size=n), base + rng.normal(scale=1.5, size=n)],
        axis=1,
    ).astype(np.float32)
    maize_area = ("QCL", "5312", "56")
    registry = _identity_registry()
    registry.at[0, "variable_id"] = maize_area
    registry.at[0, "item_code"] = "56"
    registry.at[0, "item"] = "Maize"
    lookup = build_relationship_lookup(registry)
    variables = [maize_area, WHEAT_PRODUCTION, MAIZE_PRODUCTION]

    def _top1(mechanical):
        blocks = build_topk_blocks(
            matrix, variables, top_k=1, block_size=3, min_overlap=1,
            mechanical=mechanical, relationship_lookup=lookup,
        )
        result = pd.concat(list(blocks), ignore_index=True)
        return result[result["var_a"] == WHEAT_PRODUCTION].iloc[0]

    tagged = _top1("tag")
    assert tagged["var_b"] == maize_area and tagged["relationship"] == "near_identical"
    excluded = _top1("exclude")
    assert excluded["var_b"] == MAIZE_PRODUCTION and excluded["relationship"] == "none"


def test_no_relationship_lookup_classifies_every_row_as_none():
    """A caller passing no lookup (the default) gets the pre-A4 behaviour
    back exactly, just with an always-"none" relationship column."""
    rng = np.random.default_rng(31)
    variables = ["a", "b", "c"]
    matrix = rng.normal(size=(30, 3)).astype(np.float32)

    blocks = list(build_topk_blocks(matrix, variables, top_k=5, block_size=2, min_overlap=1))
    result = pd.concat(blocks, ignore_index=True)

    assert (result["relationship"] == "none").all()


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
