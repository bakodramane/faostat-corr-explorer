from __future__ import annotations

import duckdb
import pandas as pd

from faostat_corr.storage.correlation_store import (
    clear_config,
    compute_config_hash,
    correlates_of,
    has_config,
    leaderboard,
    open_store,
    write_topk_block,
)


def _sample_block() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "var_a": [("QCL", "5510", "15"), ("QCL", "5510", "15"), ("QCL", "5510", "56")],
            "var_b": [("QCL", "5510", "56"), ("RL", "5110", "15"), ("QCL", "5510", "15")],
            "r": [0.9, -0.8, 0.9],
            "n": [100, 40, 100],
        }
    )


def test_round_trip_write_then_query_returns_expected_rows(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash="abc123",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
    )

    all_rows = conn.execute("SELECT * FROM correlations").fetchdf()
    assert len(all_rows) == 3
    assert set(all_rows["domain_a"]) == {"QCL"}
    assert set(all_rows["domain_b"]) == {"QCL", "RL"}
    assert all(all_rows["exclude_aggregates"])
    assert (all_rows["min_variable_coverage"] == 0.0).all()


def test_open_store_migrates_legacy_table_missing_provenance_columns(tmp_path):
    path = tmp_path / "legacy.duckdb"
    legacy_conn = duckdb.connect(str(path))
    legacy_conn.execute(
        """
        CREATE TABLE correlations (
            var_a VARCHAR, var_b VARCHAR, r DOUBLE, n BIGINT,
            method VARCHAR, transform VARCHAR, domain_a VARCHAR,
            domain_b VARCHAR, config_hash VARCHAR
        )
        """
    )
    legacy_conn.execute(
        "INSERT INTO correlations VALUES "
        "('5510:15', '5510:56', 0.5, 100, 'pearson', 'growth', 'QCL', 'QCL', 'legacyhash')"
    )
    legacy_conn.close()

    conn = open_store(path)
    rows = conn.execute("SELECT * FROM correlations").fetchdf()
    assert len(rows) == 1
    assert rows.iloc[0]["exclude_aggregates"] is None or pd.isna(rows.iloc[0]["exclude_aggregates"])
    assert pd.isna(rows.iloc[0]["min_variable_coverage"])

    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash="freshhash",
        exclude_aggregates=False,
        min_variable_coverage=0.25,
    )
    fresh_rows = conn.execute(
        "SELECT * FROM correlations WHERE config_hash = 'freshhash'"
    ).fetchdf()
    assert (fresh_rows["exclude_aggregates"] == False).all()  # noqa: E712
    assert (fresh_rows["min_variable_coverage"] == 0.25).all()


def test_correlates_of_filters_by_variable_domain_and_min_overlap(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash="abc123",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
    )

    result = correlates_of(conn, ("QCL", "5510", "15"), min_overlap=50)

    assert len(result) == 1
    assert result.iloc[0]["var_b"] == "5510:56"
    assert result.iloc[0]["r"] == 0.9


def test_correlates_of_sorts_by_abs_r_by_default(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash="abc123",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
    )

    result = correlates_of(conn, ("QCL", "5510", "15"), min_overlap=0, sort_by="abs_r")

    assert list(result["r"]) == [0.9, -0.8]


def test_leaderboard_filters_by_domain_and_method(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash="abc123",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
    )

    board = leaderboard(conn, domain_b="RL", method="pearson")

    assert len(board) == 1
    assert board.iloc[0]["domain_b"] == "RL"


def test_has_config_and_clear_config_round_trip(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    config_hash = compute_config_hash(
        domains=["QCL"],
        transform="growth",
        method="pearson",
        min_overlap=30,
        min_variable_coverage=0.0,
        exclude_aggregates=True,
        top_k=50,
    )
    assert not has_config(conn, config_hash)

    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash=config_hash,
        exclude_aggregates=True,
        min_variable_coverage=0.0,
    )
    assert has_config(conn, config_hash)

    clear_config(conn, config_hash)
    assert not has_config(conn, config_hash)


def test_compute_config_hash_is_stable_and_order_independent_for_domains():
    hash_a = compute_config_hash(
        domains=["QCL", "RL"],
        transform="growth",
        method="pearson",
        min_overlap=30,
        min_variable_coverage=0.0,
        exclude_aggregates=True,
        top_k=50,
    )
    hash_b = compute_config_hash(
        domains=["RL", "QCL"],
        transform="growth",
        method="pearson",
        min_overlap=30,
        min_variable_coverage=0.0,
        exclude_aggregates=True,
        top_k=50,
    )
    hash_c = compute_config_hash(
        domains=["QCL"],
        transform="growth",
        method="pearson",
        min_overlap=30,
        min_variable_coverage=0.0,
        exclude_aggregates=True,
        top_k=50,
    )

    assert hash_a == hash_b
    assert hash_a != hash_c


def test_compute_config_hash_distinguishes_aggregate_and_coverage_settings():
    """Milestone 5 audit (architecture.md §6.4): two builds differing only in
    exclude_aggregates, or only in min_variable_coverage, must not collide on
    the same config_hash - each is a genuinely different (area, year)
    support and therefore a genuinely different build, not a cosmetic
    variant of the same one."""
    base = dict(
        domains=["QCL"],
        transform="growth",
        method="pearson",
        min_overlap=30,
        min_variable_coverage=0.0,
        exclude_aggregates=True,
        top_k=50,
    )

    baseline_hash = compute_config_hash(**base)
    different_aggregates_hash = compute_config_hash(**{**base, "exclude_aggregates": False})
    different_coverage_hash = compute_config_hash(**{**base, "min_variable_coverage": 0.5})

    assert baseline_hash != different_aggregates_hash
    assert baseline_hash != different_coverage_hash
    assert different_aggregates_hash != different_coverage_hash
