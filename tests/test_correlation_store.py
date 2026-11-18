from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from faostat_corr.storage.correlation_store import (
    atomic_build,
    clear_config,
    compute_config_hash,
    config_status,
    correlates_of,
    export_store_to_parquet,
    get_config_data_vintage,
    has_config,
    leaderboard,
    list_configs,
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
    # v0.2.0/v0.3.0 additions (review items A2/A4/C/B6): a legacy row was
    # never winsorized, never classified, and has no build metadata at all -
    # NULL throughout, same treatment as the original two provenance
    # columns, rather than a guessed default.
    for column in (
        "winsorize", "relationship", "data_vintage", "package_version", "built_at", "mechanical",
    ):
        assert pd.isna(rows.iloc[0][column])

    # A legacy store must also still support list_configs (architecture.md
    # §6.4's config picker) despite the missing columns.
    configs = list_configs(conn)
    assert len(configs) == 1
    assert configs.iloc[0]["config_hash"] == "legacyhash"

    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash="freshhash",
        exclude_aggregates=False,
        min_variable_coverage=0.25,
        winsorize=0.01,
        data_vintage='{"QCL": "2026-01-01T00:00:00+00:00"}',
        package_version="0.2.0",
        built_at="2026-01-01T00:00:00+00:00",
        mechanical="exclude",
    )
    fresh_rows = conn.execute(
        "SELECT * FROM correlations WHERE config_hash = 'freshhash'"
    ).fetchdf()
    assert (fresh_rows["exclude_aggregates"] == False).all()  # noqa: E712
    assert (fresh_rows["min_variable_coverage"] == 0.25).all()
    assert (fresh_rows["winsorize"] == 0.01).all()
    assert (fresh_rows["relationship"] == "none").all()
    assert (fresh_rows["package_version"] == "0.2.0").all()
    assert (fresh_rows["mechanical"] == "exclude").all()

    # The now-two-config store (one legacy, one fresh) still lists both.
    assert set(list_configs(conn)["config_hash"]) == {"legacyhash", "freshhash"}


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


def _collinear_block(n: int) -> pd.DataFrame:
    """A perfectly collinear pair (r == 1.0 on any support), so only n
    distinguishes one build from another - the exact shape of the milestone-3
    cross-check failure, where 5320:995 vs 5320:979 read n=12629 from an
    aggregates-included build and n=10581 from an aggregates-excluded one."""
    return pd.DataFrame(
        {
            "var_a": [("QCL", "5320", "995")],
            "var_b": [("QCL", "5320", "979")],
            "r": [1.0],
            "n": [n],
        }
    )


def _store_with_two_configs(tmp_path) -> duckdb.DuckDBPyConnection:
    """Same collinear pair written under two builds: aggregates included (more
    (area, year) cells -> larger n) and excluded (fewer cells -> smaller n)."""
    conn = open_store(tmp_path / "corr.duckdb")
    write_topk_block(
        conn,
        _collinear_block(12629),
        method="pearson",
        transform="growth",
        config_hash="aggincluded",
        exclude_aggregates=False,
        min_variable_coverage=0.0,
    )
    write_topk_block(
        conn,
        _collinear_block(10581),
        method="pearson",
        transform="growth",
        config_hash="aggexcluded",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
    )
    return conn


def test_leaderboard_without_config_filter_shows_pair_under_both_builds(tmp_path):
    """Documents *why* the config filter is needed: unfiltered, a two-build
    store lists the same pair once per build, with two different n a viewer
    cannot disambiguate. This is the user-facing half of the milestone-3 bug."""
    conn = _store_with_two_configs(tmp_path)
    board = leaderboard(conn)
    assert len(board) == 2
    assert set(board["n"]) == {10581, 12629}


def test_leaderboard_config_hash_returns_single_build(tmp_path):
    conn = _store_with_two_configs(tmp_path)
    assert list(leaderboard(conn, config_hash="aggexcluded")["n"]) == [10581]
    assert list(leaderboard(conn, config_hash="aggincluded")["n"]) == [12629]


def test_leaderboard_exclude_aggregates_returns_single_build(tmp_path):
    conn = _store_with_two_configs(tmp_path)
    assert list(leaderboard(conn, exclude_aggregates=True)["n"]) == [10581]
    assert list(leaderboard(conn, exclude_aggregates=False)["n"]) == [12629]


def test_correlates_of_config_hash_returns_single_build(tmp_path):
    conn = _store_with_two_configs(tmp_path)
    var = ("QCL", "5320", "995")
    assert list(correlates_of(conn, var, config_hash="aggexcluded")["n"]) == [10581]
    assert list(correlates_of(conn, var, config_hash="aggincluded")["n"]) == [12629]


def test_correlates_of_exclude_aggregates_returns_single_build(tmp_path):
    conn = _store_with_two_configs(tmp_path)
    var = ("QCL", "5320", "995")
    assert list(correlates_of(conn, var, exclude_aggregates=True)["n"]) == [10581]
    assert list(correlates_of(conn, var, exclude_aggregates=False)["n"]) == [12629]


def test_list_configs_reports_each_build_once(tmp_path):
    conn = _store_with_two_configs(tmp_path)
    configs = list_configs(conn)
    assert set(configs["config_hash"]) == {"aggincluded", "aggexcluded"}
    assert dict(zip(configs["config_hash"], configs["exclude_aggregates"])) == {
        "aggincluded": False,
        "aggexcluded": True,
    }
    assert (configs["rows"] == 1).all()


def test_list_configs_reports_mechanical_setting(tmp_path):
    """review item B6, v0.3.0: mechanical ("exclude"/"tag") is part of
    compute_config_hash but wasn't itself a stored column before this - so
    an export naming only the config_hash couldn't say which mode a build
    used without re-hashing every combination. list_configs must surface it
    like every other build setting."""
    conn = open_store(tmp_path / "corr.duckdb")
    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash="taghash",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        mechanical="tag",
    )
    configs = list_configs(conn)
    assert configs.iloc[0]["mechanical"] == "tag"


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


def test_compute_config_hash_distinguishes_scope_settings():
    """review item B4, v0.4.0: two builds differing only in year_from/
    year_to/area_codes must not collide on the same config_hash - each is a
    genuinely different (area, year) support."""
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
    different_year_from = compute_config_hash(**base, year_from=2000)
    different_year_to = compute_config_hash(**base, year_to=2020)
    different_areas = compute_config_hash(**base, area_codes=["2", "3"])

    assert baseline_hash != different_year_from
    assert baseline_hash != different_year_to
    assert baseline_hash != different_areas
    assert len({baseline_hash, different_year_from, different_year_to, different_areas}) == 4


def test_compute_config_hash_area_codes_order_independent():
    base = dict(
        domains=["QCL"],
        transform="growth",
        method="pearson",
        min_overlap=30,
        min_variable_coverage=0.0,
        exclude_aggregates=True,
        top_k=50,
    )
    assert compute_config_hash(**base, area_codes=["3", "2"]) == compute_config_hash(
        **base, area_codes=["2", "3"]
    )


def test_write_topk_block_stores_year_and_area_scope(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash="scopedhash",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        year_from=2000,
        year_to=2020,
        area_codes=["3", "2"],
    )
    rows = conn.execute("SELECT * FROM correlations").fetchdf()
    assert (rows["year_from"] == 2000).all()
    assert (rows["year_to"] == 2020).all()
    assert (rows["area_scope"] == "2,3").all()  # sorted, comma-joined

    configs = list_configs(conn)
    assert configs.iloc[0]["year_from"] == 2000
    assert configs.iloc[0]["area_scope"] == "2,3"


def test_write_topk_block_leaves_scope_columns_null_when_unset(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash="unscopedhash",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
    )
    rows = conn.execute("SELECT * FROM correlations").fetchdf()
    assert rows["year_from"].isna().all()
    assert rows["year_to"].isna().all()
    assert rows["area_scope"].isna().all()
    assert rows["flag_filter"].isna().all()


def test_compute_config_hash_distinguishes_flag_filter():
    """review item A1, v0.5.0: two builds differing only in flag_filter must
    not collide on the same config_hash, the same reasoning as
    test_compute_config_hash_distinguishes_scope_settings."""
    base = dict(
        domains=["QCL"],
        transform="growth",
        method="pearson",
        min_overlap=30,
        min_variable_coverage=0.0,
        exclude_aggregates=True,
        top_k=50,
    )
    assert compute_config_hash(**base, flag_filter="all") != compute_config_hash(
        **base, flag_filter="official_only"
    )


def test_write_topk_block_stores_flag_filter(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash="flaghash",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        flag_filter="official_only",
    )
    rows = conn.execute("SELECT * FROM correlations").fetchdf()
    assert (rows["flag_filter"] == "official_only").all()

    configs = list_configs(conn)
    assert configs.iloc[0]["flag_filter"] == "official_only"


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


# --- export_store_to_parquet (review item B7) -------------------------------


def test_export_store_to_parquet_writes_all_rows_by_default(tmp_path):
    conn = _store_with_two_configs(tmp_path)
    out_path = tmp_path / "export" / "store.parquet"

    count = export_store_to_parquet(conn, out_path)

    assert count == 2
    assert out_path.exists()
    exported = pd.read_parquet(out_path)
    assert len(exported) == 2
    assert set(exported["config_hash"]) == {"aggincluded", "aggexcluded"}


def test_export_store_to_parquet_filters_by_config_hash(tmp_path):
    conn = _store_with_two_configs(tmp_path)
    out_path = tmp_path / "store.parquet"

    count = export_store_to_parquet(conn, out_path, config_hash="aggexcluded")

    assert count == 1
    exported = pd.read_parquet(out_path)
    assert list(exported["config_hash"]) == ["aggexcluded"]
    assert exported.iloc[0]["n"] == 10581


def test_export_store_to_parquet_creates_missing_parent_directories(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    write_topk_block(
        conn, _sample_block(), method="pearson", transform="growth", config_hash="h1",
        exclude_aggregates=True, min_variable_coverage=0.0,
    )
    out_path = tmp_path / "a" / "b" / "c" / "store.parquet"

    export_store_to_parquet(conn, out_path)

    assert out_path.exists()


def _write(conn, config_hash, **kwargs):
    return write_topk_block(
        conn,
        _sample_block(),
        method="pearson",
        transform="growth",
        config_hash=config_hash,
        exclude_aggregates=False,
        min_variable_coverage=0.0,
        **kwargs,
    )


def test_atomic_build_commits_rows_and_one_completion_record_together(tmp_path):
    path = tmp_path / "corr.duckdb"
    conn = open_store(path)
    with atomic_build(conn, "h1", data_vintage="v1", built_at="t1") as build:
        build.row_count += _write(conn, "h1", data_vintage="v1", built_at="t1")
        build.row_count += _write(conn, "h1", data_vintage="v1", built_at="t1")
    conn.close()

    conn = open_store(path)
    assert config_status(conn, "h1") == "complete"
    record = conn.execute("SELECT config_hash, data_vintage, built_at, row_count FROM correlation_builds").fetchall()
    assert record == [("h1", "v1", "t1", 6)]
    assert conn.execute("SELECT COUNT(*) FROM correlations").fetchone()[0] == 6
    assert get_config_data_vintage(conn, "h1") == "v1"


def test_atomic_build_failure_rolls_back_deletion_inserts_and_record(tmp_path):
    path = tmp_path / "corr.duckdb"
    conn = open_store(path)
    with atomic_build(conn, "h1", data_vintage="old", built_at="t0") as build:
        build.row_count += _write(conn, "h1", data_vintage="old", built_at="t0")
    with atomic_build(conn, "h2", data_vintage="other", built_at="t0") as build:
        build.row_count += _write(conn, "h2", data_vintage="other", built_at="t0")
    before = (
        conn.execute("SELECT * FROM correlations ORDER BY config_hash, var_a, var_b").fetchdf(),
        conn.execute("SELECT * FROM correlation_builds ORDER BY config_hash").fetchdf(),
    )

    with pytest.raises(KeyboardInterrupt):
        with atomic_build(conn, "h1", data_vintage="new", built_at="t1") as build:
            build.row_count += _write(conn, "h1", data_vintage="new", built_at="t1")
            assert conn.execute("SELECT COUNT(*) FROM correlations WHERE config_hash = 'h1'").fetchone()[0] == 3
            raise KeyboardInterrupt

    after = (
        conn.execute("SELECT * FROM correlations ORDER BY config_hash, var_a, var_b").fetchdf(),
        conn.execute("SELECT * FROM correlation_builds ORDER BY config_hash").fetchdf(),
    )
    pd.testing.assert_frame_equal(after[0], before[0])
    pd.testing.assert_frame_equal(after[1], before[1])
    # the connection is usable again, not stuck inside an aborted transaction
    _write(conn, "h3")


def test_empty_atomic_build_is_complete_with_zero_rows(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    assert config_status(conn, "empty") == "absent"
    assert not has_config(conn, "empty")
    with atomic_build(conn, "empty", data_vintage="v", built_at="t"):
        pass
    assert config_status(conn, "empty") == "complete"
    assert has_config(conn, "empty")
    assert get_config_data_vintage(conn, "empty") == "v"
    assert conn.execute("SELECT row_count FROM correlation_builds").fetchone()[0] == 0


def test_clear_config_removes_rows_and_record_for_that_config_only(tmp_path):
    conn = open_store(tmp_path / "corr.duckdb")
    for config in ("a", "b"):
        with atomic_build(conn, config, data_vintage="v", built_at="t") as build:
            build.row_count += _write(conn, config)
    clear_config(conn, "a")
    assert config_status(conn, "a") == "absent"
    assert config_status(conn, "b") == "complete"
    assert conn.execute("SELECT COUNT(*) FROM correlations").fetchone()[0] == 3


def test_legacy_store_without_completion_table_is_readable_and_reported_legacy(tmp_path):
    """A store from before completion records gains an empty table on open;
    its configs are readable and reported "legacy" - rows present, completeness
    unknowable - until a forced rebuild writes the record."""
    path = tmp_path / "legacy.duckdb"
    legacy = duckdb.connect(str(path))
    legacy.execute(
        """
        CREATE TABLE correlations (
            var_a VARCHAR, var_b VARCHAR, r DOUBLE, n BIGINT, method VARCHAR,
            transform VARCHAR, domain_a VARCHAR, domain_b VARCHAR, config_hash VARCHAR,
            exclude_aggregates BOOLEAN, min_variable_coverage DOUBLE, winsorize DOUBLE,
            relationship VARCHAR, data_vintage VARCHAR, package_version VARCHAR,
            built_at VARCHAR, mechanical VARCHAR, year_from BIGINT, year_to BIGINT,
            area_scope VARCHAR, flag_filter VARCHAR
        )
        """
    )
    legacy.execute(
        "INSERT INTO correlations VALUES ('5510:15', '5510:56', 0.5, 100, 'pearson', 'growth', "
        "'QCL', 'QCL', 'oldhash', false, 0.0, 0.0, 'none', 'oldvintage', '0.8.0', 'then', "
        "'exclude', NULL, NULL, NULL, 'all')"
    )
    legacy.close()

    conn = open_store(path)
    assert conn.execute("SELECT COUNT(*) FROM correlation_builds").fetchone()[0] == 0
    assert config_status(conn, "oldhash") == "legacy"
    assert has_config(conn, "oldhash")
    assert get_config_data_vintage(conn, "oldhash") == "oldvintage"
    assert len(leaderboard(conn, config_hash="oldhash")) == 1
    assert list(list_configs(conn)["config_hash"]) == ["oldhash"]

    with atomic_build(conn, "oldhash", data_vintage="newvintage", built_at="now") as build:
        build.row_count += _write(conn, "oldhash", data_vintage="newvintage")
    assert config_status(conn, "oldhash") == "complete"
    assert conn.execute("SELECT COUNT(*) FROM correlations WHERE config_hash = 'oldhash'").fetchone()[0] == 3
