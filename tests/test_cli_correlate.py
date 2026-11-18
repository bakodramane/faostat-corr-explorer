from __future__ import annotations

import pandas as pd
import pytest

from faostat_corr import cli
from faostat_corr.storage import correlation_store as correlation_store_module
from faostat_corr.storage.cache import save_area_registry, save_raw
from faostat_corr.storage.registry import build_area_registry

RAW_COLUMNS = [
    "Domain Code",
    "Domain",
    "Area Code",
    "Area",
    "Element Code",
    "Element",
    "Item Code",
    "Item",
    "Year Code",
    "Year",
    "Unit",
    "Value",
]


def _patch_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr("faostat_corr.storage.cache.DATA_DIR", data_dir)
    monkeypatch.setattr("faostat_corr.storage.cache.RAW_DIR", data_dir / "raw")
    monkeypatch.setattr("faostat_corr.storage.cache.REGISTRY_DIR", data_dir / "registry")
    monkeypatch.setattr("faostat_corr.storage.cache.MANIFEST_PATH", data_dir / "manifest.json")
    return data_dir


def _patch_correlation_store_for_cli(monkeypatch, tmp_path):
    """cli.correlate() calls the bare `open_store()` it imported at module
    load time, so a test must patch the *name bound inside faostat_corr.cli*
    (which correlate() actually calls) rather than the correlation_store
    module's own attribute - the classic "from X import Y" gotcha: rebinding
    correlation_store.open_store afterwards would never be seen by code that
    already holds its own reference to the original function object."""
    store_path = tmp_path / "correlations.duckdb"
    real_open_store = correlation_store_module.open_store
    monkeypatch.setattr(cli, "open_store", lambda path=None: real_open_store(store_path))
    return store_path


def _sample_raw() -> pd.DataFrame:
    rows = []
    for area_code, area_label in [("2", "Afghanistan"), ("3", "Albania")]:
        for i, year in enumerate(range(2010, 2018)):
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5510", "Production", "15", "Wheat", str(year), year, "t",
                    100.0 + i * 8,
                ]
            )
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5312", "Area harvested", "15", "Wheat", str(year), year, "ha",
                    50.0 + i * 4,
                ]
            )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _area_codes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "code": ["2", "3"],
            "label": ["Afghanistan", "Albania"],
            "aggregate_type": ["0", "0"],
        }
    )


def _seed(monkeypatch, tmp_path) -> object:
    _patch_data_dir(monkeypatch, tmp_path)
    save_raw("QCL", _sample_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))
    return _patch_correlation_store_for_cli(monkeypatch, tmp_path)


def _run_correlate(**overrides) -> None:
    kwargs = dict(
        domains=["QCL"],
        transform="logdiff",
        method="pearson",
        min_overlap=1,
        min_variable_coverage=0.0,
        exclude_aggregates=False,
        top_k=5,
        block_size=8,
        force=False,
        # _sample_raw's only two variables (wheat area harvested and wheat
        # production) are themselves an identity pair (review item A4), so
        # the default mechanical="exclude" would drop the only pair there is
        # and write zero rows - orthogonal to what these vintage tests check,
        # so pinned to "tag" here rather than reshaping the fixture around it.
        mechanical="tag",
    )
    kwargs.update(overrides)
    cli.correlate(**kwargs)


def _distinct_built_at(store_path) -> str:
    conn = correlation_store_module.open_store(store_path)
    try:
        return conn.execute("SELECT DISTINCT built_at FROM correlations").fetchone()[0]
    finally:
        conn.close()


def test_unchanged_manifest_skips_recompute(monkeypatch, tmp_path):
    """review item C: re-running `correlate` against a cache that hasn't
    moved on must not rebuild - `built_at` stays exactly what the first
    build wrote, not a fresh timestamp."""
    store_path = _seed(monkeypatch, tmp_path)

    _run_correlate()
    first_built_at = _distinct_built_at(store_path)

    _run_correlate()
    second_built_at = _distinct_built_at(store_path)

    assert first_built_at == second_built_at


def test_changed_manifest_triggers_rebuild(monkeypatch, tmp_path):
    """review item C: the finding this fixes - after a `refresh` moves the
    cache manifest on, a stored config whose has_config still matches must
    not keep serving the old build; it should rebuild automatically, without
    needing --force."""
    store_path = _seed(monkeypatch, tmp_path)

    _run_correlate()
    first_built_at = _distinct_built_at(store_path)

    # Simulate `faostat-corr refresh`: the same data re-pulled, which bumps
    # the manifest's pulled_at (and therefore the config's data_vintage)
    # without changing any of the correlate() settings themselves.
    save_raw("QCL", _sample_raw(), source="api")

    _run_correlate()
    second_built_at = _distinct_built_at(store_path)

    assert second_built_at != first_built_at


def test_force_rebuilds_even_with_an_unchanged_manifest(monkeypatch, tmp_path):
    store_path = _seed(monkeypatch, tmp_path)

    _run_correlate()
    first_built_at = _distinct_built_at(store_path)

    _run_correlate(force=True)
    second_built_at = _distinct_built_at(store_path)

    assert second_built_at != first_built_at


def test_data_vintage_recorded_matches_manifest_pulled_at(monkeypatch, tmp_path):
    import json

    from faostat_corr.storage.cache import domain_manifest_entry

    store_path = _seed(monkeypatch, tmp_path)
    _run_correlate()

    conn = correlation_store_module.open_store(store_path)
    stored_vintage = conn.execute(
        "SELECT DISTINCT data_vintage FROM correlations"
    ).fetchone()[0]
    conn.close()

    assert json.loads(stored_vintage) == {"QCL": domain_manifest_entry("QCL")["pulled_at"]}


def test_correlate_applies_year_range_and_narrows_n(monkeypatch, tmp_path):
    """review item B4: a year-scoped build must actually narrow the (area,
    year) grid it correlates over (fewer shared cells -> smaller n), and
    record the scope it used. A different year_from/year_to gives a
    different config_hash, so both builds coexist in the same store."""
    store_path = _seed(monkeypatch, tmp_path)
    _run_correlate()
    # _sample_raw's two areas share identical values every year (no
    # area-specific offset), so cross-year variation is the only source of
    # variance logdiff has to work with - too narrow a window (e.g. 2
    # years, losing the first to logdiff's own prior-year requirement)
    # leaves a single surviving year and collapses to zero variance,
    # dropping the variable entirely. 2012-2016 keeps enough years for a
    # non-degenerate build while still being narrower than the fixture's
    # full 2010-2017 range.
    _run_correlate(year_from=2012, year_to=2016)

    conn = correlation_store_module.open_store(store_path)
    rows = conn.execute("SELECT year_from, year_to, n FROM correlations").fetchdf()
    conn.close()

    unscoped_n = rows.loc[rows["year_from"].isna(), "n"].iloc[0]
    scoped = rows.loc[rows["year_from"] == 2012]
    assert not scoped.empty
    assert scoped["year_to"].iloc[0] == 2016
    assert scoped["n"].iloc[0] < unscoped_n


def test_correlate_applies_area_codes_and_narrows_n(monkeypatch, tmp_path):
    """review item B4: a custom area-code scope (the interim substitute for
    area-group membership, pending verified FAOSTAT source access) must
    actually narrow which areas are correlated over."""
    store_path = _seed(monkeypatch, tmp_path)
    _run_correlate()
    _run_correlate(area_codes=["2"])

    conn = correlation_store_module.open_store(store_path)
    rows = conn.execute("SELECT area_scope, n FROM correlations").fetchdf()
    conn.close()

    unscoped_n = rows.loc[rows["area_scope"].isna(), "n"].iloc[0]
    scoped = rows.loc[rows["area_scope"] == "2"]
    assert not scoped.empty
    assert scoped["n"].iloc[0] < unscoped_n


def _sample_raw_with_flags(estimated_years: set[int]) -> pd.DataFrame:
    raw = _sample_raw()
    raw["Flag"] = raw["Year"].apply(lambda year: "E" if year in estimated_years else "A")
    return raw


def test_correlate_applies_flag_filter_and_narrows_n(monkeypatch, tmp_path):
    """review item A1: a flag_filter narrower than "all" must actually
    narrow the cells correlated over, and record the flag_filter used - a
    different flag_filter gives a different config_hash, so both builds
    coexist in the same store, the same pattern as year_from/area_codes."""
    _patch_data_dir(monkeypatch, tmp_path)
    save_raw("QCL", _sample_raw_with_flags(estimated_years={2012, 2013, 2014}), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))
    store_path = _patch_correlation_store_for_cli(monkeypatch, tmp_path)

    _run_correlate()
    _run_correlate(flag_filter="official_only")

    conn = correlation_store_module.open_store(store_path)
    rows = conn.execute("SELECT flag_filter, n FROM correlations").fetchdf()
    conn.close()

    unscoped_n = rows.loc[rows["flag_filter"] == "all", "n"].iloc[0]
    scoped = rows.loc[rows["flag_filter"] == "official_only"]
    assert not scoped.empty
    assert scoped["n"].iloc[0] < unscoped_n


def test_correlate_via_main_resolves_area_group_to_narrowed_area_codes(monkeypatch, tmp_path):
    """review item B4 (closing the area-*group* gap): `--area-group-file`
    plus `--area-group` on the `correlate` subcommand must resolve to the
    group's member area codes and narrow the build the same way
    `--areas-file` already does - _sample_raw's two areas are "2"
    (Afghanistan) and "3" (Albania); scoping to a group containing only "2"
    must narrow n exactly like test_correlate_applies_area_codes_and_narrows_n
    does for a plain area-code CSV."""
    store_path = _seed(monkeypatch, tmp_path)
    cli.main(
        [
            "correlate",
            "--domain", "QCL",
            "--transform", "logdiff",
            "--method", "pearson",
            "--min-overlap", "1",
            "--min-variable-coverage", "0",
            "--include-aggregates",
            "--top-k", "5",
            "--block-size", "8",
            "--mechanical", "tag",
        ]
    )
    group_csv = tmp_path / "country_groups.csv"
    group_csv.write_text(
        '"Country Group Code","Country Group","Country Code","Country","ISO2","ISO3"\n'
        '5100,"Test Region",2,"Afghanistan","AF","AFG"\n'
    )
    cli.main(
        [
            "correlate",
            "--domain", "QCL",
            "--transform", "logdiff",
            "--method", "pearson",
            "--min-overlap", "1",
            "--min-variable-coverage", "0",
            "--include-aggregates",
            "--top-k", "5",
            "--block-size", "8",
            "--mechanical", "tag",
            "--area-group-file", str(group_csv),
            "--area-group", "Test Region",
        ]
    )

    conn = correlation_store_module.open_store(store_path)
    rows = conn.execute("SELECT area_scope, n FROM correlations").fetchdf()
    conn.close()

    unscoped_n = rows.loc[rows["area_scope"].isna(), "n"].iloc[0]
    scoped = rows.loc[rows["area_scope"] == "2"]
    assert not scoped.empty
    assert scoped["n"].iloc[0] < unscoped_n


def test_correlate_via_main_rejects_areas_file_and_area_group_together(monkeypatch, tmp_path):
    _seed(monkeypatch, tmp_path)
    group_csv = tmp_path / "country_groups.csv"
    group_csv.write_text(
        '"Country Group Code","Country Group","Country Code","Country","ISO2","ISO3"\n'
        '5100,"Test Region",2,"Afghanistan","AF","AFG"\n'
    )
    areas_csv = tmp_path / "areas.csv"
    areas_csv.write_text("Area Code\n2\n")

    with pytest.raises(SystemExit):
        cli.main(
            [
                "correlate",
                "--domain", "QCL",
                "--areas-file", str(areas_csv),
                "--area-group-file", str(group_csv),
                "--area-group", "Test Region",
            ]
        )


def test_mechanical_setting_recorded_on_stored_rows(monkeypatch, tmp_path):
    """review item B6, v0.3.0: mechanical is part of compute_config_hash but
    wasn't itself persisted before this - correlate() must write the
    mechanical mode it actually ran with, not leave it NULL."""
    store_path = _seed(monkeypatch, tmp_path)
    _run_correlate(mechanical="tag")

    conn = correlation_store_module.open_store(store_path)
    stored_mechanical = conn.execute(
        "SELECT DISTINCT mechanical FROM correlations"
    ).fetchone()[0]
    conn.close()

    assert stored_mechanical == "tag"


def test_export_store_writes_parquet_via_cli_function(monkeypatch, tmp_path):
    """review item B7: cli.export_store() (the `export-store` subcommand's
    implementation) must reach the same store the rest of this test module
    patches to - storage.correlation_store.export_store_to_parquet's own
    unit tests cover the parquet-writing maths."""
    _seed(monkeypatch, tmp_path)
    _run_correlate()

    out_path = tmp_path / "export" / "store.parquet"
    cli.export_store(out=str(out_path))

    assert out_path.exists()
    exported = pd.read_parquet(out_path)
    assert len(exported) > 0


def test_export_store_via_main_argv_with_config_hash_filter(monkeypatch, tmp_path):
    store_path = _seed(monkeypatch, tmp_path)
    _run_correlate()

    conn = correlation_store_module.open_store(store_path)
    config_hash = conn.execute("SELECT DISTINCT config_hash FROM correlations").fetchone()[0]
    conn.close()

    out_path = tmp_path / "store.parquet"
    cli.main(["export-store", "--out", str(out_path), "--config-hash", config_hash])

    exported = pd.read_parquet(out_path)
    assert set(exported["config_hash"]) == {config_hash}


@pytest.mark.parametrize("command", ["build", "refresh", "correlate"])
def test_omitted_domain_defaults_to_world_census_of_agriculture(monkeypatch, command):
    """Every command's --domain falls back to DEFAULT_DOMAIN (WCAD) when
    omitted, so the CLI and the dashboard agree on the default domain."""
    from faostat_corr.storage.cache import DEFAULT_DOMAIN

    captured = {}

    def fake(domains, *args, **kwargs):
        captured["domains"] = domains

    def fake_correlate(**kwargs):
        captured["domains"] = kwargs["domains"]

    monkeypatch.setattr(cli, "build", fake)
    monkeypatch.setattr(cli, "refresh", fake)
    monkeypatch.setattr(cli, "correlate", fake_correlate)

    cli.main([command])

    assert DEFAULT_DOMAIN == "WCAD"
    assert captured["domains"] == [DEFAULT_DOMAIN]


# --- atomic builds (reliability) -------------------------------------------


def _multi_domain_raw(domain: str, elements: list[str], seed: int) -> pd.DataFrame:
    """A synthetic QCL- or TCL-like domain with several variables, so that a
    small block_size streams several blocks."""
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = []
    for area_code in range(1, 9):
        base = rng.normal(size=len(elements))
        for year in range(2000, 2012):
            for j, element in enumerate(elements):
                value = 100 + 5 * base[j] * (year - 2000) + rng.normal() * 3 + area_code
                rows.append(
                    [
                        domain, domain, str(area_code), f"Area {area_code}",
                        element, f"Element {element}", "15", "Wheat", str(year), year, "t",
                        value,
                    ]
                )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _seed_two_domains(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    area_codes = pd.DataFrame(
        {
            "code": [str(i) for i in range(1, 9)],
            "label": [f"Area {i}" for i in range(1, 9)],
            "aggregate_type": ["0"] * 8,
        }
    )
    for domain, elements, seed in (
        ("QCL", ["5510", "5312", "5320", "5419"], 1),
        ("TCL", ["5610", "5622", "5910"], 2),
    ):
        save_raw(domain, _multi_domain_raw(domain, elements, seed), source="api")
        save_area_registry(domain, build_area_registry(area_codes))
    return _patch_correlation_store_for_cli(monkeypatch, tmp_path)


def _stored(store_path, config_hash=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows, completion records) as they are on disk, via a fresh connection."""
    conn = correlation_store_module.open_store(store_path)
    try:
        where = "" if config_hash is None else f" WHERE config_hash = '{config_hash}'"
        rows = conn.execute(
            f"SELECT * FROM correlations{where} ORDER BY config_hash, var_a, var_b"
        ).fetchdf()
        builds = conn.execute(
            f"SELECT * FROM correlation_builds{where} ORDER BY config_hash"
        ).fetchdf()
        return rows, builds
    finally:
        conn.close()


def _run_two_domain(**overrides) -> None:
    kwargs = dict(domains=["QCL", "TCL"], block_size=2, top_k=50, min_overlap=5, mechanical="exclude")
    kwargs.update(overrides)
    _run_correlate(**kwargs)


class _Interrupted(RuntimeError):
    pass


def _fail_after_first_block(monkeypatch):
    """Let exactly one block be persisted, then fail the build."""
    real_write = cli.write_topk_block
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        written = real_write(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 1:
            raise _Interrupted("simulated interruption after the first persisted block")
        return written

    monkeypatch.setattr(cli, "write_topk_block", flaky)
    return calls


def _config_hash_of(store_path) -> str:
    rows, _ = _stored(store_path)
    return rows["config_hash"].iloc[0]


def test_interrupted_initial_build_leaves_nothing_and_retries_to_the_full_result(monkeypatch, tmp_path):
    """The reproduced failure: an interruption after the first persisted
    block used to leave a partial config that a normal retry then skipped
    (the vintage matched). Now the whole build rolls back, and the retry
    produces the same rows an uninterrupted build does."""
    store_path = _seed_two_domains(monkeypatch, tmp_path)

    # Reference: what an uninterrupted build writes.
    _run_two_domain()
    reference_rows, reference_builds = _stored(store_path)
    assert len(reference_rows) > 10
    assert reference_builds["row_count"].iloc[0] == len(reference_rows)
    store_path.unlink()

    real_write = cli.write_topk_block
    calls = _fail_after_first_block(monkeypatch)
    with pytest.raises(_Interrupted):
        _run_two_domain()
    assert calls["n"] == 1

    rows, builds = _stored(store_path)
    assert rows.empty and builds.empty

    monkeypatch.setattr(cli, "write_topk_block", real_write)
    _run_two_domain()
    rows, builds = _stored(store_path)
    assert len(rows) == len(reference_rows)
    pd.testing.assert_frame_equal(
        rows.drop(columns=["built_at"]), reference_rows.drop(columns=["built_at"])
    )
    assert builds["row_count"].iloc[0] == len(rows)


def test_interrupted_forced_rebuild_keeps_the_previous_rows_and_provenance(monkeypatch, tmp_path):
    store_path = _seed_two_domains(monkeypatch, tmp_path)
    _run_two_domain()
    before_rows, before_builds = _stored(store_path)

    _fail_after_first_block(monkeypatch)
    with pytest.raises(_Interrupted):
        _run_two_domain(force=True)

    after_rows, after_builds = _stored(store_path)
    pd.testing.assert_frame_equal(after_rows, before_rows)  # includes built_at, vintage, package_version
    pd.testing.assert_frame_equal(after_builds, before_builds)


def test_interrupted_rebuild_after_a_changed_vintage_keeps_the_old_build(monkeypatch, tmp_path):
    store_path = _seed_two_domains(monkeypatch, tmp_path)
    _run_two_domain()
    before_rows, before_builds = _stored(store_path)

    save_raw("QCL", _multi_domain_raw("QCL", ["5510", "5312", "5320", "5419"], 1), source="api")
    _fail_after_first_block(monkeypatch)
    with pytest.raises(_Interrupted):
        _run_two_domain()

    after_rows, after_builds = _stored(store_path)
    pd.testing.assert_frame_equal(after_rows, before_rows)
    pd.testing.assert_frame_equal(after_builds, before_builds)


def test_changed_vintage_replaces_the_build_and_updates_the_record(monkeypatch, tmp_path):
    store_path = _seed_two_domains(monkeypatch, tmp_path)
    _run_two_domain()
    _, first = _stored(store_path)

    save_raw("QCL", _multi_domain_raw("QCL", ["5510", "5312", "5320", "5419"], 1), source="api")
    _run_two_domain()
    rows, second = _stored(store_path)

    assert len(second) == 1  # replaced, not appended
    assert second["data_vintage"].iloc[0] != first["data_vintage"].iloc[0]
    assert set(rows["data_vintage"]) == {second["data_vintage"].iloc[0]}
    assert second["row_count"].iloc[0] == len(rows)


def test_a_second_config_is_untouched_by_a_forced_rebuild_or_a_failed_one(monkeypatch, tmp_path):
    store_path = _seed_two_domains(monkeypatch, tmp_path)
    _run_two_domain()
    _run_two_domain(transform="levels")
    all_rows, all_builds = _stored(store_path)
    assert len(all_builds) == 2
    # The forced rebuilds below target the default (logdiff) config; "other" is the levels one.
    transforms = all_rows.groupby("config_hash")["transform"].first()
    first_hash = transforms[transforms == "logdiff"].index[0]
    other_hash = transforms[transforms == "levels"].index[0]
    other_before, other_build_before = _stored(store_path, other_hash)
    first_before, _ = _stored(store_path, first_hash)

    # A failed forced rebuild of one config leaves both configs as they were.
    real_write = cli.write_topk_block
    _fail_after_first_block(monkeypatch)
    with pytest.raises(_Interrupted):
        _run_two_domain(force=True)
    rows_after_failure, builds_after_failure = _stored(store_path)
    pd.testing.assert_frame_equal(rows_after_failure, all_rows)
    pd.testing.assert_frame_equal(builds_after_failure, all_builds)

    # A successful forced rebuild replaces only its own config.
    monkeypatch.setattr(cli, "write_topk_block", real_write)
    _run_two_domain(force=True)
    other_after, other_build_after = _stored(store_path, other_hash)
    pd.testing.assert_frame_equal(other_after, other_before)
    pd.testing.assert_frame_equal(other_build_after, other_build_before)
    first_after, _ = _stored(store_path, first_hash)
    assert len(first_after) == len(first_before)
    assert set(first_after["built_at"]) != set(first_before["built_at"])


def test_empty_build_is_recorded_complete_and_skipped_on_an_unchanged_retry(monkeypatch, tmp_path):
    """A successful build that yields zero rows used to look absent and was
    recomputed every time. Its completion record makes it a finished build."""
    store_path = _seed(monkeypatch, tmp_path)
    # _sample_raw's two variables are an identity pair, which mechanical="exclude"
    # drops, so this build legitimately stores nothing.
    _run_correlate(mechanical="exclude")
    rows, builds = _stored(store_path)
    assert rows.empty
    assert builds["row_count"].tolist() == [0]
    built_at = builds["built_at"].iloc[0]

    _run_correlate(mechanical="exclude")
    _, builds_again = _stored(store_path)
    assert builds_again["built_at"].tolist() == [built_at]  # skipped, not rebuilt

    # ...and it is still rebuilt when the cache moves on.
    save_raw("QCL", _sample_raw(), source="api")
    _run_correlate(mechanical="exclude")
    _, builds_refreshed = _stored(store_path)
    assert builds_refreshed["built_at"].iloc[0] != built_at
    assert len(builds_refreshed) == 1


def test_store_is_closed_after_a_skip_a_success_and_a_failure(monkeypatch, tmp_path):
    import duckdb

    store_path = _seed_two_domains(monkeypatch, tmp_path)
    opened = []
    real_open = cli.open_store

    def tracking_open(*args, **kwargs):
        conn = real_open(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(cli, "open_store", tracking_open)

    def assert_closed():
        assert opened, "correlate should have opened the store"
        with pytest.raises(duckdb.ConnectionException):
            opened[-1].execute("SELECT 1")

    _run_two_domain()
    assert_closed()
    _run_two_domain()  # skip
    assert_closed()
    _fail_after_first_block(monkeypatch)
    with pytest.raises(_Interrupted):
        _run_two_domain(force=True)
    assert_closed()
    assert store_path.exists()


def test_legacy_build_without_completion_record_is_used_and_force_repairs_it(monkeypatch, tmp_path):
    store_path = _seed_two_domains(monkeypatch, tmp_path)
    _run_two_domain()
    full_rows, builds = _stored(store_path)
    config_hash = builds["config_hash"].iloc[0]

    # Make it look like a store from before completion records, with a partial
    # build: some rows survive, no record exists.
    conn = correlation_store_module.open_store(store_path)
    conn.execute("DELETE FROM correlation_builds")
    conn.execute(
        "DELETE FROM correlations WHERE rowid IN (SELECT rowid FROM correlations ORDER BY var_a, var_b LIMIT 5)"
    )
    conn.close()
    partial_rows, no_builds = _stored(store_path)
    assert no_builds.empty and 0 < len(partial_rows) < len(full_rows)

    _run_two_domain()  # readable and used as-is: nothing changes without --force
    unchanged_rows, still_no_builds = _stored(store_path)
    pd.testing.assert_frame_equal(unchanged_rows, partial_rows)
    assert still_no_builds.empty

    _run_two_domain(force=True)
    repaired_rows, repaired_builds = _stored(store_path)
    assert len(repaired_rows) == len(full_rows)
    assert repaired_builds["config_hash"].tolist() == [config_hash]
    assert repaired_builds["row_count"].iloc[0] == len(full_rows)
