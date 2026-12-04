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


# --- reclassify -------------------------------------------------------------


def _store_old_build(store_path) -> None:
    """Rows as an older classifier would have stored them: wheat production
    against wheat area (an identity pair) as "none"; production against an
    unrelated variable from a domain with no cache, at r = 1.0, as "none";
    and a pair the older build flagged that the current rules do not."""
    conn = correlation_store_module.open_store(store_path)
    block = pd.DataFrame(
        {
            "var_a": [("QCL", "5510", "15"), ("QCL", "5510", "15"), ("QCL", "5312", "15")],
            "var_b": [("QCL", "5312", "15"), ("ZZ", "1", "1"), ("ZZ", "2", "2")],
            "r": [0.6, 1.0, 0.4],
            "n": [16, 16, 16],
            "relationship": ["none", "none", "derived_domain"],
        }
    )
    correlation_store_module.write_topk_block(
        conn, block, method="pearson", transform="logdiff", config_hash="oldbuild",
        exclude_aggregates=True, min_variable_coverage=0.0,
    )
    conn.close()


def _stored_relationships(store_path) -> list[str]:
    conn = correlation_store_module.open_store(store_path)
    values = conn.execute(
        "SELECT relationship FROM correlations ORDER BY var_a DESC, var_b DESC"
    ).fetchdf()["relationship"].tolist()
    conn.close()
    return values


def test_reclassify_rewrites_stored_relationships(monkeypatch, tmp_path):
    store_path = _seed(monkeypatch, tmp_path)
    _store_old_build(store_path)

    results = cli.reclassify()

    # Ordered: (5510:15, 5312:15), (5510:15, 1:1), (5312:15, 2:2).
    assert _stored_relationships(store_path) == ["identity", "near_identical", "derived_domain"]
    before, after = results["oldbuild"]
    assert before["none"] == 2 and after.get("none", 0) == 0
    assert after["identity"] == 1 and after["near_identical"] == 1


def test_reclassify_dry_run_writes_nothing_and_replace_unflags(monkeypatch, tmp_path):
    store_path = _seed(monkeypatch, tmp_path)
    _store_old_build(store_path)

    cli.main(["reclassify", "--dry-run"])
    assert _stored_relationships(store_path) == ["none", "none", "derived_domain"]

    cli.main(["reclassify", "--config-hash", "oldbuild", "--replace"])
    assert _stored_relationships(store_path) == ["identity", "near_identical", "none"]


def test_reclassify_unknown_config_exits_with_error(monkeypatch, tmp_path):
    store_path = _seed(monkeypatch, tmp_path)
    _store_old_build(store_path)
    with pytest.raises(SystemExit):
        cli.main(["reclassify", "--config-hash", "nosuchhash"])
    assert _stored_relationships(store_path) == ["none", "none", "derived_domain"]
