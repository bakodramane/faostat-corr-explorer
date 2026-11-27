from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from faostat_corr.app.components import (
    config_domains,
    config_label,
    config_summary,
    format_utc_timestamp,
)


def _config(**overrides):
    row = {
        "config_hash": "6d94a954deadbeef",
        "transform": "logdiff",
        "method": "pearson",
        "exclude_aggregates": True,
        "min_variable_coverage": 0.0,
        "winsorize": 0.01,
        "data_vintage": '{"TCL": "2024-01-01", "QCL": "2024-01-02"}',
        "year_from": np.nan,
        "year_to": np.nan,
        "area_scope": None,
        "flag_filter": "all",
        "mechanical": "exclude",
        "built_at": "2024-01-01T00:00:00Z",
        "package_version": "0.9.0",
        "rows": 1234,
    }
    row.update(overrides)
    return row


def test_config_label_default_build_is_compact():
    assert config_label(_config()) == "logdiff · pearson · QCL,TCL (6d94a954)"


def test_config_label_shows_non_default_scope():
    label = config_label(
        _config(year_from=2010, year_to=2023, flag_filter="official_only", area_scope="4,7,22")
    )
    assert label == "logdiff · pearson · QCL,TCL · 2010–2023 · 3 areas · official_only (6d94a954)"


def test_config_label_open_ended_year_and_build_settings():
    label = config_label(
        _config(year_from=2005, exclude_aggregates=False, mechanical="tag", winsorize=0.0)
    )
    assert "2005–any" in label
    assert "aggregates incl." in label
    assert "mechanical=tag" in label
    assert "winsorize=0" in label


def test_config_label_legacy_row_without_provenance():
    label = config_label(_config(data_vintage=None, winsorize=np.nan, mechanical=None, flag_filter=None))
    assert label == "logdiff · pearson · winsorize=? (6d94a954)"


def test_config_domains_handles_missing_and_bad_json():
    assert config_domains(None) == []
    assert config_domains("not json") == []
    assert config_domains('{"B": 1, "A": 2}') == ["A", "B"]


def test_config_summary_lists_every_setting():
    summary = config_summary(_config(year_from=2010))
    assert summary["Domains"] == "QCL, TCL"
    assert summary["Year from"] == "2010"
    assert summary["Year to"] == "any"
    assert summary["Aggregate areas"] == "excluded"
    assert summary["Rows"] == "1,234"


def test_format_utc_timestamp():
    now = datetime(2026, 9, 29, 0, 44, tzinfo=timezone.utc)
    assert format_utc_timestamp("2026-09-28T21:44:09.099966+00:00", now=now) == "2026-09-28 21:44 UTC (3h ago)"
    assert format_utc_timestamp("2026-09-29T00:30:00Z", now=now) == "2026-09-29 00:30 UTC (14m ago)"
    assert format_utc_timestamp("2026-09-20T00:44:00", now=now) == "2026-09-20 00:44 UTC (9d ago)"
    assert format_utc_timestamp("garbage") == "garbage"
    assert format_utc_timestamp(None) == "unknown"


# --- v0.9.0 milestone 2 --------------------------------------------------------

import pandas as pd  # noqa: E402

from faostat_corr.app.components import (  # noqa: E402
    EXPLORER_PRESETS,
    column_config_for,
    domain_freshness_table,
    freshness_summary,
    pair_kpis,
    scope_badge,
)


def test_domain_freshness_table_statuses(monkeypatch):
    now = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
    manifest = {
        "QCL": {"pulled_at": "2026-01-02T10:00:00+00:00", "source": "api", "rows": 100},
        "TCL": {"pulled_at": "2025-12-30T10:00:00+00:00", "source": "bulk", "rows": 50},
    }
    monkeypatch.setattr("faostat_corr.storage.cache.domain_manifest_entry", manifest.get)
    table = domain_freshness_table(["QCL", "TCL", "RL"], now=now)
    assert list(table["Status"]) == ["fresh", "stale", "unknown"]
    assert table.loc[0, "Age (h)"] == 2.0
    assert table.loc[1, "Source"] == "bulk"
    assert freshness_summary(table) == "1 stale · 1 unknown"
    assert freshness_summary(table.iloc[:1]) == "All fresh"


def test_column_config_for_formats_and_overrides():
    config = column_config_for(["r", "year_min", "official_share", "bh_significant", "unknown_col", "method"],
                               {"method": ("text", "Model", "Backtest model.")})
    assert "unknown_col" not in config
    assert config["r"]["type_config"]["format"] == "%.3f"
    assert config["year_min"]["type_config"]["format"] == "%d"
    assert config["official_share"]["type_config"]["type"] == "progress"
    assert config["official_share"]["type_config"]["format"] == "percent"
    assert config["bh_significant"]["type_config"]["type"] == "checkbox"
    assert config["method"]["label"] == "Model"


def test_explorer_presets_never_show_constant_target_missing():
    for columns in EXPLORER_PRESETS.values():
        assert columns[0] == "label"
        assert "target_missing_n" not in columns


def test_scope_badge_names_active_subsetting():
    assert scope_badge(None, None) == "Area & flag subsetting"
    assert scope_badge("All areas", "all") == "Area & flag subsetting"
    assert scope_badge("Custom area-code list", "official_only") == (
        "Area & flag subsetting (custom areas, flags: official_only)"
    )


def test_pair_kpis_from_plotted_points():
    rng = np.random.default_rng(1)
    rows = [(area, year) for area in ("2", "3", "4", "5", "6") for year in range(2000, 2010)]
    x = rng.normal(size=len(rows))
    scatter = pd.DataFrame(
        {
            "area": [a for a, _ in rows],
            "year": [y for _, y in rows],
            "x": x,
            "y": x + rng.normal(scale=0.3, size=len(rows)),
            "x_obs_flag": ["A"] * len(rows),
            "y_obs_flag": ["A"] * 25 + ["E"] * 25,
        }
    )
    kpis = pair_kpis(scatter, np.array([0.8, 0.9, 0.7]), has_flags=True)
    assert kpis["n"] == 50 and kpis["n_areas"] == 5 and kpis["n_years"] == 10
    assert (kpis["year_min"], kpis["year_max"]) == (2000, 2009)
    assert kpis["ci"][0] < kpis["r"] < kpis["ci"][1]
    assert kpis["official_share"] == 0.5
    assert kpis["median_r"] == 0.8
    no_flags = pair_kpis(scatter.drop(columns=["x_obs_flag", "y_obs_flag"]), np.array([]), has_flags=False)
    assert no_flags["official_share"] is None and no_flags["median_r"] is None
