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
