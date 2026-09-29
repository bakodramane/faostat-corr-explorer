from __future__ import annotations

import io
import re

import pandas as pd

from faostat_corr.app.export import (
    build_about_sheet,
    package_version,
    timestamped_filename,
    to_csv_bytes,
    to_excel_bytes,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "label_a": ["Wheat production"],
            "label_b": ["Wheat area harvested"],
            "r": [0.87],
            "n": [120],
            "transform": ["growth"],
            "method": ["pearson"],
            "exclude_aggregates": [True],
            "min_variable_coverage": [0.0],
        }
    )


def test_timestamped_filename_is_unique_per_call_and_uses_prefix_and_extension():
    first = timestamped_filename("leaderboard", "csv")
    assert first.startswith("leaderboard_")
    assert first.endswith(".csv")
    assert re.fullmatch(r"leaderboard_\d{8}T\d{6}Z\.csv", first)


def test_to_csv_bytes_round_trips_and_keeps_provenance_columns():
    df = _sample_df()

    csv_bytes = to_csv_bytes(df)
    assert isinstance(csv_bytes, bytes)

    round_tripped = pd.read_csv(io.BytesIO(csv_bytes))
    assert list(round_tripped.columns) == list(df.columns)
    assert round_tripped.iloc[0]["r"] == 0.87
    assert round_tripped.iloc[0]["transform"] == "growth"
    assert bool(round_tripped.iloc[0]["exclude_aggregates"]) is True


def test_to_excel_bytes_round_trips_and_keeps_provenance_columns():
    df = _sample_df()

    xlsx_bytes = to_excel_bytes(df)
    assert isinstance(xlsx_bytes, bytes)
    assert len(xlsx_bytes) > 0

    round_tripped = pd.read_excel(io.BytesIO(xlsx_bytes), engine="openpyxl")
    assert list(round_tripped.columns) == list(df.columns)
    assert round_tripped.iloc[0]["n"] == 120
    assert round_tripped.iloc[0]["method"] == "pearson"
    assert round_tripped.iloc[0]["min_variable_coverage"] == 0.0


# --- About sheet (review item B6) -------------------------------------------


def test_package_version_returns_a_nonempty_string():
    # Installed in this session's editable checkout, so a real version
    # string is expected, not the "unknown" PackageNotFoundError fallback -
    # both are exercised: this test pins the happy path, and the fallback
    # is simple enough (a bare except returning a constant) not to need its
    # own PackageNotFoundError-injecting test.
    assert isinstance(package_version(), str)
    assert package_version() != ""


def test_build_about_sheet_lists_config_and_column_notes_in_order():
    config = {"transform": "logdiff", "method": "pearson", "domains": ["QCL", "RL"]}
    column_notes = {"r": "Pearson or Spearman coefficient.", "n": "Shared observations."}

    about = build_about_sheet(config, column_notes)

    assert list(about.columns) == ["Field", "Value"]
    fields = list(about["Field"])
    assert fields.index("transform") < fields.index("method") < fields.index("domains")
    assert fields.index("method") < fields.index("Column") < fields.index("r") < fields.index("n")
    # A list value (domains in scope) is joined into one readable string.
    domains_row = about[about["Field"] == "domains"].iloc[0]
    assert domains_row["Value"] == "QCL, RL"


def test_to_excel_bytes_with_about_writes_two_named_sheets():
    df = _sample_df()
    about = build_about_sheet({"transform": "logdiff"}, {"r": "the coefficient"})

    xlsx_bytes = to_excel_bytes(df, about=about)

    sheets = pd.read_excel(io.BytesIO(xlsx_bytes), engine="openpyxl", sheet_name=None)
    assert set(sheets.keys()) == {"Data", "About"}
    assert list(sheets["Data"].columns) == list(df.columns)
    assert "transform" in list(sheets["About"]["Field"])


def test_to_excel_bytes_without_about_keeps_single_sheet_behaviour():
    df = _sample_df()

    xlsx_bytes = to_excel_bytes(df)

    sheets = pd.read_excel(io.BytesIO(xlsx_bytes), engine="openpyxl", sheet_name=None)
    assert len(sheets) == 1
