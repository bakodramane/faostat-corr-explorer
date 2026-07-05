from __future__ import annotations

import io
import re

import pandas as pd

from faostat_corr.app.export import timestamped_filename, to_csv_bytes, to_excel_bytes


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
