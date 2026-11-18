"""Leaderboard labels and export details are resolved once per domain."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st

import faostat_corr.app.metadata as metadata_module
from faostat_corr.app.metadata import (
    attach_variable_metadata,
    build_domain_metadata,
    empty_metadata,
)
from faostat_corr.storage.registry import build_variable_registry

RAW_COLUMNS = [
    "Domain Code", "Domain", "Area Code", "Area", "Element Code", "Element",
    "Item Code", "Item", "Year Code", "Year", "Unit", "Value",
]


def _raw(domain: str, variables: list[tuple[str, str, str, str, object]]) -> pd.DataFrame:
    """variables: (element_code, element, item_code, item, unit)."""
    rows = []
    for element_code, element, item_code, item, unit in variables:
        for year in (2000, 2001):
            rows.append([domain, domain, "2", "A", element_code, element, item_code, item, str(year), year, unit, 1.0])
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


# The same element/item codes mean different things in the two domains, one
# item code has a leading zero, and one variable has no unit.
QCL = _raw(
    "QCL",
    [
        ("5510", "Production", "015", "Wheat", "t"),
        ("5312", "Area harvested", "015", "Wheat", "ha"),
        ("5510", "Production", "056", "Maize", None),
    ],
)
RL = _raw(
    "RL",
    [
        ("5510", "Land under cover", "015", "Forest", "ha"),
        ("5110", "Land area", "015", "Forest", ""),
    ],
)
RAW = {"QCL": QCL, "RL": RL}


def _loader(calls: list[str]):
    def load(domain: str) -> pd.DataFrame:
        calls.append(domain)
        return build_domain_metadata(RAW[domain]) if domain in RAW else empty_metadata()

    return load


def _board() -> pd.DataFrame:
    pairs = [
        ("QCL", "5510:015", "RL", "5510:015"),   # same codes, different meanings per domain
        ("QCL", "5312:015", "RL", "5110:015"),
        ("QCL", "5510:056", "RL", "5510:015"),   # missing unit on one side
        ("QCL", "5510:015", "RL", "5510:015"),   # repeated pair
        ("QCL", "5510:015", "RL", "5510:015"),   # ...twice
        ("RL", "5110:015", "QCL", "5312:015"),   # sides swapped across domains
        ("QCL", "9999:999", "RL", "5110:015"),   # unknown variable in a cached domain
        ("QCL", "5510:015", "ZZ", "1:1"),        # a domain that isn't cached
    ]
    board = pd.DataFrame(pairs, columns=["domain_a", "var_a", "domain_b", "var_b"])
    board["r"] = [0.9, 0.8, 0.7, 0.9, 0.9, 0.6, 0.5, 0.4]
    board["n"] = range(30, 38)
    board.index = pd.RangeIndex(len(board))
    return board


def _reference(board: pd.DataFrame) -> pd.DataFrame:
    """The page's behaviour before this change: a label lookup per row and a
    per-domain details merge, each rebuilding the registry from raw rows."""

    def registry(domain):
        return build_variable_registry(RAW[domain]) if domain in RAW else None

    def label(domain, var):
        reg = registry(domain)
        if reg is None:
            return var
        lookup = {f"{e}:{i}": lab for e, i, lab in zip(reg["element_code"], reg["item_code"], reg["label"])}
        return lookup.get(var, var)

    def details(domain_column, var_column, suffix):
        columns = ["element_code", "item_code", "element", "item", "unit"]
        parts = []
        for domain, group in board.groupby(domain_column):
            reg = registry(domain)
            if reg is None:
                table = pd.DataFrame(columns=columns)
            else:
                table = reg[columns].copy()
                table.index = [f"{e}:{i}" for e, i in zip(reg["element_code"], reg["item_code"])]
            parts.append(table.reindex(group[var_column]).set_axis(group.index))
        return pd.concat(parts).reindex(board.index).add_suffix(suffix)

    out = board.copy()
    out["label_a"] = [label(d, v) for d, v in zip(board["domain_a"], board["var_a"])]
    out["label_b"] = [label(d, v) for d, v in zip(board["domain_b"], board["var_b"])]
    return pd.concat([out, details("domain_a", "var_a", "_a"), details("domain_b", "var_b", "_b")], axis=1)


def test_matches_the_original_behaviour_row_for_row():
    board = _board()
    calls: list[str] = []
    result, _ = attach_variable_metadata(board, _loader(calls))
    expected = _reference(board)

    assert list(result.index) == list(board.index)
    details = ("element_code", "item_code", "element", "item", "unit")
    for column in ("label_a", "label_b", *(f"{c}_{side}" for c in details for side in "ab")):
        pd.testing.assert_series_equal(result[column], expected[column], obj=column)
    # untouched columns keep their order and values
    pd.testing.assert_frame_equal(result[list(board.columns)], board)


def test_fixture_covers_the_awkward_cases():
    result, _ = attach_variable_metadata(_board(), _loader([]))
    # same codes, different domain -> different label and unit
    assert result.loc[0, "label_a"] == "Production - Wheat (t)"
    assert result.loc[0, "label_b"] == "Land under cover - Forest (ha)"
    # leading zeroes survive as strings
    assert result.loc[0, "item_code_a"] == "015"
    # missing unit: label has no parenthesis, details keep the blank
    assert result.loc[2, "label_a"] == "Production - Maize"
    assert pd.isna(result.loc[2, "unit_a"]) or result.loc[2, "unit_a"] in ("", None)
    assert result.loc[1, "label_b"] == "Land area - Forest"
    # repeated pairs keep their multiplicity and ordering
    assert list(result.loc[[0, 3, 4], "label_b"]) == ["Land under cover - Forest (ha)"] * 3
    # unknown variable and uncached domain fall back to the raw id, with blank details
    assert result.loc[6, "label_a"] == "9999:999"
    assert pd.isna(result.loc[6, "element_a"])
    assert result.loc[7, "label_b"] == "1:1"
    assert pd.isna(result.loc[7, "item_code_b"])
    assert result.loc[7, "label_a"] == "Production - Wheat (t)"


def test_loader_is_called_once_per_distinct_domain_on_either_side():
    calls: list[str] = []
    attach_variable_metadata(_board(), _loader(calls))
    assert sorted(calls) == ["QCL", "RL", "ZZ"]

    calls.clear()
    big = pd.concat([_board()] * 700, ignore_index=True)  # 5,600 rows
    attach_variable_metadata(big, _loader(calls))
    assert sorted(calls) == ["QCL", "RL", "ZZ"]


def test_empty_loader_table_still_resolves_every_row():
    result, tables = attach_variable_metadata(_board(), lambda domain: empty_metadata())
    assert list(result["label_a"]) == list(_board()["var_a"])
    assert result["element_a"].isna().all()
    assert set(tables) == {"QCL", "RL", "ZZ"}


# --- on the page --------------------------------------------------------------

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

import faostat_corr.app.export as export_module  # noqa: E402
import faostat_corr.storage.correlation_store as correlation_store_module  # noqa: E402
from faostat_corr.storage import cache  # noqa: E402
from faostat_corr.storage.cache import save_raw  # noqa: E402
from faostat_corr.storage.correlation_store import write_topk_block  # noqa: E402

LEADERBOARD_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "faostat_corr" / "app" / "pages" / "1_Leaderboard.py"
)


@pytest.fixture
def seeded(monkeypatch, tmp_path):
    root = tmp_path / "data"
    monkeypatch.setattr(cache, "DATA_DIR", root)
    monkeypatch.setattr(cache, "RAW_DIR", root / "raw")
    monkeypatch.setattr(cache, "REGISTRY_DIR", root / "registry")
    monkeypatch.setattr(cache, "MANIFEST_PATH", root / "manifest.json")
    store_path = tmp_path / "corr.duckdb"
    real_open = correlation_store_module.open_store
    monkeypatch.setattr(correlation_store_module, "open_store", lambda path=None: real_open(store_path))
    st.cache_data.clear()
    st.cache_resource.clear()

    save_raw("QCL", QCL, source="api")
    save_raw("RL", RL, source="api")
    conn = real_open(store_path)
    pairs = [
        (("QCL", "5510", "015"), ("RL", "5510", "015"), 0.9),
        (("QCL", "5312", "015"), ("RL", "5110", "015"), 0.8),
        (("QCL", "5510", "056"), ("RL", "5510", "015"), 0.7),
        (("QCL", "5510", "015"), ("ZZ", "1", "1"), 0.6),  # ZZ isn't cached
    ]
    block = pd.DataFrame(
        {
            "var_a": [a for a, _, _ in pairs],
            "var_b": [b for _, b, _ in pairs],
            "r": [r for _, _, r in pairs],
            "n": [40] * len(pairs),
            "relationship": ["none"] * len(pairs),
        }
    )
    vintage = '{"QCL": "%s", "RL": "%s"}' % (
        cache.read_manifest()["QCL"]["pulled_at"],
        cache.read_manifest()["RL"]["pulled_at"],
    )
    write_topk_block(
        conn, block, method="pearson", transform="growth", config_hash="meta",
        exclude_aggregates=False, min_variable_coverage=0.0, winsorize=0.0,
        data_vintage=vintage, package_version="t", built_at="2026-01-01", mechanical="tag",
    )
    conn.close()
    yield root
    st.cache_data.clear()
    st.cache_resource.clear()


def _instrument(monkeypatch):
    stats = {"registry_builds": 0, "metadata_loads": [], "export_df": None}
    real_build = metadata_module.build_variable_registry
    real_load = metadata_module.load_domain_metadata
    real_to_csv = export_module.to_csv_bytes

    def counting_build(raw):
        stats["registry_builds"] += 1
        return real_build(raw)

    def counting_load(domain, load_raw):
        stats["metadata_loads"].append(domain)
        return real_load(domain, load_raw)

    def capturing_csv(df):
        stats["export_df"] = df.copy()
        return real_to_csv(df)

    monkeypatch.setattr(metadata_module, "build_variable_registry", counting_build)
    monkeypatch.setattr(metadata_module, "load_domain_metadata", counting_load)
    monkeypatch.setattr(export_module, "to_csv_bytes", capturing_csv)
    return stats


def test_cold_render_builds_one_registry_per_available_domain(monkeypatch, seeded):
    stats = _instrument(monkeypatch)
    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    # The board spans QCL, RL and the uncached ZZ: ZZ has no registry to build.
    assert sorted(stats["metadata_loads"]) == ["QCL", "RL", "ZZ"]
    assert stats["registry_builds"] == 2

    board = at.dataframe[0].value
    assert list(board["label_a"]) == [
        "Production - Wheat (t)", "Area harvested - Wheat (ha)", "Production - Maize", "Production - Wheat (t)",
    ]
    assert list(board["label_b"]) == [
        "Land under cover - Forest (ha)", "Land area - Forest", "Land under cover - Forest (ha)", "1:1",
    ]
    export = stats["export_df"]
    assert list(export["item_code_a"]) == ["015", "015", "056", "015"]
    assert list(export["element_b"].iloc[:3]) == ["Land under cover", "Land area", "Land under cover"]
    assert export["element_b"].iloc[3] is None or pd.isna(export["element_b"].iloc[3])

    # A second render of the unchanged cache reuses every table.
    before = stats["registry_builds"]
    at.run()
    assert not at.exception
    assert stats["registry_builds"] == before


def test_labels_follow_a_rewritten_domain_and_staleness_warning_stays_separate(monkeypatch, seeded):
    stats = _instrument(monkeypatch)
    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert not any("has been refreshed since" in w.value for w in at.warning)

    renamed = QCL.copy()
    renamed["Element"] = renamed["Element"].replace({"Production": "Output"})
    save_raw("QCL", renamed, source="api")
    at.run()
    assert not at.exception

    board = at.dataframe[0].value
    assert board["label_a"].iloc[0] == "Output - Wheat (t)"
    assert stats["export_df"]["element_a"].iloc[0] == "Output"
    # The stored build's own vintage is unchanged and now differs from the
    # current cache: the existing staleness warning names the refreshed domain.
    assert any("cache for QCL has been refreshed since" in w.value for w in at.warning)
    assert stats["registry_builds"] == 3  # QCL twice, RL once
