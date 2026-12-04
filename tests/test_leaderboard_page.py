from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

import faostat_corr.app.export as export_module  # noqa: E402
import faostat_corr.storage.correlation_store as correlation_store_module  # noqa: E402
from faostat_corr.storage.cache import save_area_registry, save_raw  # noqa: E402
from faostat_corr.storage.correlation_store import write_topk_block  # noqa: E402
from faostat_corr.storage.registry import build_area_registry  # noqa: E402

LEADERBOARD_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "faostat_corr"
    / "app"
    / "pages"
    / "1_Leaderboard.py"
)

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

_AREAS = [("2", "Afghanistan"), ("3", "Albania")]
_YEARS = range(2015, 2021)


def _qcl_raw() -> pd.DataFrame:
    rows = []
    for area_code, area_label in _AREAS:
        for i, year in enumerate(_YEARS):
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5510", "Production", "15", "Wheat", str(year), year, "t",
                    100.0 + i * 10,
                ]
            )
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5312", "Area harvested", "56", "Maize", str(year), year, "ha",
                    # Not a fixed multiple of production, so the pair's r is
                    # below the near-identical threshold.
                    50.0 + i * 7 + (4.0 if i % 2 else 0.0) * int(area_code),
                ]
            )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _rl_raw() -> pd.DataFrame:
    """A second domain, with an item unrelated to QCL's (so its pairs are
    not related by definition), to exercise the export's
    per-side, per-domain code/unit merge (`_merge_variable_details`) across
    two different domains at once, which a single-domain fixture can't."""
    rows = []
    for area_code, area_label in _AREAS:
        for i, year in enumerate(_YEARS):
            rows.append(
                [
                    "RL", "Land, Inputs and Sustainability", area_code, area_label,
                    "5110", "Land area", "6620", "Cropland", str(year), year, "ha",
                    500.0 + i * 3,
                ]
            )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _area_codes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "code": [code for code, _ in _AREAS],
            "label": [label for _, label in _AREAS],
            "aggregate_type": ["0"] * len(_AREAS),
        }
    )


def _patch_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr("faostat_corr.storage.cache.DATA_DIR", data_dir)
    monkeypatch.setattr("faostat_corr.storage.cache.RAW_DIR", data_dir / "raw")
    monkeypatch.setattr("faostat_corr.storage.cache.REGISTRY_DIR", data_dir / "registry")
    monkeypatch.setattr("faostat_corr.storage.cache.MANIFEST_PATH", data_dir / "manifest.json")
    return data_dir


def _patch_correlation_store(monkeypatch, tmp_path):
    """See tests/test_session_state.py's helper of the same name: the page's
    open_store() default argument is bound at import time, so patching
    storage.cache.DATA_DIR alone can't redirect it - patching open_store
    itself works because the page re-imports it on every AppTest .run().

    Also clears st.cache_data/st.cache_resource (as test_home_page.py's
    _patch_data_dir does): _store() is cache_resource'd with no arguments,
    so a second test in this file would otherwise get back the *first*
    test's cached DuckDB connection - to its own tmp_path's now-stale
    store - regardless of this monkeypatch, since cache_resource never
    re-calls a zero-argument function once it has a cached result."""
    store_path = tmp_path / "correlations.duckdb"
    real_open_store = correlation_store_module.open_store

    def _open_store(path=None):
        return real_open_store(store_path)

    monkeypatch.setattr(correlation_store_module, "open_store", _open_store)
    st.cache_data.clear()
    st.cache_resource.clear()
    return store_path


def _capture_export_df(monkeypatch) -> dict:
    """Patches export.to_csv_bytes and export.build_about_sheet (same
    re-import-on-every-run mechanism as _patch_correlation_store above) to
    record the exact DataFrame/config dict the page hands them, then
    delegate to the real implementations - since AppTest's Dataframe element
    is read-only (no way to simulate clicking a row) and a download_button's
    `data=` bytes aren't inspectable through AppTest either, this is the
    only way to verify the export section's own output (in particular
    `_merge_variable_details`'s per-side code/unit columns, and the About
    sheet's config dict) rather than only that the page runs without
    raising."""
    captured: dict = {"serialised": []}
    real_with_provenance = export_module.with_provenance
    real_build_about_sheet = export_module.build_about_sheet
    real_to_csv_bytes = export_module.to_csv_bytes
    real_to_excel_bytes = export_module.to_excel_bytes

    def _capturing_with_provenance(df, version):
        result = real_with_provenance(df, version)
        captured["export_df"] = result.copy()
        return result

    def _capturing_build_about_sheet(config, column_notes):
        captured["about_config"] = dict(config)
        return real_build_about_sheet(config, column_notes)

    def _recording_to_csv_bytes(df):
        captured["serialised"].append("csv")
        return real_to_csv_bytes(df)

    def _recording_to_excel_bytes(df, about=None):
        captured["serialised"].append("xlsx")
        return real_to_excel_bytes(df, about=about)

    monkeypatch.setattr(export_module, "with_provenance", _capturing_with_provenance)
    monkeypatch.setattr(export_module, "build_about_sheet", _capturing_build_about_sheet)
    monkeypatch.setattr(export_module, "to_csv_bytes", _recording_to_csv_bytes)
    monkeypatch.setattr(export_module, "to_excel_bytes", _recording_to_excel_bytes)
    return captured


def test_leaderboard_export_wired_with_full_provenance_and_no_exception(monkeypatch, tmp_path):
    """review item B6, integration check: a config carrying full build
    provenance (data_vintage/package_version/built_at/winsorize, all set -
    the opposite case from test_session_state.py's legacy-NaN config) must
    flow through the export section's About-sheet construction (config
    dict, data_vintage JSON parsing) without error."""
    _patch_data_dir(monkeypatch, tmp_path)
    _patch_correlation_store(monkeypatch, tmp_path)
    captured = _capture_export_df(monkeypatch)

    save_raw("QCL", _qcl_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    conn = correlation_store_module.open_store()
    block = pd.DataFrame(
        {
            "var_a": [("QCL", "5510", "15")],
            "var_b": [("QCL", "5312", "56")],
            "r": [0.9],
            "n": [30],
            # "none": this test is about the About-sheet/provenance plumbing,
            # not relationship classification - "identity" or "same_item"
            # would be hidden by the "Hide pairs related by definition"
            # checkbox, which defaults to on.
            "relationship": ["none"],
        }
    )
    write_topk_block(
        conn,
        block,
        method="pearson",
        transform="growth",
        config_hash="fullhash",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        winsorize=0.01,
        data_vintage='{"QCL": "2024-01-01T00:00:00Z"}',
        package_version="9.9.9",
        built_at="2024-01-01T00:00:00Z",
        mechanical="tag",
    )

    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    # v0.9.0: built_at is shown in a readable UTC form, not the raw ISO string.
    assert "Built **2024-01-01 00:00 UTC (" in " ".join(c.value for c in at.caption)

    board = at.dataframe[0].value
    assert len(board) == 1

    export_df = captured["export_df"]
    # v0.9.0: nothing is serialised until a download button is clicked.
    assert captured["serialised"] == []
    assert export_df.iloc[0]["config_hash"] == "fullhash"
    assert export_df.iloc[0]["element_code_a"] == "5510"
    assert export_df.iloc[0]["item_a"] == "Wheat"
    assert export_df.iloc[0]["unit_a"] == "t"
    assert export_df.iloc[0]["element_code_b"] == "5312"
    assert export_df.iloc[0]["item_b"] == "Maize"
    assert export_df.iloc[0]["unit_b"] == "ha"

    # review item B6: mechanical is part of compute_config_hash but wasn't
    # itself a stored/exported column before this - the About sheet's
    # config dict must carry the build's actual value, not omit it.
    assert captured["about_config"]["mechanical (this configuration's build setting)"] == "tag"


def test_leaderboard_export_merges_codes_across_two_domains_without_desyncing_rows(
    monkeypatch, tmp_path
):
    """review item B6, integration check: with no domain filter applied,
    `board` spans two different domains on each side of a pair at once -
    `_merge_variable_details` must resolve each side against its own
    domain's registry via a per-domain groupby, and the concat that attaches
    the merged code/unit columns back onto `board` must not mix up which
    row gets which side's codes."""
    _patch_data_dir(monkeypatch, tmp_path)
    _patch_correlation_store(monkeypatch, tmp_path)
    captured = _capture_export_df(monkeypatch)

    save_raw("QCL", _qcl_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))
    save_raw("RL", _rl_raw(), source="api")
    save_area_registry("RL", build_area_registry(_area_codes()))

    conn = correlation_store_module.open_store()
    block = pd.DataFrame(
        {
            "var_a": [("QCL", "5510", "15"), ("QCL", "5312", "56")],
            "var_b": [("RL", "5110", "6620"), ("RL", "5110", "6620")],
            "r": [0.8, 0.6],
            "n": [30, 30],
            "relationship": ["same_item", "same_item"],
        }
    )
    write_topk_block(
        conn,
        block,
        method="pearson",
        transform="growth",
        config_hash="crosshash",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
    )

    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    # Both rows were stored as same_item pairs (review A4), so they stay
    # hidden by default - switched off since this test is about row
    # alignment, not mechanical filtering.
    hide_checkbox = next(
        cb for cb in at.sidebar.checkbox if "related by definition" in cb.label
    )
    hide_checkbox.set_value(False).run(timeout=30)
    assert not at.exception

    board = at.dataframe[0].value
    assert len(board) == 2
    assert set(board["domain_a"]) == {"QCL"}
    assert set(board["domain_b"]) == {"RL"}
    # Sorted by |r| desc (the page's default): Production (r=0.8) first,
    # Area harvested (r=0.6) second.
    assert "Production" in board.iloc[0]["label_a"]
    assert "Area harvested" in board.iloc[1]["label_a"]

    # The proof that _merge_variable_details resolved each row's *own* side
    # correctly, not a shifted or swapped one: row 0 (Production) must carry
    # Production's own element code and unit (t), row 1 (Area harvested)
    # its own (ha) - both against var_b's shared RL "Land area" side.
    export_df = captured["export_df"]
    assert list(export_df["element_code_a"]) == ["5510", "5312"]
    assert list(export_df["unit_a"]) == ["t", "ha"]
    assert (export_df["element_code_b"] == "5110").all()
    assert (export_df["unit_b"] == "ha").all()
    assert list(export_df["item_a"]) == ["Wheat", "Maize"]
    assert (export_df["item_b"] == "Cropland").all()


def test_leaderboard_hides_mirrored_pairs_and_loads_each_registry_once(monkeypatch, tmp_path):
    """v0.9.0: (A, B) and (B, A) collapse to one row by default, and the
    labels, the export's codes and the relationship checks come from a
    single label read per domain."""
    _patch_data_dir(monkeypatch, tmp_path)
    _patch_correlation_store(monkeypatch, tmp_path)
    save_raw("QCL", _qcl_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    import faostat_corr.storage.cache as cache_module

    calls: list[str] = []
    real_load_variable_labels = cache_module.load_variable_labels

    def _counting_load_variable_labels(domain, *args, **kwargs):
        calls.append(domain)
        return real_load_variable_labels(domain, *args, **kwargs)

    monkeypatch.setattr(cache_module, "load_variable_labels", _counting_load_variable_labels)

    conn = correlation_store_module.open_store()
    block = pd.DataFrame(
        {
            "var_a": [("QCL", "5510", "15"), ("QCL", "5312", "56")],
            "var_b": [("QCL", "5312", "56"), ("QCL", "5510", "15")],
            "r": [0.9, 0.9],
            "n": [30, 30],
            "relationship": ["none", "none"],
        }
    )
    write_topk_block(
        conn, block, method="pearson", transform="growth", config_hash="mirrorhash",
        exclude_aggregates=True, min_variable_coverage=0.0,
    )

    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 1
    assert calls == ["QCL"]

    mirror = next(cb for cb in at.sidebar.checkbox if "mirrored duplicate" in cb.label)
    mirror.set_value(False).run(timeout=30)
    assert not at.exception
    assert len(at.dataframe[0].value) == 2


def _store_pair(conn, r: float, n: int):
    block = pd.DataFrame(
        {
            "var_a": [("QCL", "5510", "15")],
            "var_b": [("QCL", "5312", "56")],
            "r": [r],
            "n": [n],
            "relationship": ["none"],
        }
    )
    write_topk_block(
        conn, block, method="pearson", transform="growth", config_hash="inspecthash",
        exclude_aggregates=True, min_variable_coverage=0.0, winsorize=0.01,
    )


def _select_board_row(at, row: int = 0):
    at.session_state["leaderboard_board"] = {"selection": {"rows": [row], "columns": [], "cells": []}}
    at.run(timeout=30)


def test_leaderboard_pair_inspector_renders_when_stored_values_reproduce(monkeypatch, tmp_path):
    from faostat_corr.app.plotting import recompute_r_n, scatter_dataframe
    from faostat_corr.app.rebuild import rebuild_pair_series

    _patch_data_dir(monkeypatch, tmp_path)
    _patch_correlation_store(monkeypatch, tmp_path)
    save_raw("QCL", _qcl_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))
    a, b, keys = rebuild_pair_series(
        ("QCL", "5510", "15"), ("QCL", "5312", "56"), exclude_aggregates=True, transform="growth",
        method="pearson", winsorize=0.01,
    )
    r, n = recompute_r_n(scatter_dataframe(a, b, keys))
    _store_pair(correlation_store_module.open_store(), r, n)

    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    # The small fixture's n is below the default min_overlap of 30.
    next(ni for ni in at.sidebar.number_input if "overlap" in ni.label.lower()).set_value(1).run(timeout=30)
    _select_board_row(at)
    assert not at.exception
    assert not at.error, [e.value for e in at.error]
    labels = {m.label for m in at.metric}
    assert {"Correlation (r)", "Overlap (n)", "95% CI", "Official share", "Country consistency"} <= labels
    country = next(sb for sb in at.selectbox if sb.label.startswith("Country"))
    assert "(" in country.options[0]


def test_leaderboard_pair_inspector_refuses_to_plot_a_stale_row(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    _patch_correlation_store(monkeypatch, tmp_path)
    save_raw("QCL", _qcl_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))
    _store_pair(correlation_store_module.open_store(), 0.123, 40)

    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    _select_board_row(at)
    assert not at.exception
    assert "Mismatch between the stored value" in " ".join(e.value for e in at.error)
    assert not any(m.label == "Correlation (r)" for m in at.metric)


def test_leaderboard_cross_domain_sign_and_search_filters(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    _patch_correlation_store(monkeypatch, tmp_path)
    save_raw("QCL", _qcl_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))
    save_raw("RL", _rl_raw(), source="api")
    save_area_registry("RL", build_area_registry(_area_codes()))
    block = pd.DataFrame(
        {
            "var_a": [("QCL", "5510", "15"), ("QCL", "5510", "15")],
            "var_b": [("RL", "5110", "6620"), ("QCL", "5312", "56")],
            "r": [0.8, -0.7],
            "n": [40, 40],
            "relationship": ["none", "none"],
        }
    )
    write_topk_block(
        correlation_store_module.open_store(), block, method="pearson", transform="growth",
        config_hash="filterhash", exclude_aggregates=True, min_variable_coverage=0.0,
    )
    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    assert len(at.dataframe[0].value) == 2

    cross = next(cb for cb in at.sidebar.checkbox if cb.label == "Cross-domain pairs only")
    cross.set_value(True).run(timeout=30)
    assert list(at.dataframe[0].value["domain_b"]) == ["RL"]
    cross.set_value(False).run(timeout=30)

    sign = next(sc for sc in at.get("segmented_control") if sc.label == "Sign of r")
    sign.set_value("Negative (−)").run(timeout=30)
    assert (at.dataframe[0].value["r"] < 0).all() and len(at.dataframe[0].value) == 1
    sign.set_value("All").run(timeout=30)

    search = next(ti for ti in at.text_input if ti.label == "Variable search")
    search.input("area harvested").run(timeout=30)
    assert not at.exception
    board = at.dataframe[0].value
    assert len(board) == 1 and "Area harvested" in board.iloc[0]["label_b"]


def test_leaderboard_guards_out_of_bounds_selection_and_missing_cache(monkeypatch, tmp_path):
    """A stale row selection index after filtering must not raise IndexError,
    and inspecting a row whose raw cache is absent must show a warning rather
    than a FileNotFoundError traceback."""
    _patch_data_dir(monkeypatch, tmp_path)
    _patch_correlation_store(monkeypatch, tmp_path)
    _store_pair(correlation_store_module.open_store(), 0.9, 40)

    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    # Out-of-bounds selection index (table has 1 row) should be ignored safely.
    _select_board_row(at, row=5)
    assert not at.exception

    # Selecting row 0 with no raw parquet cache should warn cleanly, not crash.
    _select_board_row(at, row=0)
    assert not at.exception
    assert any("faostat-corr build --domain QCL" in w.value for w in at.warning)


def _qcl_identity_raw() -> pd.DataFrame:
    """_qcl_raw plus wheat's own area harvested, so (Production, Area
    harvested) of wheat is an identity pair."""
    raw = _qcl_raw()
    extra = raw[raw["Element Code"] == "5312"].copy()
    extra["Item Code"] = "15"
    extra["Item"] = "Wheat"
    return pd.concat([raw, extra], ignore_index=True)


def test_leaderboard_reclassifies_pairs_an_older_build_stored_as_none(monkeypatch, tmp_path):
    """A store built by an older classifier says "none" for pairs the
    current rules flag. The page classifies every row again, so those pairs
    are hidden by default and labelled when shown."""
    _patch_data_dir(monkeypatch, tmp_path)
    _patch_correlation_store(monkeypatch, tmp_path)
    save_raw("QCL", _qcl_identity_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))
    block = pd.DataFrame(
        {
            "var_a": [("QCL", "5510", "15"), ("QCL", "5510", "15"), ("QCL", "5510", "15")],
            "var_b": [("QCL", "5312", "15"), ("QCL", "5312", "56"), ("QCL", "5510", "56")],
            "r": [0.95, 0.75, 1.0],
            "n": [40, 40, 40],
            "relationship": ["none", "none", "none"],
        }
    )
    write_topk_block(
        correlation_store_module.open_store(), block, method="pearson", transform="growth",
        config_hash="oldhash", exclude_aggregates=True, min_variable_coverage=0.0,
    )
    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    board = at.dataframe[0].value
    assert list(board["r"]) == [0.75]

    hide = next(cb for cb in at.sidebar.checkbox if "related by definition" in cb.label)
    hide.set_value(False).run(timeout=30)
    assert not at.exception
    board = at.dataframe[0].value
    assert list(board["relationship"]) == ["near_identical", "identity", "none"]


def test_leaderboard_abs_r_range_slider(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    _patch_correlation_store(monkeypatch, tmp_path)
    save_raw("QCL", _qcl_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))
    save_raw("RL", _rl_raw(), source="api")
    save_area_registry("RL", build_area_registry(_area_codes()))
    block = pd.DataFrame(
        {
            "var_a": [("QCL", "5510", "15"), ("QCL", "5510", "15"), ("QCL", "5312", "56")],
            "var_b": [("RL", "5110", "6620"), ("QCL", "5312", "56"), ("RL", "5110", "6620")],
            "r": [0.95, -0.8, 0.5],
            "n": [40, 40, 40],
            "relationship": ["none", "none", "none"],
        }
    )
    write_topk_block(
        correlation_store_module.open_store(), block, method="pearson", transform="growth",
        config_hash="rangehash", exclude_aggregates=True, min_variable_coverage=0.0,
    )
    captured = _capture_export_df(monkeypatch)
    at = AppTest.from_file(str(LEADERBOARD_PATH), default_timeout=30)
    at.run()
    assert len(at.dataframe[0].value) == 3

    slider = next(s for s in at.sidebar.slider if s.label == "|r| range")
    slider.set_range(0.7, 0.9).run(timeout=30)
    assert not at.exception
    assert list(at.dataframe[0].value["r"]) == [-0.8]
    assert captured["about_config"]["|r| range filter (bounds included)"] == "0.70 to 0.90"

    slider.set_range(0.96, 1.0).run(timeout=30)
    assert not at.exception
    assert "No correlations match" in " ".join(i.value for i in at.info)
