from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

import faostat_corr.app.export as export_module  # noqa: E402
from faostat_corr.storage.cache import save_area_registry, save_raw  # noqa: E402
from faostat_corr.storage.registry import build_area_registry  # noqa: E402

HEATMAP_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "faostat_corr"
    / "app"
    / "pages"
    / "2_Heatmap.py"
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

# 3 "Production" items + 1 "Area harvested" item, over 5 countries x 16
# years - enough (area, year) overlap that logdiff-transform correlations
# clear the page's default min_overlap=30 without needing to touch the
# sidebar widget in every test.
_AREAS = [("2", "Country2"), ("3", "Country3"), ("4", "Country4"), ("5", "Country5"), ("6", "Country6")]
_YEARS = range(2000, 2016)
_PRODUCTION_ITEMS = [("15", "Wheat"), ("56", "Maize"), ("71", "Rice")]
_AREA_HARVESTED_ITEMS = [("15", "Wheat")]


def _sample_raw() -> pd.DataFrame:
    rows = []
    for area_code, area_label in _AREAS:
        for i, year in enumerate(_YEARS):
            for item_code, item_label in _PRODUCTION_ITEMS:
                rows.append(
                    [
                        "QCL", "Crops and livestock products", area_code, area_label,
                        "5510", "Production", item_code, item_label, str(year), year,
                        "t", 100.0 + hash((area_code, item_code)) % 50 + i * 10,
                    ]
                )
            for item_code, item_label in _AREA_HARVESTED_ITEMS:
                rows.append(
                    [
                        "QCL", "Crops and livestock products", area_code, area_label,
                        "5312", "Area harvested", item_code, item_label, str(year), year,
                        "ha", 50.0 + hash((area_code, item_code)) % 20 + i * 7,
                    ]
                )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _sample_area_codes() -> pd.DataFrame:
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
    # See tests/test_home_page.py's _patch_data_dir for why: _registry/
    # _standardized_matrix are cache_data'd on their own arguments, not on
    # which monkeypatched DATA_DIR is active.
    st.cache_data.clear()
    st.cache_resource.clear()
    return data_dir


def _capture_export_df(monkeypatch) -> dict:
    """See tests/test_leaderboard_page.py's helper of the same name: patches
    export.to_csv_bytes (re-imported fresh into the page's namespace on
    every AppTest .run()) to record the exact DataFrame handed to it, since
    neither a download_button's `data=` bytes nor this page's export_df are
    otherwise inspectable through AppTest."""
    captured: dict = {}
    real_to_csv_bytes = export_module.to_csv_bytes

    def _capturing_to_csv_bytes(df):
        captured["export_df"] = df.copy()
        return real_to_csv_bytes(df)

    monkeypatch.setattr(export_module, "to_csv_bytes", _capturing_to_csv_bytes)
    return captured


def _seed_cache(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    save_raw("QCL", _sample_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_sample_area_codes()))


def test_heatmap_page_renders_with_active_settings_stated_and_n_visible(monkeypatch, tmp_path):
    _seed_cache(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HEATMAP_PATH), default_timeout=30)
    at.run()

    assert not at.exception

    captions = " ".join(c.value for c in at.caption)
    assert "Domain **QCL**" in captions
    assert "transform **logdiff**" in captions
    assert "method **pearson**" in captions
    assert "min_variable_coverage" in captions

    # Companion ranked-pairs table is present with an n column, so a
    # thin-overlap-but-high-r pair is never shown without its n
    # (architecture.md §2.2/§8).
    assert len(at.dataframe) == 1
    pairs = at.dataframe[0].value
    assert {"label_a", "label_b", "r", "n"}.issubset(pairs.columns)
    assert (pairs["n"] > 0).all()
    assert pairs["r"].between(-1.0, 1.0).all()


def test_heatmap_page_element_filter_narrows_variable_set(monkeypatch, tmp_path):
    _seed_cache(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HEATMAP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    element_select = next(sb for sb in at.selectbox if "Element" in sb.label)
    element_select.select("Production").run(timeout=30)
    assert not at.exception

    captions = " ".join(c.value for c in at.caption)
    assert "Element filter: **Production**" in captions
    # Only the 3 Production items should be in scope -> C(3,2) = 3 pairs.
    pairs = at.dataframe[0].value
    assert len(pairs) == 3


def test_heatmap_page_variable_cap_bounds_rendered_pairs(monkeypatch, tmp_path):
    _seed_cache(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HEATMAP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    element_select = next(sb for sb in at.selectbox if "Element" in sb.label)
    element_select.select("Production").run(timeout=30)

    cap_input = next(ni for ni in at.number_input if "Max variables" in ni.label)
    cap_input.set_value(2).run(timeout=30)
    assert not at.exception

    captions = " ".join(c.value for c in at.caption)
    assert "Showing **2** of 3 candidate" in captions
    pairs = at.dataframe[0].value
    assert len(pairs) == 1  # C(2,2) = 1 pair once capped to 2 variables


def test_heatmap_page_export_carries_codes_and_unit_for_both_sides(monkeypatch, tmp_path):
    """review item B6, integration check: the export's per-side element/item
    code and unit columns (joined from the single-domain registry by
    variable_id) must match the *correct* side of each pair, not be swapped
    or misaligned - the same risk test_leaderboard_page.py's equivalent
    check guards against for the two-domain case."""
    _seed_cache(monkeypatch, tmp_path)
    captured = _capture_export_df(monkeypatch)

    at = AppTest.from_file(str(HEATMAP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    element_select = next(sb for sb in at.selectbox if "Element" in sb.label)
    element_select.select("Production").run(timeout=30)
    assert not at.exception

    export_df = captured["export_df"]
    assert len(export_df) == 3  # C(3,2) Production pairs, matching the table above
    assert (export_df["element_code_a"] == "5510").all()
    assert (export_df["element_code_b"] == "5510").all()
    assert (export_df["unit_a"] == "t").all()
    assert (export_df["unit_b"] == "t").all()
    assert set(export_df["item_a"]).issubset({"Wheat", "Maize", "Rice"})
    assert export_df["domain"].eq("QCL").all()
    assert export_df["package_version"].notna().all()


def test_heatmap_page_year_and_area_scope_narrow_n(monkeypatch, tmp_path):
    """review item B4, integration check: the sidebar's Year from/Year to
    and custom area-scope upload must actually reach the rebuilt matrix -
    engine/transform.filters' own unit tests cover the filtering maths."""
    _seed_cache(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HEATMAP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    unscoped_pairs = at.dataframe[0].value
    unscoped_n = unscoped_pairs["n"].iloc[0]

    year_from_input = next(ni for ni in at.number_input if ni.label == "Year from")
    year_from_input.set_value(2010).run(timeout=30)
    assert not at.exception
    year_scoped_pairs = at.dataframe[0].value
    assert (year_scoped_pairs["n"] < unscoped_n).all()
    assert "years 2010-any" in " ".join(c.value for c in at.caption)

    area_scope_radio = next(r for r in at.sidebar.radio if r.label == "Area scope")
    area_scope_radio.set_value("Custom area-code list").run(timeout=30)
    assert not at.exception

    uploader = next(fu for fu in at.file_uploader if "Custom area scope" in fu.label)
    uploader.set_value(("areas.csv", b"Area Code\n2\n3\n", "text/csv")).run(timeout=30)
    assert not at.exception
    area_scoped_pairs = at.dataframe[0].value
    assert (area_scoped_pairs["n"] < year_scoped_pairs["n"]).all()
    assert "2 custom area(s)" in " ".join(c.value for c in at.caption)
