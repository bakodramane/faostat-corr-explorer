from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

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
    return data_dir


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
