from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

import faostat_corr.storage.correlation_store as correlation_store_module  # noqa: E402
from faostat_corr.storage.cache import save_area_registry, save_raw  # noqa: E402
from faostat_corr.storage.correlation_store import write_topk_block  # noqa: E402
from faostat_corr.storage.registry import build_area_registry  # noqa: E402

APP_DIR = Path(__file__).resolve().parents[1] / "src" / "faostat_corr" / "app"
HOME_PATH = APP_DIR / "Home.py"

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


def _sample_raw() -> pd.DataFrame:
    rows = []
    for area, area_code, base in [("Afghanistan", "2", 0), ("Albania", "3", 20)]:
        for i, year in enumerate(range(2015, 2021)):
            rows.append(
                ["QCL", "Crops and livestock products", area_code, area, "5510",
                 "Production", "15", "Wheat", str(year), year, "t", 100.0 + base + i * 10]
            )
            rows.append(
                ["QCL", "Crops and livestock products", area_code, area, "5312",
                 "Area harvested", "15", "Wheat", str(year), year, "ha", 50.0 + base + i * 7]
            )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _sample_area_codes() -> pd.DataFrame:
    return pd.DataFrame(
        {"code": ["2", "3"], "label": ["Afghanistan", "Albania"], "aggregate_type": ["0", "0"]}
    )


def _patch_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr("faostat_corr.storage.cache.DATA_DIR", data_dir)
    monkeypatch.setattr("faostat_corr.storage.cache.RAW_DIR", data_dir / "raw")
    monkeypatch.setattr("faostat_corr.storage.cache.REGISTRY_DIR", data_dir / "registry")
    monkeypatch.setattr("faostat_corr.storage.cache.MANIFEST_PATH", data_dir / "manifest.json")
    return data_dir


def _patch_correlation_store(monkeypatch, tmp_path):
    """The Leaderboard page's open_store() default argument is bound at
    faostat_corr.storage.correlation_store's import time, long before any
    test's monkeypatch runs - patching storage.cache.DATA_DIR alone can't
    redirect it. Patching open_store itself works because the page
    re-executes `from ... import open_store` on every AppTest .run(), which
    re-binds to whatever this module attribute currently is."""
    store_path = tmp_path / "correlations.duckdb"
    real_open_store = correlation_store_module.open_store

    def _open_store(path=None):
        return real_open_store(store_path)

    monkeypatch.setattr(correlation_store_module, "open_store", _open_store)
    return store_path


def _seed_cache_and_store(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    store_path = _patch_correlation_store(monkeypatch, tmp_path)

    save_raw("QCL", _sample_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_sample_area_codes()))

    conn = correlation_store_module.open_store()
    block = pd.DataFrame(
        {
            "var_a": [("QCL", "5510", "15")],
            "var_b": [("QCL", "5312", "15")],
            "r": [0.9],
            "n": [10],
        }
    )
    write_topk_block(
        conn,
        block,
        method="pearson",
        transform="growth",
        config_hash="testhash",
        exclude_aggregates=True,
        min_variable_coverage=0.0,
    )
    return store_path


def test_no_session_state_collision_between_home_and_leaderboard_widgets(monkeypatch, tmp_path):
    """Confirms empirically (not assumed) that Home.py and
    1_Leaderboard.py's same-labelled sidebar widgets (Transform, Method,
    min_overlap) do not share Streamlit session state across page
    navigation - each page's un-keyed widgets reset to that page's own
    default rather than inheriting a value set on the other page."""
    _seed_cache_and_store(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    home_transform = next(sb for sb in at.sidebar.selectbox if sb.label == "Transform")
    home_transform.select("log").run()
    assert home_transform.value == "log"

    home_method = next(sb for sb in at.sidebar.selectbox if sb.label == "Method")
    home_method.select("spearman").run()
    assert home_method.value == "spearman"

    home_overlap = next(ni for ni in at.sidebar.number_input if "overlap" in ni.label.lower())
    home_overlap.set_value(12).run()
    assert home_overlap.value == 12

    at.switch_page("pages/1_Leaderboard.py")
    at.run(timeout=30)
    assert not at.exception

    lb_transform = next(sb for sb in at.sidebar.selectbox if sb.label == "Transform")
    lb_method = next(sb for sb in at.sidebar.selectbox if sb.label == "Method")
    lb_overlap = next(ni for ni in at.sidebar.number_input if "overlap" in ni.label.lower())

    # Leaderboard's own defaults - not Home's "log"/"spearman"/12.
    assert lb_transform.value == "(any)"
    assert lb_method.value == "(any)"
    assert lb_overlap.value == 30

    lb_transform.select("diff").run()
    lb_overlap.set_value(7).run()

    at.switch_page("Home.py")
    at.run(timeout=30)
    assert not at.exception

    home_transform_again = next(sb for sb in at.sidebar.selectbox if sb.label == "Transform")
    home_overlap_again = next(ni for ni in at.sidebar.number_input if "overlap" in ni.label.lower())

    # Home's own default again - not "log" from earlier, and not
    # Leaderboard's "diff"/7.
    assert home_transform_again.value == "growth"
    assert home_overlap_again.value == 30
