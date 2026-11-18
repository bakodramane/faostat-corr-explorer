"""Dashboard caches follow their source: a domain rewritten through the normal
cache writer is reloaded on the next rerun, with no manual cache clearing, and
an unchanged or unselected domain is not."""

from __future__ import annotations

import gc
import json
import weakref
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

import faostat_corr.app.export as export_module  # noqa: E402
import faostat_corr.transform.scope as scope_module  # noqa: E402
from faostat_corr.storage import cache  # noqa: E402
from faostat_corr.storage.cache import (  # noqa: E402
    CacheSnapshot,
    read_cache_snapshot,
    save_area_registry,
    save_raw,
)
from faostat_corr.storage.registry import build_area_registry  # noqa: E402

APP_DIR = Path(__file__).resolve().parents[1] / "src" / "faostat_corr" / "app"
HOME_PATH = APP_DIR / "Home.py"
HEATMAP_PATH = APP_DIR / "pages" / "2_Heatmap.py"

RAW_COLUMNS = [
    "Domain Code", "Domain", "Area Code", "Area", "Element Code", "Element",
    "Item Code", "Item", "Year Code", "Year", "Unit", "Value",
]
_AREAS = [("2", "A2"), ("3", "A3"), ("4", "A4"), ("5", "A5"), ("6", "A6")]


def _raw(domain: str = "QCL", last_year: int = 2015, element_name: str = "Production") -> pd.DataFrame:
    """5 areas x (last_year - 1999) years, three variables with noise."""
    rng = np.random.default_rng(7)
    rows = []
    for area_code, area_label in _AREAS:
        for i, year in enumerate(range(2000, last_year + 1)):
            for element, item, name, unit in (
                ("5510", "15", element_name, "t"),
                ("5312", "15", "Area harvested", "ha"),
                ("5510", "56", element_name, "t"),
            ):
                rows.append(
                    [domain, domain, area_code, area_label, element, name, item,
                     "Wheat" if item == "15" else "Maize", str(year), year, unit,
                     100.0 + i * 5 + rng.normal() * 10]
                )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _area_registry(aggregates: tuple[str, ...] = ()) -> pd.DataFrame:
    return build_area_registry(
        pd.DataFrame(
            {
                "code": [c for c, _ in _AREAS],
                "label": [label for _, label in _AREAS],
                "aggregate_type": ["+" if c in aggregates else "0" for c, _ in _AREAS],
            }
        )
    )


@pytest.fixture
def data_dir(monkeypatch, tmp_path):
    root = tmp_path / "data"
    monkeypatch.setattr(cache, "DATA_DIR", root)
    monkeypatch.setattr(cache, "RAW_DIR", root / "raw")
    monkeypatch.setattr(cache, "REGISTRY_DIR", root / "registry")
    monkeypatch.setattr(cache, "MANIFEST_PATH", root / "manifest.json")
    st.cache_data.clear()
    st.cache_resource.clear()
    yield root
    st.cache_data.clear()
    st.cache_resource.clear()


def _seed(domain: str = "QCL", **kwargs) -> None:
    save_raw(domain, _raw(domain, **kwargs), source="api")
    save_area_registry(domain, _area_registry())


@pytest.fixture
def scope_builds(monkeypatch):
    """Counts build_scope calls, and keeps weak references to every Scope built."""
    state = {"calls": 0, "scopes": []}
    real = scope_module.build_scope

    def counting(*args, **kwargs):
        state["calls"] += 1
        scope = real(*args, **kwargs)
        state["scopes"].append(weakref.ref(scope))
        return scope

    monkeypatch.setattr(scope_module, "build_scope", counting)
    return state


def _observations(at) -> int:
    caption = next(c.value for c in at.caption if "(area, year) observations across" in c.value)
    return int(caption.split("variables over ")[1].split(" (area, year)")[0].replace(",", ""))


def _capture_about(monkeypatch) -> dict:
    captured: dict = {}
    real = export_module.build_about_sheet

    def capturing(config, column_notes):
        captured["config"] = dict(config)
        return real(config, column_notes)

    monkeypatch.setattr(export_module, "build_about_sheet", capturing)
    return captured


def _select_target(at) -> None:
    select = next(sb for sb in at.selectbox if sb.label == "Target variable")
    option = next(o for o in select.options if "Area harvested" in o)
    select.select(option).run(timeout=30)
    assert not at.exception


def _home_vintage(captured) -> str:
    return captured["config"]["data_vintage (domain: cache pulled_at)"]


# --- Home --------------------------------------------------------------------


def test_home_follows_a_rewritten_cache_with_no_manual_clearing(monkeypatch, data_dir):
    """The reproduced bug: 288 country-years stayed on screen after QCL was
    re-saved restricted to earlier years, and the export carried the new vintage."""
    captured = _capture_about(monkeypatch)
    _seed(last_year=2015)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    _select_target(at)
    full = _observations(at)
    first_pulled_at = read_cache_snapshot().pulled_at("QCL")
    assert full == 5 * 16
    assert _home_vintage(captured) == f"QCL={first_pulled_at}"

    _seed(last_year=2012)  # the normal writer, same controls, no cache clearing
    at.run()
    assert not at.exception
    assert _observations(at) == 5 * 13
    second_pulled_at = read_cache_snapshot().pulled_at("QCL")
    assert second_pulled_at != first_pulled_at
    assert _home_vintage(captured) == f"QCL={second_pulled_at}"


def test_home_reflects_a_changed_coefficient_not_just_a_count(monkeypatch, data_dir):
    _seed()
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    _select_target(at)
    before = at.dataframe[0].value.set_index("label")["r"].to_dict()

    # Same shape, different values: only the coefficients can tell the two apart.
    other = _raw()
    other["Value"] = np.random.default_rng(99).normal(size=len(other)) * 20 + 100
    save_raw("QCL", other, source="api")
    at.run()
    assert not at.exception
    after = at.dataframe[0].value.set_index("label")["r"].to_dict()
    assert after != before


def test_unchanged_rerun_and_unselected_domain_refresh_reuse_the_scope(data_dir, scope_builds):
    _seed("QCL")
    _seed("RL")
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert [d for d in at.sidebar.multiselect[0].value] == ["QCL"]
    assert scope_builds["calls"] == 1

    at.run()  # nothing changed
    assert scope_builds["calls"] == 1

    _seed("RL", last_year=2010)  # a domain outside the selection
    at.run()
    assert not at.exception
    assert scope_builds["calls"] == 1

    _seed("QCL", last_year=2012)  # the selected one
    at.run()
    assert scope_builds["calls"] == 2


def test_home_with_no_manifest_entry_still_notices_a_rewritten_cache(data_dir):
    """A cache that predates the manifest has no pulled_at to compare, so its
    revision falls back to the raw file's own stamp."""
    _seed(last_year=2015)
    (data_dir / "manifest.json").unlink()

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert _observations(at) == 5 * 16
    assert any("No manifest entry found for QCL" in w.value for w in at.warning)

    _raw(last_year=2012).to_parquet(cache.raw_path("QCL"), index=False)  # bypasses the manifest
    at.run()
    assert not at.exception
    assert _observations(at) == 5 * 13


def test_a_changed_area_registry_changes_aggregate_filtering(data_dir):
    _seed()
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert _observations(at) == 5 * 16

    save_area_registry("QCL", _area_registry(aggregates=("6",)))  # area 6 becomes an aggregate
    at.run()
    assert not at.exception
    assert _observations(at) == 4 * 16


def test_superseded_scope_revisions_are_released(data_dir, scope_builds):
    _seed(last_year=2015)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    for last_year in (2014, 2013, 2012, 2011, 2010):
        _seed(last_year=last_year)
        at.run()
        assert not at.exception
    assert scope_builds["calls"] == 6

    gc.collect()
    live = [ref for ref in scope_builds["scopes"] if ref() is not None]
    assert len(live) <= 2  # MAX_CACHED_SCOPES


# --- Heatmap -----------------------------------------------------------------


def test_heatmap_follows_a_rewritten_cache(monkeypatch, data_dir):
    captured = _capture_about(monkeypatch)
    _seed(last_year=2015)
    at = AppTest.from_file(str(HEATMAP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    first_n = int(at.dataframe[0].value["n"].max())
    first_pulled_at = read_cache_snapshot().pulled_at("QCL")
    assert first_n == 5 * 15  # logdiff loses each series' first year

    _seed(last_year=2012)
    at.run()
    assert not at.exception
    assert int(at.dataframe[0].value["n"].max()) == 5 * 12
    second_pulled_at = read_cache_snapshot().pulled_at("QCL")
    assert captured["config"]["data_vintage (cache pulled_at)"] == second_pulled_at != first_pulled_at


def test_heatmap_registry_follows_a_rewritten_cache(data_dir):
    _seed()
    at = AppTest.from_file(str(HEATMAP_PATH), default_timeout=30)
    at.run()
    labels = " ".join(at.dataframe[0].value["label_a"].astype(str)) + " ".join(
        at.dataframe[0].value["label_b"].astype(str)
    )
    assert "Production" in labels

    save_raw("QCL", _raw(element_name="Output"), source="api")
    at.run()
    assert not at.exception
    labels = " ".join(at.dataframe[0].value["label_a"].astype(str)) + " ".join(
        at.dataframe[0].value["label_b"].astype(str)
    )
    assert "Output" in labels and "Production" not in labels


# --- the revision itself -----------------------------------------------------


def test_revision_is_hashable_and_scoped_to_the_selected_domains(data_dir):
    _seed("QCL")
    _seed("RL")
    before = read_cache_snapshot()
    hash(before.revision(["QCL"]))
    _seed("RL", last_year=2010)
    after = read_cache_snapshot()
    assert after.revision(["QCL"]) == before.revision(["QCL"])
    assert after.revision(["RL"]) != before.revision(["RL"])
    assert after.revision(["QCL", "RL"]) != before.revision(["QCL", "RL"])
    assert after.revision(["RL", "QCL"]) == after.revision(["QCL", "RL"])  # order-insensitive


def test_revision_includes_the_data_directory(data_dir):
    snapshot = CacheSnapshot(data_dir="/one", manifest={"QCL": {"pulled_at": "t", "rows": 1, "source": "api"}})
    other = CacheSnapshot(data_dir="/two", manifest=snapshot.manifest)
    assert snapshot.revision(["QCL"]) != other.revision(["QCL"])


def test_registry_stamp_only_matters_when_aggregates_are_excluded(data_dir):
    _seed()
    snap = read_cache_snapshot()
    with_registry = snap.revision(["QCL"], exclude_aggregates=True)
    save_area_registry("QCL", _area_registry(aggregates=("6",)))
    snap2 = read_cache_snapshot()
    assert snap2.revision(["QCL"], exclude_aggregates=True) != with_registry
    assert snap2.revision(["QCL"], exclude_aggregates=False) == snap.revision(["QCL"], exclude_aggregates=False)


def test_manifest_snapshot_is_json_roundtrippable(data_dir):
    _seed()
    snapshot = read_cache_snapshot()
    assert json.loads(json.dumps(snapshot.manifest)) == snapshot.manifest
