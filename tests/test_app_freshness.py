from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

from faostat_corr.storage.cache import save_area_registry, save_raw  # noqa: E402
from faostat_corr.storage.registry import build_area_registry  # noqa: E402

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "faostat_corr" / "app" / "Home.py"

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
    for area, area_code in [("Afghanistan", "2"), ("Albania", "3")]:
        for year in range(2015, 2021):
            rows.append(
                ["QCL", "Crops and livestock products", area_code, area, "5510",
                 "Production", "15", "Wheat", str(year), year, "t", 100.0 + year]
            )
            rows.append(
                ["QCL", "Crops and livestock products", area_code, area, "5312",
                 "Area harvested", "15", "Wheat", str(year), year, "ha", 50.0 + year]
            )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _sample_area_codes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "code": ["2", "3"],
            "label": ["Afghanistan", "Albania"],
            "aggregate_type": ["0", "0"],
        }
    )


def _patch_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr("faostat_corr.storage.cache.DATA_DIR", data_dir)
    monkeypatch.setattr("faostat_corr.storage.cache.RAW_DIR", data_dir / "raw")
    monkeypatch.setattr("faostat_corr.storage.cache.REGISTRY_DIR", data_dir / "registry")
    monkeypatch.setattr("faostat_corr.storage.cache.MANIFEST_PATH", data_dir / "manifest.json")
    return data_dir


def _seed_cache(source: str, pulled_at: datetime, rows: int) -> None:
    save_raw("QCL", _sample_raw(), source=source)
    area_registry = build_area_registry(_sample_area_codes())
    save_area_registry("QCL", area_registry)

    import json

    from faostat_corr.storage.cache import MANIFEST_PATH, read_manifest

    manifest = read_manifest()
    manifest["QCL"]["pulled_at"] = pulled_at.isoformat()
    manifest["QCL"]["rows"] = rows
    manifest["QCL"]["source"] = source
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_app_shows_fresh_manifest_source_and_timestamp(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    fresh_time = datetime.now(timezone.utc) - timedelta(hours=1)
    _seed_cache(source="api", pulled_at=fresh_time, rows=24)

    at = AppTest.from_file(str(APP_PATH))
    at.run()

    assert not at.exception
    captions = " ".join(c.value for c in at.caption)
    assert "api" in captions
    assert "cache last refreshed" in captions
    assert not any("older than" in w.value for w in at.warning)


def test_app_shows_stale_warning_when_both_fetch_paths_would_be_unreachable(monkeypatch, tmp_path):
    # Home.py never calls fetch_domain itself - it only ever reads the local
    # parquet cache and manifest, which is exactly the offline-mode property
    # architecture.md §9 asks for: the dashboard must stay usable even if
    # both the API and the bulk path are unreachable. To simulate that
    # scenario concretely, fetch_domain is patched to always raise (as it
    # would if both paths failed), and the cache is seeded with an old,
    # bulk-sourced manifest entry (as a prior `faostat-corr build --source
    # auto` would have left behind after falling back). The app must still
    # render correctly from the cache alone, with a visible staleness
    # warning and the recorded source.
    def unreachable(*args, **kwargs):
        raise RuntimeError("simulated: both API and bulk are unreachable")

    monkeypatch.setattr("faostat_corr.access.fetcher.fetch_domain", unreachable)
    _patch_data_dir(monkeypatch, tmp_path)
    stale_time = datetime.now(timezone.utc) - timedelta(hours=48)
    _seed_cache(source="bulk", pulled_at=stale_time, rows=24)

    at = AppTest.from_file(str(APP_PATH))
    at.run()

    assert not at.exception
    warnings = " ".join(w.value for w in at.warning)
    assert "bulk" in warnings
    assert "older than" in warnings
