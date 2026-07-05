from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from faostat_corr.storage.cache import (
    domain_manifest_entry,
    is_domain_stale,
    list_cached_domains,
    read_manifest,
    save_raw,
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


def _sample_raw() -> pd.DataFrame:
    return pd.DataFrame(
        [["QCL", "Crops and livestock products", "2", "Afghanistan", "5510", "Production",
          "15", "Wheat", "2020", 2020, "t", 100.0]],
        columns=RAW_COLUMNS,
    )


def _patch_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr("faostat_corr.storage.cache.DATA_DIR", data_dir)
    monkeypatch.setattr("faostat_corr.storage.cache.RAW_DIR", data_dir / "raw")
    monkeypatch.setattr("faostat_corr.storage.cache.REGISTRY_DIR", data_dir / "registry")
    monkeypatch.setattr("faostat_corr.storage.cache.MANIFEST_PATH", data_dir / "manifest.json")
    return data_dir


def test_manifest_round_trip_via_save_raw(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)

    save_raw("QCL", _sample_raw(), source="bulk")

    manifest = read_manifest()
    assert "QCL" in manifest
    entry = manifest["QCL"]
    assert entry["source"] == "bulk"
    assert entry["rows"] == 1
    # round-trips through ISO format without error
    datetime.fromisoformat(entry["pulled_at"])

    assert domain_manifest_entry("QCL") == entry
    assert domain_manifest_entry("RFN") is None


def test_is_domain_stale_true_when_never_pulled(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)

    assert is_domain_stale("QCL", max_age_hours=24) is True


def test_is_domain_stale_false_when_fresh(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)

    save_raw("QCL", _sample_raw(), source="api")

    assert is_domain_stale("QCL", max_age_hours=24) is False


def test_is_domain_stale_true_when_older_than_max_age(monkeypatch, tmp_path):
    data_dir = _patch_data_dir(monkeypatch, tmp_path)

    save_raw("QCL", _sample_raw(), source="api")
    manifest_path = data_dir / "manifest.json"
    manifest = read_manifest()
    stale_time = datetime.now(timezone.utc) - timedelta(hours=48)
    manifest["QCL"]["pulled_at"] = stale_time.isoformat()
    import json

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    assert is_domain_stale("QCL", max_age_hours=24) is True
    assert is_domain_stale("QCL", max_age_hours=72) is False


def test_list_cached_domains_empty_before_any_build(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)

    assert list_cached_domains() == []


def test_list_cached_domains_lists_sorted_codes_with_cached_raw_data(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)

    save_raw("QCL", _sample_raw(), source="api")
    save_raw("RL", _sample_raw(), source="api")

    assert list_cached_domains() == ["QCL", "RL"]
