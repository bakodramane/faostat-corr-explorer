from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
REGISTRY_DIR = DATA_DIR / "registry"
MANIFEST_PATH = DATA_DIR / "manifest.json"


def raw_path(domain_code: str) -> Path:
    return RAW_DIR / f"{domain_code}.parquet"


def save_raw(domain_code: str, df: pd.DataFrame, source: str = "api") -> Path:
    """Write a domain's raw long-format data to the parquet cache and record
    the pull in the manifest."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = raw_path(domain_code)
    df.to_parquet(path, index=False)
    _update_manifest(domain_code, source=source, rows=len(df))
    return path


def load_raw(domain_code: str) -> pd.DataFrame:
    path = raw_path(domain_code)
    if not path.exists():
        raise FileNotFoundError(
            f"No cached data for domain {domain_code!r} at {path}. "
            f"Run `python -m faostat_corr.cli build --domain {domain_code}` first."
        )
    return pd.read_parquet(path)


def area_registry_path(domain_code: str) -> Path:
    return REGISTRY_DIR / f"{domain_code}_area.parquet"


def save_area_registry(domain_code: str, registry: pd.DataFrame) -> Path:
    """Write a domain's flagged area registry (country vs aggregate) to the
    parquet cache, so the app can filter aggregates offline."""
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    path = area_registry_path(domain_code)
    registry.to_parquet(path, index=False)
    return path


def load_area_registry(domain_code: str) -> pd.DataFrame:
    path = area_registry_path(domain_code)
    if not path.exists():
        raise FileNotFoundError(
            f"No cached area registry for domain {domain_code!r} at {path}. "
            f"Run `python -m faostat_corr.cli build --domain {domain_code}` first."
        )
    return pd.read_parquet(path)


def read_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _update_manifest(domain_code: str, *, source: str, rows: int) -> None:
    manifest = read_manifest()
    manifest[domain_code] = {
        "pulled_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "rows": rows,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
