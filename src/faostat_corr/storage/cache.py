from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values

# World Census of Agriculture - structural data from agricultural censuses.
# The default domain for the CLI (when --domain is omitted) and the
# dashboard's initial domain selection, wherever that domain is cached.
DEFAULT_DOMAIN = "WCAD"

# Where the raw cache, registries, manifest and correlation store live.
# Read from the environment or the project's .env file (without loading
# the rest of .env into the environment), defaulting to ./data as before.
# A full-catalogue cache is several GB plus a DuckDB file written in place,
# which a synced folder (OneDrive, SharePoint, Dropbox, Google Drive)
# re-uploads constantly and can lock mid-write, so point this outside any
# synced folder.
DATA_DIR_ENV_VAR = "FAOSTAT_CORR_DATA_DIR"
_SYNC_ENV_VARS = ("OneDrive", "OneDriveCommercial", "OneDriveConsumer")
_SYNC_FOLDER_NAMES = ("onedrive", "dropbox", "google drive", "googledrive", "my drive", "icloud")


def _configured_data_dir() -> Path:
    configured = os.environ.get(DATA_DIR_ENV_VAR) or dotenv_values().get(DATA_DIR_ENV_VAR)
    return Path(configured).expanduser() if configured else Path("data")


def data_dir_sync_warning(data_dir: Path | None = None) -> str | None:
    """A warning if the data directory sits inside a cloud-synced folder,
    else None."""
    resolved = (data_dir or DATA_DIR).resolve()
    sync_roots = [Path(os.environ[name]).resolve() for name in _SYNC_ENV_VARS if os.environ.get(name)]
    inside_sync_root = any(root == resolved or root in resolved.parents for root in sync_roots)
    folder_names = [part.lower() for part in resolved.parts]
    looks_synced = any(name in part for part in folder_names for name in _SYNC_FOLDER_NAMES)
    if not (inside_sync_root or looks_synced):
        return None
    return (
        f"The data directory {resolved} is inside a cloud-synced folder. The cache "
        "and correlation store are large and written in place, so syncing slows "
        f"builds and can lock or corrupt the DuckDB file. Set {DATA_DIR_ENV_VAR} "
        "(in the environment or .env) to a local folder outside it."
    )


DATA_DIR = _configured_data_dir()
RAW_DIR = DATA_DIR / "raw"
REGISTRY_DIR = DATA_DIR / "registry"
MANIFEST_PATH = DATA_DIR / "manifest.json"


def raw_path(domain_code: str) -> Path:
    return RAW_DIR / f"{domain_code}.parquet"


def list_cached_domains() -> list[str]:
    """Domain codes with a cached raw parquet file, sorted. The heatmap
    page's domain picker reads this instead of a live catalogue call, so it
    works offline against whatever `build` has already cached (architecture.md
    §9), the same way the Leaderboard's domain filter reads the correlation
    store rather than the API."""
    if not RAW_DIR.exists():
        return []
    return sorted(p.stem for p in RAW_DIR.glob("*.parquet"))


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


_LABEL_COLUMNS = ["Domain Code", "Element Code", "Element", "Item Code", "Item", "Unit"]


def load_variable_labels(domain_code: str) -> pd.DataFrame:
    """One row per (element_code, item_code) variable in a domain's cache,
    with its domain_code, element, item and unit labels - the label part of
    storage.registry.build_variable_registry, read from six dictionary-
    encoded columns instead of the whole long-format table. A full-catalogue
    domain such as TCL takes several GB in memory when loaded whole; this
    read takes a few MB, so pages that only need labels (the Leaderboard,
    relationship classification) stay light. Missing units come back as
    None."""
    import pyarrow.parquet as pq

    path = raw_path(domain_code)
    if not path.exists():
        raise FileNotFoundError(
            f"No cached data for domain {domain_code!r} at {path}. "
            f"Run `python -m faostat_corr.cli build --domain {domain_code}` first."
        )
    table = pq.read_table(path, columns=_LABEL_COLUMNS, read_dictionary=_LABEL_COLUMNS)
    labels = table.to_pandas().drop_duplicates(["Element Code", "Item Code"])
    labels = labels.astype(object).where(labels.notna(), None)
    labels = labels.rename(
        columns={
            "Domain Code": "domain_code",
            "Element Code": "element_code",
            "Element": "element",
            "Item Code": "item_code",
            "Item": "item",
            "Unit": "unit",
        }
    ).reset_index(drop=True)
    for column in ("domain_code", "element_code", "item_code"):
        labels[column] = labels[column].astype(str)
    return labels


def load_raw_multi(domain_codes: list[str]) -> pd.DataFrame:
    """Concatenate multiple domains' cached raw data into one long frame.
    variable_id already carries domain_code, so this is all a multi-domain
    build needs before the wide matrix is built - build_wide_matrix and
    build_variable_registry both already group by (Domain Code, Element
    Code, Item Code), so they need no multi-domain-specific logic of their
    own."""
    return pd.concat([load_raw(domain_code) for domain_code in domain_codes], ignore_index=True)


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


def load_area_registry_multi(domain_codes: list[str]) -> pd.DataFrame:
    """Merge multiple domains' area registries. Area codes are FAO/M49-wide,
    not domain-specific, so the same area_code should carry the same
    is_aggregate flag in every domain's registry; duplicates across domains
    are dropped by area_code."""
    registries = [load_area_registry(domain_code) for domain_code in domain_codes]
    return pd.concat(registries, ignore_index=True).drop_duplicates(subset="area_code")


def read_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def domain_manifest_entry(domain_code: str) -> dict | None:
    """A domain's manifest entry (pulled_at, source, rows), or None if it
    has never been successfully built. The single source both incremental
    refresh and the app's offline/freshness display read, rather than each
    tracking pull state on its own."""
    return read_manifest().get(domain_code)


def is_domain_stale(domain_code: str, max_age_hours: float) -> bool:
    """True if a domain has never been pulled, or its last successful pull
    is older than max_age_hours."""
    entry = domain_manifest_entry(domain_code)
    if entry is None:
        return True
    pulled_at = datetime.fromisoformat(entry["pulled_at"])
    return datetime.now(timezone.utc) - pulled_at > timedelta(hours=max_age_hours)


def _update_manifest(domain_code: str, *, source: str, rows: int) -> None:
    manifest = read_manifest()
    manifest[domain_code] = {
        "pulled_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "rows": rows,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
