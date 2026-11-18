from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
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


def _file_stamp(path: Path) -> tuple[int, int] | None:
    """(mtime_ns, size) of a file, or None if it doesn't exist."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


# (data_dir, *per-domain (domain, pulled_at, rows, source, raw_stamp,
# registry_stamp)). Strings, ints and None only, so it is hashable and usable
# as a Streamlit cache key.
Revision = tuple


@dataclass(frozen=True, eq=False)
class CacheSnapshot:
    """The cache manifest as read at one moment - once per dashboard rerun.

    Everything on a page that describes the cache (the freshness caption, an
    export's data vintage) and everything that decides whether a cached
    matrix is still current (`revision`) reads from this one object, so the
    provenance shown is the provenance the result was keyed on, and a domain
    refreshed mid-rerun can't make the two disagree.

    `data_dir` is part of every revision, so pointing the dashboard at another
    data directory can't be served from a matrix built from the first."""

    data_dir: str
    manifest: dict = field(default_factory=dict)

    def entry(self, domain_code: str) -> dict | None:
        return self.manifest.get(domain_code)

    def pulled_at(self, domain_code: str) -> str | None:
        return (self.entry(domain_code) or {}).get("pulled_at")

    def revision(self, domain_codes: Iterable[str], *, exclude_aggregates: bool = False) -> Revision:
        """A compact, hashable fingerprint of the raw data behind `domain_codes`.

        Per domain it holds the manifest's pulled_at/rows/source - which
        `save_raw` rewrites on every save, so any change made through the normal
        cache writer changes it - plus two file stamps for the cases the
        manifest can't cover: the raw parquet's (mtime, size) when the manifest
        has no entry (a cache that predates the manifest, whose entry would
        otherwise be a constant None that never invalidates), and, only when
        aggregates are excluded, the area registry's, since a changed registry
        changes which rows survive aggregate filtering. Domains outside the
        selection are not part of it, so refreshing one leaves the others'
        cached matrices in use."""
        parts = []
        for domain_code in sorted(set(domain_codes)):
            entry = self.entry(domain_code)
            raw_stamp = _file_stamp(raw_path(domain_code)) if entry is None else None
            registry_stamp = _file_stamp(area_registry_path(domain_code)) if exclude_aggregates else None
            parts.append(
                (
                    domain_code,
                    (entry or {}).get("pulled_at"),
                    (entry or {}).get("rows"),
                    (entry or {}).get("source"),
                    raw_stamp,
                    registry_stamp,
                )
            )
        return (str(self.data_dir), *parts)


def read_cache_snapshot() -> CacheSnapshot:
    """Read the manifest once and return it with the configured data dir."""
    return CacheSnapshot(data_dir=str(DATA_DIR), manifest=read_manifest())


def _update_manifest(domain_code: str, *, source: str, rows: int) -> None:
    manifest = read_manifest()
    manifest[domain_code] = {
        "pulled_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "rows": rows,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
