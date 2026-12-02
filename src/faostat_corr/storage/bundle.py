"""Pack the data directory into one archive, and restore it on a host that
cannot build it.

A full-catalogue build needs around 16 GB of memory and two hours (README,
"Build the full FAOSTAT cache and store"), far beyond what a hosted
dashboard such as Streamlit Community Cloud offers. The workflow is to build
on a capable machine, `faostat-corr pack-data` the result, upload the archive
somewhere reachable over HTTPS (a GitHub release asset works), and point the
hosted app at it with FAOSTAT_CORR_DATA_URL. On first start the app
downloads and unpacks it into its data directory; a marker file records the
URL, so publishing a new archive under a new URL replaces the old data on the
next start and an unchanged URL is never fetched twice.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tarfile
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from faostat_corr.storage.cache import DATA_DIR

logger = logging.getLogger(__name__)

DATA_URL_ENV_VAR = "FAOSTAT_CORR_DATA_URL"
DATA_SHA256_ENV_VAR = "FAOSTAT_CORR_DATA_SHA256"
MARKER_NAME = ".bundle.json"
# DuckDB's write-ahead log and temporary files, and the bundle marker itself,
# describe this machine's state rather than the data.
_SKIP_SUFFIXES = (".wal", ".tmp", ".lock")
_CHUNK = 1 << 20


def _bundle_members(data_dir: Path) -> list[Path]:
    members = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.name == MARKER_NAME or path.name.endswith(_SKIP_SUFFIXES):
            continue
        members.append(path)
    return members


def pack_bundle(out: Path, data_dir: Path = DATA_DIR) -> tuple[int, str]:
    """Write every file under `data_dir` to a gzipped tar at `out`, with
    paths relative to `data_dir`. Returns (file count, sha256 of the
    archive). Parquet and DuckDB are already compressed, so a low gzip level
    keeps packing fast without making the archive noticeably larger."""
    data_dir = data_dir.resolve()
    out = out.resolve()
    if not (data_dir / "correlations.duckdb").exists():
        raise FileNotFoundError(
            f"No correlation store at {data_dir / 'correlations.duckdb'}; run `faostat-corr correlate` first."
        )
    members = [path for path in _bundle_members(data_dir) if path != out]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, mode="w:gz", compresslevel=1) as archive:
        for path in members:
            archive.add(path, arcname=path.relative_to(data_dir).as_posix(), recursive=False)
    return len(members), _sha256(out)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract(archive: tarfile.TarFile, destination: Path) -> None:
    """Extract regular files and directories only, refusing any member that
    would land outside `destination` (absolute paths, `..`, links)."""
    destination = destination.resolve()
    for member in archive.getmembers():
        if not (member.isfile() or member.isdir()):
            raise ValueError(f"Refusing archive member {member.name!r}: not a regular file or directory.")
        target = (destination / member.name).resolve()
        if target != destination and destination not in target.parents:
            raise ValueError(f"Refusing archive member {member.name!r}: it escapes the data directory.")
    if hasattr(tarfile, "data_filter"):
        archive.extractall(destination, filter="data")
    else:  # pragma: no cover - Python < 3.11.4
        archive.extractall(destination)


def read_marker(data_dir: Path = DATA_DIR) -> dict | None:
    try:
        return json.loads((data_dir / MARKER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fetch_bundle(url: str, data_dir: Path = DATA_DIR, expected_sha256: str | None = None) -> int:
    """Download the archive at `url` and unpack it into `data_dir`,
    replacing the files it contains. Returns the number of files written."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir.parent) as scratch:
        scratch_dir = Path(scratch)
        archive_path = scratch_dir / "bundle.tar.gz"
        request = urllib.request.Request(url, headers={"User-Agent": "faostat-corr-explorer"})
        with urllib.request.urlopen(request, timeout=60) as response, archive_path.open("wb") as handle:
            shutil.copyfileobj(response, handle, _CHUNK)
        digest = _sha256(archive_path)
        if expected_sha256 and digest.lower() != expected_sha256.strip().lower():
            raise ValueError(f"Data bundle checksum mismatch: expected {expected_sha256}, got {digest}.")

        staging = scratch_dir / "unpacked"
        staging.mkdir()
        with tarfile.open(archive_path, mode="r:*") as archive:
            _safe_extract(archive, staging)
        if not (staging / "correlations.duckdb").exists():
            raise ValueError("The data bundle has no correlations.duckdb at its top level.")

        files = [path for path in staging.rglob("*") if path.is_file()]
        for path in files:
            target = data_dir / path.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
        # A stale write-ahead log from a previous store would be replayed
        # against the new one.
        for wal in data_dir.glob("*.duckdb.wal"):
            wal.unlink()

    marker = {
        "url": url,
        "sha256": digest,
        "files": len(files),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (data_dir / MARKER_NAME).write_text(json.dumps(marker, indent=2), encoding="utf-8")
    return len(files)


def ensure_bundle(
    url: str | None = None, data_dir: Path = DATA_DIR, expected_sha256: str | None = None
) -> bool:
    """Fetch the bundle if a URL is configured and this data directory has
    not already been populated from that same URL. Returns True when a
    download happened. With no URL configured this is a no-op, so a local
    install that builds its own data is unaffected."""
    url = url or os.environ.get(DATA_URL_ENV_VAR)
    if not url:
        return False
    expected_sha256 = expected_sha256 or os.environ.get(DATA_SHA256_ENV_VAR)
    marker = read_marker(data_dir)
    if marker and marker.get("url") == url and (data_dir / "correlations.duckdb").exists():
        return False
    logger.info("Fetching the data bundle from %s", url)
    count = fetch_bundle(url, data_dir=data_dir, expected_sha256=expected_sha256)
    logger.info("Unpacked %d files into %s", count, data_dir)
    return True
