"""Pack and fetch a data snapshot: the raw cache, area registries, manifest
and correlation store as one zip file.

A full-catalogue build takes hours and several GB of memory, so a hosted
dashboard (Streamlit Community Cloud, a Docker container, a Hugging Face
Space) starts from a snapshot built elsewhere instead of rebuilding. The
dashboard itself never needs FAOSTAT credentials: it only reads these files.

`pack_snapshot` writes the zip and its SHA-256 checksum. `fetch_snapshot`
downloads (or copies) a zip, checks the checksum when one is given, extracts
only the expected files with path checks, and moves `manifest.json` into
place last, so an interrupted fetch never leaves a directory that looks
complete.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import ssl
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import truststore
from dotenv import dotenv_values

from faostat_corr.storage.cache import DATA_DIR

logger = logging.getLogger(__name__)

SNAPSHOT_URL_ENV_VAR = "FAOSTAT_CORR_DATA_URL"
SNAPSHOT_SHA256_ENV_VAR = "FAOSTAT_CORR_DATA_SHA256"
# Optional bearer token for a private download location (for example a
# private Hugging Face dataset). Read from the environment only - never pass
# it on a command line, where it would end up in shell history.
SNAPSHOT_TOKEN_ENV_VAR = "FAOSTAT_CORR_DATA_TOKEN"

MANIFEST_NAME = "manifest.json"
STORE_NAME = "correlations.duckdb"
_TOP_LEVEL_FILES = (MANIFEST_NAME, STORE_NAME)
_SUBDIRS = ("raw", "registry")

# Upper bounds that stop a wrong URL or a malformed archive from filling the
# disk. A 60-domain snapshot is about 0.5 GB.
MAX_DOWNLOAD_BYTES = 10 * 1024**3
MAX_UNCOMPRESSED_BYTES = 20 * 1024**3
_CHUNK = 1024 * 1024


class SnapshotError(RuntimeError):
    """A snapshot could not be packed, downloaded, verified or extracted."""


def is_populated(data_dir: Path = DATA_DIR) -> bool:
    """True when the data directory already holds a cache manifest."""
    return (data_dir / MANIFEST_NAME).is_file()


def _snapshot_files(data_dir: Path) -> list[Path]:
    files = [data_dir / name for name in _TOP_LEVEL_FILES if (data_dir / name).is_file()]
    for subdir in _SUBDIRS:
        folder = data_dir / subdir
        if folder.is_dir():
            files.extend(sorted(folder.glob("*.parquet")))
    return files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_snapshot(out: Path, data_dir: Path = DATA_DIR) -> tuple[Path, str]:
    """Zip the cache and correlation store in `data_dir` into `out`.

    Writes `<out>.sha256` next to it (in `sha256sum` format) and returns the
    zip path and its SHA-256. Stop the dashboard and any `correlate` run
    first: DuckDB may hold unflushed changes in a `.wal` file, which is not
    packed.
    """
    data_dir = Path(data_dir)
    out = Path(out)
    if not is_populated(data_dir):
        raise SnapshotError(f"No {MANIFEST_NAME} in {data_dir.resolve()}: build the cache first.")
    if (data_dir / f"{STORE_NAME}.wal").exists():
        raise SnapshotError(
            f"{STORE_NAME}.wal exists in {data_dir.resolve()}: the store is open or was not closed cleanly. "
            "Stop the dashboard and any correlate run, then try again."
        )
    if not (data_dir / STORE_NAME).is_file():
        logger.warning("No %s in %s: the Leaderboard page will be empty.", STORE_NAME, data_dir.resolve())

    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in _snapshot_files(data_dir):
            archive.write(path, path.relative_to(data_dir).as_posix())
    os.replace(partial, out)
    checksum = sha256_file(out)
    out.with_name(out.name + ".sha256").write_text(f"{checksum}  {out.name}\n", encoding="utf-8")
    return out, checksum


class _StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Drop the Authorization header when a redirect leaves the original host.

    Release and dataset downloads usually redirect to a signed storage URL,
    which rejects (or would leak) a forwarded bearer token.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlparse(newurl).netloc != urlparse(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


def _ssl_context() -> ssl.SSLContext:
    """Verify https certificates against the operating system's trust store
    (Windows certificate store, macOS keychain, Linux system CAs) rather
    than Python's bundled CA list. On a corporate network that inspects
    HTTPS, the organisation's root certificate is installed in the system
    store, so downloads work there without turning verification off.
    Hostname and certificate checks stay on."""
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def _download(url: str, dest: Path, token: str | None, timeout: float) -> None:
    scheme = urlparse(url).scheme.lower()
    if scheme != "https":
        raise SnapshotError(f"Snapshot URLs must use https (got {scheme or 'no scheme'!r}).")
    request = urllib.request.Request(
        url, headers={"Accept": "application/octet-stream", "User-Agent": "faostat-corr-explorer"}
    )
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=_ssl_context()), _StripAuthOnRedirect
    )
    written = 0
    try:
        with opener.open(request, timeout=timeout) as response, dest.open("wb") as handle:
            for chunk in iter(lambda: response.read(_CHUNK), b""):
                written += len(chunk)
                if written > MAX_DOWNLOAD_BYTES:
                    raise SnapshotError(f"Download exceeded {MAX_DOWNLOAD_BYTES} bytes; check the URL.")
                handle.write(chunk)
    except SnapshotError:
        raise
    except Exception as exc:  # urllib raises several unrelated types (URLError, HTTPError, timeouts)
        raise SnapshotError(f"Could not download the snapshot: {exc}") from exc


def _member_target(name: str) -> PurePosixPath | None:
    """The member's relative path if it is one of the expected snapshot
    files, None for a directory entry; raises for anything unsafe or
    unexpected."""
    if name.endswith("/"):
        return None
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in name:
        raise SnapshotError(f"Unsafe path in snapshot: {name!r}")
    if len(path.parts) == 1 and path.name in _TOP_LEVEL_FILES:
        return path
    if len(path.parts) == 2 and path.parts[0] in _SUBDIRS and path.suffix == ".parquet":
        return path
    raise SnapshotError(f"Unexpected file in snapshot: {name!r}")


def _extract(archive_path: Path, staging: Path) -> None:
    try:
        archive = zipfile.ZipFile(archive_path)
    except zipfile.BadZipFile as exc:
        raise SnapshotError(f"The snapshot is not a valid zip file: {exc}") from exc
    with archive:
        members = [(info, _member_target(info.filename)) for info in archive.infolist()]
        members = [(info, target) for info, target in members if target is not None]
        if sum(info.file_size for info, _ in members) > MAX_UNCOMPRESSED_BYTES:
            raise SnapshotError(f"The snapshot expands to more than {MAX_UNCOMPRESSED_BYTES} bytes.")
        if not any(target.as_posix() == MANIFEST_NAME for _, target in members):
            raise SnapshotError(f"The snapshot has no {MANIFEST_NAME}; it was not made by pack-snapshot.")
        for info, target in members:
            dest = staging.joinpath(*target.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, dest.open("wb") as handle:
                shutil.copyfileobj(source, handle, _CHUNK)


def fetch_snapshot(
    url: str,
    data_dir: Path = DATA_DIR,
    *,
    sha256: str | None = None,
    token: str | None = None,
    force: bool = False,
    timeout: float = 120.0,
) -> bool:
    """Download (https URL) or copy (local path) a snapshot zip and unpack it
    into `data_dir`.

    Does nothing and returns False when `data_dir` already holds a manifest,
    unless `force` is set. Returns True once the snapshot is in place.
    Raises SnapshotError, leaving `data_dir` as it was, when the download,
    checksum or archive is wrong.
    """
    data_dir = Path(data_dir)
    if is_populated(data_dir) and not force:
        return False
    data_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=data_dir.parent))
    try:
        local = Path(url).expanduser()
        if "://" not in url and local.is_file():
            archive_path = local
        else:
            archive_path = work / "snapshot.zip"
            logger.info("Downloading the data snapshot from %s", urlparse(url)._replace(query="").geturl())
            _download(url, archive_path, token, timeout)
        if sha256:
            actual = sha256_file(archive_path)
            if actual.lower() != sha256.strip().lower():
                raise SnapshotError(f"Checksum mismatch: expected {sha256.strip()}, got {actual}.")
        staging = work / "staging"
        staging.mkdir()
        _extract(archive_path, staging)

        # manifest.json last: until it lands, is_populated() stays False.
        staged = sorted(p for p in staging.rglob("*") if p.is_file())
        staged.sort(key=lambda p: p.name == MANIFEST_NAME)
        for path in staged:
            dest = data_dir / path.relative_to(staging)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, dest)
        stale_wal = data_dir / f"{STORE_NAME}.wal"
        if stale_wal.exists():
            stale_wal.unlink()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return True


def snapshot_setting(name: str) -> str | None:
    value = os.environ.get(name) or dotenv_values().get(name)
    return value.strip() if value and value.strip() else None


def ensure_snapshot_from_env(data_dir: Path = DATA_DIR) -> bool:
    """Fetch the snapshot named by FAOSTAT_CORR_DATA_URL (environment or
    .env) when the data directory is still empty. Returns True only when a
    snapshot was fetched; False when no URL is set or data is already there.
    """
    url = snapshot_setting(SNAPSHOT_URL_ENV_VAR)
    if not url or is_populated(data_dir):
        return False
    return fetch_snapshot(
        url,
        data_dir,
        sha256=snapshot_setting(SNAPSHOT_SHA256_ENV_VAR),
        token=snapshot_setting(SNAPSHOT_TOKEN_ENV_VAR),
    )
