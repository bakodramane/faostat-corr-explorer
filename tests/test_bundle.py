"""storage.bundle: pack a data directory, then restore it from a URL."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from faostat_corr.storage import bundle


def _make_data_dir(root: Path) -> Path:
    data = root / "data"
    (data / "raw").mkdir(parents=True)
    (data / "registry").mkdir()
    (data / "raw" / "QCL.parquet").write_bytes(b"raw")
    (data / "registry" / "QCL_area.parquet").write_bytes(b"reg")
    (data / "manifest.json").write_text("{}")
    (data / "correlations.duckdb").write_bytes(b"store")
    (data / "correlations.duckdb.wal").write_bytes(b"wal")
    return data


def test_pack_then_fetch_round_trip(tmp_path):
    source = _make_data_dir(tmp_path / "src")
    archive = tmp_path / "bundle.tar.gz"
    count, digest = bundle.pack_bundle(archive, data_dir=source)
    assert count == 4  # the WAL is left out
    assert len(digest) == 64

    target = tmp_path / "dest" / "data"
    url = archive.as_uri()
    assert bundle.ensure_bundle(url, data_dir=target, expected_sha256=digest) is True
    assert (target / "raw" / "QCL.parquet").read_bytes() == b"raw"
    assert (target / "correlations.duckdb").read_bytes() == b"store"
    assert bundle.read_marker(target)["url"] == url

    # Same URL again: nothing to do.
    assert bundle.ensure_bundle(url, data_dir=target) is False


def test_ensure_without_url_is_noop(tmp_path, monkeypatch):
    monkeypatch.delenv(bundle.DATA_URL_ENV_VAR, raising=False)
    assert bundle.ensure_bundle(None, data_dir=tmp_path / "data") is False
    assert not (tmp_path / "data").exists()


def test_checksum_mismatch_refused(tmp_path):
    source = _make_data_dir(tmp_path / "src")
    archive = tmp_path / "bundle.tar.gz"
    bundle.pack_bundle(archive, data_dir=source)
    with pytest.raises(ValueError, match="checksum"):
        bundle.fetch_bundle(archive.as_uri(), data_dir=tmp_path / "dest", expected_sha256="0" * 64)


def test_pack_requires_a_store(tmp_path):
    (tmp_path / "data").mkdir()
    with pytest.raises(FileNotFoundError):
        bundle.pack_bundle(tmp_path / "b.tar.gz", data_dir=tmp_path / "data")


def test_path_traversal_refused(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("correlations.duckdb", "../escape.txt"):
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="escapes"):
        bundle.fetch_bundle(archive.as_uri(), data_dir=tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()
