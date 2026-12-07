from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import pytest

from faostat_corr import cli
from faostat_corr.storage import snapshot
from faostat_corr.storage.snapshot import (
    SnapshotError,
    _StripAuthOnRedirect,
    ensure_snapshot_from_env,
    fetch_snapshot,
    is_populated,
    pack_snapshot,
)


def _make_data_dir(root: Path) -> Path:
    data = root / "data"
    (data / "raw").mkdir(parents=True)
    (data / "registry").mkdir()
    (data / "manifest.json").write_text(json.dumps({"QCL": {"rows": 3}}), encoding="utf-8")
    (data / "correlations.duckdb").write_bytes(b"duckdb-bytes")
    (data / "raw" / "QCL.parquet").write_bytes(b"raw-bytes")
    (data / "registry" / "QCL_area.parquet").write_bytes(b"registry-bytes")
    # Files that must not be packed.
    (data / "raw" / "notes.txt").write_text("scratch", encoding="utf-8")
    (data / ".env").write_text("FAOSTAT_PASSWORD=secret", encoding="utf-8")
    return data


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return path


def test_pack_then_fetch_round_trip(tmp_path):
    source = _make_data_dir(tmp_path)
    out, checksum = pack_snapshot(tmp_path / "out" / "snap.zip", data_dir=source)

    assert checksum == hashlib.sha256(out.read_bytes()).hexdigest()
    assert (tmp_path / "out" / "snap.zip.sha256").read_text(encoding="utf-8").startswith(checksum)
    with zipfile.ZipFile(out) as archive:
        assert sorted(archive.namelist()) == [
            "correlations.duckdb",
            "manifest.json",
            "raw/QCL.parquet",
            "registry/QCL_area.parquet",
        ]

    target = tmp_path / "hosted" / "data"
    assert fetch_snapshot(str(out), target, sha256=checksum) is True
    assert is_populated(target)
    assert (target / "raw" / "QCL.parquet").read_bytes() == b"raw-bytes"
    assert (target / "correlations.duckdb").read_bytes() == b"duckdb-bytes"
    # No leftover staging directories beside the data directory.
    assert [p.name for p in target.parent.iterdir()] == ["data"]


def test_pack_refuses_without_manifest_or_with_open_store(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SnapshotError, match="manifest.json"):
        pack_snapshot(tmp_path / "a.zip", data_dir=empty)

    source = _make_data_dir(tmp_path)
    (source / "correlations.duckdb.wal").write_bytes(b"wal")
    with pytest.raises(SnapshotError, match="wal"):
        pack_snapshot(tmp_path / "b.zip", data_dir=source)


def test_fetch_skips_populated_dir_unless_forced(tmp_path):
    source = _make_data_dir(tmp_path)
    out, _ = pack_snapshot(tmp_path / "snap.zip", data_dir=source)
    target = tmp_path / "target"
    target.mkdir()
    (target / "manifest.json").write_text("{}", encoding="utf-8")

    assert fetch_snapshot(str(out), target) is False
    assert (target / "manifest.json").read_text(encoding="utf-8") == "{}"

    assert fetch_snapshot(str(out), target, force=True) is True
    assert "QCL" in (target / "manifest.json").read_text(encoding="utf-8")


def test_checksum_mismatch_leaves_target_untouched(tmp_path):
    source = _make_data_dir(tmp_path)
    out, _ = pack_snapshot(tmp_path / "snap.zip", data_dir=source)
    target = tmp_path / "target"

    with pytest.raises(SnapshotError, match="Checksum mismatch"):
        fetch_snapshot(str(out), target, sha256="0" * 64)
    assert not is_populated(target)
    assert not any(target.iterdir())


@pytest.mark.parametrize(
    "name",
    ["../escape.parquet", "/abs/manifest.json", "raw/../../x.parquet", "C:/x/manifest.json", "raw/run.exe"],
)
def test_unsafe_or_unexpected_members_are_rejected(tmp_path, name):
    archive = _zip(tmp_path / "bad.zip", {"manifest.json": b"{}", name: b"x"})
    target = tmp_path / "target"

    with pytest.raises(SnapshotError):
        fetch_snapshot(str(archive), target)
    assert not is_populated(target)
    assert not (tmp_path / "escape.parquet").exists()


def test_archive_without_manifest_is_rejected(tmp_path):
    archive = _zip(tmp_path / "nomanifest.zip", {"raw/QCL.parquet": b"x"})
    with pytest.raises(SnapshotError, match="manifest.json"):
        fetch_snapshot(str(archive), tmp_path / "target")


def test_not_a_zip_is_rejected(tmp_path):
    bogus = tmp_path / "bogus.zip"
    bogus.write_bytes(b"<html>not found</html>")
    with pytest.raises(SnapshotError, match="not a valid zip"):
        fetch_snapshot(str(bogus), tmp_path / "target")


def test_non_https_urls_are_refused(tmp_path):
    with pytest.raises(SnapshotError, match="https"):
        fetch_snapshot("http://example.invalid/snap.zip", tmp_path / "target")


def test_ensure_snapshot_from_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no .env here
    target = tmp_path / "target"
    monkeypatch.delenv(snapshot.SNAPSHOT_URL_ENV_VAR, raising=False)
    assert ensure_snapshot_from_env(target) is False

    source = _make_data_dir(tmp_path)
    out, checksum = pack_snapshot(tmp_path / "snap.zip", data_dir=source)
    monkeypatch.setenv(snapshot.SNAPSHOT_URL_ENV_VAR, str(out))
    monkeypatch.setenv(snapshot.SNAPSHOT_SHA256_ENV_VAR, checksum)
    assert ensure_snapshot_from_env(target) is True
    # Already populated: nothing more to do.
    assert ensure_snapshot_from_env(target) is False


def test_redirect_to_another_host_drops_authorization():
    handler = _StripAuthOnRedirect()
    request = urllib.request.Request("https://huggingface.co/datasets/x/resolve/main/snap.zip")
    request.add_header("Authorization", "Bearer token")

    same_host = handler.redirect_request(request, None, 302, "Found", {}, "https://huggingface.co/other")
    other_host = handler.redirect_request(request, None, 302, "Found", {}, "https://cdn.example.org/signed")

    assert same_host.get_header("Authorization") == "Bearer token"
    assert other_host.get_header("Authorization") is None


def test_cli_pack_and_fetch(tmp_path, monkeypatch):
    source = _make_data_dir(tmp_path)
    target = tmp_path / "target"
    monkeypatch.setattr(snapshot, "DATA_DIR", source)
    monkeypatch.setattr(cli, "pack_snapshot", lambda out: pack_snapshot(out, data_dir=source))
    cli.main(["pack-snapshot", "--out", str(tmp_path / "snap.zip")])
    assert (tmp_path / "snap.zip").is_file()

    monkeypatch.setattr(
        cli, "fetch_snapshot", lambda url, **kwargs: fetch_snapshot(url, target, **kwargs)
    )
    cli.main(["fetch-snapshot", "--url", str(tmp_path / "snap.zip")])
    assert is_populated(target)

    monkeypatch.delenv(snapshot.SNAPSHOT_URL_ENV_VAR, raising=False)
    with pytest.raises(SystemExit):
        cli.main(["fetch-snapshot"])


def test_downloads_verify_certificates_against_the_system_trust_store():
    import ssl

    import truststore

    context = snapshot._ssl_context()
    assert isinstance(context, truststore.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True
