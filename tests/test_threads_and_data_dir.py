from __future__ import annotations

from pathlib import Path

import pytest

from faostat_corr.engine import threads
from faostat_corr.storage import cache


@pytest.fixture
def clean_thread_env(monkeypatch):
    for name in (threads.THREADS_ENV_VAR, "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)


def test_default_thread_count_is_half_the_logical_cpus(monkeypatch, clean_thread_env):
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 14)
    assert threads.default_thread_count() == 7
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 1)
    assert threads.default_thread_count() == 1
    monkeypatch.setattr(threads.os, "cpu_count", lambda: None)
    assert threads.default_thread_count() == 1


def test_explicit_thread_setting_wins(monkeypatch, clean_thread_env):
    monkeypatch.setenv(threads.THREADS_ENV_VAR, "3")
    assert threads.default_thread_count() == 3
    monkeypatch.setenv(threads.THREADS_ENV_VAR, "0")
    assert threads.default_thread_count() is None


def test_existing_blas_environment_is_respected(monkeypatch, clean_thread_env):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    assert threads.default_thread_count() is None


def test_limit_blas_threads_zero_leaves_library_alone(monkeypatch, clean_thread_env):
    calls = []
    monkeypatch.setattr(threads, "threadpool_limits", lambda **kwargs: calls.append(kwargs))
    assert threads.limit_blas_threads(0) is None
    assert threads.limit_blas_threads(4) == 4
    assert calls == [{"limits": 4, "user_api": "blas"}]


def test_data_dir_defaults_to_local_data(monkeypatch, tmp_path):
    monkeypatch.delenv(cache.DATA_DIR_ENV_VAR, raising=False)
    monkeypatch.setattr(cache, "dotenv_values", lambda: {})
    assert cache._configured_data_dir() == Path("data")


def test_data_dir_from_environment_or_dotenv(monkeypatch, tmp_path):
    monkeypatch.setenv(cache.DATA_DIR_ENV_VAR, str(tmp_path / "env-dir"))
    monkeypatch.setattr(cache, "dotenv_values", lambda: {cache.DATA_DIR_ENV_VAR: str(tmp_path / "dotenv-dir")})
    assert cache._configured_data_dir() == tmp_path / "env-dir"
    monkeypatch.delenv(cache.DATA_DIR_ENV_VAR)
    assert cache._configured_data_dir() == tmp_path / "dotenv-dir"


def test_sync_warning_inside_synced_root(monkeypatch, tmp_path):
    synced_root = tmp_path / "Corp Drive"
    monkeypatch.setenv("OneDriveCommercial", str(synced_root))
    for name in ("OneDrive", "OneDriveConsumer"):
        monkeypatch.delenv(name, raising=False)
    warning = cache.data_dir_sync_warning(synced_root / "repo" / "data")
    assert warning is not None and cache.DATA_DIR_ENV_VAR in warning
    assert cache.data_dir_sync_warning(tmp_path / "local" / "data") is None


@pytest.mark.parametrize("folder", ["Dropbox", "Google Drive", "OneDrive - Some Org"])
def test_sync_warning_by_folder_name(monkeypatch, tmp_path, folder):
    for name in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer"):
        monkeypatch.delenv(name, raising=False)
    assert cache.data_dir_sync_warning(tmp_path / folder / "data") is not None
