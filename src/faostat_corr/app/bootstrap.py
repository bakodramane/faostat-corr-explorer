"""Start-up step shared by every dashboard page: on a hosted deployment with
an empty data directory, fetch the data snapshot named by
FAOSTAT_CORR_DATA_URL before anything reads the cache (docs/deployment.md).

Locally, with no URL set or a cache already built, this does nothing.
"""

from __future__ import annotations

import os

import streamlit as st

from faostat_corr.storage.snapshot import (
    SNAPSHOT_SHA256_ENV_VAR,
    SNAPSHOT_TOKEN_ENV_VAR,
    SNAPSHOT_URL_ENV_VAR,
    SnapshotError,
    ensure_snapshot_from_env,
)


def _copy_secrets_to_env() -> None:
    """Streamlit Community Cloud keeps app settings in st.secrets. Copy the
    snapshot settings into the environment so the storage layer (which does
    not import Streamlit) sees them; an existing environment value wins."""
    for name in (SNAPSHOT_URL_ENV_VAR, SNAPSHOT_SHA256_ENV_VAR, SNAPSHOT_TOKEN_ENV_VAR):
        if os.environ.get(name):
            continue
        try:
            value = st.secrets.get(name)
        except Exception:  # no secrets.toml at all raises, depending on the Streamlit version
            return
        if value:
            os.environ[name] = str(value)


# Cached for the life of the server process, so the check (and any download)
# runs once, not on every rerun or for every visitor. A failure is cached
# too, so a broken URL does not trigger a download per interaction: fix the
# setting, then reboot the app.
@st.cache_resource(show_spinner="Downloading the data snapshot (first start only)...")
def _ensure_snapshot_once() -> str | None:
    _copy_secrets_to_env()
    try:
        ensure_snapshot_from_env()
    except SnapshotError as exc:
        return str(exc)
    return None


def ensure_data_snapshot() -> None:
    """Call at the top of each page, after st.set_page_config."""
    error = _ensure_snapshot_once()
    if error:
        st.error(
            f"The data snapshot could not be loaded: {error} Check {SNAPSHOT_URL_ENV_VAR} and "
            f"{SNAPSHOT_SHA256_ENV_VAR} in the app settings, then reboot the app."
        )
