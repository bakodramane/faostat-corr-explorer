from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

import faostat
import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# The FAOSTAT token expires after 60 minutes; refresh a little early so a
# long-running build never gets caught by a mid-request expiry.
TOKEN_LIFETIME_SECONDS = 55 * 60

# faostat.set_requests_args() *appends* f"{lang}/" to its module-level
# __BASE_URL__ every time it's called, rather than setting it - confirmed
# live: a second call in the same process (re-authenticating after a 401,
# or a second AuthManager instance) produces ".../api/v1/en/en/", and every
# request after that 404s. Captured here, immediately after import and
# before any authenticate() call can mutate it, so authenticate() can reset
# it back to this pristine value each time - keeping repeated
# (re-)authentication idempotent instead of silently corrupting the base
# URL for the rest of the process.
_PRISTINE_BASE_URL = faostat.faostat.__BASE_URL__

T = TypeVar("T")


class AuthError(RuntimeError):
    """Raised when FAOSTAT credentials are missing or authentication fails."""


@dataclass
class AuthManager:
    """Owns the FAOSTAT bearer-token lifecycle: initial login and silent
    re-authentication on expiry or a 401 response.

    Credentials are read from the environment (via a local .env file) on
    every authentication attempt and are never logged or persisted.
    """

    _authenticated_at: float | None = field(default=None, init=False, repr=False)

    def _credentials_from_env(self) -> dict[str, str]:
        load_dotenv()
        token = os.environ.get("FAOSTAT_TOKEN")
        username = os.environ.get("FAOSTAT_USERNAME")
        password = os.environ.get("FAOSTAT_PASSWORD")
        if token:
            return {"token": token}
        if username and password:
            return {"username": username, "password": password}
        raise AuthError(
            "No FAOSTAT credentials found. Set FAOSTAT_TOKEN, or both "
            "FAOSTAT_USERNAME and FAOSTAT_PASSWORD, in your environment or .env file "
            "(see .env.example)."
        )

    def authenticate(self, force: bool = False) -> None:
        """Obtain (or refresh) the bearer token if needed."""
        if not force and self._authenticated_at is not None:
            age = time.monotonic() - self._authenticated_at
            if age < TOKEN_LIFETIME_SECONDS:
                return
        creds = self._credentials_from_env()
        faostat.faostat.__BASE_URL__ = _PRISTINE_BASE_URL
        faostat.set_requests_args(**creds)
        self._authenticated_at = time.monotonic()
        logger.info("Authenticated with the FAOSTAT API.")

    def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Call a faostat.* function, authenticating first and retrying once on a 401."""
        self.authenticate()
        try:
            return fn(*args, **kwargs)
        except requests.exceptions.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 401:
                logger.warning("FAOSTAT token rejected (401); re-authenticating.")
                self.authenticate(force=True)
                return fn(*args, **kwargs)
            raise
