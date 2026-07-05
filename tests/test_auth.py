from __future__ import annotations

import faostat

from faostat_corr.access.auth import AuthManager


def _fake_set_requests_args_that_accumulates(**kwargs):
    """Stands in for the real faostat.set_requests_args, which was confirmed
    live to append f"{lang}/" to its module-level __BASE_URL__ on every call
    rather than setting it - this reproduces that accumulating behaviour so
    AuthManager's defensive reset can be tested without hitting the network."""
    faostat.faostat.__BASE_URL__ += "en/"


def test_authenticate_resets_base_url_across_repeated_calls(monkeypatch):
    monkeypatch.setenv("FAOSTAT_TOKEN", "dummy-token")
    monkeypatch.setattr(faostat, "set_requests_args", _fake_set_requests_args_that_accumulates)
    original_base_url = faostat.faostat.__BASE_URL__

    auth_one = AuthManager()
    auth_one.authenticate()
    after_first = faostat.faostat.__BASE_URL__

    auth_two = AuthManager()
    auth_two.authenticate()
    after_second_instance = faostat.faostat.__BASE_URL__

    auth_one.authenticate(force=True)
    after_forced_reauth = faostat.faostat.__BASE_URL__

    assert after_first == after_second_instance == after_forced_reauth
    assert after_first == original_base_url + "en/"
    assert "en/en" not in after_forced_reauth
