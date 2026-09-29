from __future__ import annotations

import logging

import pandas as pd
import pytest

from faostat_corr.transform.flags import (
    DEFAULT_FLAG_CLASS,
    FLAG_FILTERS,
    classify_flag,
    filter_by_flag,
)


def test_classify_flag_official_includes_blank_and_a():
    assert classify_flag("") == "official"
    assert classify_flag("A") == "official"


def test_classify_flag_estimated_or_imputed():
    for flag in ("E", "F", "I"):
        assert classify_flag(flag) == "estimated_or_imputed"


def test_classify_flag_other_for_missing_break_and_external_flags():
    for flag in ("B", "L", "M", "O", "P", "Q", "U", "X"):
        assert classify_flag(flag) == "other"


def test_classify_flag_strips_whitespace():
    assert classify_flag(" A ") == "official"
    assert classify_flag("  ") == "official"  # strips to blank


def test_classify_flag_unknown_falls_back_to_default_and_logs_once(caplog):
    with caplog.at_level(logging.WARNING):
        assert classify_flag("Z") == DEFAULT_FLAG_CLASS
        assert classify_flag("Z") == DEFAULT_FLAG_CLASS  # second call, no new warning
    warnings = [r for r in caplog.records if "Unrecognised observation flag" in r.message]
    assert len(warnings) == 1


def _raw(flags: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"Value": range(len(flags)), "Flag": flags})


def test_filter_by_flag_all_is_a_noop():
    raw = _raw(["A", "E", "X"])
    filtered = filter_by_flag(raw, "all")
    assert len(filtered) == len(raw)


def test_filter_by_flag_exclude_estimated_drops_only_estimated_or_imputed():
    raw = _raw(["A", "E", "F", "I", "X", ""])
    filtered = filter_by_flag(raw, "exclude_estimated")
    assert list(filtered["Flag"]) == ["A", "X", ""]


def test_filter_by_flag_official_only_keeps_only_official():
    raw = _raw(["A", "E", "X", "", "P"])
    filtered = filter_by_flag(raw, "official_only")
    assert list(filtered["Flag"]) == ["A", ""]


def test_filter_by_flag_raises_on_unknown_filter_name():
    raw = _raw(["A"])
    with pytest.raises(ValueError):
        filter_by_flag(raw, "bogus")
    assert "bogus" not in FLAG_FILTERS


def test_filter_by_flag_raises_clearly_when_no_flag_column_and_filter_is_not_all():
    raw = pd.DataFrame({"Value": [1.0, 2.0]})  # no Flag column - predates flag tracking
    with pytest.raises(KeyError, match="predates flag tracking"):
        filter_by_flag(raw, "official_only")


def test_filter_by_flag_all_is_a_noop_even_without_a_flag_column():
    """"all" must stay usable against an old cache with no Flag column at
    all - the whole point of "all" being the backward-compatible default."""
    raw = pd.DataFrame({"Value": [1.0, 2.0]})
    filtered = filter_by_flag(raw, "all")
    assert len(filtered) == 2


def test_filter_by_flag_correlation_driven_by_estimated_cells_drops_under_official_only():
    """A pair whose correlation is entirely carried by estimated-flagged
    cells should lose those cells under official_only - the scenario the
    review finding is actually about (part of a correlation reflecting an
    estimation rule, not genuine co-movement)."""
    raw = pd.DataFrame(
        {
            "Area Code": ["2", "2", "2", "2", "3", "3"],
            "Year": [2020, 2021, 2022, 2023, 2020, 2021],
            "Value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "Flag": ["E", "E", "E", "E", "A", "A"],
        }
    )
    official_only = filter_by_flag(raw, "official_only")
    assert len(official_only) == 2
    assert set(official_only["Area Code"]) == {"3"}
