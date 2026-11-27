"""v0.9.0: country names, FAOSTAT observation flags and candidate lag in the
pair-level detail helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faostat_corr.app.plotting import recompute_r_n, scatter_dataframe
from faostat_corr.app.rebuild import (
    load_area_labels,
    rebuild_pair_flags,
    rebuild_pair_series,
    rebuild_standardized_matrix,
)
from faostat_corr.engine.correlate import one_vs_all_ranked
from faostat_corr.engine.residuals import compute_residuals
from faostat_corr.storage.cache import save_area_registry, save_raw
from faostat_corr.storage.registry import build_area_registry
from faostat_corr.transform.scope import build_scope
from faostat_corr.transform.transforms import lag_candidates

_AREAS = [("2", "Afghanistan"), ("3", "Albania"), ("4", "Algeria")]
_YEARS = range(2000, 2015)
WHEAT = ("QCL", "5510", "15")
MAIZE = ("QCL", "5510", "56")


def _patch_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr("faostat_corr.storage.cache.DATA_DIR", data_dir)
    monkeypatch.setattr("faostat_corr.storage.cache.RAW_DIR", data_dir / "raw")
    monkeypatch.setattr("faostat_corr.storage.cache.REGISTRY_DIR", data_dir / "registry")
    monkeypatch.setattr("faostat_corr.storage.cache.MANIFEST_PATH", data_dir / "manifest.json")


def _raw(with_flags: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for area_code, area_name in _AREAS:
        for year in _YEARS:
            for item_code, item in (("15", "Wheat"), ("56", "Maize")):
                rows.append(
                    {
                        "Domain Code": "QCL", "Domain": "Crops", "Area Code": area_code, "Area": area_name,
                        "Element Code": "5510", "Element": "Production", "Item Code": item_code,
                        "Item": item, "Year Code": str(year), "Year": year, "Unit": "t",
                        "Value": float(100 + rng.integers(0, 1000)),
                        "Flag": "A" if item_code == "15" else ("E" if year % 2 else "A"),
                    }
                )
    df = pd.DataFrame(rows)
    return df if with_flags else df.drop(columns="Flag")


def _seed(monkeypatch, tmp_path, with_flags: bool = True):
    _patch_data_dir(monkeypatch, tmp_path)
    save_raw("QCL", _raw(with_flags), source="api")
    registry = pd.DataFrame(
        {"code": [c for c, _ in _AREAS], "label": [n for _, n in _AREAS], "aggregate_type": ["0"] * 3}
    )
    save_area_registry("QCL", build_area_registry(registry))


def test_scope_carries_area_labels(monkeypatch, tmp_path):
    _seed(monkeypatch, tmp_path)
    for exclude in (True, False):
        scope = build_scope(["QCL"], exclude_aggregates=exclude, min_variable_coverage=0.0)
        assert scope.area_labels == dict(_AREAS)


def test_load_area_labels_reads_raw_then_falls_back_to_registry(monkeypatch, tmp_path):
    _seed(monkeypatch, tmp_path)
    assert load_area_labels(["QCL"]) == dict(_AREAS)
    assert load_area_labels(["MISSING"]) == {}

    # A raw file without an "Area" column falls back to the area registry.
    save_raw("QCL", _raw().drop(columns="Area"), source="api")
    assert load_area_labels(["QCL"]) == dict(_AREAS)


def test_scatter_dataframe_area_names_optional():
    keys = [("2", 2000), ("9", 2001)]
    plain = scatter_dataframe(np.array([1.0, 2.0]), np.array([3.0, 4.0]), keys)
    assert "area_name" not in plain.columns
    named = scatter_dataframe(np.array([1.0, 2.0]), np.array([3.0, 4.0]), keys, {"2": "Afghanistan"})
    assert list(named.columns) == ["area", "area_name", "year", "x", "y"]
    assert list(named["area_name"]) == ["Afghanistan", "9"]


@pytest.mark.parametrize("transform", ["levels", "logdiff", "within"])
@pytest.mark.parametrize("lag", [1, 2])
def test_rebuild_pair_series_lag_matches_lagged_ranking(monkeypatch, tmp_path, transform, lag):
    """The lagged pair's r and n equal the Explorer's own lagged one-vs-all
    ranking on the full standardised matrix."""
    _seed(monkeypatch, tmp_path)
    standardized, variables, keys = rebuild_standardized_matrix(
        ["QCL"], exclude_aggregates=True, min_variable_coverage=0.0,
        transform=transform, method="pearson", winsorize=0.0,
    )
    target_index = variables.index(WHEAT)
    lagged = lag_candidates(standardized, keys, lag, target_index)
    ranked = one_vs_all_ranked(lagged, variables, {}, target_index, keys, min_overlap=1)
    expected = ranked.set_index("variable_id").loc[[MAIZE]].iloc[0]

    a, b, pair_keys = rebuild_pair_series(
        WHEAT, MAIZE, exclude_aggregates=True, transform=transform, method="pearson",
        winsorize=0.0, lag=lag,
    )
    r, n = recompute_r_n(scatter_dataframe(a, b, pair_keys))
    assert n == expected["n"]
    assert r == pytest.approx(expected["r"], abs=1e-4)

    unlagged = rebuild_pair_series(WHEAT, MAIZE, exclude_aggregates=True, transform=transform,
                                   method="pearson", winsorize=0.0)
    assert recompute_r_n(scatter_dataframe(*unlagged))[1] > n


def test_rebuild_pair_flags_and_legacy_cache(monkeypatch, tmp_path):
    _seed(monkeypatch, tmp_path)
    flags = rebuild_pair_flags(WHEAT, MAIZE, exclude_aggregates=True)
    assert flags[WHEAT][("2", 2001)] == "A"
    assert flags[MAIZE][("2", 2001)] == "E"
    assert flags[MAIZE][("2", 2002)] == "A"

    _seed(monkeypatch, tmp_path, with_flags=False)
    assert rebuild_pair_flags(WHEAT, MAIZE, exclude_aggregates=True) == {WHEAT: {}, MAIZE: {}}


def test_compute_residuals_adds_names_and_observation_flags():
    rng = np.random.default_rng(0)
    keys = [(area, year) for area in ("2", "3") for year in range(2000, 2012)]
    x = rng.normal(size=len(keys))
    y = 2 * x + rng.normal(scale=0.1, size=len(keys))
    y[5] += 10
    x_flags = ["A"] * len(keys)
    y_flags = ["E" if i == 5 else None for i in range(len(keys))]
    result = compute_residuals(
        x, y, x, y, keys, x_obs_flags=x_flags, y_obs_flags=y_flags, area_labels={"2": "Afghanistan"},
    )
    assert list(result.columns[:2]) == ["area", "area_name"]
    assert {"x_obs_flag", "y_obs_flag", "severity"}.issubset(result.columns)
    top = result.iloc[0]
    assert (top["area"], top["year"]) == keys[5]
    assert top["area_name"] == "Afghanistan"
    assert top["y_obs_flag"] == "E"
    assert top["x_obs_flag"] == "A"
    assert (result["severity"] == result["flag"]).all()
    # Missing flags become "" and an unmapped area falls back to its code.
    others = result.iloc[1:]
    assert set(others["y_obs_flag"]) == {""}
    assert set(others.loc[others["area"] == "3", "area_name"]) <= {"3"}
