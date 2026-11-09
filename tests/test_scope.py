"""The wide matrix is built one domain at a time (transform.scope)
with a factorised pivot (transform.wide). Both must give exactly what the
previous concatenate-then-pivot_table pipeline gave, which is reproduced
here as the reference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faostat_corr.app.rebuild import rebuild_transformed_matrix
from faostat_corr.storage.cache import save_area_registry, save_raw
from faostat_corr.storage.registry import build_area_registry, build_variable_registry
from faostat_corr.transform.filters import (
    exclude_aggregate_areas,
    filter_by_area_codes,
    filter_by_variable_coverage,
    filter_by_year_range,
)
from faostat_corr.transform.flags import classify_flag, filter_by_flag
from faostat_corr.transform.scope import build_scope
from faostat_corr.transform.transforms import apply_transform, rank_transform, winsorize_columns
from faostat_corr.transform.wide import build_official_matrix, build_wide_matrix

DOMAINS = ["QCL", "QV", "RL"]
AREAS = [("2", "Afghanistan"), ("3", "Albania"), ("4", "Algeria"), ("10", "Australia"), ("5000", "World")]


def _patch_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr("faostat_corr.storage.cache.DATA_DIR", data_dir)
    monkeypatch.setattr("faostat_corr.storage.cache.RAW_DIR", data_dir / "raw")
    monkeypatch.setattr("faostat_corr.storage.cache.REGISTRY_DIR", data_dir / "registry")
    monkeypatch.setattr("faostat_corr.storage.cache.MANIFEST_PATH", data_dir / "manifest.json")


def _domain_raw(domain_code: str, seed: int) -> pd.DataFrame:
    """A deliberately messy domain: uneven area/year coverage per domain, a
    sparse variable, a repeated cell, a missing Value, a missing Year, an
    aggregate area, and a mix of flags."""
    rng = np.random.default_rng(seed)
    years = range(2000 + seed, 2016 + seed)
    rows = []
    for e_code, element in [("5510", "Production"), ("5312", "Area harvested")]:
        for i_code, item in [("15", "Wheat"), ("27", "Rice"), ("56", "Maize")]:
            sparse = (e_code, i_code) == ("5312", "56")
            for area_code, area in AREAS[seed % 2 :]:
                for year in years:
                    if sparse and year % 5:
                        continue
                    if rng.random() < 0.15:
                        continue
                    rows.append(
                        {
                            "Domain Code": domain_code,
                            "Domain": f"{domain_code} domain",
                            "Area Code": area_code,
                            "Area": area,
                            "Element Code": e_code,
                            "Element": element,
                            "Item Code": i_code,
                            "Item": item,
                            "Year Code": str(year),
                            "Year": year,
                            "Unit": "t",
                            "Value": float(rng.lognormal(5, 1)),
                            "Flag": str(rng.choice(["A", "E", "I", "X", ""])),
                        }
                    )
    df = pd.DataFrame(rows)
    df = pd.concat([df, df.iloc[[3]].assign(Value=df.iloc[3]["Value"] * 3)], ignore_index=True)
    df.loc[5, "Value"] = np.nan
    df["Year"] = df["Year"].astype("Int64")
    df.loc[7, "Year"] = pd.NA
    return df


@pytest.fixture
def cached_domains(monkeypatch, tmp_path) -> dict[str, pd.DataFrame]:
    _patch_data_dir(monkeypatch, tmp_path)
    area_codes = pd.DataFrame(
        {
            "code": [code for code, _ in AREAS],
            "label": [label for _, label in AREAS],
            "aggregate_type": ["0", "0", "0", "0", "+"],
        }
    )
    raws = {}
    for seed, domain_code in enumerate(DOMAINS):
        raws[domain_code] = _domain_raw(domain_code, seed)
        save_raw(domain_code, raws[domain_code])
        save_area_registry(domain_code, build_area_registry(area_codes))
    return raws


def _reference_wide(raw: pd.DataFrame):
    """The previous build_wide_matrix, verbatim in substance."""
    df = raw.dropna(subset=["Value", "Year"]).copy()
    df["variable_id"] = list(zip(df["Domain Code"], df["Element Code"], df["Item Code"]))
    df["obs_key"] = list(zip(df["Area Code"], df["Year"].astype(int)))
    pivot = df.pivot_table(index="obs_key", columns="variable_id", values="Value", aggfunc="mean")
    return pivot.to_numpy(dtype=np.float32), list(pivot.index), list(pivot.columns)


def _reference_official(raw: pd.DataFrame, observation_keys, variables) -> np.ndarray:
    df = raw.dropna(subset=["Value", "Year"]).copy()
    df["variable_id"] = list(zip(df["Domain Code"], df["Element Code"], df["Item Code"]))
    df["obs_key"] = list(zip(df["Area Code"], df["Year"].astype(int)))
    df["is_official"] = (df["Flag"].map(classify_flag) == "official").astype(np.float32)
    pivot = df.pivot_table(index="obs_key", columns="variable_id", values="is_official", aggfunc="mean")
    return pivot.reindex(index=observation_keys, columns=variables).to_numpy(dtype=np.float32)


def _reference_filtered(raws, *, area_registry, coverage, area_codes=None, year_from=None, flag_filter="all"):
    raw = pd.concat([raws[d] for d in DOMAINS], ignore_index=True)
    if area_registry is not None:
        raw = exclude_aggregate_areas(raw, area_registry)
    raw = filter_by_area_codes(raw, area_codes)
    raw = filter_by_year_range(raw, year_from, None)
    raw = filter_by_flag(raw, flag_filter)
    return filter_by_variable_coverage(raw, coverage)


def test_build_wide_matrix_matches_pivot_table_reference(cached_domains):
    raw = pd.concat(cached_domains.values(), ignore_index=True)
    wide = build_wide_matrix(raw)
    values, observation_keys, variables = _reference_wide(raw)

    np.testing.assert_array_equal(wide.values, values)
    assert wide.values.dtype == np.float32
    assert wide.observation_keys == observation_keys
    assert wide.variables == variables
    assert all(type(area) is str and type(year) is int for area, year in wide.observation_keys)


def test_build_official_matrix_matches_pivot_table_reference(cached_domains):
    raw = pd.concat(cached_domains.values(), ignore_index=True)
    wide = build_wide_matrix(raw)
    np.testing.assert_array_equal(
        build_official_matrix(raw, wide), _reference_official(raw, wide.observation_keys, wide.variables)
    )


@pytest.mark.parametrize(
    "exclude_aggregates,coverage,area_codes,year_from,flag_filter",
    [
        (True, 0.0, None, None, "all"),
        (False, 0.0, None, None, "all"),
        (True, 0.3, None, None, "all"),
        (True, 0.3, ["2", "3", "10"], 2003, "exclude_estimated"),
        (False, 0.2, None, None, "official_only"),
    ],
)
def test_build_scope_matches_concatenated_pipeline(
    cached_domains, exclude_aggregates, coverage, area_codes, year_from, flag_filter
):
    area_registry = None
    if exclude_aggregates:
        from faostat_corr.storage.cache import load_area_registry_multi

        area_registry = load_area_registry_multi(DOMAINS)
    reference_raw = _reference_filtered(
        cached_domains,
        area_registry=area_registry,
        coverage=coverage,
        area_codes=area_codes,
        year_from=year_from,
        flag_filter=flag_filter,
    )
    values, observation_keys, variables = _reference_wide(reference_raw)

    scope = build_scope(
        DOMAINS,
        exclude_aggregates=exclude_aggregates,
        min_variable_coverage=coverage,
        area_codes=area_codes,
        year_from=year_from,
        flag_filter=flag_filter,
        with_registry=True,
        with_official=True,
    )

    if coverage > 0:
        # The fixture's sparse variable must actually be dropped, or the
        # coverage path isn't being exercised.
        assert len(scope.wide.variables) < len(build_wide_matrix(pd.concat(cached_domains.values())).variables)
    np.testing.assert_array_equal(scope.wide.values, values)
    assert scope.wide.observation_keys == observation_keys
    assert scope.wide.variables == variables
    np.testing.assert_array_equal(
        scope.official, _reference_official(reference_raw, observation_keys, variables)
    )
    pd.testing.assert_frame_equal(scope.registry, build_variable_registry(reference_raw))
    reference_labels = dict(zip(*build_variable_registry(reference_raw)[["variable_id", "label"]].T.values))
    assert {v: scope.wide.labels[v] for v in variables} == {v: reference_labels[v] for v in variables}


@pytest.mark.parametrize("transform,method", [("logdiff", "pearson"), ("within_log", "spearman")])
def test_rebuild_transformed_matrix_matches_concatenated_pipeline(cached_domains, transform, method):
    from faostat_corr.storage.cache import load_area_registry_multi

    reference_raw = _reference_filtered(
        cached_domains, area_registry=load_area_registry_multi(DOMAINS), coverage=0.3
    )
    values, observation_keys, variables = _reference_wide(reference_raw)
    expected = winsorize_columns(apply_transform(values, observation_keys, transform), 0.01)
    if method == "spearman":
        expected = rank_transform(expected)

    transformed, got_variables, got_keys = rebuild_transformed_matrix(
        DOMAINS,
        exclude_aggregates=True,
        min_variable_coverage=0.3,
        transform=transform,
        method=method,
        winsorize=0.01,
    )
    np.testing.assert_array_equal(transformed, expected)
    assert got_variables == variables
    assert got_keys == observation_keys


def test_build_scope_with_nothing_left_after_filtering(cached_domains):
    scope = build_scope(
        DOMAINS,
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        area_codes=["999"],
        with_registry=True,
        with_official=True,
    )
    assert scope.wide.values.shape == (0, 0)
    assert scope.wide.variables == [] and scope.wide.observation_keys == []
    assert scope.registry.empty
    assert scope.official.shape == (0, 0)


def test_registry_labels_without_units():
    """Index domains (QI, TI) have no Unit at all, so the column reads back
    from parquet as all-NaN float64; others leave some units blank."""
    raw = pd.DataFrame(
        {
            "Domain Code": ["QI", "QI", "CP"],
            "Domain": ["Production indices", "Production indices", "Consumer prices"],
            "Area Code": ["2", "3", "2"],
            "Element Code": ["432", "432", "23013"],
            "Element": ["Gross Production Index Number", "Gross Production Index Number", "Value"],
            "Item Code": ["2051", "2051", "23012"],
            "Item": ["Agriculture", "Agriculture", "Food price inflation"],
            "Year": [2010, 2010, 2010],
            "Unit": [np.nan, np.nan, np.nan],
            "Value": [101.0, 99.0, 3.2],
        }
    )
    labels = build_variable_registry(raw)["label"].tolist()
    assert labels == ["Value - Food price inflation", "Gross Production Index Number - Agriculture"]
    raw["Unit"] = ["", "", "%"]
    assert build_variable_registry(raw)["label"].tolist() == [
        "Value - Food price inflation (%)",
        "Gross Production Index Number - Agriculture",
    ]
