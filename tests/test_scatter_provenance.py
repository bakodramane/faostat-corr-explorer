from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from faostat_corr.app.plotting import recompute_r_n, scatter_dataframe
from faostat_corr.app.rebuild import (
    rebuild_pair_series,
    rebuild_standardized_matrix,
    rebuild_transformed_matrix,
)
from faostat_corr.engine.topk import build_topk_blocks
from faostat_corr.storage.cache import save_area_registry, save_raw
from faostat_corr.storage.correlation_store import open_store, write_topk_block
from faostat_corr.storage.registry import build_area_registry
from faostat_corr.transform.filters import filter_by_variable_coverage
from faostat_corr.transform.flags import FLAG_FILTERS
from faostat_corr.transform.standardize import standardize_columns
from faostat_corr.transform.transforms import TRANSFORMS, apply_transform
from faostat_corr.transform.wide import build_wide_matrix

RAW_COLUMNS = [
    "Domain Code",
    "Domain",
    "Area Code",
    "Area",
    "Element Code",
    "Element",
    "Item Code",
    "Item",
    "Year Code",
    "Year",
    "Unit",
    "Value",
]


def _patch_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr("faostat_corr.storage.cache.DATA_DIR", data_dir)
    monkeypatch.setattr("faostat_corr.storage.cache.RAW_DIR", data_dir / "raw")
    monkeypatch.setattr("faostat_corr.storage.cache.REGISTRY_DIR", data_dir / "registry")
    monkeypatch.setattr("faostat_corr.storage.cache.MANIFEST_PATH", data_dir / "manifest.json")
    return data_dir


def _area_codes() -> pd.DataFrame:
    # "9999" is flagged as an aggregate (World) - a genuinely different
    # aggregate-area setting changes the (area, year) support, not just a
    # cosmetic label.
    return pd.DataFrame(
        {
            "code": ["2", "3", "9999"],
            "label": ["Afghanistan", "Albania", "World"],
            "aggregate_type": ["0", "0", "+"],
        }
    )


def _synthetic_qcl_raw(extra_rows: list | None = None) -> pd.DataFrame:
    rows = []
    for area_code, area_label, offset_x, offset_y in [
        ("2", "Afghanistan", 0, 0),
        ("3", "Albania", 20, 10),
        ("9999", "World", 500, 250),
    ]:
        for i, year in enumerate(range(2010, 2016)):
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5510", "Production", "15", "Wheat", str(year), year, "t",
                    100.0 + offset_x + i * 10,
                ]
            )
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5312", "Area harvested", "15", "Wheat", str(year), year, "ha",
                    50.0 + offset_y + i * 7,
                ]
            )
    if extra_rows:
        rows.extend(extra_rows)
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def test_scatter_reproduces_stored_r_n_for_nondefault_aggregate_setting(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _synthetic_qcl_raw()
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    # Non-default: faostat_corr.cli.correlate()'s own default is
    # exclude_aggregates=True. Building with False here (aggregates
    # included) is exactly the kind of build-time setting a scatter must
    # replay, not silently override with a page's own default widget state.
    exclude_aggregates = False
    min_variable_coverage = 0.0
    transform = "growth"
    method = "pearson"

    filtered = filter_by_variable_coverage(raw, min_variable_coverage)
    wide = build_wide_matrix(filtered)
    transformed = apply_transform(wide.values, wide.observation_keys, transform)
    standardized, variables = standardize_columns(transformed, wide.variables)

    conn = open_store(tmp_path / "correlations.duckdb")
    for block in build_topk_blocks(standardized, variables, top_k=5, block_size=2, min_overlap=5):
        write_topk_block(
            conn,
            block,
            method=method,
            transform=transform,
            config_hash="testhash",
            exclude_aggregates=exclude_aggregates,
            min_variable_coverage=min_variable_coverage,
        )

    stored = conn.execute("SELECT * FROM correlations").fetchdf()
    assert len(stored) == 2  # each of the 2 variables correlated against the other
    row = stored.iloc[0]
    assert bool(row["exclude_aggregates"]) is False
    assert row["n"] == 15  # 3 areas (World included) x 5 growth-observations

    element_a, item_a = row["var_a"].split(":")
    element_b, item_b = row["var_b"].split(":")

    # The fix: rebuild using the row's OWN stored settings.
    rebuilt, rebuilt_variables, observation_keys = rebuild_transformed_matrix(
        [row["domain_a"]],
        exclude_aggregates=bool(row["exclude_aggregates"]),
        min_variable_coverage=float(row["min_variable_coverage"]),
        transform=row["transform"],
        method=row["method"],
    )
    index_a = rebuilt_variables.index((row["domain_a"], element_a, item_a))
    index_b = rebuilt_variables.index((row["domain_b"], element_b, item_b))
    scatter = scatter_dataframe(rebuilt[:, index_a], rebuilt[:, index_b], observation_keys)
    recomputed_r, recomputed_n = recompute_r_n(scatter)

    assert recomputed_n == row["n"]
    assert abs(recomputed_r - row["r"]) < 1e-6

    # Sanity check the scenario is genuinely discriminating: rebuilding with
    # the *wrong* (default) exclude_aggregates=True - the pre-fix bug, which
    # ignored the row's own stored setting - must NOT match n.
    wrong, wrong_variables, wrong_keys = rebuild_transformed_matrix(
        [row["domain_a"]],
        exclude_aggregates=True,
        min_variable_coverage=float(row["min_variable_coverage"]),
        transform=row["transform"],
        method=row["method"],
    )
    wrong_index_a = wrong_variables.index((row["domain_a"], element_a, item_a))
    wrong_index_b = wrong_variables.index((row["domain_b"], element_b, item_b))
    wrong_scatter = scatter_dataframe(
        wrong[:, wrong_index_a], wrong[:, wrong_index_b], wrong_keys
    )
    _, wrong_n = recompute_r_n(wrong_scatter)
    assert wrong_n != row["n"]


def test_rebuild_transformed_matrix_applies_min_variable_coverage(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    thin_variable_row = [
        "QCL", "Crops and livestock products", "2", "Afghanistan", "5510", "Production",
        "56", "Maize", "2010", 2010, "t", 999.0,
    ]
    raw = _synthetic_qcl_raw(extra_rows=[thin_variable_row])
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    _, variables_unfiltered, _ = rebuild_transformed_matrix(
        ["QCL"],
        exclude_aggregates=False,
        min_variable_coverage=0.0,
        transform="growth",
        method="pearson",
    )
    _, variables_filtered, _ = rebuild_transformed_matrix(
        ["QCL"],
        exclude_aggregates=False,
        min_variable_coverage=0.5,
        transform="growth",
        method="pearson",
    )

    thin_variable = ("QCL", "5510", "56")
    assert thin_variable in variables_unfiltered
    assert thin_variable not in variables_filtered


def test_rebuild_standardized_matrix_matches_transform_then_standardize_separately(
    monkeypatch, tmp_path
):
    """review item B2: rebuild_standardized_matrix exists purely to bundle
    rebuild_transformed_matrix + standardize_columns behind one cache
    boundary for the explorer - this pins down that bundling doesn't change
    the result versus calling the two steps separately."""
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _synthetic_qcl_raw()
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    transformed, transformed_variables, transformed_keys = rebuild_transformed_matrix(
        ["QCL"],
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        transform="logdiff",
        method="pearson",
        winsorize=0.01,
    )
    expected_standardized, expected_variables = standardize_columns(
        transformed, transformed_variables
    )

    standardized, variables, keys = rebuild_standardized_matrix(
        ["QCL"],
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        transform="logdiff",
        method="pearson",
        winsorize=0.01,
    )

    assert variables == expected_variables
    assert keys == transformed_keys
    np.testing.assert_allclose(standardized, expected_standardized, equal_nan=True)


# --- Year and area-code scoping (review item B4) ---------------------------


def test_rebuild_transformed_matrix_applies_year_range(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _synthetic_qcl_raw()  # years 2010-2015
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    _, _, keys = rebuild_transformed_matrix(
        ["QCL"],
        exclude_aggregates=False,
        min_variable_coverage=0.0,
        transform="levels",
        method="pearson",
        year_from=2012,
        year_to=2013,
    )

    years_in_scope = {year for _, year in keys}
    assert years_in_scope == {2012, 2013}


def test_rebuild_transformed_matrix_applies_area_codes(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _synthetic_qcl_raw()  # areas "2" (Afghanistan), "3" (Albania), "9999" (World)
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    _, _, keys = rebuild_transformed_matrix(
        ["QCL"],
        exclude_aggregates=False,
        min_variable_coverage=0.0,
        transform="levels",
        method="pearson",
        area_codes=["2"],
    )

    areas_in_scope = {area for area, _ in keys}
    assert areas_in_scope == {"2"}


def test_rebuild_transformed_matrix_year_and_area_scope_are_a_noop_when_unset(
    monkeypatch, tmp_path
):
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _synthetic_qcl_raw()
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    scoped_args = dict(
        exclude_aggregates=False, min_variable_coverage=0.0, transform="levels", method="pearson"
    )
    unscoped = rebuild_transformed_matrix(["QCL"], **scoped_args)
    explicitly_unscoped = rebuild_transformed_matrix(
        ["QCL"], **scoped_args, year_from=None, year_to=None, area_codes=None
    )

    assert unscoped[1] == explicitly_unscoped[1]
    assert unscoped[2] == explicitly_unscoped[2]
    np.testing.assert_array_equal(unscoped[0], explicitly_unscoped[0])


def test_pair_series_matches_full_matrix_path_under_year_and_area_scope(monkeypatch, tmp_path):
    """The scope must be reapplied by rebuild_pair_series, not skipped like
    min_variable_coverage is - unlike coverage, a scope changes which cells
    a surviving variable's own series carries."""
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _nonadditive_wheat_raw(extra_rows=_maize_rows_at_unshared_area())
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    full_r, full_n = _full_path_pair_rn(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        transform="growth",
        method="pearson",
    )
    # _full_path_pair_rn doesn't thread year_from/area_codes through, so
    # apply the same scope directly here to compare a genuinely narrowed
    # full-matrix path against the two-variable path.
    scoped_transformed, scoped_variables, scoped_keys = rebuild_transformed_matrix(
        ["QCL"],
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        transform="growth",
        method="pearson",
        year_from=2003,
        area_codes=["2", "3"],
    )
    scatter = scatter_dataframe(
        scoped_transformed[:, scoped_variables.index(WHEAT_PRODUCTION)],
        scoped_transformed[:, scoped_variables.index(WHEAT_AREA_HARVESTED)],
        scoped_keys,
    )
    scoped_full_r, scoped_full_n = recompute_r_n(scatter)

    pair_r, pair_n = _pair_path_rn(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=True,
        transform="growth",
        method="pearson",
    )
    values_a, values_b, keys = rebuild_pair_series(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=True,
        transform="growth",
        method="pearson",
        year_from=2003,
        area_codes=["2", "3"],
    )
    scoped_pair_scatter = scatter_dataframe(values_a, values_b, keys)
    scoped_pair_r, scoped_pair_n = recompute_r_n(scoped_pair_scatter)

    # Sanity: the scope must have actually narrowed something versus the
    # unscoped pair path, or this test would pass vacuously.
    assert scoped_pair_n < pair_n
    assert scoped_pair_n == scoped_full_n
    assert scoped_pair_r == pytest.approx(scoped_full_r, abs=1e-5)
    assert full_n != scoped_full_n  # full_r/full_n unused otherwise; documents the contrast


# --- Two-variable rebuild path (hardening pass) ---------------------------
#
# rebuild_pair_series rebuilds only the two selected variables' columns, to
# avoid pivoting and transforming a whole domain's ~700+ variables just to
# scatter two of them. These tests pin down that it produces r and n
# identical to the full-matrix rebuild_transformed_matrix, which is the whole
# basis for switching the leaderboard scatter over to it.

WHEAT_PRODUCTION = ("QCL", "5510", "15")
WHEAT_AREA_HARVESTED = ("QCL", "5312", "15")


def _maize_rows_at_unshared_area() -> list:
    """A third variable (Maize) whose only data sits at an area the two wheat
    variables never cover, so the full-domain matrix carries both an extra
    column and extra observation-key rows that the two-variable path does
    not - the wheat pair's r/n must be identical regardless."""
    return [
        [
            "QCL", "Crops and livestock products", "4", "Country4", "5510",
            "Production", "56", "Maize", str(year), year, "t", 300.0 + i * 5,
        ]
        for i, year in enumerate(range(2000, 2010))
    ]


def _nonadditive_wheat_raw(extra_rows: list | None = None) -> pd.DataFrame:
    """Two wheat variables over 3 areas (incl. World) x 10 years, with a
    deliberate area-year interaction and a small periodic term so the series
    are NOT perfectly additive - otherwise `within`/`diff` would collapse to
    zero-variance residuals and give a degenerate (NaN) r that compares equal
    trivially. This makes every one of the six transforms produce a genuine,
    finite r to compare across the two rebuild paths."""
    rows = []
    for a_idx, (area_code, area_label) in enumerate(
        [("2", "Afghanistan"), ("3", "Albania"), ("9999", "World")]
    ):
        for i, year in enumerate(range(2000, 2010)):
            production = 100.0 + 30 * a_idx + 12 * i + 1.5 * a_idx * i + (i % 3) * 4
            area_harvested = 50.0 + 15 * a_idx + 6 * i + 0.8 * a_idx * i + (i % 2) * 3
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5510", "Production", "15", "Wheat", str(year), year, "t",
                    production,
                ]
            )
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5312", "Area harvested", "15", "Wheat", str(year), year, "ha",
                    area_harvested,
                ]
            )
    if extra_rows:
        rows.extend(extra_rows)
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _full_path_pair_rn(
    variable_a,
    variable_b,
    *,
    exclude_aggregates,
    min_variable_coverage,
    transform,
    method,
    winsorize=0.0,
    flag_filter="all",
):
    transformed, variables, keys = rebuild_transformed_matrix(
        [variable_a[0]],
        exclude_aggregates=exclude_aggregates,
        min_variable_coverage=min_variable_coverage,
        transform=transform,
        method=method,
        winsorize=winsorize,
        flag_filter=flag_filter,
    )
    scatter = scatter_dataframe(
        transformed[:, variables.index(variable_a)],
        transformed[:, variables.index(variable_b)],
        keys,
    )
    return recompute_r_n(scatter)


def _pair_path_rn(
    variable_a, variable_b, *, exclude_aggregates, transform, method, winsorize=0.0, flag_filter="all"
):
    values_a, values_b, keys = rebuild_pair_series(
        variable_a,
        variable_b,
        exclude_aggregates=exclude_aggregates,
        transform=transform,
        method=method,
        winsorize=winsorize,
        flag_filter=flag_filter,
    )
    scatter = scatter_dataframe(values_a, values_b, keys)
    return recompute_r_n(scatter)


@pytest.mark.parametrize("transform", TRANSFORMS)
@pytest.mark.parametrize("exclude_aggregates", [True, False])
@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_pair_series_matches_full_matrix_path(
    monkeypatch, tmp_path, transform, exclude_aggregates, method
):
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _nonadditive_wheat_raw(extra_rows=_maize_rows_at_unshared_area())
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    full_r, full_n = _full_path_pair_rn(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=exclude_aggregates,
        min_variable_coverage=0.0,
        transform=transform,
        method=method,
    )
    pair_r, pair_n = _pair_path_rn(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=exclude_aggregates,
        transform=transform,
        method=method,
    )

    # n must match exactly, and the non-additive data must yield a genuine
    # finite r (so this isn't a vacuous NaN == NaN comparison).
    assert pair_n == full_n
    assert pair_n > 0
    assert not math.isnan(full_r)
    assert pair_r == pytest.approx(full_r, abs=1e-5)


def test_pair_series_matches_full_matrix_path_with_logdiff_and_winsorize(monkeypatch, tmp_path):
    """Review item A2's two additions (the logdiff transform and
    winsorisation) both flow through the same per-variable pipeline as every
    other transform, so this pins them down together in the one combination
    the Leaderboard scatter would actually reproduce from a stored row."""
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _nonadditive_wheat_raw(extra_rows=_maize_rows_at_unshared_area())
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    full_r, full_n = _full_path_pair_rn(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        transform="logdiff",
        method="pearson",
        winsorize=0.01,
    )
    pair_r, pair_n = _pair_path_rn(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=True,
        transform="logdiff",
        method="pearson",
        winsorize=0.01,
    )

    assert pair_n == full_n
    assert pair_n > 0
    assert not math.isnan(full_r)
    assert pair_r == pytest.approx(full_r, abs=1e-5)


def test_pair_series_ignores_min_variable_coverage_that_full_path_applies(
    monkeypatch, tmp_path
):
    """min_variable_coverage is a variable-selection filter: applying it in
    the full path (here strong enough to drop the thin Maize variable, but
    keeping both wheat variables) must not change the wheat pair's r/n, so
    the two-variable path is correct to skip it entirely for a pair already
    in the store."""
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _nonadditive_wheat_raw(extra_rows=_maize_rows_at_unshared_area())
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    # 0.5 keeps the well-covered wheat variables, drops the thin Maize one.
    full_r, full_n = _full_path_pair_rn(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=True,
        min_variable_coverage=0.5,
        transform="growth",
        method="pearson",
    )
    pair_r, pair_n = _pair_path_rn(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=True,
        transform="growth",
        method="pearson",
    )

    assert pair_n == full_n
    assert not math.isnan(full_r)
    assert pair_r == pytest.approx(full_r, abs=1e-5)


# --- Observation flag scoping (review item A1) ------------------------------


def _wheat_raw_with_flags(estimated_years: set[int]) -> pd.DataFrame:
    """The same non-additive wheat/maize fixture as above, with a Flag
    column: "E" (estimated) for the given years, "A" (official) elsewhere -
    genuinely different support under exclude_estimated/official_only, not
    just a cosmetic column, so the provenance comparison below is
    discriminating rather than vacuous."""
    raw = _nonadditive_wheat_raw(extra_rows=_maize_rows_at_unshared_area())
    raw["Flag"] = raw["Year"].apply(lambda year: "E" if year in estimated_years else "A")
    return raw


@pytest.mark.parametrize("flag_filter", FLAG_FILTERS)
def test_pair_series_matches_full_matrix_path_under_each_flag_filter(
    monkeypatch, tmp_path, flag_filter
):
    """The two-variable rebuild path must reproduce the full-matrix path
    under every flag_filter setting (review item A1), the same guarantee
    test_pair_series_matches_full_matrix_path already pins down for
    transform/exclude_aggregates."""
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _wheat_raw_with_flags(estimated_years={2004, 2005})
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    full_r, full_n = _full_path_pair_rn(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        transform="growth",
        method="pearson",
        flag_filter=flag_filter,
    )
    pair_r, pair_n = _pair_path_rn(
        WHEAT_PRODUCTION,
        WHEAT_AREA_HARVESTED,
        exclude_aggregates=True,
        transform="growth",
        method="pearson",
        flag_filter=flag_filter,
    )

    assert pair_n == full_n
    assert pair_n > 0
    assert not math.isnan(full_r)
    assert pair_r == pytest.approx(full_r, abs=1e-5)


def test_flag_filter_genuinely_narrows_the_rebuilt_matrix(monkeypatch, tmp_path):
    """Sanity check that the fixture above is discriminating: official_only
    must drop the years flagged "E", not silently no-op."""
    _patch_data_dir(monkeypatch, tmp_path)
    raw = _wheat_raw_with_flags(estimated_years={2004, 2005})
    save_raw("QCL", raw, source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))

    _, _, all_keys = rebuild_transformed_matrix(
        ["QCL"],
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        transform="levels",
        method="pearson",
        flag_filter="all",
    )
    _, _, official_keys = rebuild_transformed_matrix(
        ["QCL"],
        exclude_aggregates=True,
        min_variable_coverage=0.0,
        transform="levels",
        method="pearson",
        flag_filter="official_only",
    )

    assert {year for _, year in official_keys} == {y for _, y in all_keys if y not in (2004, 2005)}
    assert len(official_keys) < len(all_keys)
