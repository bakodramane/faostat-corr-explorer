from __future__ import annotations

import pandas as pd

DEFAULT_MIN_VARIABLE_COVERAGE = 0.0


def exclude_aggregate_areas(raw: pd.DataFrame, area_registry: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose Area Code is flagged as an aggregate (region, income
    group, World) in the area registry (architecture.md §3.3). Default
    behaviour excludes aggregates; callers wanting region-level analysis
    should skip this filter."""
    aggregate_codes = set(area_registry.loc[area_registry["is_aggregate"], "area_code"])
    if not aggregate_codes:
        return raw
    return raw.loc[~raw["Area Code"].isin(aggregate_codes)].copy()


def filter_by_variable_coverage(
    raw: pd.DataFrame, min_variable_coverage: float = DEFAULT_MIN_VARIABLE_COVERAGE
) -> pd.DataFrame:
    """Drop variables (domain, element, item) whose fill rate across the
    dataset's (area, year) grid falls below min_variable_coverage, before the
    variable ever enters the wide matrix (architecture.md §3.4)."""
    if min_variable_coverage <= 0.0:
        return raw
    total_keys = raw[["Area Code", "Year"]].drop_duplicates().shape[0]
    if total_keys == 0:
        return raw

    group_cols = ["Domain Code", "Element Code", "Item Code"]
    fill_rate = raw.groupby(group_cols)["Value"].count() / total_keys
    keep = fill_rate[fill_rate >= min_variable_coverage].reset_index()[group_cols]
    return raw.merge(keep, on=group_cols, how="inner")
