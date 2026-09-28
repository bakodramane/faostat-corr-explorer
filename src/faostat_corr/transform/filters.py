from __future__ import annotations

from collections.abc import Iterable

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


def filter_by_year_range(
    raw: pd.DataFrame, year_from: int | None = None, year_to: int | None = None
) -> pd.DataFrame:
    """Drop rows outside `[year_from, year_to]` (inclusive; either bound may
    be left `None` for an open side) - review item B4's year scoping,
    applied as a row filter before the wide matrix is built, like every
    other filter here, so the per-variable property (architecture.md §2.2)
    holds: narrowing to a year window is a property of each observation,
    not something layered on after the fact.

    A year-on-year transform (`logdiff`/`growth`/`diff`) still loses the
    window's first year regardless of this filter, since it needs a prior
    year to difference against and this filter has, by construction,
    removed any year before `year_from` that could supply one - a property
    of those transforms, not a bug in this filter."""
    if year_from is None and year_to is None:
        return raw
    mask = pd.Series(True, index=raw.index)
    if year_from is not None:
        mask &= raw["Year"] >= year_from
    if year_to is not None:
        mask &= raw["Year"] <= year_to
    return raw.loc[mask].copy()


def filter_by_area_codes(raw: pd.DataFrame, area_codes: Iterable[str] | None) -> pd.DataFrame:
    """Keep only rows whose Area Code is in `area_codes` - a custom area
    scope, e.g. from an uploaded CSV of area codes (review item B4).
    `None` or empty leaves `raw` unchanged, matching the other filters'
    convention that "no scope given" means "don't narrow"."""
    codes = set(area_codes) if area_codes is not None else set()
    if not codes:
        return raw
    return raw.loc[raw["Area Code"].astype(str).isin(codes)].copy()


def read_area_codes_csv(path_or_buffer) -> list[str]:
    """A custom area-code scope from a CSV (review item B4) - the CLI's
    `--areas-file` and the app's file-uploader widget share this, since
    `pandas.read_csv` accepts a file path or a file-like buffer (what
    `st.file_uploader` hands back) identically.

    Looks for a column named "Area Code" or "area_code" (case-insensitive,
    matching the cache's own column naming); falls back to the file's first
    column when neither is present, so a bare single-column list of codes
    also works. Values are read as strings throughout - an area code such
    as "004" would otherwise lose its leading zero to pandas' default
    numeric inference."""
    frame = pd.read_csv(path_or_buffer, dtype=str)
    for candidate in ("Area Code", "area_code", "area code"):
        matches = [c for c in frame.columns if c.strip().lower() == candidate.lower()]
        if matches:
            return frame[matches[0]].dropna().astype(str).str.strip().unique().tolist()
    return frame.iloc[:, 0].dropna().astype(str).str.strip().unique().tolist()
