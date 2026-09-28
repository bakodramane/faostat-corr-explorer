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


def _read_area_group_frame(path_or_buffer) -> pd.DataFrame:
    """Shared parser for a FAOSTAT Country-Group CSV (review item B4, area-
    *group* membership): one row per (group, member country) pair -
    "Country Group Code","Country Group","Country Code","Country","ISO2",
    "ISO3" is the schema FAOSTAT itself publishes it under (confirmed
    directly by the maintainer, since this environment's network policy
    blocks fetching or verifying it live). A country legitimately appears
    under several groups at once (its region, an income group, "World"),
    unlike area_registry's aggregate_type, which marks the *group* row
    itself rather than membership in it - so this is a genuinely different
    table, not a restatement of one the codebase already has.

    Column names are matched case-insensitively and only the group-code
    column, the group-name column, or the member-code column that's
    actually present is required - not all three - so a differently
    laid-out export of the same data (e.g. missing ISO columns, or only a
    group code and no name) still works."""
    frame = pd.read_csv(path_or_buffer, dtype=str)
    frame = frame.rename(columns=lambda c: c.strip())

    def _find(*candidates: str) -> str | None:
        lowered = {c.lower(): c for c in frame.columns}
        for candidate in candidates:
            if candidate in lowered:
                return lowered[candidate]
        return None

    group_code_col = _find("country group code", "group code", "group_code")
    group_name_col = _find("country group", "group", "group_name", "group name")
    area_code_col = _find("country code", "area code", "area_code")

    if area_code_col is None:
        raise KeyError(
            "No member area-code column found in this Country-Group CSV - "
            f"expected one of 'Country Code'/'Area Code'; got columns {list(frame.columns)}."
        )
    if group_code_col is None and group_name_col is None:
        raise KeyError(
            "No group-code or group-name column found in this Country-Group "
            f"CSV - expected one of 'Country Group Code'/'Country Group'; "
            f"got columns {list(frame.columns)}."
        )

    frame = frame.dropna(subset=[area_code_col])
    frame[area_code_col] = frame[area_code_col].astype(str).str.strip()
    if group_code_col is not None:
        frame[group_code_col] = frame[group_code_col].astype(str).str.strip()
    if group_name_col is not None:
        frame[group_name_col] = frame[group_name_col].astype(str).str.strip()

    frame.attrs["group_code_col"] = group_code_col
    frame.attrs["group_name_col"] = group_name_col
    frame.attrs["area_code_col"] = area_code_col
    return frame


def list_area_groups(path_or_buffer) -> pd.DataFrame:
    """The distinct groups present in a Country-Group CSV (review item B4),
    for populating a picker (e.g. the app's group selectbox) without first
    knowing what's in the file - one row per distinct group, with whichever
    of `group_code`/`group_name` the file actually carries plus a
    `member_count`."""
    frame = _read_area_group_frame(path_or_buffer)
    group_code_col = frame.attrs["group_code_col"]
    group_name_col = frame.attrs["group_name_col"]
    area_code_col = frame.attrs["area_code_col"]

    key_cols = [c for c in (group_code_col, group_name_col) if c is not None]
    groups = frame.groupby(key_cols, as_index=False)[area_code_col].nunique()
    groups = groups.rename(columns={area_code_col: "member_count"})
    rename_map = {}
    if group_code_col is not None:
        rename_map[group_code_col] = "group_code"
    if group_name_col is not None:
        rename_map[group_name_col] = "group_name"
    return (
        groups.rename(columns=rename_map)
        .sort_values(list(rename_map.values()))
        .reset_index(drop=True)
    )


def area_codes_for_group(path_or_buffer, group: str) -> list[str]:
    """Member area codes for one group (a region, income group, or other
    named/coded group FAO publishes - e.g. "Africa" or "5100") from a
    Country-Group CSV (review item B4's area-*group* scoping), for direct
    use as `area_codes` anywhere else in the pipeline already accepts it
    (`filter_by_area_codes`, `compute_config_hash`, `app/rebuild.py`, the
    CLI's `--area-codes`-shaped parameters) - area-group scoping is
    implemented as *resolving a group to its member codes*, not as a
    separate filter, so every pipeline that already understands a custom
    area-code scope understands a group scope for free.

    `group` is matched case-insensitively and stripped, against a group
    code or a group name, whichever the file carries and matches. Raises
    `ValueError` naming the groups actually present if nothing matches -
    a silent empty scope would otherwise look identical to "this region
    genuinely has no member data cached", which is a different, much
    quieter failure than "you mistyped the group name"."""
    frame = _read_area_group_frame(path_or_buffer)
    group_code_col = frame.attrs["group_code_col"]
    group_name_col = frame.attrs["group_name_col"]
    area_code_col = frame.attrs["area_code_col"]

    query = str(group).strip().lower()
    mask = pd.Series(False, index=frame.index)
    if group_code_col is not None:
        mask |= frame[group_code_col].str.lower() == query
    if group_name_col is not None:
        mask |= frame[group_name_col].str.lower() == query

    matched = frame.loc[mask]
    if matched.empty:
        # Built from the already-parsed `frame`, not by re-reading
        # `path_or_buffer` (e.g. via list_area_groups) - a file-like buffer
        # (an uploaded file, an io.StringIO) has already been consumed by
        # the read above, and a second pd.read_csv against it would hit EOF
        # and fail with an unrelated, much more confusing error.
        names_col = group_name_col or group_code_col
        available = sorted(frame[names_col].unique().tolist())
        raise ValueError(
            f"No group matched {group!r} in this Country-Group CSV. Available "
            f"groups: {available}."
        )
    return matched[area_code_col].dropna().unique().tolist()
