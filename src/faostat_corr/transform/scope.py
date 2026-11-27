"""Load and filter a multi-domain scope one domain at a time.

Concatenating every cached domain's raw long-format rows before pivoting
needs several times the memory of the final wide matrix: the full FAOSTAT
bulk is roughly 70 million country-level rows, against a ~15,000 x ~23,000
wide matrix (about 1.4 GB in float32). Here each domain is loaded,
filtered and pivoted on its own, its raw rows are released, and the
per-domain matrices are joined on (area, year) at the end, so peak memory
is set by the largest single domain rather than by the sum of all of them.

The result is the same as filtering and pivoting the concatenation: every
filter except variable coverage acts row by row, and coverage is applied
afterwards against the (area, year) grid of the whole filtered scope,
exactly as filter_by_variable_coverage defines it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from faostat_corr.storage.cache import load_area_registry_multi, load_raw
from faostat_corr.storage.registry import build_variable_registry
from faostat_corr.transform.filters import (
    exclude_aggregate_areas,
    filter_by_area_codes,
    filter_by_year_range,
)
from faostat_corr.transform.flags import DEFAULT_FLAG_FILTER, filter_by_flag
from faostat_corr.transform.wide import (
    VARIABLE_COLUMNS,
    WideMatrix,
    build_official_matrix,
    build_wide_matrix,
)

_EMPTY_RAW = pd.DataFrame(
    {
        col: pd.Series(dtype=object)
        for col in ("Domain Code", "Domain", "Area Code", "Element Code", "Element", "Item Code", "Item", "Unit")
    }
).assign(Year=pd.Series(dtype="Int64"), Value=pd.Series(dtype=float))


@dataclass(frozen=True)
class Scope:
    wide: WideMatrix
    registry: pd.DataFrame | None = None  # build_variable_registry output, if requested
    official: np.ndarray | None = None  # build_official_matrix output, if requested
    # Area code -> country/area name, from the raw "Area" column of every
    # loaded domain (v0.9.0). Built from the filtered rows, so it never needs
    # an area registry and works with aggregates included too.
    area_labels: dict[str, str] = field(default_factory=dict)


@dataclass
class _DomainPart:
    wide: WideMatrix
    registry: pd.DataFrame | None
    official: np.ndarray | None


def filter_domain_rows(
    raw: pd.DataFrame,
    *,
    area_registry: pd.DataFrame | None,
    area_codes: list[str] | tuple[str, ...] | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
) -> pd.DataFrame:
    """The row-level filters every build path applies before variable
    coverage, in the order cli.correlate has always applied them."""
    if area_registry is not None:
        raw = exclude_aggregate_areas(raw, area_registry)
    raw = filter_by_area_codes(raw, area_codes)
    raw = filter_by_year_range(raw, year_from, year_to)
    return filter_by_flag(raw, flag_filter)


def build_scope(
    domains: list[str],
    *,
    exclude_aggregates: bool,
    min_variable_coverage: float,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: list[str] | tuple[str, ...] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
    with_registry: bool = False,
    with_official: bool = False,
) -> Scope:
    """The filtered raw-levels wide matrix for `domains` - and optionally
    its variable registry and official-flag matrix - built one domain at a
    time (see the module docstring)."""
    domains = sorted(set(domains))
    area_registry = load_area_registry_multi(domains) if exclude_aggregates else None

    parts: list[_DomainPart] = []
    area_labels: dict[str, str] = {}
    grid_keys: list[pd.DataFrame] = []
    value_counts: list[pd.Series] = []
    for domain_code in domains:
        raw = filter_domain_rows(
            load_raw(domain_code),
            area_registry=area_registry,
            area_codes=area_codes,
            year_from=year_from,
            year_to=year_to,
            flag_filter=flag_filter,
        )
        if raw.empty:
            continue
        area_labels.update(area_labels_from_raw(raw))
        if min_variable_coverage > 0.0:
            grid_keys.append(raw[["Area Code", "Year"]].drop_duplicates())
            value_counts.append(raw.groupby(VARIABLE_COLUMNS)["Value"].count())
        wide = build_wide_matrix(raw)
        parts.append(
            _DomainPart(
                wide=wide,
                registry=build_variable_registry(raw) if with_registry else None,
                official=build_official_matrix(raw, wide) if with_official else None,
            )
        )
        del raw

    if min_variable_coverage > 0.0 and parts:
        parts = _apply_variable_coverage(parts, grid_keys, value_counts, min_variable_coverage)

    scope = _join_parts(parts, with_registry=with_registry, with_official=with_official)
    return Scope(wide=scope.wide, registry=scope.registry, official=scope.official, area_labels=area_labels)


def area_labels_from_raw(raw: pd.DataFrame) -> dict[str, str]:
    """Area code -> area name from a raw long-format frame's "Area Code" and
    "Area" columns; empty if the frame has no "Area" column."""
    if "Area" not in raw.columns or "Area Code" not in raw.columns:
        return {}
    pairs = raw[["Area Code", "Area"]].drop_duplicates(subset="Area Code").dropna()
    return dict(zip(pairs["Area Code"].astype(str), pairs["Area"].astype(str)))


def _apply_variable_coverage(
    parts: list[_DomainPart],
    grid_keys: list[pd.DataFrame],
    value_counts: list[pd.Series],
    min_variable_coverage: float,
) -> list[_DomainPart]:
    """filter_by_variable_coverage, applied to already-pivoted parts: a
    variable's fill rate is its non-missing Value count over the number of
    distinct (Area Code, Year) pairs in the whole filtered scope."""
    total_keys = pd.concat(grid_keys, ignore_index=True).drop_duplicates().shape[0]
    if total_keys == 0:
        return parts
    fill_rate = pd.concat(value_counts) / total_keys
    keep = set(fill_rate[fill_rate >= min_variable_coverage].index)

    kept_parts = []
    for part in parts:
        col_mask = np.fromiter((v in keep for v in part.wide.variables), dtype=bool, count=len(part.wide.variables))
        if not col_mask.any():
            continue
        values = part.wide.values[:, col_mask]
        # A row survives only if a kept variable has a value there, as when
        # pivoting rows that already passed the coverage filter.
        row_mask = ~np.isnan(values).all(axis=1)
        variables = [v for v, k in zip(part.wide.variables, col_mask) if k]
        registry = part.registry
        if registry is not None:
            registry = registry[registry["variable_id"].isin(keep)].reset_index(drop=True)
        official = part.official[np.ix_(row_mask, col_mask)] if part.official is not None else None
        kept_parts.append(
            _DomainPart(
                wide=WideMatrix(
                    values=values[row_mask],
                    observation_keys=[k for k, r in zip(part.wide.observation_keys, row_mask) if r],
                    variables=variables,
                    labels={v: label for v, label in part.wide.labels.items() if v in keep},
                ),
                registry=registry,
                official=official,
            )
        )
    return kept_parts


def _join_parts(parts: list[_DomainPart], *, with_registry: bool, with_official: bool) -> Scope:
    """Join per-domain wide matrices on (area, year): rows are the sorted
    union of every part's observation keys, columns the sorted union of
    their variables - the order a single pivot over all domains gives."""
    if not parts:
        empty = WideMatrix(values=np.empty((0, 0), dtype=np.float32), observation_keys=[], variables=[], labels={})
        registry = build_variable_registry(_EMPTY_RAW) if with_registry else None
        official = np.empty((0, 0), dtype=np.float32) if with_official else None
        return Scope(wide=empty, registry=registry, official=official)
    if len(parts) == 1:
        part = parts[0]
        return Scope(wide=part.wide, registry=part.registry, official=part.official)

    observation_keys = sorted(set().union(*(p.wide.observation_keys for p in parts)))
    variables = sorted(v for p in parts for v in p.wide.variables)
    if len(set(variables)) != len(variables):
        raise ValueError("The same variable appears in more than one cached domain file.")
    row_of = {key: i for i, key in enumerate(observation_keys)}
    col_of = {v: j for j, v in enumerate(variables)}

    def _join(matrices: list[np.ndarray]) -> np.ndarray:
        out = np.full((len(observation_keys), len(variables)), np.nan, dtype=np.float32)
        for part, matrix in zip(parts, matrices):
            rows = np.fromiter((row_of[k] for k in part.wide.observation_keys), dtype=np.int64)
            cols = np.fromiter((col_of[v] for v in part.wide.variables), dtype=np.int64)
            out[rows[:, None], cols[None, :]] = matrix
        return out

    labels: dict = {}
    for part in parts:
        labels.update(part.wide.labels)
    wide = WideMatrix(
        values=_join([p.wide.values for p in parts]),
        observation_keys=observation_keys,
        variables=variables,
        labels=labels,
    )
    registry = None
    if with_registry:
        registry = pd.concat([p.registry for p in parts], ignore_index=True)
        registry = registry.sort_values(["domain_code", "element_code", "item_code"], kind="stable")
        registry = registry.reset_index(drop=True)
    official = _join([p.official for p in parts]) if with_official else None
    return Scope(wide=wide, registry=registry, official=official)
