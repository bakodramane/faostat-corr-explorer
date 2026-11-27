from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from faostat_corr.storage.cache import (
    area_registry_path,
    load_area_registry,
    load_area_registry_multi,
    load_raw,
    raw_path,
)
from faostat_corr.transform.flags import DEFAULT_FLAG_FILTER
from faostat_corr.transform.scope import area_labels_from_raw, build_scope, filter_domain_rows
from faostat_corr.transform.standardize import standardize_columns
from faostat_corr.transform.transforms import (
    apply_transform,
    lag_candidates,
    rank_transform,
    winsorize_columns,
)
from faostat_corr.transform.wide import ObservationKey, VariableId, build_wide_matrix


def rebuild_transformed_matrix(
    domains: list[str],
    *,
    exclude_aggregates: bool,
    min_variable_coverage: float,
    transform: str,
    method: str,
    winsorize: float = 0.0,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: list[str] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
) -> tuple[np.ndarray, list[VariableId], list[tuple[str, int]]]:
    """Rebuild the transformed wide matrix under an exact build
    configuration: the same load -> filter(aggregates) -> filter(area
    scope) -> filter(year range) -> filter(flags) -> filter(coverage) ->
    transform -> winsorize -> (rank if spearman) pipeline
    faostat_corr.cli.correlate uses before standardising and running the
    blocked top-K builder. Domains are loaded and pivoted one at a time
    (transform.scope.build_scope), so a full-catalogue scope fits in memory.

    Used by the leaderboard scatter to reproduce a stored row's exact
    points from its own recorded provenance, rather than from whatever a
    viewer's current widget state happens to be - a plain, testable
    function rather than inline page code so its output can be checked
    directly against a stored row's r/n.

    year_from/year_to/area_codes (review item B4) narrow the (area, year)
    grid before variable coverage is computed, so coverage reflects the
    scoped grid, not the full one - a variable well-covered globally but
    thin within the chosen scope should be dropped on that basis.
    flag_filter (review item A1) narrows by observation provenance the same
    way, applied at the same point cli.correlate applies it - after the area/
    year scope, before coverage - so a variable whose coverage is thin once
    estimated cells are excluded is dropped on that basis too.
    """
    wide = build_scope(
        domains,
        exclude_aggregates=exclude_aggregates,
        min_variable_coverage=min_variable_coverage,
        year_from=year_from,
        year_to=year_to,
        area_codes=area_codes,
        flag_filter=flag_filter,
    ).wide
    transformed = transform_values(
        wide.values, wide.observation_keys, transform=transform, method=method, winsorize=winsorize
    )
    return transformed, wide.variables, wide.observation_keys


def transform_values(
    values: np.ndarray,
    observation_keys: list[ObservationKey],
    *,
    transform: str,
    method: str,
    winsorize: float = 0.0,
) -> np.ndarray:
    """transform -> winsorize -> (rank if spearman), the step every build
    path applies to a raw-levels wide matrix before standardising."""
    transformed = apply_transform(values, observation_keys, transform)
    transformed = winsorize_columns(transformed, winsorize)
    if method == "spearman":
        transformed = rank_transform(transformed)
    return transformed


def rebuild_standardized_matrix(
    domains: list[str],
    *,
    exclude_aggregates: bool,
    min_variable_coverage: float,
    transform: str,
    method: str,
    winsorize: float = 0.0,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: list[str] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
) -> tuple[np.ndarray, list[VariableId], list[ObservationKey]]:
    """rebuild_transformed_matrix, then standardize_columns - the exact
    load -> filter -> transform -> winsorize -> (rank) -> standardise
    sequence every build path shares (cli.correlate included), wrapped once
    so the explorer can cache the whole thing as a single unit (review item
    B2), keyed on its full configuration, rather than recomputing it on
    every widget interaction. Intended for `st.cache_resource` rather than
    `st.cache_data`: a multi-domain matrix can reach hundreds of megabytes,
    and cache_resource returns the same object to every caller instead of
    cache_data's default deep copy on each cache hit.

    standardize_columns can drop zero-variance or all-missing columns, so
    the returned variable list may be shorter than rebuild_transformed_matrix's
    own - observation_keys is unaffected either way, since standardisation
    only ever drops columns, never rows.
    """
    transformed, variables, observation_keys = rebuild_transformed_matrix(
        domains,
        exclude_aggregates=exclude_aggregates,
        min_variable_coverage=min_variable_coverage,
        transform=transform,
        method=method,
        winsorize=winsorize,
        year_from=year_from,
        year_to=year_to,
        area_codes=area_codes,
        flag_filter=flag_filter,
    )
    standardized, kept_variables = standardize_columns(transformed, variables)
    return standardized, kept_variables, observation_keys


def _pair_row_mask(
    raw: pd.DataFrame, variable_a: VariableId, variable_b: VariableId
) -> np.ndarray:
    """Boolean mask selecting exactly the rows belonging to the two given
    variables. Uses per-code equality on (Domain, Element, Item) rather than
    three independent .isin() sets, which would wrongly also match
    cross-combinations of the two variables' codes."""

    def _matches(variable: VariableId) -> pd.Series:
        domain_code, element_code, item_code = variable
        return (
            (raw["Domain Code"] == domain_code)
            & (raw["Element Code"] == element_code)
            & (raw["Item Code"] == item_code)
        )

    return (_matches(variable_a) | _matches(variable_b)).to_numpy()


def rebuild_pair_series(
    variable_a: VariableId,
    variable_b: VariableId,
    *,
    exclude_aggregates: bool,
    transform: str,
    method: str,
    winsorize: float = 0.0,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: list[str] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
    lag: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[ObservationKey]]:
    """Rebuild just the two selected variables' transformed series - not the
    whole domain's wide matrix - to plot a leaderboard pair's scatter.

    This yields r and n identical to rebuild_transformed_matrix (proven in
    tests/test_scatter_provenance.py) at a fraction of the cost, because:

    - Every transform is per-variable (architecture.md §3.1): levels, log,
      growth, diff, logdiff, within, within_log and rank each depend only on
      a single variable's own series. `within`'s two-way residual
      x_it - mean_i - mean_t + grand_mean uses only that variable's own
      country- and year-means; growth/diff/logdiff's previous-year lookup
      returns a variable's own prior value or NaN, unaffected by which other
      variables share the observation index. Extra rows a full-domain matrix
      would carry (observation keys where only some third variable has data)
      are NaN for both of these two columns and drop out of the
      pairwise-complete scatter, so they can't change the result.
      `within` is column-independent bit for bit, not just up to round-off
      (see transform.transforms._within) - which Spearman needs, since
      ranking breaks analytically tied residuals on round-off.
    - Winsorisation (review item A2) is also per-column: `winsorize_columns`
      computes each column's clipping bounds from that column's own
      non-missing values via `np.nanquantile`, so the extra NaN rows a
      full-domain matrix carries (as above) cannot shift the bounds, and the
      extra columns a full-domain matrix carries are clipped independently
      and never touch these two.
    - Pearson r is invariant to the global per-column standardisation the
      store applies (architecture.md §4.2), and a pair's r/n depend only on
      the two columns' shared support.

    min_variable_coverage is deliberately not reapplied: it is a
    variable-selection filter, and any pair already in the correlation store
    passed it at build time. It only ever drops whole variables, never alters
    a surviving one's series, so omitting it here cannot change this pair's
    values (asserted in the same test). year_from/year_to/area_codes (review
    item B4) are different: unlike coverage, a scope narrows *which cells*
    a surviving variable's own series carries, so - like exclude_aggregates
    and winsorize - they must be reapplied here to reproduce a stored row
    exactly. flag_filter (review item A1) is the same kind of cell-level
    narrowing, so it must be reapplied here too.

    `lag` (default 0, v0.9.0) shifts `variable_b` - the candidate - so row
    (area, year) holds its transformed value at (area, year - lag), applied
    after transform/winsorize/rank exactly as the Explorer lags its whole
    standardised matrix before ranking. `lag=0` is a no-op.

    Raises ValueError (via list.index) if either variable is absent after
    aggregate exclusion - e.g. a variable that only ever appears in
    aggregate areas - which the leaderboard page already handles.
    """
    raw = _load_pair_raw(
        variable_a, variable_b, exclude_aggregates=exclude_aggregates,
        year_from=year_from, year_to=year_to, area_codes=area_codes, flag_filter=flag_filter,
    )
    wide = build_wide_matrix(raw)
    transformed = transform_values(
        wide.values, wide.observation_keys, transform=transform, method=method, winsorize=winsorize
    )

    index_a = wide.variables.index(variable_a)
    index_b = wide.variables.index(variable_b)
    if lag:
        transformed = lag_candidates(transformed, wide.observation_keys, lag, target_index=index_a)
    return transformed[:, index_a], transformed[:, index_b], wide.observation_keys


def _load_pair_raw(
    variable_a: VariableId,
    variable_b: VariableId,
    *,
    exclude_aggregates: bool,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: list[str] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
) -> pd.DataFrame:
    """The two variables' raw long-format rows under the given row filters -
    the shared first step of rebuild_pair_series and rebuild_pair_flags."""
    domains = sorted({variable_a[0], variable_b[0]})
    area_registry = load_area_registry_multi(domains) if exclude_aggregates else None
    frames = []
    for domain_code in domains:
        raw = load_raw(domain_code)
        # Narrow to the pair's rows first: the remaining filters act row by
        # row, so the order doesn't change the result, and a large domain's
        # other variables are never copied.
        raw = raw.loc[_pair_row_mask(raw, variable_a, variable_b)]
        frames.append(
            filter_domain_rows(
                raw,
                area_registry=area_registry,
                area_codes=area_codes,
                year_from=year_from,
                year_to=year_to,
                flag_filter=flag_filter,
            )
        )
    return pd.concat(frames, ignore_index=True)


def rebuild_pair_flags(
    variable_a: VariableId,
    variable_b: VariableId,
    *,
    exclude_aggregates: bool,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: list[str] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
) -> dict[VariableId, dict[ObservationKey, str]]:
    """Each variable's FAOSTAT observation flag per (area code, year), under
    the same row filters rebuild_pair_series applies - for the residual
    review table and its CSV export (v0.9.0). A variable maps to an empty
    dict when the cache has no "Flag" column (it predates flag tracking)."""
    raw = _load_pair_raw(
        variable_a, variable_b, exclude_aggregates=exclude_aggregates,
        year_from=year_from, year_to=year_to, area_codes=area_codes, flag_filter=flag_filter,
    )
    result: dict[VariableId, dict[ObservationKey, str]] = {variable_a: {}, variable_b: {}}
    if "Flag" not in raw.columns or raw.empty:
        return result
    for variable in (variable_a, variable_b):
        domain_code, element_code, item_code = variable
        rows = raw.loc[
            (raw["Domain Code"] == domain_code)
            & (raw["Element Code"] == element_code)
            & (raw["Item Code"] == item_code)
        ]
        result[variable] = {
            (str(area), int(year)): "" if pd.isna(flag) else str(flag)
            for area, year, flag in zip(rows["Area Code"], rows["Year"], rows["Flag"])
        }
    return result


def load_area_labels(domains: Sequence[str]) -> dict[str, str]:
    """Area code -> area name for the given cached domains, reading only the
    "Area Code" and "Area" columns of each raw parquet file. Falls back to a
    domain's area registry (area_code/area) when its raw file lacks an
    "Area" column. Domains with neither file are skipped."""
    labels: dict[str, str] = {}
    for domain_code in sorted(set(domains)):
        path = raw_path(domain_code)
        if path.exists():
            try:
                raw = pd.read_parquet(path, columns=["Area Code", "Area"])
            except (KeyError, ValueError):
                raw = None
            if raw is not None:
                labels.update(area_labels_from_raw(raw))
                continue
        if area_registry_path(domain_code).exists():
            registry = load_area_registry(domain_code)
            if {"area_code", "area"}.issubset(registry.columns):
                labels.update(
                    dict(zip(registry["area_code"].astype(str), registry["area"].astype(str)))
                )
    return labels


ROBUSTNESS_TRANSFORMS = ("levels", "log", "logdiff", "growth", "diff", "within", "within_log")
ROBUSTNESS_SPEARMAN = ("levels", "logdiff")


def _pair_r_n(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    both = ~(np.isnan(a) | np.isnan(b))
    n = int(both.sum())
    if n < 2:
        return float("nan"), n
    x, y = a[both].astype(float), b[both].astype(float)
    if x.std() == 0 or y.std() == 0:
        return float("nan"), n
    r = float(np.corrcoef(x, y)[0, 1])
    if abs(r) < 1e-12:
        r = 0.0
    return r, n


def _ranks(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average").to_numpy()


def transform_robustness_table(
    variable_a: VariableId,
    variable_b: VariableId,
    *,
    exclude_aggregates: bool,
    winsorize: float = 0.0,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: list[str] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
    lag: int = 0,
) -> pd.DataFrame:
    """One pair's correlation under every transform - the README's
    "consistency across transforms" check - from a single load of the
    pair's raw rows and a single two-column wide matrix.

    For each of ROBUSTNESS_TRANSFORMS: Pearson r and n after transform ->
    winsorize (and the candidate lag, applied after the transform as
    rebuild_pair_series does). For ROBUSTNESS_SPEARMAN transforms, also an
    exact Spearman (ranked within the pair's own overlap). Returns columns
    `transform`, `method`, `r`, `n` - the Pearson rows match
    rebuild_pair_series(transform=..., method="pearson") exactly."""
    raw = _load_pair_raw(
        variable_a, variable_b, exclude_aggregates=exclude_aggregates,
        year_from=year_from, year_to=year_to, area_codes=area_codes, flag_filter=flag_filter,
    )
    wide = build_wide_matrix(raw)
    index_a = wide.variables.index(variable_a)
    index_b = wide.variables.index(variable_b)
    rows = []
    for transform in ROBUSTNESS_TRANSFORMS:
        transformed = transform_values(
            wide.values, wide.observation_keys, transform=transform, method="pearson", winsorize=winsorize
        )
        if lag:
            transformed = lag_candidates(transformed, wide.observation_keys, lag, target_index=index_a)
        a, b = transformed[:, index_a], transformed[:, index_b]
        r, n = _pair_r_n(a, b)
        rows.append({"transform": transform, "method": "pearson", "r": r, "n": n})
        if transform in ROBUSTNESS_SPEARMAN:
            both = ~(np.isnan(a) | np.isnan(b))
            spearman_r, _ = _pair_r_n(_ranks(a[both]), _ranks(b[both]))
            rows.append({"transform": transform, "method": "spearman", "r": spearman_r, "n": int(both.sum())})
    return pd.DataFrame(rows, columns=["transform", "method", "r", "n"])


def _r2(value: float) -> str:
    """r to two decimals, without a "-0.00"."""
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text


def robustness_note(table: pd.DataFrame) -> str:
    """A plain-English reading of a transform_robustness_table:
    - a likely trend or scale artefact when |r| >= 0.7 in levels but below
      0.2 in both logdiff and within_log;
    - a sign that flips between transforms with |r| >= 0.2;
    - otherwise stable or mixed, by the spread of the Pearson |r|."""
    pearson = table[table["method"] == "pearson"].set_index("transform")["r"]
    finite = pearson.dropna()
    if len(finite) < 2:
        return "Too little overlap to compare transforms."
    levels = pearson.get("levels", np.nan)
    logdiff = pearson.get("logdiff", np.nan)
    within_log = pearson.get("within_log", np.nan)
    if abs(levels) >= 0.7 and abs(logdiff) < 0.2 and abs(within_log) < 0.2:
        return (
            f"Likely a trend or scale artefact: r = {_r2(levels)} in levels drops to {_r2(logdiff)} (logdiff) "
            f"and {_r2(within_log)} (within_log) once shared trends and country size are removed."
        )
    strong = finite[finite.abs() >= 0.2]
    if (strong > 0).any() and (strong < 0).any():
        return "The sign of r flips between transforms - read this pair with care."
    spread = float(finite.abs().max() - finite.abs().min())
    if spread <= 0.15:
        return f"Consistent across transforms (|r| varies by {spread:.2f}) - a robust relationship."
    return f"Mixed: |r| varies by {spread:.2f} across transforms; check which components drive it."
