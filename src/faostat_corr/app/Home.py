from __future__ import annotations

import io
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st

from faostat_corr.app.components import render_export_buttons
from faostat_corr.app.export import (
    build_about_sheet,
    package_version,
    timestamped_filename,
    to_csv_bytes,
    with_provenance,
)
from faostat_corr.app.plotting import (
    country_correlation_histogram,
    exact_spearman,
    indexed_time_series,
    recompute_r_n,
    residual_highlighted_scatter,
    scatter_dataframe,
)
from faostat_corr.app.rebuild import rebuild_pair_flags, rebuild_pair_series, transform_values
from faostat_corr.domains import domain_help, domain_label
from faostat_corr.engine.backtest import DEFAULT_SEED as BACKTEST_SEED
from faostat_corr.engine.backtest import HOLDOUT_SCHEMES as BACKTEST_HOLDOUT_SCHEMES
from faostat_corr.engine.backtest import combine_backtests, run_backtest
from faostat_corr.engine.correlate import (
    DEFAULT_MIN_OVERLAP,
    official_share_one_vs_all,
    one_vs_all_ranked,
)
from faostat_corr.engine.country_spread import (
    MIN_COUNTRY_YEARS,
    TOP_N_CANDIDATES,
    country_spread_table,
    per_country_correlations,
    summarize_country_spread,
)
from faostat_corr.engine.coverage import gap_coverage
from faostat_corr.engine.relationships import build_relationship_lookup, classify_pair
from faostat_corr.engine.residuals import compute_residuals
from faostat_corr.engine.threads import limit_blas_threads
from faostat_corr.storage.cache import (
    DEFAULT_DOMAIN,
    domain_manifest_entry,
    list_cached_domains,
)
from faostat_corr.transform.filters import (
    DEFAULT_MIN_VARIABLE_COVERAGE,
    area_codes_for_group,
    list_area_groups,
    read_area_codes_csv,
)
from faostat_corr.transform.flags import DEFAULT_FLAG_FILTER, FLAG_FILTERS
from faostat_corr.transform.scope import Scope, build_scope
from faostat_corr.transform.standardize import standardize_columns
from faostat_corr.transform.transforms import DEFAULT_WINSORIZE_LIMIT, TRANSFORMS, lag_candidates

METHODS = ("pearson", "spearman")
STALE_WARNING_HOURS = 24.0
ANY_DOMAIN = "(any)"
ANY_ELEMENT = "(all elements)"
# Read once at import time (review item B6): the installed package doesn't
# change mid-session, so there's no reason to re-read it on every rerun.
export_package_version = package_version()
# See engine.threads: numpy's default thread count can be several times
# slower on laptops with mixed performance/efficiency cores.
limit_blas_threads()

st.set_page_config(page_title="FAOSTAT Correlation Explorer", layout="wide")
st.title("FAOSTAT Correlation Explorer")
st.caption(
    "Exploratory only - many high correlations across thousands of pairs arise by "
    "chance, correlation is not causation, and a strong correlate is a candidate "
    "predictor, not a guaranteed one. Coverage (n) and stability matter for imputation."
)


# st.cache_resource (review item B2), not st.cache_data: a multi-domain
# matrix can reach hundreds of megabytes, and cache_resource returns the
# same object to every caller rather than cache_data's default deep copy on
# every cache hit. One entry holds the filtered raw-levels matrix, its
# registry and its official-flag matrix, so the selected domains are read
# from disk once per scope rather than once per use, and one
# domain at a time (transform.scope.build_scope).
@st.cache_resource(show_spinner="Loading the selected domains...")
def _scope(
    domains: list[str],
    exclude_aggregates: bool,
    min_variable_coverage: float,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: tuple[str, ...] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
) -> Scope:
    return build_scope(
        domains,
        exclude_aggregates=exclude_aggregates,
        min_variable_coverage=min_variable_coverage,
        year_from=year_from,
        year_to=year_to,
        area_codes=area_codes,
        flag_filter=flag_filter,
        with_registry=True,
        with_official=True,
    )


@st.cache_data(show_spinner="Loading the variable registry...")
def _registry(
    domains: list[str],
    exclude_aggregates: bool,
    min_variable_coverage: float,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: tuple[str, ...] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
) -> pd.DataFrame:
    return _scope(
        domains, exclude_aggregates, min_variable_coverage, year_from, year_to, area_codes, flag_filter
    ).registry


# Cached separately from _scope so that switching the target variable
# doesn't re-run transform -> winsorize -> standardise on every rerun, and
# switching the transform doesn't reload the data.
@st.cache_resource(show_spinner="Transforming and standardising the selected domains...")
def _standardized_matrix(
    domains: list[str],
    exclude_aggregates: bool,
    min_variable_coverage: float,
    transform: str,
    method: str,
    winsorize: float,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: tuple[str, ...] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
):
    """The same pipeline as app.rebuild.rebuild_standardized_matrix, from
    the cached _scope rather than a fresh load."""
    wide = _scope(
        domains, exclude_aggregates, min_variable_coverage, year_from, year_to, area_codes, flag_filter
    ).wide
    transformed = transform_values(
        wide.values, wide.observation_keys, transform=transform, method=method, winsorize=winsorize
    )
    standardized, kept_variables = standardize_columns(transformed, wide.variables)
    return standardized, kept_variables, wide.observation_keys


def _raw_matrix(
    domains: list[str],
    exclude_aggregates: bool,
    min_variable_coverage: float,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: tuple[str, ...] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
):
    """The wide matrix in raw levels - no transform, no winsorisation - for
    gap_coverage (review item B1) and the backtest section (review item
    B3), which both must measure/predict on a candidate's actual presence
    or level, not whatever a transform happens to leave non-NaN there.
    Built from the same filtered raw data _standardized_matrix's pipeline
    uses (same domains/exclude_aggregates/min_variable_coverage/year and
    area scope, and now flag_filter), so its variable set is a superset of
    standardized_variables (standardize_columns can drop columns; nothing
    upstream of it does) and its observation_keys line up with the rest of
    the page's.

    Also returns the cell-aligned official-flag indicator
    (transform.wide.build_official_matrix, review item A1) for
    official_share_one_vs_all - built alongside the wide matrix, from the
    same filtered raw data, since it must share the wide matrix's exact
    missingness pattern."""
    scope = _scope(
        domains, exclude_aggregates, min_variable_coverage, year_from, year_to, area_codes, flag_filter
    )
    return scope.wide, scope.official


@st.cache_data(show_spinner="Rebuilding the selected pair...")
def _pair_detail(
    target: tuple[str, str, str],
    candidate: tuple[str, str, str],
    exclude_aggregates: bool,
    transform: str,
    method: str,
    winsorize: float,
    year_from: int | None,
    year_to: int | None,
    area_codes: tuple[str, ...] | None,
    flag_filter: str,
    lag: int,
    area_labels: dict[str, str],
) -> dict:
    """Everything the detail panel draws for one (target, candidate) pair,
    cached as one unit so switching the country in the time-series picker
    (or any other rerun) doesn't reload parquet files or refit Theil-Sen.

    The candidate is lagged by `lag` years throughout (transformed series,
    raw levels, flags), matching the ranked list's own alignment."""
    pair_args = dict(
        exclude_aggregates=exclude_aggregates,
        year_from=year_from,
        year_to=year_to,
        area_codes=list(area_codes) if area_codes else None,
        flag_filter=flag_filter,
    )
    values_a, values_b, pair_keys = rebuild_pair_series(
        target, candidate, transform=transform, method=method, winsorize=winsorize, lag=lag, **pair_args
    )
    exact_r = None
    if method == "spearman":
        # The ranked list's own r ranks each variable's whole column once
        # (transform.transforms.rank_transform), an approximation for speed
        # (review item C); re-fetching under method="pearson" skips that
        # step, giving the raw transformed values exact_spearman then ranks
        # fresh within just this pair's overlap.
        raw_a, raw_b, raw_keys = rebuild_pair_series(
            target, candidate, transform=transform, method="pearson", winsorize=winsorize, lag=lag, **pair_args
        )
        exact_r = exact_spearman(scatter_dataframe(raw_a, raw_b, raw_keys))

    level_a, level_b, level_keys = rebuild_pair_series(
        target, candidate, transform="levels", method="pearson", winsorize=0.0, lag=lag, **pair_args
    )

    # Residual-based validation (review item B5): a robust fit flags the
    # country-years that stand out most from the relationship, for a data
    # reviewer to look at - not to exclude anything, just to surface it.
    # x_raw/y_raw are the same cells' raw levels (from the levels rebuild
    # above), looked up by observation key since the levels series can have
    # a different NaN pattern than the transformed one (e.g. logdiff has no
    # value at all in a country's first in-scope year, levels does).
    level_lookup_a = dict(zip(level_keys, level_a))
    level_lookup_b = dict(zip(level_keys, level_b))
    x_raw = np.array([level_lookup_a.get(k, np.nan) for k in pair_keys])
    y_raw = np.array([level_lookup_b.get(k, np.nan) for k in pair_keys])
    # FAOSTAT observation flags of the raw cells behind each point - the
    # candidate's at (area, year - lag) when lagged.
    flags = rebuild_pair_flags(target, candidate, **pair_args)
    x_flags = [flags[target].get((area, year), "") for area, year in pair_keys]
    y_flags = [flags[candidate].get((area, year - lag), "") for area, year in pair_keys]
    flagged = compute_residuals(
        values_a, values_b, x_raw, y_raw, pair_keys,
        x_obs_flags=x_flags, y_obs_flags=y_flags, area_labels=area_labels,
    )
    return {
        "values_a": values_a,
        "values_b": values_b,
        "pair_keys": pair_keys,
        "level_a": level_a,
        "level_b": level_b,
        "level_keys": level_keys,
        "flagged": flagged,
        "per_country_r": per_country_correlations(values_a, values_b, pair_keys),
        "exact_r": exact_r,
        "has_flags": bool(flags[target] or flags[candidate]),
    }


cached_domains = list_cached_domains()
if not cached_domains:
    st.info(
        "No cached domains found. Run "
        f"`python -m faostat_corr.cli build --domain {DEFAULT_DOMAIN}` first."
    )
    st.stop()

st.sidebar.header("Scope")
default_domains = [DEFAULT_DOMAIN] if DEFAULT_DOMAIN in cached_domains else cached_domains[:1]
domains = st.sidebar.multiselect(
    "Domains to include (cross-domain scope)",
    cached_domains,
    default=default_domains,
    format_func=domain_label,
    help=domain_help(cached_domains) or None,
)
if not domains:
    st.warning("Select at least one domain to explore.")
    st.stop()
domains = sorted(domains)

# Year and area scoping (review item B4). Two mutually exclusive ways to
# scope by area: a custom list of area codes (e.g. exported from
# elsewhere), or a named region/income group/special group resolved from
# an uploaded FAOSTAT Country-Group CSV ("Country Group Code", "Country
# Group", "Country Code" columns - the file FAO publishes region/group
# membership under; this environment can't fetch it live, so it's supplied
# by upload rather than bundled or auto-fetched).
year_scope_cols = st.sidebar.columns(2)
year_from = year_scope_cols[0].number_input(
    "Year from", min_value=1900, max_value=2100, value=None, step=1, placeholder="any"
)
year_to = year_scope_cols[1].number_input(
    "Year to", min_value=1900, max_value=2100, value=None, step=1, placeholder="any"
)
if year_from is not None and year_to is not None and year_from > year_to:
    st.warning("Year from must be less than or equal to Year to.")
    st.stop()
area_scope_mode = st.sidebar.radio(
    "Area scope", ("All areas", "Custom area-code list", "Named region/group"), horizontal=True
)
area_codes: tuple[str, ...] | None = None
if area_scope_mode == "Custom area-code list":
    areas_file = st.sidebar.file_uploader(
        "Custom area scope (CSV with an Area Code column)",
        type=["csv"],
    )
    if areas_file is not None:
        try:
            area_codes = tuple(sorted(read_area_codes_csv(areas_file)))
        except Exception as exc:  # noqa: BLE001 - any parse failure is the user's file, not a bug
            st.sidebar.error(f"Couldn't read area codes from that file: {exc}")
        else:
            st.sidebar.caption(f"{len(area_codes)} area code(s) loaded from the uploaded file.")
elif area_scope_mode == "Named region/group":
    group_file = st.sidebar.file_uploader(
        "FAOSTAT Country-Group CSV",
        type=["csv"],
    )
    if group_file is not None:
        # Read the upload's bytes once, then wrap them in a fresh io.BytesIO
        # per parse call below - an uploaded file's own read cursor doesn't
        # reset itself, so a second pd.read_csv against the same object
        # (list_area_groups, then area_codes_for_group) would otherwise hit
        # EOF and fail.
        group_bytes = group_file.getvalue()
        try:
            groups = list_area_groups(io.BytesIO(group_bytes))
        except Exception as exc:  # noqa: BLE001 - any parse failure is the user's file, not a bug
            st.sidebar.error(f"Couldn't read groups from that file: {exc}")
        else:
            label_col = "group_name" if "group_name" in groups.columns else "group_code"
            chosen_group = st.sidebar.selectbox(
                "Group", groups[label_col], help="From the uploaded Country-Group CSV."
            )
            if chosen_group is not None:
                try:
                    area_codes = tuple(
                        sorted(area_codes_for_group(io.BytesIO(group_bytes), chosen_group))
                    )
                except Exception as exc:  # noqa: BLE001 - a genuine parse/lookup failure
                    st.sidebar.error(f"Couldn't resolve group {chosen_group!r}: {exc}")
                else:
                    st.sidebar.caption(f"{len(area_codes)} area code(s) in {chosen_group!r}.")

flag_filter = st.sidebar.selectbox(
    "Observation flag filter",
    FLAG_FILTERS,
    index=FLAG_FILTERS.index(DEFAULT_FLAG_FILTER),
    help="Restrict which cells count towards a correlation, by FAOSTAT's own "
    "observation flag (review item A1): 'all' (default) keeps every cell; "
    "'exclude_estimated' drops estimated/forecast/imputed cells; "
    "'official_only' keeps only official (or unflagged pre-flag-era) cells. "
    "A correlation partly driven by how FAO estimates one series from "
    "another looks weaker, or vanishes, once those cells are excluded.",
)

st.sidebar.header("Configuration")
transform = st.sidebar.selectbox(
    "Transform", TRANSFORMS, index=TRANSFORMS.index("logdiff")
)
method = st.sidebar.selectbox("Method", METHODS)
winsorize = st.sidebar.number_input(
    "Winsorize limit (clip each column's tails before correlating)",
    min_value=0.0,
    max_value=0.49,
    value=DEFAULT_WINSORIZE_LIMIT,
    step=0.01,
    format="%.2f",
    help="0 disables winsorisation. A small positive value (e.g. 0.01) "
    "bounds how much a single extreme cell - most often produced by "
    "growth/logdiff at a small prior-year base - can dominate a column's "
    "variance after standardisation.",
)
min_overlap = st.sidebar.number_input(
    "Minimum shared observations (min_overlap)",
    min_value=1,
    value=DEFAULT_MIN_OVERLAP,
    step=1,
)
lag = st.sidebar.selectbox(
    "Candidate lag (years)",
    [0, 1, 2, 3],
    help="Correlate the target at year t against each candidate's own "
    "value at year t - lag (review item A7), for a predictor that might "
    "lead the target rather than move with it in the same year. Applies "
    "throughout this page: ranking, gap coverage (a candidate present at "
    "t - lag covers a target gap at t), official share, per-country spread, "
    "the backtest, and the detail panel. Explorer-only: never used for the "
    "correlation store's own top-K build.",
)
min_variable_coverage = st.sidebar.slider(
    "Minimum variable coverage (fill rate)",
    min_value=0.0,
    max_value=1.0,
    value=DEFAULT_MIN_VARIABLE_COVERAGE,
    step=0.05,
)
exclude_aggregates = st.sidebar.checkbox(
    "Exclude aggregate areas (regions, income groups, World)", value=True
)
hide_mechanical = st.sidebar.checkbox(
    "Hide pairs related by definition (yield vs its own production/area, "
    "the same item across domains, a domain derived from another)",
    value=True,
)

scope_bits = []
if year_from is not None or year_to is not None:
    scope_bits.append(f"years {year_from or 'any'}-{year_to or 'any'}")
if area_codes:
    scope_bits.append(f"{len(area_codes)} custom area(s)")
if flag_filter != DEFAULT_FLAG_FILTER:
    scope_bits.append(f"flags: {flag_filter}")
scope_suffix = f", **scope = {', '.join(scope_bits)}**" if scope_bits else ""
st.info(
    f"Active configuration: **domains = {', '.join(domains)}**, "
    f"**transform = {transform}**, **method = {method}**{scope_suffix}."
)

try:
    standardized, standardized_variables, observation_keys = _standardized_matrix(
        domains,
        exclude_aggregates,
        min_variable_coverage,
        transform,
        method,
        winsorize,
        year_from,
        year_to,
        area_codes,
        flag_filter,
    )
    registry = _registry(
        domains,
        exclude_aggregates,
        min_variable_coverage,
        year_from,
        year_to,
        area_codes,
        flag_filter,
    )
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
except (KeyError, ValueError) as exc:
    # KeyError: filter_by_flag on a cache built before flag tracking
    # existed; ValueError: an invalid scope argument. Either way a clear
    # message and the remediation beat a traceback in the browser.
    st.error(
        f"Couldn't load the selected scope: {exc}\n\n"
        f"Rebuild the cache with `faostat-corr build --domain {' --domain '.join(domains)}`, "
        "or set the observation flag filter back to 'all'."
    )
    st.stop()

if not standardized_variables:
    st.warning(
        "No variables are left under the active scope. Relax the year range, area scope, "
        "observation flag filter, or minimum variable coverage in the sidebar."
    )
    st.stop()

st.caption(
    f"Loaded {len(standardized_variables):,} variables over {len(observation_keys):,} "
    f"(area, year) observations across {len(domains)} domain(s) "
    f"({'aggregates excluded' if exclude_aggregates else 'aggregates included'}), "
    f"{standardized.nbytes / 1e6:.1f} MB in memory."
)

# Offline/staleness visibility (architecture.md §9): a user looking at a
# cached build - possibly hours or days old, possibly fetched via bulk
# fallback rather than the API - should be able to see that plainly rather
# than assume the dashboard reflects a fresh, API-sourced pull. Shown once
# per selected domain, since the scope is no longer a single fixed domain.
for domain in domains:
    manifest_entry = domain_manifest_entry(domain)
    if manifest_entry is None:
        st.warning(
            f"No manifest entry found for {domain} - freshness unknown "
            "(the cache may predate incremental-refresh tracking)."
        )
        continue
    pulled_at = datetime.fromisoformat(manifest_entry["pulled_at"])
    age_hours = (datetime.now(timezone.utc) - pulled_at).total_seconds() / 3600
    freshness_message = (
        f"{domain} cache last refreshed **{pulled_at:%Y-%m-%d %H:%M UTC}** "
        f"({age_hours:.1f}h ago) via **{manifest_entry['source']}**, "
        f"{manifest_entry['rows']:,} rows."
    )
    if age_hours > STALE_WARNING_HOURS:
        st.warning(
            f"{freshness_message} This is older than {STALE_WARNING_HOURS:.0f}h - "
            "run `faostat-corr refresh` to update it."
        )
    else:
        st.caption(freshness_message)

# Labels carry the domain code (review item B2), e.g. "[QCL] Production -
# Wheat (t)" - essential once the scope can span more than one domain, where
# the same element/item label can otherwise appear for several domains at
# once with nothing to tell them apart.
labels_lookup = {
    vid: f"[{domain_code}] {label}"
    for vid, domain_code, label in zip(
        registry["variable_id"], registry["domain_code"], registry["label"]
    )
}
element_lookup = dict(zip(registry["variable_id"], registry["element"]))
item_lookup = dict(zip(registry["variable_id"], registry["item"]))
relationship_lookup = build_relationship_lookup(registry)

st.subheader("Find a target variable")
filter_cols = st.columns(3)
filter_domain = filter_cols[0].selectbox(
    "Domain",
    [ANY_DOMAIN, *domains],
    format_func=domain_label,
    help=domain_help(domains) or None,
)
elements_available = sorted(
    {element_lookup.get(v, "") for v in standardized_variables} - {""}
)
filter_element = filter_cols[1].selectbox("Element", [ANY_ELEMENT, *elements_available])
item_search = filter_cols[2].text_input("Item search", placeholder="e.g. wheat")

candidates = standardized_variables
if filter_domain != ANY_DOMAIN:
    candidates = [v for v in candidates if v[0] == filter_domain]
if filter_element != ANY_ELEMENT:
    candidates = [v for v in candidates if element_lookup.get(v) == filter_element]
if item_search.strip():
    needle = item_search.strip().lower()
    candidates = [v for v in candidates if needle in str(item_lookup.get(v, "")).lower()]

if not candidates:
    st.warning("No variables match these filters. Widen the domain/element/item search above.")
    st.stop()

target = st.selectbox(
    "Target variable",
    options=candidates,
    format_func=lambda v: labels_lookup.get(v, str(v)),
)

if target is not None:
    target_index = standardized_variables.index(target)

    # Candidate lag (review item A7): every column shifted by `lag` years,
    # then the target's own column restored to unlagged - so
    # one_vs_all_ranked (unmodified) correlates the target at year t
    # against each *candidate's* value at year t - lag, without touching
    # the target-vs-target self-comparison it already excludes.
    lagged_matrix = lag_candidates(standardized, observation_keys, lag, target_index)

    ranked = one_vs_all_ranked(
        lagged_matrix,
        standardized_variables,
        labels_lookup,
        target_index,
        observation_keys,
        min_overlap=int(min_overlap),
    )
    # Whole numbers read better than "2000.0" in both the table and any
    # exported copy; pandas' nullable Int64 keeps a missing value (a
    # candidate that shares no year with the target - not possible once it
    # has passed min_overlap, but kept NaN-safe regardless) as <NA> rather
    # than forcing the column back to float.
    ranked["year_min"] = ranked["year_min"].astype("Int64")
    ranked["year_max"] = ranked["year_max"].astype("Int64")

    # Gap coverage (review item B1): how much of the target's own missing
    # data each candidate could plausibly fill, computed on raw presence -
    # not the transformed matrix `ranked` was built from, since an imputer
    # needs the candidate's actual level (gap_coverage's own docstring).
    # Joined by variable_id rather than position: standardize_columns can
    # drop zero-variance columns, so the raw matrix's column order isn't
    # guaranteed to match standardized_variables'.
    raw, official = _raw_matrix(
        domains,
        exclude_aggregates,
        min_variable_coverage,
        year_from,
        year_to,
        area_codes,
        flag_filter,
    )
    raw_target_index = raw.variables.index(target)
    # The candidate lag applies to raw presence and flags too: a lag-1
    # candidate covers a target gap at (area, t) if it is present at
    # (area, t - 1), and its official share is measured on that alignment.
    raw_values = lag_candidates(raw.values, raw.observation_keys, lag, raw_target_index)
    official_values = (
        lag_candidates(official, raw.observation_keys, lag, raw_target_index)
        if official is not None
        else None
    )
    gap_df = gap_coverage(raw_values, raw_target_index, raw.observation_keys)
    gap_df["variable_id"] = raw.variables
    # Read from gap_df (the target's own row), not from `ranked`: ranked may
    # be empty after min_overlap or hide_mechanical even when the target
    # has missing cells.
    target_missing_value = gap_df["target_missing_n"].iloc[raw_target_index]
    target_missing_n = 0 if pd.isna(target_missing_value) else int(target_missing_value)
    ranked = ranked.merge(
        gap_df[["variable_id", "target_missing_n", "gap_fill_n", "gap_fill_share", "gap_fill_recent_share"]],
        on="variable_id",
        how="left",
    )
    # official_share (review item A1): the share of each candidate's raw-level
    # pairwise-complete overlap with the target that is flagged "official" on
    # both sides - computed on raw levels (like gap_coverage above), since a
    # Flag describes a single raw observation, not a transformed value; for a
    # differenced transform (logdiff etc.) this is a proxy for the cells
    # actually feeding `ranked`'s own r, not an exact match (build_official_matrix's
    # own docstring). A candidate with a strong r but a low official_share is
    # the scenario A1 exists to surface - part of that correlation may just
    # restate an FAO derivation rule, not genuine co-movement; flag_filter in
    # the sidebar is the direct way to check whether r survives under
    # official_only.
    official_share_df = pd.DataFrame(
        {
            "variable_id": raw.variables,
            "official_share": official_share_one_vs_all(
                raw_values, official_values, raw_target_index, min_overlap=int(min_overlap)
            ),
        }
    )
    ranked = ranked.merge(official_share_df, on="variable_id", how="left")
    # A heuristic ranking aid (review item B1), not a validated score: a
    # candidate that is both well correlated and well populated where the
    # target is missing ranks higher than one that is only one or the
    # other. NaN wherever gap_fill_share itself is (the target has no
    # eligible missing cells at all - a fully complete series, e.g.).
    ranked["imputation_score"] = ranked["r"].abs() * ranked["gap_fill_share"]

    # Relationships by definition (review item A4): classified here against
    # the live one-vs-all ranking, since this page computes it directly
    # rather than reading pre-built top-K rows from the store (which
    # `faostat-corr correlate --mechanical` already handles at build time).
    ranked["relationship"] = [
        classify_pair(target, v, relationship_lookup) for v in ranked["variable_id"]
    ]
    if hide_mechanical:
        ranked = ranked[ranked["relationship"] == "none"].reset_index(drop=True)

    # Per-country correlation spread (review item A6): only for the top
    # TOP_N_CANDIDATES candidates currently in view - computing this
    # per-country breakdown for every candidate would cost far more than
    # the ranking itself for a screening aid most of them will never be
    # looked at closely. NaN beyond that (still shown, sortable, just not
    # computed for the long tail).
    top_candidates = ranked.head(TOP_N_CANDIDATES)
    top_candidate_indices = [standardized_variables.index(v) for v in top_candidates["variable_id"]]
    pooled_r_lookup = dict(zip(top_candidate_indices, top_candidates["r"]))
    # lagged_matrix, not standardized: pooled_r_lookup holds the *lagged*
    # pooled r, so the per-country r it is compared against (median_r,
    # same_sign_share) must come from the same lagged alignment.
    spread_table = country_spread_table(
        lagged_matrix, target_index, top_candidate_indices, observation_keys, pooled_r_lookup,
    )
    # dtype=object explicitly: an empty spread_table (e.g. no candidates
    # cleared min_overlap under the active scope) would otherwise infer
    # float64 for this column from an empty list, and fail the merge below
    # against ranked["variable_id"]'s object (tuple) dtype.
    spread_table["variable_id"] = pd.Series(
        [standardized_variables[i] for i in spread_table["candidate_index"]], dtype=object
    )
    ranked = ranked.merge(
        spread_table[["variable_id", "median_r", "iqr_r", "same_sign_share", "n_countries"]],
        on="variable_id",
        how="left",
    )

    display_columns = [
        "label", "r", "n", "n_areas", "n_years", "year_min", "year_max",
        "ci_lower", "ci_upper", "bh_significant", "official_share",
        "target_missing_n",
        "gap_fill_n", "gap_fill_share", "gap_fill_recent_share",
        "imputation_score", "relationship",
        "median_r", "iqr_r", "same_sign_share", "n_countries",
    ]

    st.subheader(
        f"Correlates of: {labels_lookup.get(target, str(target))} "
        f"({transform} / {method})"
    )
    if lag:
        st.caption(
            f"Candidate lag = **{lag} year(s)**: each candidate's own value at "
            f"year t - {lag} is correlated against the target at year t. Gap "
            "coverage, official share, per-country spread, the backtest, and the "
            "detail panel all use the same lagged alignment."
        )
    st.caption(
        f"Target is missing {target_missing_n:,} "
        "eligible cells (countries where it has any data, years from its own first "
        "reported year to the cache's last year). gap_fill_share/gap_fill_recent_share "
        "are the share of those a candidate is present for, overall and in the most "
        "recent 5 years; imputation_score = |r| x gap_fill_share, a heuristic ranking "
        "aid, not a validated one - see \"Interpreting results\" in the README."
    )
    # Not pre-sorted by imputation_score here: st.dataframe already supports
    # interactive sort by clicking a column header, and the selection below
    # (ranked.iloc[selected_rows[0]]) indexes into `ranked` in exactly the
    # order passed to st.dataframe - pre-sorting a *copy* for display would
    # desynchronise that mapping. Default order stays sorted by |r| (as
    # one_vs_all_ranked returns it), the same convention the Leaderboard
    # page already uses.
    event = st.dataframe(
        ranked[display_columns],
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="ranked_correlates",
    )
    st.caption(
        "n_areas/n_years are the distinct countries/years behind a pair's overlap - "
        "a more conservative signal than n alone, since FAOSTAT cells are clustered "
        "by country. ci_lower/ci_upper (95%, Fisher z-transform, using n_areas) and "
        "bh_significant (Benjamini-Hochberg at 5% false discovery rate across this "
        "list) are screening aids across many simultaneous candidates, not "
        "confirmatory results - both are blank where n_areas is 3 or fewer. Click any "
        "column header to sort by it."
    )
    st.caption(
        "New to these numbers? See \"Understanding the correlations\" in the README "
        "for how to read a coefficient (transform, n, and the limits of pooled correlation)."
    )

    # Export the ranked list currently in view, self-describing with codes
    # (not just display labels), the full active configuration, and
    # generation provenance attached to every row (review item B6) - this
    # list has no stored per-row provenance of its own (it's computed live,
    # not read from the correlation store), so this is what makes an
    # exported copy reproducible without the app open alongside it.
    code_columns = ["variable_id", "domain_code", "element_code", "item_code", "element", "item", "unit"]
    codes_by_variable = registry.set_index("variable_id")[code_columns[1:]]
    export_df = ranked[[*display_columns, "p_value", "variable_id"]].join(
        codes_by_variable, on="variable_id"
    )
    export_df["target"] = labels_lookup.get(target, str(target))
    export_df["target_variable_id"] = str(target)
    export_df = with_provenance(export_df, export_package_version)

    config = {
        "generated_at": export_df["generated_at"].iloc[0] if len(export_df) else None,
        "package_version": export_package_version,
        "target": labels_lookup.get(target, str(target)),
        "domains (scope)": domains,
        "year_from": year_from,
        "year_to": year_to,
        "area_codes (custom scope)": list(area_codes) if area_codes else "(none - all areas)",
        "flag_filter": flag_filter,
        "candidate lag (years)": lag,
        "transform": transform,
        "method": method,
        "winsorize": winsorize,
        "exclude_aggregates": exclude_aggregates,
        "min_variable_coverage": min_variable_coverage,
        "min_overlap": int(min_overlap),
        "hide_mechanical": hide_mechanical,
        "data_vintage (domain: cache pulled_at)": ", ".join(
            f"{d}={(domain_manifest_entry(d) or {}).get('pulled_at', 'unknown')}" for d in domains
        ),
    }
    column_notes = {
        "r": "Pearson or Spearman coefficient (method) under the active transform.",
        "n": "Shared (area, year) cells the coefficient rests on.",
        "n_areas / n_years": "Distinct countries/years in that overlap - a more conservative signal than n alone.",
        "year_min / year_max": "Earliest/latest year in the overlap.",
        "ci_lower / ci_upper": "95% CI for r (Fisher z-transform, n_eff=n_areas); blank where n_areas<=3.",
        "bh_significant": (
            "Benjamini-Hochberg flag at 5% FDR across this list - a screening aid, "
            "not a confirmatory result."
        ),
        "official_share": (
            "Share of the raw-level overlap flagged 'official' on both sides - low "
            "alongside a high r means the correlation may partly restate an FAO "
            "estimation rule; see the flag_filter sidebar setting."
        ),
        "target_missing_n": "Eligible cells (this target's own countries/years) where the target is missing.",
        "gap_fill_n / gap_fill_share": "Of those, how many/what share this candidate is present for.",
        "gap_fill_recent_share": "The same share over the cache's most recent 5 years.",
        "imputation_score": "|r| x gap_fill_share - a heuristic ranking aid, not a validated score.",
        "relationship": "Whether this pair is related by definition (identity/same_item/derived_domain/none).",
        "median_r / iqr_r": (
            f"Median/interquartile range of this pair's own per-country r "
            f"(countries with >= {MIN_COUNTRY_YEARS} shared years); blank beyond the top "
            f"{TOP_N_CANDIDATES} candidates, not computed for the rest."
        ),
        "same_sign_share / n_countries": (
            "Share of qualifying countries whose own r shares the pooled r's sign, "
            "and how many countries qualified."
        ),
    }
    about = build_about_sheet(config, column_notes)

    render_export_buttons(export_df, about=about, prefix="correlates_of_one")

    # Out-of-sample backtest (review item B3): a simple, transparent
    # benchmark for whether a candidate could actually stand in for missing
    # target values - distinct from, and much simpler than, correlation
    # strength alone. Placed ahead of the row-selection detail panel below
    # (which can `st.stop()` the script when no row is selected) so it
    # always renders regardless of whether a row is currently selected.
    st.subheader("Test as a predictor")
    st.caption(
        "A simple, transparent out-of-sample benchmark: how well could each "
        "candidate actually fill in missing values of the target, on raw "
        "levels, using a holdout of the target's own observed cells? This "
        "is a screening aid, not a validation of any specific imputation "
        "pipeline, and differs from the imputation methods used in FAO's "
        "production systems."
    )
    backtest_candidates = st.multiselect(
        "Candidates to test (up to 5)",
        options=list(ranked["variable_id"]),
        format_func=lambda v: labels_lookup.get(v, str(v)),
        max_selections=5,
    )
    backtest_scheme = st.radio(
        "Holdout scheme",
        BACKTEST_HOLDOUT_SCHEMES,
        format_func=lambda s: (
            "Random 10% of the target's observed cells"
            if s == "random"
            else "Each country's last 3 observed years"
        ),
        horizontal=True,
    )
    if not backtest_candidates:
        st.caption("Select up to five candidates above to run the backtest.")
    else:
        backtest_results = {}
        for backtest_candidate in backtest_candidates:
            candidate_label = labels_lookup.get(backtest_candidate, str(backtest_candidate))
            if backtest_candidate not in raw.variables:
                st.warning(
                    f"{candidate_label} isn't present in the raw cache under the "
                    "active filters, so it can't be backtested."
                )
                continue
            backtest_results[candidate_label] = run_backtest(
                raw.values[:, raw_target_index],
                raw.values[:, raw.variables.index(backtest_candidate)],
                raw.observation_keys,
                scheme=backtest_scheme,
                seed=BACKTEST_SEED,
                lag=lag,
            )
        backtest_table = combine_backtests(backtest_results)
        if not backtest_table.empty:
            st.dataframe(backtest_table, width="stretch", hide_index=True)
            st.caption(
                "mae: mean absolute error (target's own units). mdape: median "
                "absolute percentage error. coverage: share of holdout cells the "
                "method could predict at all. `ratio`/`log_linear` are fitted on "
                "training cells only. The target-only baselines (`carry_forward`/"
                "`linear_interpolation`/`country_trend`) ignore the candidate, so "
                "they are shown once. beats_best_baseline_pp: percentage points of "
                "MdAPE below the best baseline (positive = better than every baseline)."
                + (f" Candidates are lagged by {lag} year(s)." if lag else "")
            )

    # Detail panel (review item B2): a scatter of the selected correlate,
    # plus a country-level time-series overlay in raw levels - the two
    # checks the README's "Reading a coefficient with confidence" section
    # asks for (the scatter, and whether the relationship holds within
    # individual countries) that this page previously offered neither of.
    selected_rows = event.selection.rows if event is not None else []
    if not selected_rows:
        st.caption("Select a row above to see a scatter and country time series for that pair.")
        st.stop()

    candidate = ranked.iloc[selected_rows[0]]["variable_id"]
    st.subheader(f"{labels_lookup.get(target, str(target))} vs {labels_lookup.get(candidate, str(candidate))}")

    area_labels = _scope(
        domains, exclude_aggregates, min_variable_coverage, year_from, year_to, area_codes, flag_filter
    ).area_labels
    lag_note = f" (lagged by {lag} yr)" if lag else ""
    try:
        detail = _pair_detail(
            target, candidate, exclude_aggregates, transform, method, winsorize,
            year_from, year_to, area_codes, flag_filter, lag, area_labels,
        )
    except ValueError:
        st.warning(
            "One of these variables isn't present in the cache under the active "
            "settings (e.g. it only appears in aggregate areas, which are "
            "currently excluded), so it can't be plotted here."
        )
        st.stop()
    values_a, values_b, pair_keys = detail["values_a"], detail["values_b"], detail["pair_keys"]
    level_a, level_b, level_keys = detail["level_a"], detail["level_b"], detail["level_keys"]
    flagged = detail["flagged"]

    scatter = scatter_dataframe(values_a, values_b, pair_keys, area_labels)
    detail_r, detail_n = recompute_r_n(scatter)
    st.caption(
        f"transform = **{transform}**, method = **{method}**"
        + (f", candidate lagged by **{lag} year(s)**" if lag else "")
        + f" - r = {detail_r:.3f}, n = {detail_n:,} on these {len(scatter):,} plotted points."
    )
    if detail["exact_r"] is not None:
        st.caption(
            f"Exact Spearman on this pair's own overlap (re-ranked from scratch): "
            f"r = {detail['exact_r']:.3f}, vs the whole-column-ranking approximation above: "
            f"r = {detail_r:.3f}."
        )

    st.altair_chart(residual_highlighted_scatter(scatter, flagged), width="stretch")

    if not flagged.empty:
        st.caption(
            f"{len(flagged)} country-year(s) with the largest standardised residuals "
            "from a robust (Theil-Sen) fit, highlighted above in red - a data-quality "
            "screening aid, not a claim that these points are wrong. `x`/`y` are the "
            "transformed values the fit used; `x_raw`/`y_raw` are the same cells' raw "
            "levels for context; `x_obs_flag`/`y_obs_flag` are the FAOSTAT observation "
            "flags of those raw cells (blank when the cache predates flag tracking)."
            + (f" The candidate (y) is lagged by {lag} year(s)." if lag else "")
        )
        review_columns = [
            "area_name", "area", "year", "x_raw", "y_raw", "x", "y",
            "standardized_residual", "severity", "x_obs_flag", "y_obs_flag",
        ]
        st.dataframe(flagged[review_columns], width="stretch", hide_index=True)
        pair_slug = re.sub(
            r"[^A-Za-z0-9]+", "_",
            f"{labels_lookup.get(target, str(target))}_vs_"
            f"{labels_lookup.get(candidate, str(candidate))}",
        ).strip("_")[:80]
        st.download_button(
            "Download for data review",
            data=lambda: to_csv_bytes(flagged),
            file_name=timestamped_filename(f"data_review_{pair_slug}", "csv"),
            mime="text/csv",
        )

    # Per-country correlation spread for this specific pair (review item
    # A6): a small distribution alongside the pooled r/n above, showing how
    # consistent the relationship is across individual countries.
    candidate_per_country_r = detail["per_country_r"]
    if len(candidate_per_country_r) > 0:
        spread_summary = summarize_country_spread(candidate_per_country_r, detail_r)
        st.caption(
            f"Per-country correlation (countries with >= {MIN_COUNTRY_YEARS} shared "
            f"years): median r = {spread_summary['median_r']:.3f}, "
            f"IQR = {spread_summary['iqr_r']:.3f}, "
            f"{spread_summary['same_sign_share']:.0%} of "
            f"{spread_summary['n_countries']} countries share the pooled r's sign."
        )
        st.altair_chart(country_correlation_histogram(candidate_per_country_r), width="stretch")
    else:
        st.caption(
            f"No country has at least {MIN_COUNTRY_YEARS} shared years with this pair, "
            "so a per-country breakdown can't be shown."
        )

    areas_with_both = sorted(
        {
            key[0]
            for key, a, b in zip(level_keys, level_a, level_b)
            if not (np.isnan(a) or np.isnan(b))
        },
        key=lambda code: (area_labels.get(code, code).lower(), code),
    )
    if not areas_with_both:
        st.info("No country has both variables present, so no time series can be shown.")
    else:
        area_choice = st.selectbox(
            "Country (time series in raw levels, each indexed to 100 at its first "
            "shared year - the two variables are rarely on comparable scales)",
            areas_with_both,
            format_func=lambda code: f"{area_labels.get(code, code)} ({code})",
        )
        time_series = indexed_time_series(level_a, level_b, level_keys, area_choice)
        if time_series.empty:
            st.info(f"No shared years for {area_labels.get(area_choice, area_choice)}.")
        else:
            st.line_chart(
                time_series.set_index("year")[["a_index", "b_index"]].rename(
                    columns={"a_index": "target", "b_index": f"predictor{lag_note}"}
                )
            )
