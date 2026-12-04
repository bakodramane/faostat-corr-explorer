from __future__ import annotations

import pandas as pd
import streamlit as st

from faostat_corr.app.bootstrap import ensure_data_snapshot
from faostat_corr.app.components import (
    EXPLORER_PRESETS,
    SIGN_OPTIONS,
    PairConfig,
    active_filter_summary,
    cache_status_table,
    column_config_for,
    domain_freshness_table,
    filter_candidates,
    freshness_summary,
    render_correlation_controls,
    render_export_buttons,
    render_page_header,
    render_pair_inspector,
    render_reset_button,
    render_scope_controls,
)
from faostat_corr.app.export import build_about_sheet, package_version, with_provenance
from faostat_corr.app.plotting import backtest_comparison_chart
from faostat_corr.app.rebuild import transform_values
from faostat_corr.domains import domain_help, domain_label
from faostat_corr.engine.backtest import DEFAULT_SEED as BACKTEST_SEED
from faostat_corr.engine.backtest import HOLDOUT_SCHEMES as BACKTEST_HOLDOUT_SCHEMES
from faostat_corr.engine.backtest import combine_backtests, run_backtest
from faostat_corr.engine.correlate import official_share_one_vs_all, one_vs_all_ranked
from faostat_corr.engine.country_spread import MIN_COUNTRY_YEARS, TOP_N_CANDIDATES, country_spread_table
from faostat_corr.engine.coverage import gap_coverage
from faostat_corr.engine.relationships import build_relationship_lookup, classify_pair
from faostat_corr.engine.threads import limit_blas_threads
from faostat_corr.storage.cache import DEFAULT_DOMAIN, domain_manifest_entry, list_cached_domains
from faostat_corr.transform.flags import DEFAULT_FLAG_FILTER
from faostat_corr.transform.scope import Scope, build_scope
from faostat_corr.transform.standardize import standardize_columns
from faostat_corr.transform.transforms import lag_candidates

PAGE = "home"
ANY_DOMAIN = "(any)"
ANY_ELEMENT = "(all elements)"
# Read once at import time (review item B6): the installed package doesn't
# change mid-session, so there's no reason to re-read it on every rerun.
export_package_version = package_version()
# See engine.threads: numpy's default thread count can be several times
# slower on laptops with mixed performance/efficiency cores.
limit_blas_threads()

st.set_page_config(page_title="FAOSTAT Correlation Explorer", layout="wide")
ensure_data_snapshot()
render_page_header(
    "FAOSTAT Correlation Explorer",
    "Rank every variable in scope against one target as a candidate imputation predictor - exploratory "
    "screening, not proof of a relationship.",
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


cached_domains = list_cached_domains()
if not cached_domains:
    st.info(
        "No cached domains found. Run "
        f"`python -m faostat_corr.cli build --domain {DEFAULT_DOMAIN}` first."
    )
    st.stop()

with st.sidebar:
    st.header("Scope")
    default_domains = [DEFAULT_DOMAIN] if DEFAULT_DOMAIN in cached_domains else cached_domains[:1]
    domains = st.multiselect(
        "Domains to include (cross-domain scope)",
        cached_domains,
        default=default_domains,
        format_func=domain_label,
        help=domain_help(cached_domains) or None,
        key=f"{PAGE}_domains",
    )
    scope = render_scope_controls(PAGE)
    st.header("Correlation settings")
    settings = render_correlation_controls(PAGE)
    render_reset_button(PAGE)
    with st.expander("Cache status", icon=":material/database:"):
        status = cache_status_table(cached_domains)
        st.caption(
            f"{len(cached_domains)} cached domain(s); "
            f"{int(status['Flags'].sum())} with observation flags, "
            f"{int(status['Area registry'].sum())} with an area registry."
        )
        st.table(
            status.set_index("Domain")[["Last pulled (UTC)", "Source", "Flags", "Area registry", "Status"]],
            alt="Cached domains and what each cache contains",
        )

if not domains:
    st.warning("Select at least one domain to explore.")
    st.stop()
domains = sorted(domains)
year_from, year_to, area_codes, flag_filter = (
    scope.year_from, scope.year_to, scope.area_codes, scope.flag_filter
)
transform, method, min_overlap = settings.transform, settings.method, settings.min_overlap
hide_mechanical, winsorize, lag = settings.hide_mechanical, settings.winsorize, settings.lag
min_variable_coverage, exclude_aggregates = settings.min_variable_coverage, settings.exclude_aggregates

scope_bits = []
if year_from is not None or year_to is not None:
    scope_bits.append(f"years {year_from or 'any'}-{year_to or 'any'}")
if area_codes:
    scope_bits.append(f"{len(area_codes)} custom area(s)")
if flag_filter != DEFAULT_FLAG_FILTER:
    scope_bits.append(f"flags: {flag_filter}")
if lag:
    scope_bits.append(f"candidate lag {lag} yr")
scope_suffix = f" · {', '.join(scope_bits)}" if scope_bits else ""
st.info(
    f"**{', '.join(domains)}** · **{transform}** / **{method}**{scope_suffix}",
    icon=":material/tune:",
)

try:
    standardized, standardized_variables, observation_keys = _standardized_matrix(
        domains, exclude_aggregates, min_variable_coverage, transform, method, winsorize,
        year_from, year_to, area_codes, flag_filter,
    )
    registry = _registry(
        domains, exclude_aggregates, min_variable_coverage, year_from, year_to, area_codes, flag_filter,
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

# Scope & freshness bar: four headline numbers, with the per-domain cache
# details (architecture.md §9 offline/staleness visibility) one click away
# instead of one banner per domain.
freshness = domain_freshness_table(domains)
kpi_cols = st.columns(4)
kpi_cols[0].metric(
    "Variables in scope", f"{len(standardized_variables):,}", border=True,
    help=f"Across {len(domains)} domain(s), after the coverage and scope filters.",
)
kpi_cols[1].metric(
    "Panel grid", f"{len(observation_keys):,}", border=True,
    help="(country, year) observations - " + ("aggregates excluded." if exclude_aggregates else "aggregates included."),
)
kpi_cols[2].metric("Memory footprint", f"{standardized.nbytes / 1e6:.1f} MB", border=True)
kpi_cols[3].metric("Cache freshness", freshness_summary(freshness), border=True)
with st.popover("View domain freshness & details", icon=":material/schedule:"):
    st.caption(
        f"Loaded {len(standardized_variables):,} variables over {len(observation_keys):,} "
        f"(area, year) observations across {len(domains)} domain(s) "
        f"({'aggregates excluded' if exclude_aggregates else 'aggregates included'}), "
        f"{standardized.nbytes / 1e6:.1f} MB in memory."
    )
    for row in freshness.itertuples(index=False):
        if row.Status == "unknown":
            st.caption(f"No manifest entry for {row.Domain} - freshness unknown (the cache may predate tracking).")
        else:
            st.caption(
                f"{row.Domain} cache last refreshed **{row[1]} UTC** ({row[2]:.1f}h ago) via "
                f"**{row.Source}**, {int(row.Rows or 0):,} rows."
            )
    st.table(freshness.set_index("Domain"), alt="Cache freshness for each selected domain")
stale = freshness[freshness["Status"] == "stale"]
if not stale.empty:
    st.warning(
        "Cache older than 24h for "
        + ", ".join(f"{r.Domain} (last refreshed {r[1]} UTC via {r.Source})" for r in stale.itertuples(index=False))
        + " - run `faostat-corr refresh` to update it.",
        icon=":material/history:",
    )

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
        classify_pair(target, v, relationship_lookup, r=r_value)
        for v, r_value in zip(ranked["variable_id"], ranked["r"])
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

    st.subheader(f"Correlates of {labels_lookup.get(target, str(target))}")
    badges = st.container(horizontal=True)
    badges.badge(f"{transform} / {method}", icon=":material/functions:")
    badges.badge(f"Target missing {target_missing_n:,} cells", icon=":material/grid_off:", color="orange")
    if lag:
        badges.badge(f"Candidates lagged {lag} yr", icon=":material/schedule:", color="violet")
    if lag:
        st.caption(
            f"Candidate lag = **{lag} year(s)**: each candidate's own value at year t - {lag} is "
            "correlated against the target at year t. Gap coverage, official share, per-country "
            "spread, the backtest and the pair inspector all use the same lagged alignment."
        )
    st.caption(
        f"Target is missing {target_missing_n:,} eligible cells (countries where it has any data, "
        "years from its own first reported year to the cache's last year). Gap fill % is the share "
        "of those a candidate is present for. Select a row to inspect the pair."
    )

    # Post-ranking filters (v0.9.0 milestone 3): narrow the ranked list
    # without recomputing it. `shown` is what the table, the selection and the
    # export all use, in the same order.
    candidate_domains = sorted({v[0] for v in ranked["variable_id"]})
    filter_domains_key = f"{PAGE}_filter_domains"
    filter_domains_opts_key = f"{PAGE}_filter_domains_options"
    prev_domain_opts = st.session_state.get(filter_domains_opts_key)
    if prev_domain_opts is not None and prev_domain_opts != candidate_domains:
        # Scope changed (e.g. a domain was added or swapped in the sidebar):
        # keep any user narrowing that still applies, include newly added
        # domains when the user had everything selected, and drop removed ones
        # so Streamlit never holds stale values outside `options`.
        prev_selected = st.session_state.get(filter_domains_key, [])
        if set(prev_selected) == set(prev_domain_opts):
            st.session_state[filter_domains_key] = list(candidate_domains)
        else:
            added = [d for d in candidate_domains if d not in prev_domain_opts]
            kept = [d for d in prev_selected if d in candidate_domains]
            st.session_state[filter_domains_key] = kept + added or list(candidate_domains)
    st.session_state[filter_domains_opts_key] = list(candidate_domains)
    with st.expander("Filter candidates", icon=":material/filter_list:", expanded=False):
        filter_row = st.columns([2, 2, 2], vertical_alignment="bottom")
        chosen_domains = filter_row[0].multiselect(
            "Candidate domains", candidate_domains, default=candidate_domains, format_func=domain_label,
            key=filter_domains_key,
        )
        search = filter_row[1].text_input(
            "Candidate search", placeholder="e.g. fertilizer", key=f"{PAGE}_filter_search"
        )
        sign = filter_row[2].segmented_control(
            "Sign", SIGN_OPTIONS, default=SIGN_OPTIONS[0], key=f"{PAGE}_filter_sign"
        ) or SIGN_OPTIONS[0]
        threshold_row = st.columns([2, 2, 2], vertical_alignment="bottom")
        significant_only = threshold_row[0].checkbox("FDR < 5% only", key=f"{PAGE}_filter_significant")
        min_gap_fill = 0.0
        if target_missing_n > 0:
            min_gap_fill = threshold_row[1].slider(
                "Min gap fill %", 0, 100, 0, step=5, key=f"{PAGE}_filter_gap_fill",
                help="Only candidates present for at least this share of the target's missing cells.",
            ) / 100
        min_official = threshold_row[2].slider(
            "Min official %", 0, 100, 0, step=5, key=f"{PAGE}_filter_official",
            help="Only candidates whose overlap with the target is at least this share official on both sides.",
        ) / 100
    candidate_filters = dict(
        domains=chosen_domains if set(chosen_domains) != set(candidate_domains) else None,
        search=search,
        sign=sign,
        significant_only=significant_only,
        min_gap_fill=min_gap_fill or None,
        min_official=min_official or None,
    )
    shown = filter_candidates(ranked, **candidate_filters)

    with st.container(horizontal=True, vertical_alignment="bottom"):
        preset = st.segmented_control(
            "Table view", list(EXPLORER_PRESETS), default="Imputation focus", key=f"{PAGE}_preset",
        ) or "Imputation focus"
        st.badge(f"Showing {len(shown):,} of {len(ranked):,} correlates", icon=":material/filter_alt:")
    # The table receives every display column (so exports and tests see the
    # full frame) and column_order picks the preset's subset. The selection
    # below indexes `shown` in the order passed, so nothing is re-sorted.
    event = st.dataframe(
        shown[display_columns],
        hide_index=True,
        column_order=EXPLORER_PRESETS[preset],
        column_config=column_config_for(display_columns),
        on_select="rerun",
        selection_mode="single-row",
        key="ranked_correlates",
        alt="Candidate correlates ranked by absolute correlation",
    )

    # Export the ranked list currently in view, self-describing with codes
    # (not just display labels), the full active configuration, and
    # generation provenance attached to every row (review item B6).
    code_columns = ["variable_id", "domain_code", "element_code", "item_code", "element", "item", "unit"]
    codes_by_variable = registry.set_index("variable_id")[code_columns[1:]]
    export_df = shown[[*display_columns, "p_value", "variable_id"]].join(codes_by_variable, on="variable_id")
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
        **{f"candidate filter: {k}": v for k, v in active_filter_summary(**candidate_filters).items()},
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
            "Benjamini-Hochberg flag at 5% FDR across this list - a screening aid, not a confirmatory result."
        ),
        "official_share": (
            "Share of the raw-level overlap flagged 'official' on both sides - low alongside a high r means "
            "the correlation may partly restate an FAO estimation rule; see the flag_filter setting."
        ),
        "target_missing_n": "Eligible cells (this target's own countries/years) where the target is missing.",
        "gap_fill_n / gap_fill_share": "Of those, how many/what share this candidate is present for.",
        "gap_fill_recent_share": "The same share over the cache's most recent 5 years.",
        "imputation_score": "|r| x gap_fill_share - a heuristic ranking aid, not a validated score.",
        "relationship": "Whether this pair is related by definition "
        "(identity/same_item/nested_item/derived_domain/near_identical/none).",
        "median_r / iqr_r": (
            f"Median/interquartile range of this pair's own per-country r (countries with >= "
            f"{MIN_COUNTRY_YEARS} shared years); blank beyond the top {TOP_N_CANDIDATES} candidates."
        ),
        "same_sign_share / n_countries": (
            "Share of qualifying countries whose own r shares the pooled r's sign, and how many qualified."
        ),
    }
    about = build_about_sheet(config, column_notes)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"{len(shown):,} correlates shown · click a column header to sort.", width="stretch")
        render_export_buttons(export_df, about=about, prefix="correlates_of_one")

    # Pair inspector, straight under the table it belongs to.
    st.subheader("Pair inspector")
    selected_rows = event.selection.rows if event is not None else []
    # A selection can outlive a filter change that shrinks the table.
    selected_rows = [i for i in selected_rows if i < len(shown)]
    if not selected_rows:
        st.info(
            "Select a row in the table above to inspect that pair: scatter with its robust fit, "
            "country consistency and time series, and the residual review for data validation.",
            icon=":material/ads_click:",
        )
    else:
        selected = shown.iloc[selected_rows[0]]
        candidate = selected["variable_id"]
        area_labels = _scope(
            domains, exclude_aggregates, min_variable_coverage, year_from, year_to, area_codes, flag_filter
        ).area_labels
        gap_share = selected.get("gap_fill_share")
        render_pair_inspector(
            target,
            candidate,
            target_label=labels_lookup.get(target, str(target)),
            candidate_label=labels_lookup.get(candidate, str(candidate)),
            config=PairConfig(
                exclude_aggregates=exclude_aggregates,
                transform=transform,
                method=method,
                winsorize=winsorize,
                year_from=year_from,
                year_to=year_to,
                area_codes=area_codes,
                flag_filter=flag_filter,
                lag=lag,
            ),
            area_labels=area_labels,
            key_prefix=f"{PAGE}_pair",
            extra_caption=(
                f"gap fill {gap_share:.0%} of the target's missing cells" if pd.notna(gap_share) else None
            ),
        )

    # Out-of-sample backtest (review item B3): a simple, transparent
    # benchmark for whether a candidate could actually stand in for missing
    # target values - distinct from, and much simpler than, correlation
    # strength alone. Independent of the row selection, so up to five
    # candidates can be compared at once.
    st.subheader("Test as a predictor")
    st.caption(
        "How well could each candidate fill in missing values of the target, on raw levels, using a "
        "holdout of the target's own observed cells? A screening aid, not a validation of any specific "
        "imputation pipeline."
    )
    backtest_options = list(ranked["variable_id"])
    backtest_key = f"{PAGE}_backtest_candidates"
    if backtest_key in st.session_state:
        valid_backtest = [v for v in st.session_state[backtest_key] if v in backtest_options]
        if valid_backtest != st.session_state[backtest_key]:
            st.session_state[backtest_key] = valid_backtest
    backtest_candidates = st.multiselect(
        "Candidates to test (up to 5)",
        options=backtest_options,
        format_func=lambda v: labels_lookup.get(v, str(v)),
        max_selections=5,
        key=backtest_key,
    )
    backtest_scheme = st.radio(
        "Holdout scheme",
        BACKTEST_HOLDOUT_SCHEMES,
        format_func=lambda s: (
            "Random 10% of the target's observed cells" if s == "random" else "Each country's last 3 observed years"
        ),
        horizontal=True,
        key=f"{PAGE}_backtest_scheme",
    )
    if not backtest_candidates:
        st.caption("Select up to five candidates above to run the backtest.")
    else:
        backtest_results = {}
        for backtest_candidate in backtest_candidates:
            candidate_label = labels_lookup.get(backtest_candidate, str(backtest_candidate))
            if backtest_candidate not in raw.variables:
                st.warning(
                    f"{candidate_label} isn't present in the raw cache under the active filters, so it "
                    "can't be backtested."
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
            st.altair_chart(
                backtest_comparison_chart(backtest_table),
                width="stretch",
                alt="MdAPE of each candidate's models against the best target-only baseline",
            )
            st.dataframe(
                backtest_table,
                hide_index=True,
                column_config=column_config_for(
                    backtest_table.columns, {"method": ("text", "Method", "Model or baseline.")}
                ),
                alt="Backtest results by candidate and method",
            )
            st.caption(
                "`ratio`/`log_linear` are fitted on training cells only. The target-only baselines "
                "(`carry_forward`/`linear_interpolation`/`country_trend`) ignore the candidate, so they "
                "are shown once. vs best baseline: MdAPE percentage points below the best baseline "
                "(positive = better than every baseline)."
                + (f" Candidates are lagged by {lag} year(s)." if lag else "")
            )
            backtest_config = {
                "generated_at": None,
                "package_version": export_package_version,
                "target": labels_lookup.get(target, str(target)),
                "target_variable_id": str(target),
                "holdout scheme": backtest_scheme,
                "seed": BACKTEST_SEED,
                "candidate lag (years)": lag,
                "domains (scope)": domains,
                "year_from": year_from,
                "year_to": year_to,
                "area_codes (custom scope)": list(area_codes) if area_codes else "(none - all areas)",
                "flag_filter": flag_filter,
                "exclude_aggregates": exclude_aggregates,
                "min_variable_coverage": min_variable_coverage,
            }
            backtest_export = with_provenance(backtest_table, export_package_version)
            backtest_config["generated_at"] = backtest_export["generated_at"].iloc[0]
            backtest_notes = {
                "mae": "Mean absolute error on the holdout, in the target's own units.",
                "mdape": "Median absolute percentage error on the holdout (lower is better).",
                "coverage": "Share of holdout cells the method could predict.",
                "beats_best_baseline_pp": "MdAPE points below the best target-only baseline (positive = better).",
            }
            render_export_buttons(
                backtest_export,
                about=build_about_sheet(backtest_config, backtest_notes),
                prefix="backtest",
            )
