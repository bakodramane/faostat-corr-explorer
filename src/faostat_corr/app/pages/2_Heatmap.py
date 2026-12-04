from __future__ import annotations

import streamlit as st

from faostat_corr.app.bootstrap import ensure_data_snapshot
from faostat_corr.app.components import (
    PairConfig,
    column_config_for,
    render_correlation_controls,
    render_export_buttons,
    render_page_header,
    render_pair_inspector,
    render_reset_button,
    render_scope_controls,
)
from faostat_corr.app.export import build_about_sheet, package_version, with_provenance
from faostat_corr.app.plotting import (
    DEFAULT_HEATMAP_VARIABLE_CAP,
    cap_variables_for_heatmap,
    heatmap_chart,
    heatmap_dataframe,
    order_variables_for_heatmap,
    short_heatmap_labels,
)
from faostat_corr.app.rebuild import transform_values
from faostat_corr.domains import domain_help, domain_label
from faostat_corr.engine.correlate import masked_pearson
from faostat_corr.engine.relationships import build_relationship_lookup, classify_pair
from faostat_corr.storage.cache import DEFAULT_DOMAIN, domain_manifest_entry, list_cached_domains
from faostat_corr.transform.flags import DEFAULT_FLAG_FILTER
from faostat_corr.transform.scope import Scope, build_scope
from faostat_corr.transform.standardize import standardize_columns

PAGE = "heatmap"
ANY_ELEMENT = "(all elements)"
ANNOTATE_MAX_VARIABLES = 18
export_package_version = package_version()

st.set_page_config(page_title="Heatmap - FAOSTAT Correlation Explorer", layout="wide")
ensure_data_snapshot()
render_page_header(
    "Within-domain heatmap",
    "Pairwise correlations among a domain's best-covered variables, narrowed to a legible set before "
    "anything is drawn.",
)


# st.cache_resource, not st.cache_data (v0.9.0): a domain's matrix can be
# large, and cache_data deep-copies its return value on every cache hit.
# One entry holds the filtered raw-levels matrix and its variable registry,
# so the domain parquet is read once per scope - the same
# transform.scope.build_scope path Home.py uses.
@st.cache_resource(show_spinner="Loading and filtering the domain...")
def _scope(
    domain_code: str,
    exclude_aggregates: bool,
    min_variable_coverage: float,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: tuple[str, ...] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
) -> Scope:
    return build_scope(
        [domain_code],
        exclude_aggregates=exclude_aggregates,
        min_variable_coverage=min_variable_coverage,
        year_from=year_from,
        year_to=year_to,
        area_codes=area_codes,
        flag_filter=flag_filter,
        with_registry=True,
    )


@st.cache_resource(show_spinner="Transforming the domain's series...")
def _standardized_matrix(
    domain_code: str,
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
    """The same transform -> winsorize -> (rank) -> standardise pipeline the
    Leaderboard scatter and `faostat-corr correlate` use (app/rebuild.py,
    transform/standardize.py), run on the cached _scope rather than a fresh
    load, so the heatmap applies the identical aggregate-exclusion,
    coverage, winsorisation, and year/area/flag scope (review items B4/A1)."""
    wide = _scope(
        domain_code, exclude_aggregates, min_variable_coverage, year_from, year_to, area_codes, flag_filter
    ).wide
    transformed = transform_values(
        wide.values, wide.observation_keys, transform=transform, method=method, winsorize=winsorize
    )
    return standardize_columns(transformed, wide.variables)


domains = list_cached_domains()
if not domains:
    st.info(
        "No cached domains found. Run "
        f"`python -m faostat_corr.cli build --domain {DEFAULT_DOMAIN}` first."
    )
    st.stop()

with st.sidebar:
    st.header("Scope")
    domain = st.selectbox(
        "Domain",
        domains,
        index=domains.index(DEFAULT_DOMAIN) if DEFAULT_DOMAIN in domains else 0,
        format_func=domain_label,
        help=domain_help(domains) or None,
        key=f"{PAGE}_domain",
    )
    scope = render_scope_controls(PAGE)
    st.header("Correlation settings")
    settings = render_correlation_controls(PAGE, show_lag=False, hide_mechanical_default=False)
    render_reset_button(PAGE)

year_from, year_to, area_codes, flag_filter = scope.year_from, scope.year_to, scope.area_codes, scope.flag_filter
transform, method = settings.transform, settings.method
min_overlap, winsorize = settings.min_overlap, settings.winsorize
min_variable_coverage, exclude_aggregates = settings.min_variable_coverage, settings.exclude_aggregates
hide_mechanical = settings.hide_mechanical

try:
    registry = _scope(
        domain, exclude_aggregates, min_variable_coverage, year_from, year_to, area_codes, flag_filter
    ).registry
    standardized, variables = _standardized_matrix(
        domain, exclude_aggregates, min_variable_coverage, transform, method, winsorize,
        year_from, year_to, area_codes, flag_filter,
    )
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
except (KeyError, ValueError) as exc:
    # KeyError: filter_by_flag on a cache built before flag tracking.
    st.error(
        f"Couldn't load domain {domain} under the active scope: {exc}\n\n"
        f"Rebuild the cache with `faostat-corr build --domain {domain}`, "
        "or set the observation flag filter back to 'all'."
    )
    st.stop()
if registry is None or registry.empty:
    st.warning(
        f"No variables are left for domain {domain} under the active scope. Relax the year "
        "range, area scope, observation flag filter, or minimum variable coverage in the sidebar."
    )
    st.stop()

labels_lookup = dict(zip(registry["variable_id"], registry["label"]))
coverage_lookup = dict(zip(registry["variable_id"], registry["n_observations"]))
element_lookup = dict(zip(registry["variable_id"], registry["element"]))
item_lookup = dict(zip(registry["variable_id"], registry["item"]))
details_lookup = {
    v: (e, i, u)
    for v, e, i, u in zip(registry["variable_id"], registry["element"], registry["item"], registry["unit"])
}
elements = sorted(registry["element"].dropna().unique())

control_cols = st.columns([2, 2, 1], vertical_alignment="bottom")
element_choice = control_cols[0].selectbox(
    "Element",
    [ANY_ELEMENT, *elements],
    key=f"{PAGE}_element",
    help="Narrow the heatmap to the items of one element, e.g. 'Production' or 'Area harvested'. "
    "Axis labels then drop the element name.",
)
item_search = control_cols[1].text_input("Item search", placeholder="e.g. wheat", key=f"{PAGE}_item_search")
max_variables = control_cols[2].number_input(
    "Max variables shown",
    min_value=2,
    max_value=DEFAULT_HEATMAP_VARIABLE_CAP,
    value=DEFAULT_HEATMAP_VARIABLE_CAP,
    step=1,
    key=f"{PAGE}_max_variables",
    help=f"Hard-capped at {DEFAULT_HEATMAP_VARIABLE_CAP}: beyond that, labels overlap and the matrix "
    "stops being legible, well before it's large enough to be a memory concern.",
)

if element_choice == ANY_ELEMENT:
    candidate_variables = variables
else:
    candidate_variables = [v for v in variables if element_lookup.get(v) == element_choice]
if item_search.strip():
    needle = item_search.strip().lower()
    candidate_variables = [v for v in candidate_variables if needle in str(item_lookup.get(v, "")).lower()]

picked_key = f"{PAGE}_picked"
if picked_key in st.session_state:
    valid_picked = [v for v in st.session_state[picked_key] if v in candidate_variables]
    if valid_picked != st.session_state[picked_key]:
        st.session_state[picked_key] = valid_picked
with st.expander("Pick variables by hand", icon=":material/checklist:"):
    picked = st.multiselect(
        f"Variables (up to {int(max_variables)}; empty = best-covered first)",
        candidate_variables,
        format_func=lambda v: labels_lookup.get(v, str(v)),
        max_selections=int(max_variables),
        key=picked_key,
    )

if len(picked) >= 2:
    capped_variables = list(picked)
elif len(candidate_variables) < 2:
    st.warning(
        f"Only {len(candidate_variables)} variable(s) available for domain={domain}, "
        f"element={element_choice} under the active filters - need at least 2 to draw "
        "a heatmap. Pick a different element, widen the item search, or relax min_variable_coverage."
    )
    st.stop()
else:
    capped_variables = cap_variables_for_heatmap(candidate_variables, coverage_lookup, cap=int(max_variables))

scope_bits = []
if year_from is not None or year_to is not None:
    scope_bits.append(f"years {year_from or 'any'}-{year_to or 'any'}")
if area_codes:
    scope_bits.append(f"{len(area_codes)} custom area(s)")
if flag_filter != DEFAULT_FLAG_FILTER:
    scope_bits.append(f"flags: {flag_filter}")
scope_suffix = f", scope = **{', '.join(scope_bits)}**" if scope_bits else ""

st.caption(
    f"Domain **{domain}**, transform **{transform}**, method **{method}**, "
    f"aggregate areas **{'excluded' if exclude_aggregates else 'included'}**, "
    f"min_variable_coverage = **{min_variable_coverage:g}**, "
    f"winsorize = **{winsorize:g}**, "
    f"min_overlap = **{int(min_overlap)}**{scope_suffix}. Element filter: **{element_choice}**. "
    f"Showing **{len(capped_variables)}** of {len(candidate_variables)} candidate "
    f"variable(s)"
    + (
        " (picked by hand)."
        if len(picked) >= 2
        else (
            f" (capped at {int(max_variables)} by data coverage - the "
            f"{len(capped_variables)} best-covered are shown)."
            if len(candidate_variables) > len(capped_variables)
            else "."
        )
    )
)

indices = [variables.index(v) for v in capped_variables]
submatrix = standardized[:, indices]
r, n = masked_pearson(submatrix, min_overlap=int(min_overlap))

display_cols = st.columns(2)
cluster = display_cols[0].toggle(
    "Cluster similar variables", value=True, key=f"{PAGE}_cluster",
    help="Order rows and columns by average-linkage clustering on 1 - |r|, so correlated groups sit "
    "together along the diagonal.",
)
annotate = display_cols[1].toggle(
    "Show r in cells", value=len(capped_variables) <= ANNOTATE_MAX_VARIABLES, key=f"{PAGE}_annotate",
)
short_labels = short_heatmap_labels(
    capped_variables, details_lookup, strip_element=element_choice != ANY_ELEMENT
)
ordered = order_variables_for_heatmap(r, capped_variables) if cluster else capped_variables
cell_df = heatmap_dataframe(r, n, capped_variables, short_labels, include_diagonal=True)
st.altair_chart(
    heatmap_chart(cell_df, order=[short_labels[v] for v in ordered], annotate=annotate),
    width="stretch",
    alt=f"Correlation heatmap of {len(capped_variables)} variables in {domain}",
)
st.caption(
    "Hover a cell for its exact r and n (a strong r on a thin n is as misleading here as on the "
    "Leaderboard). Grey cells: the diagonal, or fewer shared observations than min_overlap - never "
    "r = 0. The table below lists each unordered pair once; select a row to inspect it."
)

pairs_df = heatmap_dataframe(r, n, capped_variables, labels_lookup)
pairs_df = (
    pairs_df.loc[pairs_df["var_a"] < pairs_df["var_b"]]
    .dropna(subset=["r"])
    .sort_values("r", key=abs, ascending=False)
)
relationship_lookup = build_relationship_lookup(registry)
pairs_df["relationship"] = [
    classify_pair(a, b, relationship_lookup, r=r_value)
    for a, b, r_value in zip(pairs_df["var_a"], pairs_df["var_b"], pairs_df["r"])
]
if hide_mechanical:
    pairs_df = pairs_df[pairs_df["relationship"] == "none"]
pairs_df = pairs_df.reset_index(drop=True)
table_columns = ["label_a", "label_b", "r", "n", "relationship"]
on_screen_columns = [c for c in table_columns if not (hide_mechanical and c == "relationship")]
event = st.dataframe(
    pairs_df[table_columns],
    hide_index=True,
    column_order=on_screen_columns,
    column_config=column_config_for(table_columns),
    on_select="rerun",
    selection_mode="single-row",
    key=f"{PAGE}_pairs",
    alt="Variable pairs in the heatmap, strongest first",
)

# Export the pairs table currently in view, with each side's FAOSTAT codes
# and unit (not just the display label) and this run's full configuration
# (review item B6) - this page has no correlation-store row to carry its own
# provenance (it's computed live, like Home.py's ranked list), so this is
# what makes an exported copy reproducible without the app open alongside it.
code_columns = ["element_code", "item_code", "element", "item", "unit"]
codes_by_variable = registry.set_index("variable_id")[code_columns]
export_df = (
    pairs_df[["label_a", "label_b", "r", "n", "relationship", "var_a", "var_b"]]
    .join(codes_by_variable.add_suffix("_a"), on="var_a")
    .join(codes_by_variable.add_suffix("_b"), on="var_b")
    .drop(columns=["var_a", "var_b"])
)
export_df["domain"] = domain
export_df = with_provenance(export_df, export_package_version)

config = {
    "generated_at": export_df["generated_at"].iloc[0] if len(export_df) else None,
    "package_version": export_package_version,
    "domain": domain,
    "year_from": year_from,
    "year_to": year_to,
    "area_codes (custom scope)": list(area_codes) if area_codes else "(none - all areas)",
    "flag_filter": flag_filter,
    "transform": transform,
    "method": method,
    "winsorize": winsorize,
    "exclude_aggregates": exclude_aggregates,
    "min_variable_coverage": min_variable_coverage,
    "min_overlap": int(min_overlap),
    "element filter": element_choice,
    "item search": item_search.strip() or "(none)",
    "variables picked by hand": len(picked) >= 2,
    "hide pairs related by definition": hide_mechanical,
    "max_variables (heatmap cap)": int(max_variables),
    "data_vintage (cache pulled_at)": (domain_manifest_entry(domain) or {}).get("pulled_at", "unknown"),
}
column_notes = {
    "r": "Pearson or Spearman coefficient (method) under the active transform.",
    "n": "Shared (area, year) cells the coefficient rests on.",
    "relationship": "Whether this pair is related by definition "
        "(identity/same_item/nested_item/derived_domain/near_identical/none).",
    "element_code_a / item_code_a / unit_a": "FAOSTAT codes and unit for the first variable (label_a).",
    "element_code_b / item_code_b / unit_b": "FAOSTAT codes and unit for the second variable (label_b).",
}
about = build_about_sheet(config, column_notes)
with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(f"{len(pairs_df):,} pairs", width="stretch")
    render_export_buttons(export_df, about=about, prefix="heatmap_pairs")

selected_rows = event.selection.rows if event is not None else []
# A selection can outlive a filter change that shrinks `pairs_df`.
selected_rows = [i for i in selected_rows if i < len(pairs_df)]
if selected_rows:
    st.subheader("Pair inspector")
    pair = pairs_df.iloc[selected_rows[0]]
    render_pair_inspector(
        pair["var_a"],
        pair["var_b"],
        target_label=pair["label_a"],
        candidate_label=pair["label_b"],
        config=PairConfig(
            exclude_aggregates=exclude_aggregates,
            transform=transform,
            method=method,
            winsorize=winsorize,
            year_from=year_from,
            year_to=year_to,
            area_codes=area_codes,
            flag_filter=flag_filter,
        ),
        area_labels=_scope(
            domain, exclude_aggregates, min_variable_coverage, year_from, year_to, area_codes, flag_filter
        ).area_labels,
        key_prefix=f"{PAGE}_pair",
    )
