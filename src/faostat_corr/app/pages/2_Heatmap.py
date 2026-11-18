from __future__ import annotations

import io
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from faostat_corr.app.export import (
    build_about_sheet,
    package_version,
    timestamped_filename,
    to_csv_bytes,
    to_excel_bytes,
)
from faostat_corr.app.plotting import (
    DEFAULT_HEATMAP_VARIABLE_CAP,
    cap_variables_for_heatmap,
    heatmap_chart,
    heatmap_dataframe,
)
from faostat_corr.app.rebuild import rebuild_transformed_matrix
from faostat_corr.domains import domain_help, domain_label
from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP, masked_pearson
from faostat_corr.storage.cache import (
    DEFAULT_DOMAIN,
    list_cached_domains,
    load_raw_multi,
    read_cache_snapshot,
)
from faostat_corr.storage.registry import build_variable_registry
from faostat_corr.transform.filters import (
    DEFAULT_MIN_VARIABLE_COVERAGE,
    area_codes_for_group,
    filter_by_area_codes,
    filter_by_year_range,
    list_area_groups,
    read_area_codes_csv,
)
from faostat_corr.transform.flags import DEFAULT_FLAG_FILTER, FLAG_FILTERS, filter_by_flag
from faostat_corr.transform.standardize import standardize_columns
from faostat_corr.transform.transforms import DEFAULT_WINSORIZE_LIMIT, TRANSFORMS

ANY_ELEMENT = "(all elements)"
METHODS = ("pearson", "spearman")
export_package_version = package_version()

st.set_page_config(page_title="Heatmap - FAOSTAT Correlation Explorer", layout="wide")
st.title("Within-domain heatmap")
st.caption(
    "Exploratory only - many high correlations across thousands of pairs arise by "
    "chance, correlation is not causation, and a strong correlate is a candidate "
    "predictor, not a guaranteed one. Coverage (n) and stability matter for imputation. "
    "A single domain can hold thousands of variables, far more than a heatmap can show "
    "legibly, so the variable set is narrowed below before anything is rendered."
)


# Both caches below are keyed on `revision`, a fingerprint of the selected
# domain's raw data from this rerun's one cache snapshot (see
# storage.cache.CacheSnapshot), so a domain re-saved through the cache writer
# is reloaded rather than served from an entry built from the old data. The
# matrix cache is bounded so superseded revisions are evicted.
MAX_CACHED_MATRICES = 3


@st.cache_data(show_spinner="Loading the variable registry...", max_entries=4)
def _registry(
    domain_code: str,
    revision: tuple,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: tuple[str, ...] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
) -> pd.DataFrame:
    try:
        raw = load_raw_multi([domain_code])
    except FileNotFoundError:
        return pd.DataFrame()
    raw = filter_by_area_codes(raw, area_codes)
    raw = filter_by_year_range(raw, year_from, year_to)
    raw = filter_by_flag(raw, flag_filter)
    return build_variable_registry(raw)


@st.cache_data(
    show_spinner="Loading, filtering, and transforming the domain's series...", max_entries=MAX_CACHED_MATRICES
)
def _standardized_matrix(
    domain_code: str,
    revision: tuple,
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
    """Reuses the same rebuild + standardise pipeline the Leaderboard scatter
    and `faostat-corr correlate` use (app/rebuild.py, transform/standardize.py)
    so the heatmap applies the identical aggregate-exclusion, coverage,
    winsorisation, and year/area/flag scope (review items B4/A1) as the rest
    of the app, rather than a page-specific variant."""
    transformed, variables, _ = rebuild_transformed_matrix(
        [domain_code],
        exclude_aggregates=exclude_aggregates,
        min_variable_coverage=min_variable_coverage,
        transform=transform,
        method=method,
        winsorize=winsorize,
        year_from=year_from,
        year_to=year_to,
        area_codes=list(area_codes) if area_codes else None,
        flag_filter=flag_filter,
    )
    return standardize_columns(transformed, variables)


snapshot = read_cache_snapshot()  # the only manifest read this rerun
domains = list_cached_domains()
if not domains:
    st.info(
        "No cached domains found. Run "
        f"`python -m faostat_corr.cli build --domain {DEFAULT_DOMAIN}` first."
    )
    st.stop()

default_domain_index = domains.index(DEFAULT_DOMAIN) if DEFAULT_DOMAIN in domains else 0
domain = st.selectbox(
    "Domain",
    domains,
    index=default_domain_index,
    format_func=domain_label,
    help=domain_help(domains) or None,
)

st.sidebar.header("Configuration")
transform = st.sidebar.selectbox("Transform", TRANSFORMS, index=TRANSFORMS.index("logdiff"))
method = st.sidebar.selectbox("Method", METHODS)
winsorize = st.sidebar.number_input(
    "Winsorize limit (clip each column's tails before correlating)",
    min_value=0.0,
    max_value=0.49,
    value=DEFAULT_WINSORIZE_LIMIT,
    step=0.01,
    format="%.2f",
)
min_overlap = st.sidebar.number_input(
    "Minimum shared observations (min_overlap)",
    min_value=1,
    value=DEFAULT_MIN_OVERLAP,
    step=1,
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

# Year and area scoping (review item B4) - a custom area-code list, or a
# named region/group resolved from an uploaded FAOSTAT Country-Group CSV
# (see Home.py's sidebar for the same pattern, documented there in full).
year_scope_cols = st.sidebar.columns(2)
year_from = year_scope_cols[0].number_input(
    "Year from", min_value=1900, max_value=2100, value=None, step=1, placeholder="any"
)
year_to = year_scope_cols[1].number_input(
    "Year to", min_value=1900, max_value=2100, value=None, step=1, placeholder="any"
)
area_scope_mode = st.sidebar.radio(
    "Area scope", ("All areas", "Custom area-code list", "Named region/group"), horizontal=True
)
area_codes: tuple[str, ...] | None = None
if area_scope_mode == "Custom area-code list":
    areas_file = st.sidebar.file_uploader(
        "Custom area scope (CSV with an Area Code column)", type=["csv"]
    )
    if areas_file is not None:
        try:
            area_codes = tuple(sorted(read_area_codes_csv(areas_file)))
        except Exception as exc:  # noqa: BLE001 - any parse failure is the user's file, not a bug
            st.sidebar.error(f"Couldn't read area codes from that file: {exc}")
        else:
            st.sidebar.caption(f"{len(area_codes)} area code(s) loaded from the uploaded file.")
elif area_scope_mode == "Named region/group":
    group_file = st.sidebar.file_uploader("FAOSTAT Country-Group CSV", type=["csv"])
    if group_file is not None:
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
    "'official_only' keeps only official (or unflagged pre-flag-era) cells.",
)

registry = _registry(domain, snapshot.revision([domain]), year_from, year_to, area_codes, flag_filter)
if registry.empty:
    st.error(f"No cached raw data for domain {domain!r} under the active scope.")
    st.stop()

labels_lookup = dict(zip(registry["variable_id"], registry["label"]))
coverage_lookup = dict(zip(registry["variable_id"], registry["n_observations"]))
element_lookup = dict(zip(registry["variable_id"], registry["element"]))
elements = sorted(registry["element"].dropna().unique())

element_choice = st.selectbox(
    "Element (narrows the heatmap to items within one element, e.g. "
    "'Production' or 'Area harvested')",
    [ANY_ELEMENT, *elements],
)
max_variables = st.number_input(
    "Max variables shown (heatmap legibility cap)",
    min_value=2,
    max_value=DEFAULT_HEATMAP_VARIABLE_CAP,
    value=DEFAULT_HEATMAP_VARIABLE_CAP,
    step=1,
    help=f"Hard-capped at {DEFAULT_HEATMAP_VARIABLE_CAP}: beyond that, cell labels "
    "overlap and the matrix stops being legible, well before it's large enough "
    "to be a memory concern.",
)

try:
    standardized, variables = _standardized_matrix(
        domain,
        snapshot.revision([domain], exclude_aggregates=exclude_aggregates),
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
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

if element_choice == ANY_ELEMENT:
    candidate_variables = variables
else:
    candidate_variables = [v for v in variables if element_lookup.get(v) == element_choice]

if len(candidate_variables) < 2:
    st.warning(
        f"Only {len(candidate_variables)} variable(s) available for domain={domain}, "
        f"element={element_choice} under the active filters - need at least 2 to draw "
        "a heatmap. Pick a different element, or relax min_variable_coverage."
    )
    st.stop()

capped_variables = cap_variables_for_heatmap(
    candidate_variables, coverage_lookup, cap=int(max_variables)
)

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
        f" (capped at {int(max_variables)} by data coverage - the "
        f"{len(capped_variables)} best-covered are shown)."
        if len(candidate_variables) > len(capped_variables)
        else "."
    )
)

indices = [variables.index(v) for v in capped_variables]
submatrix = standardized[:, indices]
r, n = masked_pearson(submatrix, min_overlap=int(min_overlap))

cell_df = heatmap_dataframe(r, n, capped_variables, labels_lookup)

st.altair_chart(heatmap_chart(cell_df), use_container_width=True)

st.caption(
    "New to these numbers? See \"Understanding the correlations\" in the README "
    "for how to read a coefficient (transform, n, and the limits of pooled correlation)."
)

st.caption(
    "Hover a cell for its exact r and n (a strong r on a thin n is as misleading "
    "here as on the Leaderboard), or use the sortable table below - each "
    "unordered pair appears once."
)
pairs_df = (
    cell_df.loc[cell_df["var_a"] < cell_df["var_b"]]
    .dropna(subset=["r"])
    .sort_values("r", key=abs, ascending=False)
)
st.dataframe(
    pairs_df[["label_a", "label_b", "r", "n"]],
    width="stretch",
    hide_index=True,
)

# Export the pairs table currently in view, with each side's FAOSTAT codes
# and unit (not just the display label) and this run's full configuration
# (review item B6) - this page has no correlation-store row to carry its own
# provenance (it's computed live, like Home.py's ranked list), so this is
# what makes an exported copy reproducible without the app open alongside it.
code_columns = ["element_code", "item_code", "element", "item", "unit"]
codes_by_variable = registry.set_index("variable_id")[code_columns]
export_df = (
    pairs_df[["label_a", "label_b", "r", "n", "var_a", "var_b"]]
    .join(codes_by_variable.add_suffix("_a"), on="var_a")
    .join(codes_by_variable.add_suffix("_b"), on="var_b")
    .drop(columns=["var_a", "var_b"])
)
export_df["domain"] = domain
export_df["generated_at"] = datetime.now(timezone.utc).isoformat()
export_df["package_version"] = export_package_version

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
    "max_variables (heatmap cap)": int(max_variables),
    "data_vintage (cache pulled_at)": snapshot.pulled_at(domain) or "unknown",
}
column_notes = {
    "r": "Pearson or Spearman coefficient (method) under the active transform.",
    "n": "Shared (area, year) cells the coefficient rests on.",
    "element_code_a / item_code_a / unit_a": "FAOSTAT codes and unit for the first variable (label_a).",
    "element_code_b / item_code_b / unit_b": "FAOSTAT codes and unit for the second variable (label_b).",
}
about = build_about_sheet(config, column_notes)

csv_col, xlsx_col = st.columns(2)
csv_col.download_button(
    "Download CSV",
    data=to_csv_bytes(export_df),
    file_name=timestamped_filename("heatmap_pairs", "csv"),
    mime="text/csv",
)
xlsx_col.download_button(
    "Download Excel",
    data=to_excel_bytes(export_df, about=about),
    file_name=timestamped_filename("heatmap_pairs", "xlsx"),
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
