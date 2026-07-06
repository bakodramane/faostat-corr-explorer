from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

from faostat_corr.app.export import timestamped_filename, to_csv_bytes, to_excel_bytes
from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP, one_vs_all_ranked
from faostat_corr.storage.cache import domain_manifest_entry, load_area_registry, load_raw
from faostat_corr.transform.filters import (
    DEFAULT_MIN_VARIABLE_COVERAGE,
    exclude_aggregate_areas,
    filter_by_variable_coverage,
)
from faostat_corr.transform.standardize import standardize_columns
from faostat_corr.transform.transforms import TRANSFORMS, apply_transform, rank_transform
from faostat_corr.transform.wide import build_wide_matrix

DOMAIN = "QCL"
METHODS = ("pearson", "spearman")
STALE_WARNING_HOURS = 24.0

st.set_page_config(page_title="FAOSTAT Correlation Explorer", layout="wide")
st.title("FAOSTAT Correlation Explorer")
st.caption(
    "Exploratory only - many high correlations across thousands of pairs arise by "
    "chance, correlation is not causation, and a strong correlate is a candidate "
    "predictor, not a guaranteed one. Coverage (n) and stability matter for imputation."
)


@st.cache_data(show_spinner="Loading and filtering cached domain data...")
def _load_matrix(domain_code: str, exclude_aggregates: bool, min_variable_coverage: float):
    raw = load_raw(domain_code)
    if exclude_aggregates:
        area_registry = load_area_registry(domain_code)
        raw = exclude_aggregate_areas(raw, area_registry)
    raw = filter_by_variable_coverage(raw, min_variable_coverage)
    return build_wide_matrix(raw)


st.sidebar.header("Configuration")
transform = st.sidebar.selectbox(
    "Transform", TRANSFORMS, index=TRANSFORMS.index("growth")
)
method = st.sidebar.selectbox("Method", METHODS)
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

st.info(f"Active configuration: **transform = {transform}**, **method = {method}**.")

try:
    wide = _load_matrix(DOMAIN, exclude_aggregates, min_variable_coverage)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

st.caption(
    f"Loaded {len(wide.variables):,} variables over {len(wide.observation_keys):,} "
    f"(area, year) observations from the {DOMAIN} cache "
    f"({'aggregates excluded' if exclude_aggregates else 'aggregates included'})."
)

# Offline/staleness visibility (architecture.md §9): a user looking at a
# cached build - possibly hours or days old, possibly fetched via bulk
# fallback rather than the API - should be able to see that plainly rather
# than assume the dashboard reflects a fresh, API-sourced pull.
manifest_entry = domain_manifest_entry(DOMAIN)
if manifest_entry is None:
    st.warning(
        f"No manifest entry found for {DOMAIN} - freshness unknown "
        "(the cache may predate incremental-refresh tracking)."
    )
else:
    pulled_at = datetime.fromisoformat(manifest_entry["pulled_at"])
    age_hours = (datetime.now(timezone.utc) - pulled_at).total_seconds() / 3600
    freshness_message = (
        f"{DOMAIN} cache last refreshed **{pulled_at:%Y-%m-%d %H:%M UTC}** "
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

transformed = apply_transform(wide.values, wide.observation_keys, transform)
if method == "spearman":
    transformed = rank_transform(transformed)
standardized, standardized_variables = standardize_columns(transformed, wide.variables)

target = st.selectbox(
    "Target variable",
    options=standardized_variables,
    format_func=lambda v: wide.labels.get(v, str(v)),
)

if target is not None:
    target_index = standardized_variables.index(target)

    ranked = one_vs_all_ranked(
        standardized,
        standardized_variables,
        wide.labels,
        target_index,
        min_overlap=int(min_overlap),
    )
    st.subheader(
        f"Correlates of: {wide.labels.get(target, str(target))} "
        f"({transform} / {method})"
    )
    st.dataframe(
        ranked[["label", "r", "n"]],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "New to these numbers? See \"Understanding the correlations\" in the README "
        "for how to read a coefficient (transform, n, and the limits of pooled correlation)."
    )

    # Export the ranked list currently in view, self-describing with the
    # page's active configuration attached to every row - this list has no
    # stored per-row provenance of its own (it's computed live, not read
    # from the correlation store), so the whole page's active settings are
    # what make an exported copy reproducible later.
    export_df = ranked[["label", "r", "n"]].copy()
    export_df["target"] = wide.labels.get(target, str(target))
    export_df["transform"] = transform
    export_df["method"] = method
    export_df["exclude_aggregates"] = exclude_aggregates
    export_df["min_variable_coverage"] = min_variable_coverage
    csv_col, xlsx_col = st.columns(2)
    csv_col.download_button(
        "Download CSV",
        data=to_csv_bytes(export_df),
        file_name=timestamped_filename("correlates_of_one", "csv"),
        mime="text/csv",
    )
    xlsx_col.download_button(
        "Download Excel",
        data=to_excel_bytes(export_df),
        file_name=timestamped_filename("correlates_of_one", "xlsx"),
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
