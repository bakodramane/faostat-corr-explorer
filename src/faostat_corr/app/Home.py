from __future__ import annotations

import streamlit as st

from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP, one_vs_all_ranked
from faostat_corr.storage.cache import load_area_registry, load_raw
from faostat_corr.transform.filters import (
    DEFAULT_MIN_VARIABLE_COVERAGE,
    exclude_aggregate_areas,
    filter_by_variable_coverage,
)
from faostat_corr.transform.transforms import TRANSFORMS, apply_transform, rank_transform
from faostat_corr.transform.wide import build_wide_matrix

DOMAIN = "QCL"
METHODS = ("pearson", "spearman")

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

target = st.selectbox(
    "Target variable",
    options=wide.variables,
    format_func=lambda v: wide.labels.get(v, str(v)),
)

if target is not None:
    target_index = wide.variables.index(target)

    transformed = apply_transform(wide.values, wide.observation_keys, transform)
    if method == "spearman":
        transformed = rank_transform(transformed)

    ranked = one_vs_all_ranked(
        transformed,
        wide.variables,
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
