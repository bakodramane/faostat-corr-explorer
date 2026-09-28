from __future__ import annotations

import pandas as pd
import streamlit as st

from faostat_corr.app.plotting import (
    DEFAULT_HEATMAP_VARIABLE_CAP,
    cap_variables_for_heatmap,
    heatmap_chart,
    heatmap_dataframe,
)
from faostat_corr.app.rebuild import rebuild_transformed_matrix
from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP, masked_pearson
from faostat_corr.storage.cache import list_cached_domains, load_raw_multi
from faostat_corr.storage.registry import build_variable_registry
from faostat_corr.transform.filters import DEFAULT_MIN_VARIABLE_COVERAGE
from faostat_corr.transform.standardize import standardize_columns
from faostat_corr.transform.transforms import DEFAULT_WINSORIZE_LIMIT, TRANSFORMS

ANY_ELEMENT = "(all elements)"
METHODS = ("pearson", "spearman")

st.set_page_config(page_title="Heatmap - FAOSTAT Correlation Explorer", layout="wide")
st.title("Within-domain heatmap")
st.caption(
    "Exploratory only - many high correlations across thousands of pairs arise by "
    "chance, correlation is not causation, and a strong correlate is a candidate "
    "predictor, not a guaranteed one. Coverage (n) and stability matter for imputation. "
    "A single domain can hold thousands of variables, far more than a heatmap can show "
    "legibly, so the variable set is narrowed below before anything is rendered."
)


@st.cache_data(show_spinner="Loading the variable registry...")
def _registry(domain_code: str) -> pd.DataFrame:
    try:
        raw = load_raw_multi([domain_code])
    except FileNotFoundError:
        return pd.DataFrame()
    return build_variable_registry(raw)


@st.cache_data(show_spinner="Loading, filtering, and transforming the domain's series...")
def _standardized_matrix(
    domain_code: str,
    exclude_aggregates: bool,
    min_variable_coverage: float,
    transform: str,
    method: str,
    winsorize: float,
):
    """Reuses the same rebuild + standardise pipeline the Leaderboard scatter
    and `faostat-corr correlate` use (app/rebuild.py, transform/standardize.py)
    so the heatmap applies the identical aggregate-exclusion, coverage, and
    winsorisation as the rest of the app, rather than a page-specific
    variant."""
    transformed, variables, _ = rebuild_transformed_matrix(
        [domain_code],
        exclude_aggregates=exclude_aggregates,
        min_variable_coverage=min_variable_coverage,
        transform=transform,
        method=method,
        winsorize=winsorize,
    )
    return standardize_columns(transformed, variables)


domains = list_cached_domains()
if not domains:
    st.info(
        "No cached domains found. Run "
        "`python -m faostat_corr.cli build --domain QCL` first."
    )
    st.stop()

default_domain_index = domains.index("QCL") if "QCL" in domains else 0
domain = st.selectbox("Domain", domains, index=default_domain_index)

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

registry = _registry(domain)
if registry.empty:
    st.error(f"No cached raw data for domain {domain!r}.")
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
        domain, exclude_aggregates, min_variable_coverage, transform, method, winsorize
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

st.caption(
    f"Domain **{domain}**, transform **{transform}**, method **{method}**, "
    f"aggregate areas **{'excluded' if exclude_aggregates else 'included'}**, "
    f"min_variable_coverage = **{min_variable_coverage:g}**, "
    f"winsorize = **{winsorize:g}**, "
    f"min_overlap = **{int(min_overlap)}**. Element filter: **{element_choice}**. "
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
