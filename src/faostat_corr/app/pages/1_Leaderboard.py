from __future__ import annotations

import pandas as pd
import streamlit as st

from faostat_corr.app.export import timestamped_filename, to_csv_bytes, to_excel_bytes
from faostat_corr.app.plotting import recompute_r_n, scatter_dataframe
from faostat_corr.app.rebuild import rebuild_pair_series
from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP
from faostat_corr.storage.cache import load_raw_multi
from faostat_corr.storage.correlation_store import leaderboard, list_configs, open_store
from faostat_corr.storage.registry import build_variable_registry

ANY = "(any)"
R_TOLERANCE = 1e-3

st.set_page_config(page_title="Leaderboard - FAOSTAT Correlation Explorer", layout="wide")
st.title("Leaderboard")
st.caption(
    "Exploratory only - many high correlations across thousands of pairs arise by "
    "chance, correlation is not causation, and a strong correlate is a candidate "
    "predictor, not a guaranteed one. Coverage (n) and stability matter for imputation. "
    "Populated by `faostat-corr correlate`; each row is one variable's precomputed "
    "top-K correlates, not a full pairwise scan."
)


@st.cache_resource
def _store():
    return open_store()


@st.cache_data(show_spinner="Querying the correlation store...")
def _known_domains() -> list[str]:
    conn = _store()
    df = conn.execute(
        "SELECT domain FROM ("
        "  SELECT domain_a AS domain FROM correlations"
        "  UNION SELECT domain_b AS domain FROM correlations"
        ") ORDER BY domain"
    ).fetchdf()
    return df["domain"].tolist()


@st.cache_data(show_spinner="Querying the correlation store...")
def _list_configs() -> pd.DataFrame:
    return list_configs(_store())


@st.cache_data(show_spinner="Querying the correlation store...")
def _query_leaderboard(domain_a, domain_b, config_hash, min_overlap, sort_by, limit):
    conn = _store()
    return leaderboard(
        conn,
        domain_a=domain_a,
        domain_b=domain_b,
        config_hash=config_hash,
        min_overlap=min_overlap,
        sort_by=sort_by,
        limit=limit,
    )


@st.cache_data(show_spinner="Loading variable labels...")
def _label_lookup(domain_code: str) -> dict[str, str]:
    try:
        raw = load_raw_multi([domain_code])
    except FileNotFoundError:
        return {}
    registry = build_variable_registry(raw)
    return {
        f"{element}:{item}": label
        for element, item, label in zip(
            registry["element_code"], registry["item_code"], registry["label"]
        )
    }


@st.cache_data(show_spinner="Loading and transforming the selected pair's series...")
def _pair_series(
    variable_a: tuple[str, str, str],
    variable_b: tuple[str, str, str],
    exclude_aggregates: bool,
    transform: str,
    method: str,
):
    """Cached wrapper: rebuilds *only the two selected variables'* columns
    under the row's own stored build configuration (the row-provenance
    columns on the correlations table), not this page's current widget
    state - that mismatch is what silently made the scatter's points
    disagree with the stored r/n before the provenance fix.

    Uses the two-variable path (app.rebuild.rebuild_pair_series) rather than
    rebuilding the whole domain's ~700+ variable matrix to use two of them:
    it yields r/n identical to the full path (proven in
    tests/test_scatter_provenance.py) but renders in a fraction of the time
    and memory. min_variable_coverage isn't passed - a stored pair already
    passed it, and it cannot change a surviving pair's values."""
    return rebuild_pair_series(
        variable_a,
        variable_b,
        exclude_aggregates=exclude_aggregates,
        transform=transform,
        method=method,
    )


domains = _known_domains()
if not domains:
    st.info(
        "The correlation store is empty. Run "
        "`python -m faostat_corr.cli correlate --domain QCL` to populate it."
    )
    st.stop()

configs = _list_configs()
if configs.empty:
    st.info(
        "The correlation store is empty. Run "
        "`python -m faostat_corr.cli correlate --domain QCL` to populate it."
    )
    st.stop()


def _config_label(row: pd.Series) -> str:
    aggregates = "aggregates excluded" if row["exclude_aggregates"] else "aggregates included"
    return (
        f"{row['transform']} / {row['method']} / {aggregates} / "
        f"cov>={row['min_variable_coverage']:g}  "
        f"({row['config_hash'][:8]}, {int(row['rows']):,} rows)"
    )


st.sidebar.header("Filters")
# A store can hold several builds at once (architecture.md §6.4). Pinning the
# board to one config_hash is what stops the same pair appearing twice with
# different n - one row per build - which a viewer could not otherwise tell
# apart. transform/method/aggregates are all fixed by the chosen config, so
# they are shown as part of its label rather than offered as separate filters
# that could contradict it.
config_labels = [_config_label(row) for _, row in configs.iterrows()]
config_choice = st.sidebar.selectbox(
    "Configuration (one build of the store)",
    range(len(configs)),
    format_func=lambda i: config_labels[i],
)
active_config = configs.iloc[config_choice]
config_hash = active_config["config_hash"]

domain_a = st.sidebar.selectbox("Source domain", [ANY, *domains])
domain_b = st.sidebar.selectbox("Target domain", [ANY, *domains])
min_overlap = st.sidebar.number_input(
    "Minimum shared observations (min_overlap)",
    min_value=0,
    value=DEFAULT_MIN_OVERLAP,
    step=1,
)
sort_by = st.sidebar.radio(
    "Sort by", ["abs_r", "r"], format_func=lambda s: "|r|" if s == "abs_r" else "r"
)
limit = st.sidebar.number_input("Rows to show", min_value=10, max_value=5000, value=200, step=10)


def _none_if_any(value: str) -> str | None:
    return None if value == ANY else value


board = _query_leaderboard(
    _none_if_any(domain_a),
    _none_if_any(domain_b),
    config_hash,
    int(min_overlap),
    sort_by,
    int(limit),
).copy()

if board.empty:
    st.info("No correlations match this filter. Relax min_overlap or the domain/transform/method filters.")
    st.stop()

board["label_a"] = [
    _label_lookup(d).get(v, v) for d, v in zip(board["domain_a"], board["var_a"])
]
board["label_b"] = [
    _label_lookup(d).get(v, v) for d, v in zip(board["domain_b"], board["var_b"])
]

st.caption(
    f"{len(board):,} correlate pairs from configuration **{_config_label(active_config)}** - "
    "every row below belongs to this single build, so no pair appears twice under "
    "different settings."
)
st.caption(
    "New to these numbers? See \"Understanding the correlations\" in the README "
    "for how to read a coefficient (transform, n, and the limits of pooled correlation)."
)

display_columns = ["label_a", "domain_a", "label_b", "domain_b", "r", "n", "transform", "method"]

# Export the exact rows currently in view (this filter's board), with the
# per-row provenance (transform/method/exclude_aggregates/
# min_variable_coverage) that scatter reproducibility already depends on -
# an exported table is then self-describing even though a single leaderboard
# view can span several different build configurations at once.
export_columns = display_columns + ["exclude_aggregates", "min_variable_coverage"]
export_df = board[export_columns]
csv_col, xlsx_col = st.columns(2)
csv_col.download_button(
    "Download CSV",
    data=to_csv_bytes(export_df),
    file_name=timestamped_filename("leaderboard", "csv"),
    mime="text/csv",
)
xlsx_col.download_button(
    "Download Excel",
    data=to_excel_bytes(export_df),
    file_name=timestamped_filename("leaderboard", "xlsx"),
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

event = st.dataframe(
    board[display_columns],
    width="stretch",
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
)

selected_rows = event.selection.rows if event is not None else []
if not selected_rows:
    st.caption("Select a row above to see a scatter of the two transformed series.")
    st.stop()

row = board.iloc[selected_rows[0]]
element_a, item_a = row["var_a"].split(":", 1)
element_b, item_b = row["var_b"].split(":", 1)
variable_a = (row["domain_a"], element_a, item_a)
variable_b = (row["domain_b"], element_b, item_b)

st.subheader(f"{row['label_a']} vs {row['label_b']}")

row_exclude_aggregates = row.get("exclude_aggregates")
row_min_variable_coverage = row.get("min_variable_coverage")
if pd.isna(row_exclude_aggregates) or pd.isna(row_min_variable_coverage):
    st.warning(
        "This row predates build-configuration tracking (aggregate exclusion / "
        "coverage threshold weren't recorded yet), so the scatter can't be "
        "reproduced exactly. Rebuild the store with `faostat-corr correlate "
        "--force` to restore this for this row."
    )
    st.stop()

row_exclude_aggregates = bool(row_exclude_aggregates)
row_min_variable_coverage = float(row_min_variable_coverage)

try:
    values_a, values_b, observation_keys = _pair_series(
        variable_a,
        variable_b,
        row_exclude_aggregates,
        row["transform"],
        row["method"],
    )
except ValueError:
    st.warning(
        "One of these variables isn't present in the cache under this row's "
        "settings (e.g. it only appears in aggregate areas, which this row "
        "excludes), so it can't be plotted here."
    )
    st.stop()

scatter = scatter_dataframe(values_a, values_b, observation_keys)
recomputed_r, recomputed_n = recompute_r_n(scatter)

r_matches = recomputed_n > 0 and abs(recomputed_r - row["r"]) < R_TOLERANCE
n_matches = recomputed_n == row["n"]

if not (r_matches and n_matches):
    st.error(
        f"Mismatch between the stored value and what these exact settings "
        f"reproduce: stored r = {row['r']:.4f}, n = {row['n']:,} vs recomputed "
        f"r = {recomputed_r:.4f}, n = {recomputed_n:,}. Not plotting, since the "
        "stored value may be from a stale or differently-configured build. "
        "Rebuild the store with `faostat-corr correlate --force`."
    )
    st.stop()

st.caption(
    f"transform = **{row['transform']}**, method = **{row['method']}**, "
    f"aggregate areas **{'excluded' if row_exclude_aggregates else 'included'}**, "
    f"min_variable_coverage = **{row_min_variable_coverage:g}** - the exact "
    f"settings this row was built with. r = {row['r']:.3f}, n = {row['n']:,} "
    f"(recomputed from these {recomputed_n:,} plotted points: "
    f"r = {recomputed_r:.3f})."
)
st.scatter_chart(scatter, x="x", y="y")
