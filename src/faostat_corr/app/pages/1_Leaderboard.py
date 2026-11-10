from __future__ import annotations

import json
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
from faostat_corr.app.plotting import exact_spearman, recompute_r_n, scatter_dataframe
from faostat_corr.app.rebuild import rebuild_pair_series
from faostat_corr.domains import domain_help, domain_label
from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP
from faostat_corr.storage.cache import DEFAULT_DOMAIN, domain_manifest_entry, load_raw_multi
from faostat_corr.storage.correlation_store import leaderboard, list_configs, open_store
from faostat_corr.storage.registry import build_variable_registry
from faostat_corr.transform.flags import DEFAULT_FLAG_FILTER

ANY = "(any)"
R_TOLERANCE = 1e-3
export_package_version = package_version()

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
def _query_leaderboard(
    domain_a, domain_b, config_hash, min_overlap, sort_by, limit, hide_mechanical
):
    conn = _store()
    return leaderboard(
        conn,
        domain_a=domain_a,
        domain_b=domain_b,
        config_hash=config_hash,
        min_overlap=min_overlap,
        sort_by=sort_by,
        limit=limit,
        hide_mechanical=hide_mechanical,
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


@st.cache_data(show_spinner="Loading variable details...")
def _variable_details_lookup(domain_code: str) -> pd.DataFrame:
    """element/item codes, labels and unit for every variable in
    `domain_code`, indexed by the same "{element_code}:{item_code}" string
    board's var_a/var_b columns use - so an export can attach each side's
    codes and unit next to its display label (review item B6) without a
    second full registry build at export time. Returns an empty frame with
    the same columns if the domain's cache is missing, matching
    _label_lookup's empty-dict fallback."""
    columns = ["element_code", "item_code", "element", "item", "unit"]
    try:
        raw = load_raw_multi([domain_code])
    except FileNotFoundError:
        return pd.DataFrame(columns=columns)
    registry = build_variable_registry(raw)
    details = registry[columns].copy()
    details.index = [
        f"{element}:{item}"
        for element, item in zip(registry["element_code"], registry["item_code"])
    ]
    return details


def _merge_variable_details(
    board: pd.DataFrame, domain_column: str, var_column: str, suffix: str
) -> pd.DataFrame:
    """`board`'s `var_column` values resolved to element/item codes, labels
    and unit via `_variable_details_lookup`, grouped by `domain_column`
    since a leaderboard view with no domain filter can span several domains
    at once - each needing its own registry lookup. Suffixed (`_a`/`_b`) so
    the two sides of a pair can sit side by side in the export."""
    parts = [
        _variable_details_lookup(domain_code).reindex(group[var_column]).set_axis(group.index)
        for domain_code, group in board.groupby(domain_column)
    ]
    combined = pd.concat(parts).reindex(board.index) if parts else pd.DataFrame(index=board.index)
    return combined.add_suffix(suffix)


@st.cache_data(show_spinner="Loading and transforming the selected pair's series...")
def _pair_series(
    variable_a: tuple[str, str, str],
    variable_b: tuple[str, str, str],
    exclude_aggregates: bool,
    transform: str,
    method: str,
    winsorize: float,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: tuple[str, ...] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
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
    passed it, and it cannot change a surviving pair's values. year_from/
    year_to/area_codes/flag_filter (review items B4/A1) *are* passed
    through, unlike coverage: a scope (by area, year, or observation flag)
    changes which cells a surviving variable's own series carries, so it
    must be reapplied to reproduce a stored row exactly."""
    return rebuild_pair_series(
        variable_a,
        variable_b,
        exclude_aggregates=exclude_aggregates,
        transform=transform,
        method=method,
        winsorize=winsorize,
        year_from=year_from,
        year_to=year_to,
        area_codes=list(area_codes) if area_codes else None,
        flag_filter=flag_filter,
    )


domains = _known_domains()
if not domains:
    st.info(
        "The correlation store is empty. Run "
        f"`python -m faostat_corr.cli correlate --domain {DEFAULT_DOMAIN}` to populate it."
    )
    st.stop()

configs = _list_configs()
if configs.empty:
    st.info(
        "The correlation store is empty. Run "
        f"`python -m faostat_corr.cli correlate --domain {DEFAULT_DOMAIN}` to populate it."
    )
    st.stop()


def _config_label(row: pd.Series) -> str:
    aggregates = "aggregates excluded" if row["exclude_aggregates"] else "aggregates included"
    # winsorize predates provenance tracking on some stores (pre-v0.2.0
    # builds), so it may be NaN here - shown as "nan" rather than hidden,
    # since that itself signals the row can't be replayed exactly (see the
    # scatter's own NaN guard below).
    winsorize = row.get("winsorize")
    return (
        f"{row['transform']} / {row['method']} / {aggregates} / "
        f"cov>={row['min_variable_coverage']:g} / winsorize={winsorize:g}  "
        f"({row['config_hash'][:8]}, {int(row['rows']):,} rows)"
    )


def _staleness_warning(active_config: pd.Series) -> str | None:
    """None if the config's recorded data_vintage matches the cache's
    *current* manifest for every domain it was built from; otherwise a
    message naming which domain(s) have been refreshed since (review item
    C) - the app-side half of the same check cli.correlate makes before
    trusting has_config."""
    data_vintage = active_config.get("data_vintage")
    if pd.isna(data_vintage):
        return (
            "This configuration predates data-vintage tracking, so staleness "
            "against the current cache can't be checked."
        )
    vintage = json.loads(data_vintage)
    stale_domains = [
        domain
        for domain, built_pulled_at in vintage.items()
        if (domain_manifest_entry(domain) or {}).get("pulled_at") != built_pulled_at
    ]
    if not stale_domains:
        return None
    return (
        f"The cache for {', '.join(sorted(stale_domains))} has been refreshed since "
        "this configuration was built, so it no longer reflects the current cache. "
        "Rebuild with `faostat-corr correlate` (a matching run rebuilds "
        "automatically; a different one needs `--force`)."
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

domains_help = domain_help(domains) or None
domain_a = st.sidebar.selectbox(
    "Source domain", [ANY, *domains], format_func=domain_label, help=domains_help
)
domain_b = st.sidebar.selectbox(
    "Target domain", [ANY, *domains], format_func=domain_label, help=domains_help
)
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
hide_mechanical = st.sidebar.checkbox(
    "Hide pairs related by definition (yield vs its own production/area, "
    "the same item across domains, a domain derived from another)",
    value=True,
    help="Only has an effect against a store built with `--mechanical tag`; "
    "the default `--mechanical exclude` build never stores these pairs in "
    "the first place.",
)


def _none_if_any(value: str) -> str | None:
    return None if value == ANY else value


board = _query_leaderboard(
    _none_if_any(domain_a),
    _none_if_any(domain_b),
    config_hash,
    int(min_overlap),
    sort_by,
    int(limit),
    hide_mechanical,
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
board = pd.concat(
    [
        board,
        _merge_variable_details(board, "domain_a", "var_a", "_a"),
        _merge_variable_details(board, "domain_b", "var_b", "_b"),
    ],
    axis=1,
)

st.caption(
    f"{len(board):,} correlate pairs from configuration **{_config_label(active_config)}** - "
    "every row below belongs to this single build, so no pair appears twice under "
    "different settings."
)
built_at = active_config.get("built_at")
if not pd.isna(built_at):
    st.caption(f"Built **{built_at}**.")
staleness_warning = _staleness_warning(active_config)
if staleness_warning:
    st.warning(staleness_warning)
st.caption(
    "New to these numbers? See \"Understanding the correlations\" in the README "
    "for how to read a coefficient (transform, n, and the limits of pooled correlation)."
)

display_columns = [
    "label_a",
    "domain_a",
    "label_b",
    "domain_b",
    "r",
    "n",
    "transform",
    "method",
    "relationship",
]

# Export the exact rows currently in view (this filter's board), with the
# per-row provenance (transform/method/exclude_aggregates/
# min_variable_coverage) that scatter reproducibility already depends on,
# each side's FAOSTAT codes and unit (not just the display label), and the
# active configuration's own build provenance (review item B6) - an exported
# table is then self-describing even though a single leaderboard view can
# span several different build configurations at once.
code_columns = [
    "element_code_a", "item_code_a", "element_a", "item_a", "unit_a",
    "element_code_b", "item_code_b", "element_b", "item_b", "unit_b",
]
export_columns = display_columns + code_columns + [
    "exclude_aggregates", "min_variable_coverage", "winsorize", "config_hash",
]
export_df = board[export_columns].copy()
export_df["generated_at"] = datetime.now(timezone.utc).isoformat()
export_df["package_version"] = export_package_version

built_package_version = active_config.get("package_version")
data_vintage_raw = active_config.get("data_vintage")
if pd.isna(data_vintage_raw):
    data_vintage_display = "unknown (this configuration predates data-vintage tracking)"
else:
    data_vintage_display = ", ".join(
        f"{d}={pulled_at}" for d, pulled_at in sorted(json.loads(data_vintage_raw).items())
    )

config = {
    "generated_at": export_df["generated_at"].iloc[0] if len(export_df) else None,
    "exporting_package_version": export_package_version,
    "config_hash": config_hash,
    "transform": active_config["transform"],
    "method": active_config["method"],
    "exclude_aggregates": active_config["exclude_aggregates"],
    "min_variable_coverage": active_config["min_variable_coverage"],
    "winsorize": active_config["winsorize"],
    "year_from (this configuration's build scope)": active_config.get("year_from"),
    "year_to (this configuration's build scope)": active_config.get("year_to"),
    "area_scope (this configuration's build scope)": (
        active_config.get("area_scope") or "(none - all areas)"
    ),
    "flag_filter (this configuration's build scope)": (
        active_config["flag_filter"]
        if not pd.isna(active_config.get("flag_filter"))
        else "unknown (predates flag-filter tracking)"
    ),
    "mechanical (this configuration's build setting)": (
        active_config["mechanical"]
        if not pd.isna(active_config["mechanical"])
        else "unknown (predates mechanical-setting tracking)"
    ),
    "built_at (this configuration)": built_at if not pd.isna(built_at) else "unknown (predates tracking)",
    "built_with_package_version": (
        built_package_version if not pd.isna(built_package_version) else "unknown (predates tracking)"
    ),
    "data_vintage (domain: cache pulled_at, at build time)": data_vintage_display,
    "rows in this configuration": int(active_config["rows"]),
    "domain_a filter": domain_a,
    "domain_b filter": domain_b,
    "min_overlap filter": int(min_overlap),
    "sort_by": sort_by,
    "hide_mechanical filter": hide_mechanical,
    "rows in this export": len(export_df),
}
column_notes = {
    "r": "Pearson or Spearman coefficient (method) under this configuration's transform.",
    "n": "Shared (area, year) cells the coefficient rests on.",
    "relationship": "Whether this pair is related by definition (identity/same_item/derived_domain/none).",
    "element_code_a / item_code_a / unit_a": "FAOSTAT codes and unit for the first variable (label_a).",
    "element_code_b / item_code_b / unit_b": "FAOSTAT codes and unit for the second variable (label_b).",
}
about = build_about_sheet(config, column_notes)

csv_col, xlsx_col = st.columns(2)
csv_col.download_button(
    "Download CSV",
    data=to_csv_bytes(export_df),
    file_name=timestamped_filename("leaderboard", "csv"),
    mime="text/csv",
)
xlsx_col.download_button(
    "Download Excel",
    data=to_excel_bytes(export_df, about=about),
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
row_winsorize = row.get("winsorize")
if (
    pd.isna(row_exclude_aggregates)
    or pd.isna(row_min_variable_coverage)
    or pd.isna(row_winsorize)
):
    st.warning(
        "This row predates build-configuration tracking (aggregate exclusion / "
        "coverage threshold / winsorize limit weren't all recorded yet), so "
        "the scatter can't be reproduced exactly. Rebuild the store with "
        "`faostat-corr correlate --force` to restore this for this row."
    )
    st.stop()

row_exclude_aggregates = bool(row_exclude_aggregates)
row_min_variable_coverage = float(row_min_variable_coverage)
row_winsorize = float(row_winsorize)
# year_from/year_to/area_scope (review item B4): NULL here means "no scope
# was applied" (the common case), not "unknown" - unlike the three columns
# above, there is no pre-v0.4.0 ambiguity to guard against, since scoping
# didn't exist before this column did.
row_year_from = row.get("year_from")
row_year_from = None if pd.isna(row_year_from) else int(row_year_from)
row_year_to = row.get("year_to")
row_year_to = None if pd.isna(row_year_to) else int(row_year_to)
row_area_scope = row.get("area_scope")
row_area_codes = None if pd.isna(row_area_scope) else tuple(row_area_scope.split(","))
# flag_filter (review item A1): same "NULL means no scope applied" reading
# as year_from/year_to/area_scope above - scoping by flag didn't exist
# before this column did, so NULL here is unambiguous.
row_flag_filter_raw = row.get("flag_filter")
row_flag_filter = DEFAULT_FLAG_FILTER if pd.isna(row_flag_filter_raw) else row_flag_filter_raw

try:
    values_a, values_b, observation_keys = _pair_series(
        variable_a,
        variable_b,
        row_exclude_aggregates,
        row["transform"],
        row["method"],
        row_winsorize,
        row_year_from,
        row_year_to,
        row_area_codes,
        row_flag_filter,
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

scope_bits = []
if row_year_from is not None or row_year_to is not None:
    scope_bits.append(f"years {row_year_from or 'any'}-{row_year_to or 'any'}")
if row_area_codes:
    scope_bits.append(f"{len(row_area_codes)} custom area(s)")
if row_flag_filter != DEFAULT_FLAG_FILTER:
    scope_bits.append(f"flags: {row_flag_filter}")
scope_suffix = f", scope = **{', '.join(scope_bits)}**" if scope_bits else ""

st.caption(
    f"transform = **{row['transform']}**, method = **{row['method']}**, "
    f"aggregate areas **{'excluded' if row_exclude_aggregates else 'included'}**, "
    f"min_variable_coverage = **{row_min_variable_coverage:g}**, "
    f"winsorize = **{row_winsorize:g}**{scope_suffix} - the exact "
    f"settings this row was built with. r = {row['r']:.3f}, n = {row['n']:,} "
    f"(recomputed from these {recomputed_n:,} plotted points: "
    f"r = {recomputed_r:.3f})."
)

if row["method"] == "spearman":
    # The stored value ranks each variable's whole column once, then slices
    # to this pair's overlap (transform.transforms.rank_transform, used for
    # speed at scale); re-fetching under method="pearson" skips that ranking
    # step, so `values_a`/`values_b` here are the raw transformed series,
    # which exact_spearman then ranks only within this pair's own overlap
    # (review item C) - a second, independent way to compute this row's
    # Spearman r, worth showing alongside the stored (approximate) one.
    raw_values_a, raw_values_b, raw_keys = _pair_series(
        variable_a, variable_b, row_exclude_aggregates, row["transform"], "pearson", row_winsorize,
        row_year_from, row_year_to, row_area_codes, row_flag_filter,
    )
    exact_r = exact_spearman(scatter_dataframe(raw_values_a, raw_values_b, raw_keys))
    st.caption(
        f"Exact Spearman on this pair's own overlap (re-ranked from scratch, "
        f"rather than sliced from each variable's whole-column ranking): "
        f"r = {exact_r:.3f}, vs the stored approximation: r = {row['r']:.3f}. "
        "These agree closely when the overlap is close to each variable's "
        "full extent, and can diverge when it's a small, uneven slice of "
        "either one."
    )

st.scatter_chart(scatter, x="x", y="y")
