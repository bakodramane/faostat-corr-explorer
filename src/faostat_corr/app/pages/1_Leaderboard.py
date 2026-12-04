from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from faostat_corr.app.bootstrap import ensure_data_snapshot
from faostat_corr.app.components import (
    PairConfig,
    cached_area_labels,
    column_config_for,
    config_label,
    config_summary,
    format_utc_timestamp,
    render_export_buttons,
    render_page_header,
    render_pair_inspector,
)
from faostat_corr.app.export import build_about_sheet, package_version, with_provenance
from faostat_corr.domains import domain_help, domain_label
from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP
from faostat_corr.engine.relationships import (
    NEAR_IDENTICAL_ABS_R,
    RELATIONSHIP_DESCRIPTIONS,
    RelationshipLookup,
    build_relationship_lookup,
    classify_pairs,
)
from faostat_corr.storage.cache import DEFAULT_DOMAIN, domain_manifest_entry, load_variable_labels
from faostat_corr.storage.correlation_store import classified_leaderboard, list_configs, open_store
from faostat_corr.storage.registry import build_variable_labels
from faostat_corr.transform.flags import DEFAULT_FLAG_FILTER

ANY = "(any)"
PAGE = "leaderboard"
export_package_version = package_version()

st.set_page_config(page_title="Leaderboard - FAOSTAT Correlation Explorer", layout="wide")
ensure_data_snapshot()
render_page_header(
    "Leaderboard",
    "The strongest stored pairs from `faostat-corr correlate` - each variable's precomputed top-K "
    "correlates, not a full pairwise scan.",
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


_DETAIL_COLUMNS = ["element_code", "item_code", "element", "item", "unit", "label"]
_LOOKUP_COLUMNS = ["variable_id", "domain_code", "item_code", "item", "element"]


@st.cache_data(show_spinner="Loading variable details...")
def _domain_variable_labels(domain_code: str) -> pd.DataFrame:
    """element/item codes, labels and unit for every variable in
    `domain_code`, read from the label columns of the domain's cache only
    (storage.cache.load_variable_labels), not the whole long-format table.
    Empty (same columns) if the domain's cache is missing."""
    try:
        labels = build_variable_labels(load_variable_labels(domain_code))
    except FileNotFoundError:
        return pd.DataFrame(columns=[*_DETAIL_COLUMNS, "variable_id", "domain_code"])
    return labels


def _domain_variable_registry(domain_code: str) -> pd.DataFrame:
    """_domain_variable_labels indexed by the same "{element_code}:{item_code}"
    string the board's var_a/var_b columns use - so the display labels and an
    export's per-side codes and unit (review item B6) come from one parquet
    read per domain."""
    labels = _domain_variable_labels(domain_code)
    details = labels[_DETAIL_COLUMNS].copy()
    details.index = [
        f"{element}:{item}" for element, item in zip(labels["element_code"], labels["item_code"])
    ]
    return details


@st.cache_resource(show_spinner="Loading variable labels for relationship checks...")
def _relationship_lookup(domain_codes: tuple[str, ...]) -> RelationshipLookup:
    """One relationship lookup over every domain in the store, so pairs are
    classified with the same label vocabulary a full build uses. Held as a
    resource: the lookup caches its per-label and per-pair decisions."""
    frames = [_domain_variable_labels(domain)[_LOOKUP_COLUMNS] for domain in domain_codes]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return build_relationship_lookup(pd.DataFrame(columns=_LOOKUP_COLUMNS))
    return build_relationship_lookup(pd.concat(frames, ignore_index=True))


def _variable_ids(domains: pd.Series, variables: pd.Series) -> list[tuple[str, str, str]]:
    return [
        (domain, *variable.split(":", 1)) for domain, variable in zip(domains, variables)
    ]


@st.cache_data(show_spinner="Querying the correlation store...")
def _query_leaderboard(
    domain_a, domain_b, config_hash, min_overlap, sort_by, limit, hide_mechanical, deduplicate=True,
    cross_domain_only=False, sign="all", abs_r_range=(0.0, 1.0),
):
    """The board, with every row's relationship classified by the current
    rules (engine.relationships), whatever classifier the store was built
    with. Returns (board, complete) - see classified_leaderboard."""
    conn = _store()
    lookup = _relationship_lookup(tuple(_known_domains()))

    def _classify(rows: pd.DataFrame) -> list[str]:
        return classify_pairs(
            _variable_ids(rows["domain_a"], rows["var_a"]),
            _variable_ids(rows["domain_b"], rows["var_b"]),
            lookup,
            r=rows["r"],
        )

    abs_r_min, abs_r_max = abs_r_range
    return classified_leaderboard(
        conn,
        classify=_classify,
        limit=limit,
        hide_mechanical=hide_mechanical,
        near_identical_abs_r=NEAR_IDENTICAL_ABS_R,
        domain_a=domain_a,
        domain_b=domain_b,
        config_hash=config_hash,
        min_overlap=min_overlap,
        sort_by=sort_by,
        deduplicate=deduplicate,
        cross_domain_only=cross_domain_only,
        sign=sign,
        abs_r_min=abs_r_min if abs_r_min > 0 else None,
        abs_r_max=abs_r_max if abs_r_max < 1 else None,
    )


def _label_lookup(domain_code: str) -> dict[str, str]:
    return _domain_variable_registry(domain_code)["label"].to_dict()


def _variable_details_lookup(domain_code: str) -> pd.DataFrame:
    return _domain_variable_registry(domain_code).drop(columns="label")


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
    return f"{config_label(row)}, {int(row['rows']):,} rows"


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
abs_r_range = st.sidebar.slider(
    "|r| range",
    min_value=0.0,
    max_value=1.0,
    value=(0.0, 1.0),
    step=0.01,
    format="%.2f",
    help="Keep only pairs whose absolute correlation lies in this range, bounds included. "
    "For example, 0.70 to 0.90 shows strong pairs while leaving out near-perfect ones.",
)
hide_mechanical = st.sidebar.checkbox(
    "Hide pairs related by definition",
    value=True,
    help="Pairs related by construction rather than by co-movement: two elements of one item "
    "that are defined from each other (units, currencies, per-capita forms, yield, calories, "
    "emission factors), the same item in two domains, an aggregate and its component or "
    "by-product, a domain derived from another, and any pair with "
    f"|r| ≥ {NEAR_IDENTICAL_ABS_R}. Checked with the current rules on every load, whatever "
    "the store was built with.",
)
deduplicate = st.sidebar.checkbox(
    "Hide mirrored duplicate pairs (A–B / B–A)",
    value=True,
    help="Each variable's top-K correlates are stored separately, so a pair "
    "that is in both variables' top-K is stored twice, once from each side. "
    "Ticked, each pair is listed once and the row limit counts distinct pairs.",
)
cross_domain_only = st.sidebar.checkbox(
    "Cross-domain pairs only", value=False,
    help="Keep only pairs whose two variables come from different domains.",
)
_SIGN_DISPLAY = {"All": "All", "Positive (+)": "Pos (+)", "Negative (−)": "Neg (−)"}
sign_choice = st.sidebar.segmented_control(
    "Sign of r",
    ["All", "Positive (+)", "Negative (−)"],
    default="All",
    format_func=_SIGN_DISPLAY.__getitem__,
) or "All"
sign = {"All": "all", "Positive (+)": "positive", "Negative (−)": "negative"}[sign_choice]


def _none_if_any(value: str) -> str | None:
    return None if value == ANY else value


board, board_complete = _query_leaderboard(
    _none_if_any(domain_a),
    _none_if_any(domain_b),
    config_hash,
    int(min_overlap),
    sort_by,
    int(limit),
    hide_mechanical,
    deduplicate,
    cross_domain_only,
    sign,
    (float(abs_r_range[0]), float(abs_r_range[1])),
)
board = board.copy()

if board.empty:
    st.info(
        "No correlations match these filters. Lower the minimum shared observations, widen the "
        "|r| range or the source/target domain filters, untick 'Hide pairs related by "
        "definition', or pick another configuration."
    )
    st.stop()
if not board_complete:
    st.warning(
        f"Only {len(board):,} pairs not related by definition were found among the strongest "
        "rows of this configuration. Narrow the |r| range or the domain filters to search "
        "further."
    )

board["label_a"] = [
    _label_lookup(d).get(v, v) for d, v in zip(board["domain_a"], board["var_a"])
]
board["label_b"] = [
    _label_lookup(d).get(v, v) for d, v in zip(board["domain_b"], board["var_b"])
]
search = st.text_input(
    "Variable search", placeholder="e.g. wheat",
    help="Keeps pairs where either variable's label contains this text. Searches the rows loaded "
    "under 'Rows to show'.",
)
if search.strip():
    needle = search.strip().lower()
    board = board[
        board["label_a"].str.lower().str.contains(needle, regex=False)
        | board["label_b"].str.lower().str.contains(needle, regex=False)
    ].reset_index(drop=True)
    if board.empty:
        st.info(f"No loaded pair has a variable matching {search.strip()!r}. Raise 'Rows to show' or clear the search.")
        st.stop()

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
with st.expander("Configuration details"):
    st.table(pd.Series(config_summary(active_config), name="Value").rename_axis("Setting"))
    st.caption(
        f"The store holds {len(configs)} configuration(s), {int(configs['rows'].sum()):,} rows in total."
    )
built_at = active_config.get("built_at")
if not pd.isna(built_at):
    st.caption(f"Built **{format_utc_timestamp(built_at)}**.")
staleness_warning = _staleness_warning(active_config)
if staleness_warning:
    st.warning(staleness_warning)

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
export_df = with_provenance(board[export_columns], export_package_version)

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
    "hide mirrored duplicate pairs": deduplicate,
    "cross-domain pairs only": cross_domain_only,
    "sign filter": sign,
    "|r| range filter (bounds included)": f"{abs_r_range[0]:.2f} to {abs_r_range[1]:.2f}",
    "variable search": search.strip() or "(none)",
    "rows in this export": len(export_df),
}
column_notes = {
    "r": "Pearson or Spearman coefficient (method) under this configuration's transform.",
    "n": "Shared (area, year) cells the coefficient rests on.",
    "relationship": "Whether this pair is related by definition, classified with the current "
    "rules: "
    + "; ".join(f"{name}: {text}" for name, text in RELATIONSHIP_DESCRIPTIONS.items()),
    "element_code_a / item_code_a / unit_a": "FAOSTAT codes and unit for the first variable (label_a).",
    "element_code_b / item_code_b / unit_b": "FAOSTAT codes and unit for the second variable (label_b).",
}
about = build_about_sheet(config, column_notes)

render_export_buttons(export_df, about=about, prefix="leaderboard")

on_screen_columns = [c for c in display_columns if c not in ("transform", "method")]
if hide_mechanical:
    on_screen_columns.remove("relationship")
event = st.dataframe(
    board[display_columns],
    hide_index=True,
    column_order=on_screen_columns,
    column_config=column_config_for(display_columns),
    on_select="rerun",
    selection_mode="single-row",
    key=f"{PAGE}_board",
    alt="Stored correlate pairs ranked by correlation",
)

selected_rows = event.selection.rows if event is not None else []
# A selection can outlive a filter or search change that shrinks `board`.
selected_rows = [i for i in selected_rows if i < len(board)]
st.subheader("Pair inspector")
if not selected_rows:
    st.info(
        "Select a row above to inspect that pair under the exact settings it was built with.",
        icon=":material/ads_click:",
    )
    st.stop()

row = board.iloc[selected_rows[0]]
element_a, item_a = row["var_a"].split(":", 1)
element_b, item_b = row["var_b"].split(":", 1)
variable_a = (row["domain_a"], element_a, item_a)
variable_b = (row["domain_b"], element_b, item_b)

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

scope_bits = []
if row_year_from is not None or row_year_to is not None:
    scope_bits.append(f"years {row_year_from or 'any'}-{row_year_to or 'any'}")
if row_area_codes:
    scope_bits.append(f"{len(row_area_codes)} custom area(s)")
if row_flag_filter != DEFAULT_FLAG_FILTER:
    scope_bits.append(f"flags: {row_flag_filter}")
scope_suffix = f", scope = **{', '.join(scope_bits)}**" if scope_bits else ""
st.caption(
    f"Rebuilt under the row's own settings: transform = **{row['transform']}**, method = "
    f"**{row['method']}**, aggregate areas **{'excluded' if row_exclude_aggregates else 'included'}**, "
    f"min_variable_coverage = **{row_min_variable_coverage:g}**, winsorize = **{row_winsorize:g}**"
    f"{scope_suffix}. Stored r = {row['r']:.3f}, n = {row['n']:,}; the points are checked against "
    "these before anything is plotted."
)
render_pair_inspector(
    variable_a,
    variable_b,
    target_label=row["label_a"],
    candidate_label=row["label_b"],
    config=PairConfig(
        exclude_aggregates=row_exclude_aggregates,
        transform=row["transform"],
        method=row["method"],
        winsorize=row_winsorize,
        year_from=row_year_from,
        year_to=row_year_to,
        area_codes=row_area_codes,
        flag_filter=row_flag_filter,
    ),
    area_labels=cached_area_labels(tuple(sorted({variable_a[0], variable_b[0]}))),
    key_prefix=f"{PAGE}_pair",
    expected_r=float(row["r"]),
    expected_n=int(row["n"]),
)
