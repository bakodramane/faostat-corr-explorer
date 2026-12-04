from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import duckdb
import pandas as pd

from faostat_corr.storage.cache import DATA_DIR
from faostat_corr.transform.wide import VariableId

CORR_STORE_PATH = DATA_DIR / "correlations.duckdb"
TABLE_NAME = "correlations"

# "abs_r" ranks by |r| so strong negative correlates surface alongside
# strong positive ones; both the leaderboard and correlates-of-one queries
# expose this as the "sort by r or |r|" option from architecture.md §8.
_SORT_EXPRESSIONS = {"r": "r", "abs_r": "abs(r)"}


def _variable_str(variable_id: VariableId) -> str:
    _, element_code, item_code = variable_id
    return f"{element_code}:{item_code}"


def open_store(path: Path = CORR_STORE_PATH) -> duckdb.DuckDBPyConnection:
    """Open (creating if needed) the DuckDB correlation store with the
    var_a/var_b/r/n/method/transform/domain_a/domain_b schema from
    architecture.md §6.2, plus config_hash (§6.4) and the build-provenance
    columns exclude_aggregates/min_variable_coverage a scatter needs to
    exactly reproduce a stored row rather than guess at the settings that
    produced it.

    ADD COLUMN IF NOT EXISTS runs on every open so a store created before
    these two columns existed gets them added (NULL for its existing rows -
    those rows predate provenance tracking and are never backfilled with a
    guess; only a --force rebuild of that config repopulates them), while a
    brand-new store just gets a no-op after CREATE TABLE already included
    them.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(path))
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            var_a VARCHAR,
            var_b VARCHAR,
            r DOUBLE,
            n BIGINT,
            method VARCHAR,
            transform VARCHAR,
            domain_a VARCHAR,
            domain_b VARCHAR,
            config_hash VARCHAR,
            exclude_aggregates BOOLEAN,
            min_variable_coverage DOUBLE,
            winsorize DOUBLE,
            relationship VARCHAR,
            data_vintage VARCHAR,
            package_version VARCHAR,
            built_at VARCHAR,
            mechanical VARCHAR,
            year_from BIGINT,
            year_to BIGINT,
            area_scope VARCHAR,
            flag_filter VARCHAR
        )
        """
    )
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS exclude_aggregates BOOLEAN")
    conn.execute(
        f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS min_variable_coverage DOUBLE"
    )
    # winsorize (review item A2, v0.2.0): NULL for any row written before this
    # column existed, same as exclude_aggregates/min_variable_coverage above -
    # never backfilled with a guess, only restored by a --force rebuild of
    # that config.
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS winsorize DOUBLE")
    # relationship (review item A4, v0.2.0): NULL for a pre-existing row
    # rather than assumed "none" - an old row's pair was never checked
    # against the classifier at all, which is a different state from having
    # been checked and found unrelated.
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS relationship VARCHAR")
    # data_vintage/package_version/built_at (review item C, v0.2.0): NOT part
    # of config_hash - they record *when* and *from what data* a config was
    # built, not *what* was built, so a re-run of an unchanged configuration
    # still hits has_config and skips recompute. Instead, cli.correlate
    # compares a stored config's data_vintage against the current cache
    # manifest before trusting has_config, and rebuilds if the cache has
    # moved on since - this is what actually fixes the finding (a stale
    # store silently outliving a `refresh`), rather than the hash itself.
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS data_vintage VARCHAR")
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS package_version VARCHAR")
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS built_at VARCHAR")
    # mechanical (review item B6, v0.3.0): part of config_hash since v0.2.0
    # (compute_config_hash), but never itself stored - so a config_hash
    # alone couldn't tell an export whether its build used "exclude" or
    # "tag" without re-hashing every combination. NULL for a row written
    # before this column existed, same as the other provenance columns
    # above - never backfilled with a guess.
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS mechanical VARCHAR")
    # year_from/year_to/area_scope (review item B4, v0.4.0): NULL for a row
    # written before this column existed - "unscoped" and "predates
    # tracking" are different states (see winsorize/relationship above), so
    # never backfilled with a guess, only restored by a --force rebuild.
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS year_from BIGINT")
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS year_to BIGINT")
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS area_scope VARCHAR")
    # flag_filter (review item A1, v0.5.0): NULL for a row written before
    # this column existed - "all" (the current default) and "predates
    # tracking" are different states, same reasoning as year_from/year_to/
    # area_scope above, so never backfilled with a guess.
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS flag_filter VARCHAR")
    return conn


def compute_config_hash(
    *,
    domains: Sequence[str],
    transform: str,
    method: str,
    min_overlap: int,
    min_variable_coverage: float,
    exclude_aggregates: bool,
    top_k: int,
    winsorize: float = 0.0,
    mechanical: str = "exclude",
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: Sequence[str] | None = None,
    flag_filter: str = "all",
) -> str:
    """Stable hash of a build's (scope, transform, method, thresholds), so a
    re-run of the same configuration can read the store (via has_config)
    instead of recomputing the blocked top-K build (architecture.md §6.4).

    winsorize (review item A2, v0.2.0) changes the coefficients a build
    produces exactly as much as transform or the thresholds do, so it is
    part of the hash like everything else here, rather than a cosmetic
    setting layered on afterwards. mechanical (review item A4, v0.2.0)
    likewise changes *which pairs* a build stores - "exclude" drops a
    classified pair from top-K entirely, freeing its slot for another pair -
    so two builds differing only in this setting are different builds, not
    the same one re-labelled. year_from/year_to/area_codes (review item B4,
    v0.4.0) narrow the (area, year) grid itself, which changes every
    coefficient computed from it - the same reasoning as exclude_aggregates
    or min_variable_coverage, just a finer-grained cut. `area_codes` is
    sorted before hashing (like `domains`) so the same custom scope given in
    a different order hashes identically. flag_filter (review item A1,
    v0.5.0) narrows the same grid by observation provenance instead of area
    or year, so it changes coefficients the same way and is part of the hash
    for the same reason."""
    payload = {
        "domains": sorted(domains),
        "transform": transform,
        "method": method,
        "min_overlap": min_overlap,
        "min_variable_coverage": min_variable_coverage,
        "exclude_aggregates": exclude_aggregates,
        "top_k": top_k,
        "winsorize": winsorize,
        "mechanical": mechanical,
        "year_from": year_from,
        "year_to": year_to,
        "area_codes": sorted(area_codes) if area_codes else None,
        "flag_filter": flag_filter,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def has_config(conn: duckdb.DuckDBPyConnection, config_hash: str) -> bool:
    row = conn.execute(
        f"SELECT EXISTS(SELECT 1 FROM {TABLE_NAME} WHERE config_hash = ?)", [config_hash]
    ).fetchone()
    return bool(row[0])


def clear_config(conn: duckdb.DuckDBPyConnection, config_hash: str) -> None:
    """Delete a config's previously stored rows, ahead of a forced recompute."""
    conn.execute(f"DELETE FROM {TABLE_NAME} WHERE config_hash = ?", [config_hash])


def get_config_data_vintage(conn: duckdb.DuckDBPyConnection, config_hash: str) -> str | None:
    """The data_vintage recorded for a config_hash already in the store, or
    None if the config isn't present, or predates data_vintage tracking
    (v0.1.x). cli.correlate compares this against the current cache manifest
    before trusting has_config, so a store isn't silently served stale after
    a `refresh` (review item C)."""
    row = conn.execute(
        f"SELECT data_vintage FROM {TABLE_NAME} WHERE config_hash = ? LIMIT 1", [config_hash]
    ).fetchone()
    return row[0] if row else None


def write_topk_block(
    conn: duckdb.DuckDBPyConnection,
    block: pd.DataFrame,
    *,
    method: str,
    transform: str,
    config_hash: str,
    exclude_aggregates: bool,
    min_variable_coverage: float,
    winsorize: float = 0.0,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: Sequence[str] | None = None,
    data_vintage: str | None = None,
    package_version: str | None = None,
    built_at: str | None = None,
    mechanical: str | None = None,
    flag_filter: str | None = None,
) -> None:
    """Write one block's top-K rows (as yielded by
    engine.topk.build_topk_blocks: var_a, var_b, r, n, relationship keyed by
    variable_id tuple) to the store, tagged with this build's
    method/transform/config_hash, full provenance (exclude_aggregates,
    min_variable_coverage, winsorize, year_from, year_to, area_codes,
    flag_filter) that a later scatter needs to rebuild the exact
    two-variable slice that produced this row, and build metadata
    (data_vintage, package_version, built_at, mechanical) that is recorded
    but not part of what a scatter replays. Called once per block so
    results land incrementally rather than being accumulated in memory
    across the whole build.

    `area_codes` is stored as a single sorted, comma-joined string
    (`area_scope`) - the same value repeated on every row of a config, like
    `data_vintage` - rather than normalised into its own table, since it is
    read back whole (for the scatter rebuild and the export's About sheet),
    never queried by individual code.

    `block["relationship"]` is optional: a block from a caller that predates
    review item A4 (or a test fixture not exercising it) is stored as "none"
    for every row, the same value build_topk_blocks itself defaults to when
    given no relationship_lookup - a caller that never classifies anything
    and a caller that classifies and finds nothing related read identically
    from the store afterwards."""
    if block.empty:
        return
    relationship = block["relationship"] if "relationship" in block.columns else "none"
    area_scope = ",".join(sorted(area_codes)) if area_codes else None
    # `to_write` is read by name below via DuckDB's local-variable replacement
    # scan ("FROM to_write"), not by any reference in this Python scope - a
    # linter that doesn't know that convention flags it as unused.
    to_write = pd.DataFrame(  # noqa: F841
        {
            "var_a": [_variable_str(v) for v in block["var_a"]],
            "var_b": [_variable_str(v) for v in block["var_b"]],
            "r": block["r"].astype(float),
            "n": block["n"].astype("int64"),
            "method": method,
            "transform": transform,
            "domain_a": [v[0] for v in block["var_a"]],
            "domain_b": [v[0] for v in block["var_b"]],
            "config_hash": config_hash,
            "exclude_aggregates": exclude_aggregates,
            "min_variable_coverage": min_variable_coverage,
            "winsorize": winsorize,
            "relationship": relationship,
            "data_vintage": data_vintage,
            "package_version": package_version,
            "built_at": built_at,
            "mechanical": mechanical,
            "year_from": year_from,
            "year_to": year_to,
            "area_scope": area_scope,
            "flag_filter": flag_filter,
        }
    )
    conn.execute(
        f"INSERT INTO {TABLE_NAME} "
        "SELECT var_a, var_b, r, n, method, transform, domain_a, domain_b, config_hash, "
        "exclude_aggregates, min_variable_coverage, winsorize, relationship, "
        "data_vintage, package_version, built_at, mechanical, "
        "year_from, year_to, area_scope, flag_filter "
        "FROM to_write"
    )


def list_configs(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The distinct build configurations present in the store, one row each,
    with the provenance a caller needs to pick one coherent configuration to
    query against (architecture.md §6.4). A single store can hold several
    builds at once - e.g. an aggregates-included and an aggregates-excluded
    build of the same domain, which otherwise share transform and method - so
    both the app's config picker and any cross-check driven off the store read
    the real set of configurations from here rather than assuming one."""
    return conn.execute(
        f"""
        SELECT config_hash, transform, method, exclude_aggregates,
               min_variable_coverage, winsorize, data_vintage, package_version,
               built_at, mechanical, year_from, year_to, area_scope, flag_filter,
               COUNT(*) AS rows
        FROM {TABLE_NAME}
        GROUP BY config_hash, transform, method, exclude_aggregates,
                 min_variable_coverage, winsorize, data_vintage, package_version,
                 built_at, mechanical, year_from, year_to, area_scope, flag_filter
        ORDER BY rows DESC, config_hash
        """
    ).fetchdf()


def correlates_of(
    conn: duckdb.DuckDBPyConnection,
    variable_id: VariableId,
    *,
    method: str | None = None,
    transform: str | None = None,
    exclude_aggregates: bool | None = None,
    config_hash: str | None = None,
    min_overlap: int = 0,
    sort_by: str = "abs_r",
    limit: int | None = None,
    hide_mechanical: bool = False,
) -> pd.DataFrame:
    """Stored correlates of one variable, filtered and sorted by r (or |r|).

    exclude_aggregates and config_hash narrow the result to a single coherent
    build: without them, a store holding two configs (e.g. the same pair built
    with aggregates included and excluded) would return the same var_b twice
    with different n, which a caller cannot disambiguate. config_hash pins the
    whole configuration (scope, thresholds, top_k); exclude_aggregates is the
    coarser of the two, kept for callers that only care about that axis.

    hide_mechanical (review item A4) drops any row whose relationship is not
    "none" - a build made with mechanical="exclude" (the default) never
    stores anything else, so this only has visible effect against a
    mechanical="tag" build, where it is the query-side equivalent of the
    "Hide pairs related by definition" checkbox. A pre-v0.2.0 row's
    relationship is NULL (never classified at all, not classified and found
    unrelated - see write_topk_block), so it is excluded from a hide_mechanical
    query along with genuinely related pairs, until that row is rebuilt."""
    domain = variable_id[0]
    clauses = ["domain_a = ?", "var_a = ?", "n >= ?"]
    params: list = [domain, _variable_str(variable_id), min_overlap]
    if method is not None:
        clauses.append("method = ?")
        params.append(method)
    if transform is not None:
        clauses.append("transform = ?")
        params.append(transform)
    if exclude_aggregates is not None:
        clauses.append("exclude_aggregates = ?")
        params.append(exclude_aggregates)
    if config_hash is not None:
        clauses.append("config_hash = ?")
        params.append(config_hash)
    if hide_mechanical:
        clauses.append("relationship = 'none'")

    sql = (
        f"SELECT * FROM {TABLE_NAME} WHERE {' AND '.join(clauses)} "
        f"ORDER BY {_SORT_EXPRESSIONS[sort_by]} DESC"
    )
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchdf()


LEADERBOARD_SIGNS = ("all", "positive", "negative")


def leaderboard(
    conn: duckdb.DuckDBPyConnection,
    *,
    domain_a: str | None = None,
    domain_b: str | None = None,
    method: str | None = None,
    transform: str | None = None,
    exclude_aggregates: bool | None = None,
    config_hash: str | None = None,
    min_overlap: int = 0,
    sort_by: str = "abs_r",
    limit: int = 100,
    hide_mechanical: bool = False,
    deduplicate: bool = True,
    cross_domain_only: bool = False,
    sign: str = "all",
    abs_r_min: float | None = None,
    abs_r_max: float | None = None,
    max_abs_r_exclusive: float | None = None,
    offset: int = 0,
) -> pd.DataFrame:
    """Global leaderboard of stored correlate pairs, filtered by domain,
    transform, method, exclude_aggregates/config_hash, and min_overlap,
    sorted by r or |r| (architecture.md §8).

    exclude_aggregates and config_hash keep the board within a single build:
    a store holding more than one configuration would otherwise list the same
    pair twice with different n (once per config), which a viewer cannot tell
    apart. config_hash pins the whole configuration; exclude_aggregates is the
    coarser axis, for callers filtering only on that.

    hide_mechanical (review item A4) drops any row whose relationship is not
    "none" - see correlates_of's docstring for the same option.

    deduplicate (default True, v0.9.0) keeps one row per unordered pair
    within a configuration. Top-K blocks are written per source variable, so
    when A is in B's top-K and B is in A's, the store holds both (A, B) and
    (B, A) with the same r and n. The collapse runs after the WHERE filters
    and before ORDER BY/LIMIT, so `limit` counts distinct pairs, and a
    filter that already fixes the direction (domain_a="QCL",
    domain_b="TCL") is unaffected. The row kept is the one whose
    (domain_a, var_a) sorts first. Pass False for the raw directed rows.

    cross_domain_only (default False) keeps only pairs whose two variables
    come from different domains; sign ("all", "positive" or "negative")
    keeps only r > 0 or r < 0. Both are applied in SQL before LIMIT.

    abs_r_min and abs_r_max keep only rows with abs_r_min <= |r| <= abs_r_max
    (either bound may be None); max_abs_r_exclusive additionally keeps only
    |r| < that value, which is how a caller hiding near-identical pairs
    (engine.relationships.NEAR_IDENTICAL_ABS_R) drops them in SQL rather
    than paging through them. Ties in the sort order are broken by the
    pair's own identifiers, so successive pages read with `offset` never
    overlap or skip a row."""
    if sign not in LEADERBOARD_SIGNS:
        raise ValueError(f"Unknown sign {sign!r}; expected one of {LEADERBOARD_SIGNS}.")
    clauses = ["n >= ?"]
    params: list = [min_overlap]
    if cross_domain_only:
        clauses.append("domain_a <> domain_b")
    if sign == "positive":
        clauses.append("r > 0")
    elif sign == "negative":
        clauses.append("r < 0")
    for column, value in (
        ("domain_a", domain_a),
        ("domain_b", domain_b),
        ("method", method),
        ("transform", transform),
        ("exclude_aggregates", exclude_aggregates),
        ("config_hash", config_hash),
    ):
        if value is not None:
            clauses.append(f"{column} = ?")
            params.append(value)
    if hide_mechanical:
        clauses.append("relationship = 'none'")
    if abs_r_min is not None:
        clauses.append("abs(r) >= ?")
        params.append(float(abs_r_min))
    if abs_r_max is not None:
        clauses.append("abs(r) <= ?")
        params.append(float(abs_r_max))
    if max_abs_r_exclusive is not None:
        clauses.append("abs(r) < ?")
        params.append(float(max_abs_r_exclusive))

    qualify = ""
    if deduplicate:
        side_a = "(domain_a || '|' || var_a)"
        side_b = "(domain_b || '|' || var_b)"
        qualify = (
            f" QUALIFY ROW_NUMBER() OVER (PARTITION BY config_hash, "
            f"LEAST({side_a}, {side_b}), GREATEST({side_a}, {side_b}) "
            f"ORDER BY domain_a, var_a) = 1"
        )
    sql = (
        f"SELECT * FROM {TABLE_NAME} WHERE {' AND '.join(clauses)}{qualify} "
        f"ORDER BY {_SORT_EXPRESSIONS[sort_by]} DESC, "
        "config_hash, domain_a, var_a, domain_b, var_b LIMIT ? OFFSET ?"
    )
    params.extend([limit, int(offset)])
    return conn.execute(sql, params).fetchdf()


def classified_leaderboard(
    conn: duckdb.DuckDBPyConnection,
    *,
    classify: Callable[[pd.DataFrame], Sequence[str]],
    limit: int = 100,
    hide_mechanical: bool = False,
    near_identical_abs_r: float | None = None,
    batch_size: int | None = None,
    max_rows_scanned: int = 250_000,
    **filters,
) -> tuple[pd.DataFrame, bool]:
    """`leaderboard`, with each row's `relationship` recomputed by
    `classify` (a function from a page of rows to one class per row) rather
    than read as stored.

    A store keeps the relationship class its build's classifier gave each
    pair, so a store built before the classifier learned a rule shows those
    pairs as "none". Reclassifying at read time applies the current rules
    to every store. With hide_mechanical, rows whose class is not "none"
    are dropped and further pages are read until `limit` rows remain, the
    rows run out, or `max_rows_scanned` rows have been read; with
    `near_identical_abs_r` the SQL also skips |r| at or above it, since
    those rows would be dropped anyway.

    A stored class other than "none" is kept where `classify` finds
    nothing, so reclassifying never un-hides a pair an earlier build
    flagged. Returns (board, complete): complete is False only when the
    scan limit stopped the search before `limit` rows were found."""
    if not hide_mechanical:
        board = leaderboard(conn, limit=limit, **filters)
        board["relationship"] = _merge_relationships(board, classify(board))
        return board, True

    batch_size = batch_size or max(limit * 4, 1000)
    kept: list[pd.DataFrame] = []
    found = 0
    offset = 0
    while True:
        page = leaderboard(
            conn,
            limit=batch_size,
            offset=offset,
            hide_mechanical=True,
            max_abs_r_exclusive=near_identical_abs_r,
            **filters,
        )
        if page.empty:
            break
        page["relationship"] = _merge_relationships(page, classify(page))
        page = page[page["relationship"] == "none"]
        kept.append(page)
        found += len(page)
        offset += batch_size
        if found >= limit:
            break
        if offset >= max_rows_scanned:
            board = pd.concat(kept, ignore_index=True)
            return board.head(limit).reset_index(drop=True), False
    if not kept:
        return leaderboard(conn, limit=0, **filters).assign(relationship=[]), True
    board = pd.concat(kept, ignore_index=True)
    return board.head(limit).reset_index(drop=True), True


def reclassify_config(
    conn: duckdb.DuckDBPyConnection,
    config_hash: str,
    classify: Callable[[pd.DataFrame], Sequence[str]],
    *,
    replace: bool = False,
    dry_run: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """Rewrite the stored `relationship` column of one configuration's rows
    with `classify` (a function from rows to one class per row), so the
    store itself - and every export or query reading it - carries the
    current classification, not only the pages that classify on load.

    By default a stored class other than "none" is kept where `classify`
    finds nothing, as classified_leaderboard does, so reclassifying never
    un-flags a pair; `replace` writes `classify`'s answer as is. Only rows
    whose class changes are written. With `dry_run` nothing is written.
    Returns the class counts (before, after) for the configuration."""
    rows = conn.execute(
        f"SELECT rowid AS row_id, domain_a, var_a, domain_b, var_b, r, relationship "
        f"FROM {TABLE_NAME} WHERE config_hash = ?",
        [config_hash],
    ).fetchdf()
    before = rows["relationship"].fillna("(unset)").value_counts()
    classified = list(classify(rows)) if len(rows) else []
    new = classified if replace else _merge_relationships(rows, classified)
    rows["new_relationship"] = new
    after = rows["new_relationship"].fillna("(unset)").value_counts()
    changed = rows.loc[
        rows["new_relationship"].ne(rows["relationship"]) | rows["relationship"].isna(),
        ["row_id", "new_relationship"],
    ]
    if not dry_run and not changed.empty:
        conn.register("_reclassified", changed)
        try:
            conn.execute(
                f"UPDATE {TABLE_NAME} SET relationship = _reclassified.new_relationship "
                f"FROM _reclassified WHERE {TABLE_NAME}.rowid = _reclassified.row_id"
            )
        finally:
            conn.unregister("_reclassified")
    return before, after


def config_domains(conn: duckdb.DuckDBPyConnection, config_hash: str) -> list[str]:
    """The domains a configuration's stored pairs come from, sorted."""
    return conn.execute(
        f"SELECT domain FROM (SELECT domain_a AS domain FROM {TABLE_NAME} WHERE config_hash = ? "
        f"UNION SELECT domain_b FROM {TABLE_NAME} WHERE config_hash = ?) ORDER BY domain",
        [config_hash, config_hash],
    ).fetchdf()["domain"].tolist()


def _merge_relationships(board: pd.DataFrame, classified: Sequence[str]) -> list[str]:
    stored = board["relationship"] if "relationship" in board else [None] * len(board)
    return [
        new if new != "none" or old is None or pd.isna(old) else old
        for new, old in zip(classified, stored)
    ]


def export_store_to_parquet(
    conn: duckdb.DuckDBPyConnection, out_path: Path, config_hash: str | None = None
) -> int:
    """Write the store's correlations table - optionally narrowed to one
    `config_hash` - to a parquet file at `out_path` (review item B7), for
    analysis outside the app entirely (e.g. from R via the `arrow` package,
    docs/r_example.R). Returns the number of rows written.

    Uses DuckDB's own `COPY ... TO ... (FORMAT PARQUET)` rather than
    `fetchdf().to_parquet(...)`, so the export streams through DuckDB
    without ever materialising the whole table as a pandas DataFrame in
    this process - the same reason the correlation store is DuckDB in the
    first place (architecture.md §6.2) for a table that can run to
    millions of rows. `out_path`'s parent directory is created if needed;
    the path is escaped for DuckDB's SQL string literal (COPY's destination
    can't be a bound parameter), not shell-escaped, since this never goes
    through a shell.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    escaped_path = str(out_path).replace("'", "''")
    if config_hash is not None:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE config_hash = ?", [config_hash]
        ).fetchone()[0]
        conn.execute(
            f"COPY (SELECT * FROM {TABLE_NAME} WHERE config_hash = ?) "
            f"TO '{escaped_path}' (FORMAT PARQUET)",
            [config_hash],
        )
    else:
        count = conn.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()[0]
        conn.execute(f"COPY (SELECT * FROM {TABLE_NAME}) TO '{escaped_path}' (FORMAT PARQUET)")
    return int(count)
