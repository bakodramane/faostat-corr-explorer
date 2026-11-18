from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from faostat_corr.storage.cache import DATA_DIR
from faostat_corr.transform.wide import VariableId

CORR_STORE_PATH = DATA_DIR / "correlations.duckdb"
TABLE_NAME = "correlations"
# One row per configuration whose build ran to completion: written in the same
# transaction as the correlation rows it describes, so a configuration is
# "built" exactly when this table says so - never because some of its rows
# happen to be present, and never absent because a legitimate build yielded no
# rows. See atomic_build.
BUILDS_TABLE = "correlation_builds"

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
    # Completion records (v0.9.0). A store written before this table existed
    # simply gains it empty: its rows stay readable, but their completeness
    # was never recorded and can't be established retrospectively - see
    # config_status and the "legacy" state below.
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {BUILDS_TABLE} (
            config_hash VARCHAR,
            data_vintage VARCHAR,
            built_at VARCHAR,
            row_count BIGINT
        )
        """
    )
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


# config_status values.
STATUS_COMPLETE = "complete"
STATUS_LEGACY = "legacy"
STATUS_ABSENT = "absent"


def config_status(conn: duckdb.DuckDBPyConnection, config_hash: str) -> str:
    """Whether a configuration has been built, and whether that is known.

    "complete": a completion record exists, written in the same transaction
    as the rows it counts (so the build ran to the end, even if it yielded no
    rows). "legacy": rows exist but no completion record does - a build from
    before completion records, which may or may not have been interrupted;
    that can't be established after the fact, so it is readable and treated as
    built (what every earlier version did) but `correlate --force` is the
    way to make it provably complete. "absent": neither."""
    has_record = conn.execute(
        f"SELECT EXISTS(SELECT 1 FROM {BUILDS_TABLE} WHERE config_hash = ?)", [config_hash]
    ).fetchone()[0]
    if has_record:
        return STATUS_COMPLETE
    has_rows = conn.execute(
        f"SELECT EXISTS(SELECT 1 FROM {TABLE_NAME} WHERE config_hash = ?)", [config_hash]
    ).fetchone()[0]
    return STATUS_LEGACY if has_rows else STATUS_ABSENT


def has_config(conn: duckdb.DuckDBPyConnection, config_hash: str) -> bool:
    """True for a completed build (including a legitimately empty one) and for
    a legacy build whose rows predate completion records - see config_status."""
    return config_status(conn, config_hash) != STATUS_ABSENT


def clear_config(conn: duckdb.DuckDBPyConnection, config_hash: str) -> None:
    """Delete a config's stored rows and completion record. Inside an
    atomic_build this is part of the transaction and is undone on failure;
    called on its own it takes effect at once."""
    conn.execute(f"DELETE FROM {TABLE_NAME} WHERE config_hash = ?", [config_hash])
    conn.execute(f"DELETE FROM {BUILDS_TABLE} WHERE config_hash = ?", [config_hash])


def get_config_data_vintage(conn: duckdb.DuckDBPyConnection, config_hash: str) -> str | None:
    """The data_vintage recorded for a config_hash already in the store, or
    None if the config isn't present, or predates data_vintage tracking
    (v0.1.x). Read from the completion record when there is one (the only
    place an empty build keeps it), else from the config's rows.
    cli.correlate compares this against the current cache manifest before
    trusting has_config, so a store isn't silently served stale after a
    `refresh` (review item C)."""
    row = conn.execute(
        f"SELECT data_vintage FROM {BUILDS_TABLE} WHERE config_hash = ? LIMIT 1", [config_hash]
    ).fetchone()
    if row:
        return row[0]
    row = conn.execute(
        f"SELECT data_vintage FROM {TABLE_NAME} WHERE config_hash = ? LIMIT 1", [config_hash]
    ).fetchone()
    return row[0] if row else None


@dataclass
class BuildSession:
    """Handed to the body of an atomic_build: the caller adds each written
    block's row count so the completion record carries the total."""

    row_count: int = 0


@contextmanager
def atomic_build(
    conn: duckdb.DuckDBPyConnection,
    config_hash: str,
    *,
    data_vintage: str | None,
    built_at: str | None,
) -> Iterator[BuildSession]:
    """Replace a configuration's stored build in one DuckDB transaction.

    On entry the transaction begins and the config's existing rows and
    completion record are deleted; the body streams its blocks through
    write_topk_block as before; on normal exit the completion record (config
    hash, data vintage, build time, total row count) is inserted and the
    transaction commits. Any exception - including KeyboardInterrupt -
    rolls back the deletion, every insert and the record together, so a
    failed forced rebuild leaves the previous build exactly as it was and a
    failed first build leaves nothing, and is retried from scratch rather
    than mistaken for a finished one."""
    conn.execute("BEGIN TRANSACTION")
    try:
        clear_config(conn, config_hash)
        session = BuildSession()
        yield session
        conn.execute(
            f"INSERT INTO {BUILDS_TABLE} VALUES (?, ?, ?, ?)",
            [config_hash, data_vintage, built_at, session.row_count],
        )
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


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
) -> int:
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
    from the store afterwards.

    Returns the number of rows written. It does not commit on its own account:
    inside an atomic_build the rows only become visible with the build's
    completion record."""
    if block.empty:
        return 0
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
    return len(block)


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
    "none" - see correlates_of's docstring for the same option."""
    clauses = ["n >= ?"]
    params: list = [min_overlap]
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

    sql = (
        f"SELECT * FROM {TABLE_NAME} WHERE {' AND '.join(clauses)} "
        f"ORDER BY {_SORT_EXPRESSIONS[sort_by]} DESC LIMIT ?"
    )
    params.append(limit)
    return conn.execute(sql, params).fetchdf()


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
