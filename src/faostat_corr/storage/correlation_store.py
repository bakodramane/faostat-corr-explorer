from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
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
            min_variable_coverage DOUBLE
        )
        """
    )
    conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS exclude_aggregates BOOLEAN")
    conn.execute(
        f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS min_variable_coverage DOUBLE"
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
) -> str:
    """Stable hash of a build's (scope, transform, method, thresholds), so a
    re-run of the same configuration can read the store (via has_config)
    instead of recomputing the blocked top-K build (architecture.md §6.4)."""
    payload = {
        "domains": sorted(domains),
        "transform": transform,
        "method": method,
        "min_overlap": min_overlap,
        "min_variable_coverage": min_variable_coverage,
        "exclude_aggregates": exclude_aggregates,
        "top_k": top_k,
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


def write_topk_block(
    conn: duckdb.DuckDBPyConnection,
    block: pd.DataFrame,
    *,
    method: str,
    transform: str,
    config_hash: str,
    exclude_aggregates: bool,
    min_variable_coverage: float,
) -> None:
    """Write one block's top-K rows (as yielded by
    engine.topk.build_topk_blocks: var_a, var_b, r, n keyed by variable_id
    tuple) to the store, tagged with this build's method/transform/
    config_hash and full provenance (exclude_aggregates,
    min_variable_coverage) - everything a later scatter needs to rebuild
    the exact two-variable slice that produced this row, rather than
    reapplying whatever a viewer's current widget state happens to be.
    Called once per block so results land incrementally rather than being
    accumulated in memory across the whole build."""
    if block.empty:
        return
    to_write = pd.DataFrame(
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
        }
    )
    conn.execute(
        f"INSERT INTO {TABLE_NAME} "
        "SELECT var_a, var_b, r, n, method, transform, domain_a, domain_b, config_hash, "
        "exclude_aggregates, min_variable_coverage "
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
               min_variable_coverage, COUNT(*) AS rows
        FROM {TABLE_NAME}
        GROUP BY config_hash, transform, method, exclude_aggregates,
                 min_variable_coverage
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
) -> pd.DataFrame:
    """Stored correlates of one variable, filtered and sorted by r (or |r|).

    exclude_aggregates and config_hash narrow the result to a single coherent
    build: without them, a store holding two configs (e.g. the same pair built
    with aggregates included and excluded) would return the same var_b twice
    with different n, which a caller cannot disambiguate. config_hash pins the
    whole configuration (scope, thresholds, top_k); exclude_aggregates is the
    coarser of the two, kept for callers that only care about that axis."""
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
) -> pd.DataFrame:
    """Global leaderboard of stored correlate pairs, filtered by domain,
    transform, method, exclude_aggregates/config_hash, and min_overlap,
    sorted by r or |r| (architecture.md §8).

    exclude_aggregates and config_hash keep the board within a single build:
    a store holding more than one configuration would otherwise list the same
    pair twice with different n (once per config), which a viewer cannot tell
    apart. config_hash pins the whole configuration; exclude_aggregates is the
    coarser axis, for callers filtering only on that."""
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

    sql = (
        f"SELECT * FROM {TABLE_NAME} WHERE {' AND '.join(clauses)} "
        f"ORDER BY {_SORT_EXPRESSIONS[sort_by]} DESC LIMIT ?"
    )
    params.append(limit)
    return conn.execute(sql, params).fetchdf()
