"""Variable labels and export details for the Leaderboard, resolved once per domain.

A leaderboard board lists pairs by "{element_code}:{item_code}" strings plus
each side's domain. Turning those into display labels and the element/item/unit
columns of an export needs the domain's variable registry. One table per
distinct domain on the board carries both, and `attach_variable_metadata`
applies it to every row of both sides in a vectorised join - no per-row cache
lookup, and no second registry build for the export.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from faostat_corr.storage.registry import build_variable_registry

DETAIL_COLUMNS = ["element_code", "item_code", "element", "item", "unit"]
METADATA_COLUMNS = [*DETAIL_COLUMNS, "label"]

MetadataLoader = Callable[[str], pd.DataFrame]


def empty_metadata() -> pd.DataFrame:
    """The table for a domain with no cached data: no variables, so every row
    that refers to it keeps its raw-ID label and blank details."""
    return pd.DataFrame(columns=METADATA_COLUMNS, index=pd.Index([], dtype=object))


def build_domain_metadata(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per variable in `raw` (a single domain's cached rows), indexed by
    the "{element_code}:{item_code}" string a board's var_a/var_b columns use,
    with the display label and the element/item codes, names and unit an export
    carries. One registry build; codes stay strings, so leading zeroes survive."""
    registry = build_variable_registry(raw)
    table = registry[METADATA_COLUMNS].copy()
    table.index = [
        f"{element}:{item}" for element, item in zip(registry["element_code"], registry["item_code"])
    ]
    return table


def distinct_domains(board: pd.DataFrame) -> list[str]:
    """Every domain on either side of the board, sorted."""
    return sorted(set(board["domain_a"]).union(board["domain_b"]))


def attach_variable_metadata(
    board: pd.DataFrame, load_metadata: MetadataLoader
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """`board` plus `label_a`/`label_b` and the `{column}_a`/`{column}_b` detail
    columns, with `load_metadata(domain)` called exactly once per distinct
    domain appearing on either side.

    Row order, repeated pairs and the board's index are preserved. A variable
    the domain's table doesn't know (the domain isn't cached, or the variable
    isn't in it) keeps its raw "element:item" id as its label and gets blank
    details. Returns the extended board and the tables used, keyed by domain."""
    tables = {domain: load_metadata(domain) for domain in distinct_domains(board)}
    extra = []
    for side in ("a", "b"):
        extra.append(_resolve_side(board, tables, f"domain_{side}", f"var_{side}", f"_{side}"))
    return pd.concat([board, *extra], axis=1), tables


def _resolve_side(
    board: pd.DataFrame, tables: dict[str, pd.DataFrame], domain_column: str, var_column: str, suffix: str
) -> pd.DataFrame:
    parts = []
    for domain, group in board.groupby(domain_column, sort=False):
        table = tables[domain]
        variables = group[var_column]
        resolved = table.reindex(variables.to_numpy())
        resolved.index = group.index
        known = variables.isin(table.index)
        resolved["label"] = resolved["label"].where(known, variables)
        parts.append(resolved)
    combined = pd.concat(parts).reindex(board.index) if parts else pd.DataFrame(index=board.index)
    combined = combined[["label", *DETAIL_COLUMNS]] if parts else combined
    # Labels are always text (a raw id stands in where a variable is unknown).
    if "label" in combined.columns:
        combined["label"] = combined["label"].astype(str)
    return combined.add_suffix(suffix)


def load_domain_metadata(domain_code: str, load_raw: Callable[[str], pd.DataFrame]) -> pd.DataFrame:
    """build_domain_metadata for a cached domain, or the empty table if it
    isn't cached."""
    try:
        raw = load_raw(domain_code)
    except FileNotFoundError:
        return empty_metadata()
    return build_domain_metadata(raw)

