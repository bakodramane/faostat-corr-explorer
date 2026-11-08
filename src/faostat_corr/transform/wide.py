from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from faostat_corr.storage.registry import build_variable_registry

VariableId = tuple[str, str, str]  # (domain_code, element_code, item_code)
ObservationKey = tuple[str, int]  # (area_code, year)

VARIABLE_COLUMNS = ["Domain Code", "Element Code", "Item Code"]


@dataclass(frozen=True)
class WideMatrix:
    values: np.ndarray  # float32, shape (n_observations, n_variables), NaN for missing
    observation_keys: list[ObservationKey]
    variables: list[VariableId]
    labels: dict[VariableId, str]


def _present_rows(raw: pd.DataFrame) -> pd.DataFrame:
    return raw.dropna(subset=["Value", "Year"])


def _observation_index(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([df["Area Code"], df["Year"].astype(int)])


def _variable_index(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([df[col] for col in VARIABLE_COLUMNS])


def _as_tuples(index: pd.MultiIndex) -> list[tuple]:
    """Plain-Python tuples (str codes, int year), as the previous
    pivot_table-based build produced, rather than numpy scalars."""
    return list(zip(*(index.get_level_values(level).tolist() for level in range(index.nlevels))))


def _scatter_cell_means(
    values: np.ndarray, row_codes: np.ndarray, col_codes: np.ndarray, n_rows: int, n_cols: int
) -> np.ndarray:
    """A float32 (n_rows, n_cols) matrix, NaN where no row falls, holding
    the mean of `values` per (row, col) cell - what pivot_table's
    aggfunc="mean" computed, without its per-row Python tuples.

    Almost every FAOSTAT cell has exactly one row, so that case is written
    directly; only a cache with repeated (area, year, variable) rows pays
    for a groupby. The mean is taken in the values' own dtype and cast to
    float32 at the end, as pivot_table(...).to_numpy(dtype=np.float32) did.
    """
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    flat = row_codes.astype(np.int64) * n_cols + col_codes.astype(np.int64)
    if pd.Index(flat).is_unique:
        out.flat[flat] = values
    else:
        means = pd.Series(values).groupby(flat, sort=False).mean()
        out.flat[means.index.to_numpy()] = means.to_numpy()
    return out


def build_wide_matrix(raw: pd.DataFrame) -> WideMatrix:
    """Reshape a domain's long-format cache into the wide (area, year) x
    variable observation matrix described in architecture.md §4.2, on raw
    levels (no transform, no aggregate-area filtering — Milestone 2).

    Rows are sorted by (area_code, year) and columns by (domain, element,
    item), the order pivot_table gave. Keys are factorised into integer
    codes rather than materialised as one Python tuple per row, which is
    what kept a multi-million-row domain from fitting in memory.
    """
    df = _present_rows(raw)

    registry = build_variable_registry(raw)
    labels = dict(zip(registry["variable_id"], registry["label"]))

    if df.empty:
        return WideMatrix(
            values=np.empty((0, 0), dtype=np.float32), observation_keys=[], variables=[], labels=labels
        )

    obs_codes, obs_uniques = _observation_index(df).factorize(sort=True)
    var_codes, var_uniques = _variable_index(df).factorize(sort=True)
    values = _scatter_cell_means(
        df["Value"].to_numpy(), obs_codes, var_codes, len(obs_uniques), len(var_uniques)
    )

    return WideMatrix(
        values=values,
        observation_keys=_as_tuples(obs_uniques),
        variables=_as_tuples(var_uniques),
        labels=labels,
    )


def build_official_matrix(raw: pd.DataFrame, wide: WideMatrix) -> np.ndarray:
    """A (n_observations, n_variables) matrix aligned cell-for-cell with
    `wide.values` (same observation_keys/variables, built from the same
    `raw`), 1.0 where that cell's Flag classifies as "official"
    (transform.flags.classify_flag), 0.0 where it's present but not
    official, and NaN wherever `wide.values` itself is NaN - review item
    A1's official_share diagnostic (engine.correlate.official_share_one_vs_all)
    needs an indicator that shares the value matrix's own missingness
    pattern exactly, not a separately-computed one, so the two matrices'
    masks always agree cell-for-cell.

    Built on raw levels, like `wide` itself - a Flag describes a single raw
    observation's own provenance, not a transformed value's, so a caller
    correlating a *transformed* matrix should treat this as a proxy for the
    cells feeding that correlation (e.g. logdiff draws on two raw years'
    flags, not one) rather than an exact per-cell match; explorer/Home.py
    documents this alongside where it's used.
    """
    df = _present_rows(raw)
    n_rows, n_cols = len(wide.observation_keys), len(wide.variables)
    if df.empty or n_rows == 0 or n_cols == 0:
        return np.full((n_rows, n_cols), np.nan, dtype=np.float32)

    if "Flag" in df.columns:
        from faostat_corr.transform.flags import classify_flag  # local import: avoids a cycle

        is_official = (df["Flag"].map(classify_flag) == "official").to_numpy(dtype=np.float32)
    else:
        # A cache built before flag tracking existed (review item A1): no
        # Flag column at all, so "official" can't be determined - NaN
        # throughout, same as a cell with no data, rather than a guess.
        is_official = np.full(len(df), np.nan, dtype=np.float32)

    row_codes = pd.MultiIndex.from_tuples(wide.observation_keys).get_indexer(_observation_index(df))
    col_codes = pd.MultiIndex.from_tuples(wide.variables).get_indexer(_variable_index(df))
    keep = (row_codes >= 0) & (col_codes >= 0)
    return _scatter_cell_means(is_official[keep], row_codes[keep], col_codes[keep], n_rows, n_cols)
