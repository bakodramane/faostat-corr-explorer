from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from faostat_corr.storage.registry import build_variable_registry

VariableId = tuple[str, str, str]  # (domain_code, element_code, item_code)
ObservationKey = tuple[str, int]  # (area_code, year)


@dataclass(frozen=True)
class WideMatrix:
    values: np.ndarray  # float32, shape (n_observations, n_variables), NaN for missing
    observation_keys: list[ObservationKey]
    variables: list[VariableId]
    labels: dict[VariableId, str]


def build_wide_matrix(raw: pd.DataFrame) -> WideMatrix:
    """Reshape a domain's long-format cache into the wide (area, year) x
    variable observation matrix described in architecture.md §4.2, on raw
    levels (no transform, no aggregate-area filtering — Milestone 2)."""
    df = raw.dropna(subset=["Value", "Year"]).copy()
    df["variable_id"] = list(zip(df["Domain Code"], df["Element Code"], df["Item Code"]))
    df["obs_key"] = list(zip(df["Area Code"], df["Year"].astype(int)))

    registry = build_variable_registry(raw)
    labels = dict(zip(registry["variable_id"], registry["label"]))

    pivot = df.pivot_table(
        index="obs_key", columns="variable_id", values="Value", aggfunc="mean"
    )
    values = pivot.to_numpy(dtype=np.float32)

    return WideMatrix(
        values=values,
        observation_keys=list(pivot.index),
        variables=list(pivot.columns),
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
    df = raw.dropna(subset=["Value", "Year"]).copy()
    df["variable_id"] = list(zip(df["Domain Code"], df["Element Code"], df["Item Code"]))
    df["obs_key"] = list(zip(df["Area Code"], df["Year"].astype(int)))

    if "Flag" in df.columns:
        from faostat_corr.transform.flags import classify_flag  # local import: avoids a cycle

        df["is_official"] = (df["Flag"].map(classify_flag) == "official").astype(np.float32)
    else:
        # A cache built before flag tracking existed (review item A1): no
        # Flag column at all, so "official" can't be determined - NaN
        # throughout, same as a cell with no data, rather than a guess.
        df["is_official"] = np.nan

    pivot = df.pivot_table(
        index="obs_key", columns="variable_id", values="is_official", aggfunc="mean"
    )
    pivot = pivot.reindex(index=wide.observation_keys, columns=wide.variables)
    return pivot.to_numpy(dtype=np.float32)
