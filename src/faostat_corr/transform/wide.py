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
