from __future__ import annotations

import numpy as np
import pandas as pd

TRANSFORMS = ("levels", "log", "growth", "diff", "within", "rank")


def apply_transform(
    matrix: np.ndarray, observation_keys: list[tuple[str, int]], transform: str
) -> np.ndarray:
    """Apply one of the six per-variable transforms (architecture.md §3.1) to a
    wide (observation x variable) matrix, ahead of correlation."""
    if transform == "levels":
        return matrix.astype(np.float32)
    if transform == "log":
        return _log(matrix)
    if transform == "growth":
        return _year_over_year(matrix, observation_keys, mode="growth")
    if transform == "diff":
        return _year_over_year(matrix, observation_keys, mode="diff")
    if transform == "within":
        return _within(matrix, observation_keys)
    if transform == "rank":
        return rank_transform(matrix)
    raise ValueError(f"Unknown transform {transform!r}. Expected one of {TRANSFORMS}.")


def rank_transform(matrix: np.ndarray) -> np.ndarray:
    """Average ranks per column, NaNs preserved. Feeds Spearman: Pearson on
    rank-transformed columns (architecture.md §3.2)."""
    ranked = pd.DataFrame(matrix).rank(method="average", na_option="keep")
    return ranked.to_numpy(dtype=np.float32)


def _log(matrix: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.log(matrix)
    result[matrix <= 0] = np.nan
    return result.astype(np.float32)


def _previous_year_values(
    matrix: np.ndarray, observation_keys: list[tuple[str, int]]
) -> np.ndarray:
    """For each row (area, year), the matrix row for (area, year - 1), or NaN
    if that calendar year is absent from the observation index entirely."""
    row_of_key = {key: i for i, key in enumerate(observation_keys)}
    prev_positions = np.array(
        [row_of_key.get((area, year - 1), -1) for area, year in observation_keys]
    )
    valid = prev_positions >= 0
    prev_values = np.full(matrix.shape, np.nan, dtype=np.float32)
    prev_values[valid] = matrix[prev_positions[valid]]
    return prev_values


def _year_over_year(
    matrix: np.ndarray, observation_keys: list[tuple[str, int]], mode: str
) -> np.ndarray:
    prev_values = _previous_year_values(matrix, observation_keys)
    with np.errstate(invalid="ignore", divide="ignore"):
        if mode == "growth":
            result = (matrix - prev_values) / prev_values
            result[prev_values == 0] = np.nan
        else:
            result = matrix - prev_values
    return result.astype(np.float32)


def _within(matrix: np.ndarray, observation_keys: list[tuple[str, int]]) -> np.ndarray:
    """Two-way residuals x_it - mean_i - mean_t + grand_mean, per column, with
    each mean computed only over that column's non-missing observations."""
    areas = [key[0] for key in observation_keys]
    years = [key[1] for key in observation_keys]
    df = pd.DataFrame(matrix)

    grand_mean = df.mean(skipna=True)
    area_mean = df.groupby(areas).transform("mean")
    year_mean = df.groupby(years).transform("mean")

    residual = df - area_mean - year_mean + grand_mean
    residual = residual.where(df.notna())
    return residual.to_numpy(dtype=np.float32)
