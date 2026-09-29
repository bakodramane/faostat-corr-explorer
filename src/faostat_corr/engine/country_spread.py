from __future__ import annotations

import numpy as np
import pandas as pd

# review item A6: a pooled correlation can be dominated by a handful of
# large countries, or hold up unevenly across the panel - the per-country
# spread is a direct check of how consistent the relationship actually is,
# beyond what n_areas/n_years (review item A5) alone can show.
MIN_COUNTRY_YEARS = 8
TOP_N_CANDIDATES = 50


def per_country_correlations(
    target_values: np.ndarray,
    candidate_values: np.ndarray,
    observation_keys: list[tuple[str, int]],
    *,
    min_country_years: int = MIN_COUNTRY_YEARS,
) -> np.ndarray:
    """Pearson r computed separately within each country that has at least
    `min_country_years` shared (target and candidate both present) points -
    one value per qualifying country, in no particular order. A country
    with fewer than `min_country_years` points, or with zero variance in
    either series (a constant run - r is undefined), contributes nothing;
    an empty array means no country qualified."""
    areas = np.asarray([k[0] for k in observation_keys])
    target_values = np.asarray(target_values, dtype=float)
    candidate_values = np.asarray(candidate_values, dtype=float)
    valid = ~(np.isnan(target_values) | np.isnan(candidate_values))
    areas = areas[valid]
    x = target_values[valid]
    y = candidate_values[valid]

    correlations = []
    for area in np.unique(areas):
        mask = areas == area
        if mask.sum() < min_country_years:
            continue
        xi, yi = x[mask], y[mask]
        if np.std(xi) == 0 or np.std(yi) == 0:
            continue
        r = np.corrcoef(xi, yi)[0, 1]
        if not np.isnan(r):
            correlations.append(r)
    return np.array(correlations, dtype=float)


def summarize_country_spread(per_country_r: np.ndarray, pooled_r: float) -> dict[str, float]:
    """median, interquartile range, the share of qualifying countries whose
    own correlation has the same sign as the pooled `r`, and how many
    countries contributed (review item A6). All NaN (n_countries=0) when no
    country qualified. `same_sign_share` is NaN when `pooled_r` itself is
    NaN or exactly 0 (no sign to match)."""
    n_countries = len(per_country_r)
    if n_countries == 0:
        return {
            "median_r": np.nan, "iqr_r": np.nan, "same_sign_share": np.nan, "n_countries": 0,
        }
    median_r = float(np.median(per_country_r))
    q1, q3 = np.percentile(per_country_r, [25, 75])
    iqr_r = float(q3 - q1)
    if np.isnan(pooled_r) or pooled_r == 0:
        same_sign_share = np.nan
    else:
        same_sign_share = float(np.mean(np.sign(per_country_r) == np.sign(pooled_r)))
    return {
        "median_r": median_r, "iqr_r": iqr_r, "same_sign_share": same_sign_share,
        "n_countries": n_countries,
    }


def country_spread_table(
    matrix: np.ndarray,
    target_index: int,
    candidate_indices: list[int],
    observation_keys: list[tuple[str, int]],
    pooled_r: dict[int, float],
    *,
    min_country_years: int = MIN_COUNTRY_YEARS,
) -> pd.DataFrame:
    """`summarize_country_spread` for each of `candidate_indices` against
    `matrix[:, target_index]` (review item A6), typically the top
    `TOP_N_CANDIDATES` rows of a ranked list - not every candidate, since
    computing this per-country breakdown for thousands of candidates would
    cost far more than the ranking itself for a screening aid most of them
    will never be looked at closely. `pooled_r` maps each candidate index to
    its already-computed pooled correlation (e.g. from `one_vs_all_ranked`),
    read rather than recomputed here.

    Returns one row per candidate index, in the same order as
    `candidate_indices`, with a `candidate_index` column to join back onto
    the caller's own ranked table."""
    target_values = matrix[:, target_index]
    rows = []
    for candidate_index in candidate_indices:
        per_country_r = per_country_correlations(
            target_values,
            matrix[:, candidate_index],
            observation_keys,
            min_country_years=min_country_years,
        )
        summary = summarize_country_spread(per_country_r, pooled_r.get(candidate_index, np.nan))
        rows.append({"candidate_index": candidate_index, **summary})
    return pd.DataFrame(
        rows, columns=["candidate_index", "median_r", "iqr_r", "same_sign_share", "n_countries"]
    )
