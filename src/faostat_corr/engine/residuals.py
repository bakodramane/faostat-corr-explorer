from __future__ import annotations

import numpy as np
import pandas as pd

# review item B5: a pooled coefficient can look strong while a handful of
# country-years are quietly driving it - values worth a data-quality look
# (a unit error, a duplicated row, a genuine one-off) rather than treated as
# signal. This flags the largest outliers from a robust fit, for a human to
# review, not to exclude them from anything upstream.
MIN_COUNTRY_POINTS_FOR_OWN_FIT = 8
TOP_N_RESIDUALS = 25
DEFAULT_SEED = 0

# Scales the median absolute deviation to be comparable to a standard
# deviation under normality (MAD x 1.4826 ~= sigma for a normal
# distribution) - the standard convention for a "robust z-score".
_MAD_TO_STD = 1.4826

_RESULT_COLUMNS = [
    "area", "year", "x", "y", "x_raw", "y_raw", "fitted", "residual",
    "standardized_residual", "flag", "severity",
]


def _theil_sen_fit(
    x: np.ndarray, y: np.ndarray, *, rng: np.random.Generator, max_pairs: int = 200_000
) -> tuple[float, float]:
    """Theil-Sen robust line: the median slope over all pairs of points (or
    a random sample of pairs, capped at `max_pairs`, once full pairwise
    enumeration would be too costly), then the median of `y - slope*x` for
    the intercept. Unlike OLS, a handful of bad points can't drag the whole
    line towards them - exactly the property needed here, since the line is
    what *other* bad points get flagged against."""
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    total_pairs = n * (n - 1) // 2
    if total_pairs <= max_pairs:
        i, j = np.triu_indices(n, k=1)
    else:
        # Sampling without materialising all pairs: n large enough here that
        # full enumeration's memory (two O(n^2) index arrays) is the actual
        # constraint, not runtime.
        i = rng.integers(0, n, size=max_pairs)
        j = rng.integers(0, n, size=max_pairs)
        keep = i != j
        i, j = i[keep], j[keep]
    dx = x[j] - x[i]
    valid = dx != 0
    if not valid.any():
        return (np.nan, np.nan)
    slopes = (y[j][valid] - y[i][valid]) / dx[valid]
    slope = float(np.median(slopes))
    intercept = float(np.median(y - slope * x))
    return slope, intercept


def pooled_theil_sen(x, y, *, seed: int = DEFAULT_SEED) -> tuple[float, float]:
    """(slope, intercept) of one pooled Theil-Sen line through every
    finite (x, y) point - the same fit compute_residuals falls back to for a
    country with too few points of its own, exposed so the scatter can draw
    it. (nan, nan) with fewer than two points or no x variation."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = ~(np.isnan(x) | np.isnan(y))
    return _theil_sen_fit(x[valid], y[valid], rng=np.random.default_rng(seed))


def _flag_label(abs_z: float) -> str:
    if abs_z >= 5:
        return "extreme (|z| >= 5)"
    if abs_z >= 3:
        return "high (|z| >= 3)"
    return "notable"


def compute_residuals(
    x: np.ndarray,
    y: np.ndarray,
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    observation_keys: list[tuple[str, int]],
    *,
    min_country_points: int = MIN_COUNTRY_POINTS_FOR_OWN_FIT,
    top_n: int = TOP_N_RESIDUALS,
    seed: int = DEFAULT_SEED,
    x_obs_flags=None,
    y_obs_flags=None,
    area_labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    """The `top_n` country-years with the largest absolute standardised
    residual from a robust fit of `y` on `x` (review item B5): a per-country
    Theil-Sen line where a country has at least `min_country_points` shared
    points, falling back to one pooled Theil-Sen line (fit once, over every
    point) otherwise - the same per-country-with-pooled-fallback shape as
    the backtest's ratio/log-linear models (`engine.backtest`), for the same
    reason: a thin country shouldn't get a line fit to its own handful of
    points alone.

    Residuals are standardised by one *global* median absolute deviation
    (over every point's residual, not per country) so the ranking that
    picks the top `top_n` is comparable across countries - the whole point
    is to surface the most unusual country-years in the pair as a whole.

    `x`/`y` are the transformed values the fit runs on; `x_raw`/`y_raw` are
    the same cells' raw levels, included alongside so a reviewer isn't
    looking at a transformed number with no context for what the actual
    data point was. All four arrays and `observation_keys` must be the same
    length and row-aligned; a row is dropped before fitting if `x` or `y`
    is NaN there (not `x_raw`/`y_raw` - the fit only needs the transformed
    pair).

    `flag` is a convenience label ("extreme (|z| >= 5)", "high (|z| >= 3)",
    "notable" otherwise) - a heuristic, not a statistical test - so an
    export reads sensibly without the app open alongside it. `severity`
    carries the same label under a name that can't be confused with a
    FAOSTAT observation flag; `flag` is kept for existing callers.

    Optional, all default None (v0.9.0):
    - `x_obs_flags` / `y_obs_flags`: the FAOSTAT observation flag of each
      row's raw cell (row-aligned like `x`), added as `x_obs_flag` /
      `y_obs_flag` so a reviewer can see whether an outlier is an official
      figure or an FAO estimate. A missing flag (NaN/None, e.g. a cache that
      predates flag tracking) becomes "".
    - `area_labels`: area code -> country name, added as `area_name`
      (falling back to the code when a code is unmapped).
    Each extra column appears only when its argument is passed.

    Standardisation falls back to the standard deviation when the MAD
    itself is 0 but real spread still exists (a near-perfect fit with a
    handful of true outliers has exactly this shape: most residuals are
    ~0, so the *median* absolute deviation is 0 even though the outliers
    are real - precisely the case this feature exists to catch).

    Returns an empty frame (with the same columns) if there are fewer than
    2 valid points, or if every residual is identical (both MAD and std are
    0 - a fully degenerate case, not expected in practice)."""
    areas = np.asarray([k[0] for k in observation_keys])
    years = np.asarray([k[1] for k in observation_keys], dtype=np.int64)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_raw = np.asarray(x_raw, dtype=float)
    y_raw = np.asarray(y_raw, dtype=float)

    extras: dict[str, np.ndarray] = {}
    for name, flags in (("x_obs_flag", x_obs_flags), ("y_obs_flag", y_obs_flags)):
        if flags is not None:
            extras[name] = np.asarray(
                ["" if f is None or (isinstance(f, float) and np.isnan(f)) else str(f) for f in flags],
                dtype=object,
            )
    columns = list(_RESULT_COLUMNS)
    if area_labels is not None:
        columns.insert(1, "area_name")
    columns.extend(extras)

    valid = ~(np.isnan(x) | np.isnan(y))
    extras = {name: values[valid] for name, values in extras.items()}
    areas, years = areas[valid], years[valid]
    x, y, x_raw, y_raw = x[valid], y[valid], x_raw[valid], y_raw[valid]
    n = len(x)
    if n < 2:
        return pd.DataFrame(columns=columns)

    rng = np.random.default_rng(seed)
    pooled_slope, pooled_intercept = _theil_sen_fit(x, y, rng=rng)

    fitted = np.full(n, np.nan)
    for area in np.unique(areas):
        mask = areas == area
        if mask.sum() >= min_country_points:
            slope, intercept = _theil_sen_fit(x[mask], y[mask], rng=rng)
        else:
            slope, intercept = pooled_slope, pooled_intercept
        fitted[mask] = slope * x[mask] + intercept

    residual = y - fitted
    finite_residual = residual[~np.isnan(residual)]
    if len(finite_residual) < 2:
        return pd.DataFrame(columns=columns)
    mad = float(np.median(np.abs(finite_residual - np.median(finite_residual))))
    if mad == 0:
        # A majority-zero MAD is not necessarily degenerate: a near-perfect
        # fit with a handful of true outliers gives exactly this (most
        # residuals are ~0, so the *median* absolute deviation is 0 even
        # though real spread exists) - precisely the case this feature
        # should catch, not discard. Fall back to the standard deviation as
        # the scale in that case; only a truly degenerate fit (every
        # residual identical, std == 0 too) returns empty.
        std = float(np.std(finite_residual))
        if std == 0:
            return pd.DataFrame(columns=columns)
        scale = std
    else:
        scale = mad * _MAD_TO_STD
    standardized = residual / scale

    result = pd.DataFrame(
        {
            "area": areas,
            "year": years,
            "x": x,
            "y": y,
            "x_raw": x_raw,
            "y_raw": y_raw,
            "fitted": fitted,
            "residual": residual,
            "standardized_residual": standardized,
            **extras,
        }
    )
    if area_labels is not None:
        result.insert(1, "area_name", [area_labels.get(a, a) for a in areas])
    result = result.dropna(subset=["standardized_residual"])
    result["flag"] = result["standardized_residual"].abs().map(_flag_label)
    result["severity"] = result["flag"]
    result = result[columns]
    result = result.reindex(result["standardized_residual"].abs().sort_values(ascending=False).index)
    return result.head(top_n).reset_index(drop=True)
