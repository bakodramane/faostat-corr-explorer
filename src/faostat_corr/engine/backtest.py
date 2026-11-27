from __future__ import annotations

import numpy as np
import pandas as pd

from faostat_corr.transform.transforms import lag_candidates

# review item B3: how well a candidate could actually stand in for a missing
# target value, not just how well the two co-move - a benchmark for
# imputation usability, distinct from (and simpler than) the imputation
# methods FAO's production systems use. Operates on raw, untransformed
# levels throughout: a ratio or log-linear model of "predict this variable's
# value from that one" is only meaningful in the variables' own units, not
# on a standardised or transformed scale.
RANDOM_HOLDOUT_FRACTION = 0.10
LAST_YEARS_HOLDOUT = 3
MIN_COUNTRY_TRAINING_POINTS = 3
DEFAULT_SEED = 0

HOLDOUT_SCHEMES = ("random", "last_years")

_METRIC_COLUMNS = ["method", "mae", "mdape", "coverage"]


def _pair_frame(
    target_values: np.ndarray,
    predictor_values: np.ndarray,
    observation_keys: list[tuple[str, int]],
) -> pd.DataFrame:
    """One row per (area, year) where the *target* is observed - the
    backtest's working table. `predictor` is left NaN wherever the
    predictor itself is missing there, which is exactly what limits a
    method's coverage: a cell the target has no value for was never a
    prediction target to begin with, so it is dropped here rather than
    carried through as a spurious gap."""
    areas = [key[0] for key in observation_keys]
    years = [key[1] for key in observation_keys]
    frame = pd.DataFrame(
        {"area": areas, "year": years, "target": target_values, "predictor": predictor_values}
    )
    return frame.loc[~frame["target"].isna()].reset_index(drop=True)


def _split_random(frame: pd.DataFrame, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(frame)
    n_holdout = round(n * RANDOM_HOLDOUT_FRACTION)
    mask = np.zeros(n, dtype=bool)
    if n_holdout > 0:
        mask[rng.choice(n, size=n_holdout, replace=False)] = True
    return mask


def _split_last_years(frame: pd.DataFrame) -> np.ndarray:
    mask = np.zeros(len(frame), dtype=bool)
    for _, group in frame.groupby("area"):
        holdout_years = set(group["year"].sort_values(ascending=False).iloc[:LAST_YEARS_HOLDOUT])
        mask[group.index[group["year"].isin(holdout_years)]] = True
    return mask


def split_holdout(frame: pd.DataFrame, scheme: str, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Boolean holdout mask (True = held out) over `frame`'s rows, aligned
    with `_pair_frame`'s output. "random" draws a fixed fraction
    (`RANDOM_HOLDOUT_FRACTION`) of all eligible cells under `seed`, for
    reproducibility (review item B3's "deterministic under the seed").
    "last_years" holds out each country's own most recent
    `LAST_YEARS_HOLDOUT` observed years - "own" and "observed" both matter:
    a country that stops reporting early has its holdout drawn from *its*
    last observed years, not the grid's."""
    if scheme == "random":
        return _split_random(frame, seed)
    if scheme == "last_years":
        return _split_last_years(frame)
    raise ValueError(f"Unknown holdout scheme: {scheme!r} (expected one of {HOLDOUT_SCHEMES})")


def _fit_ratio(train_frame: pd.DataFrame) -> tuple[dict[str, float], float]:
    """Per-country median of `target / predictor` over training cells where
    the predictor is present and non-zero (a zero predictor makes the ratio
    undefined, not zero). A country needs at least
    `MIN_COUNTRY_TRAINING_POINTS` such cells to get its own `k_i`; every
    other country falls back to the pooled median ratio at predict time
    (`_predict_ratio`), including one with zero valid training cells at all,
    which never gets an entry here."""
    valid = train_frame.loc[train_frame["predictor"].notna() & (train_frame["predictor"] != 0)]
    if valid.empty:
        return {}, np.nan
    ratio = valid["target"] / valid["predictor"]
    global_ratio = float(ratio.median())
    per_country = ratio.groupby(valid["area"]).agg(["median", "count"])
    qualifying = per_country.loc[per_country["count"] >= MIN_COUNTRY_TRAINING_POINTS, "median"]
    return qualifying.to_dict(), global_ratio


def _predict_ratio(
    holdout_frame: pd.DataFrame, ratios: dict[str, float], global_ratio: float
) -> np.ndarray:
    k = holdout_frame["area"].map(ratios).fillna(global_ratio)
    predicted = k * holdout_frame["predictor"]
    return predicted.where(holdout_frame["predictor"].notna()).to_numpy()


def _fit_log_linear(
    train_frame: pd.DataFrame,
) -> tuple[dict[str, tuple[float, float]], tuple[float, float] | None]:
    """Per-country OLS of `ln(target)` on `ln(predictor)`, restricted to
    training cells where both are strictly positive (a log is undefined
    otherwise). Mirrors `_fit_ratio`'s fallback: a country needs at least
    `MIN_COUNTRY_TRAINING_POINTS` valid cells *and* more than one distinct
    predictor value (otherwise a slope isn't identified) to get its own
    fit; every other country falls back to the pooled fit over all valid
    training cells at predict time."""
    valid = train_frame.loc[(train_frame["predictor"] > 0) & (train_frame["target"] > 0)].copy()
    if valid.empty:
        return {}, None
    valid["ln_predictor"] = np.log(valid["predictor"])
    valid["ln_target"] = np.log(valid["target"])

    pooled = None
    if len(valid) >= 2 and valid["ln_predictor"].nunique() > 1:
        slope, intercept = np.polyfit(valid["ln_predictor"], valid["ln_target"], 1)
        pooled = (float(intercept), float(slope))

    fits: dict[str, tuple[float, float]] = {}
    for area, group in valid.groupby("area"):
        if len(group) >= MIN_COUNTRY_TRAINING_POINTS and group["ln_predictor"].nunique() > 1:
            slope, intercept = np.polyfit(group["ln_predictor"], group["ln_target"], 1)
            fits[area] = (float(intercept), float(slope))
    return fits, pooled


def _predict_log_linear(
    holdout_frame: pd.DataFrame,
    fits: dict[str, tuple[float, float]],
    pooled: tuple[float, float] | None,
) -> np.ndarray:
    pooled_intercept, pooled_slope = pooled if pooled is not None else (np.nan, np.nan)
    intercepts = holdout_frame["area"].map(lambda a: fits.get(a, (np.nan, np.nan))[0])
    slopes = holdout_frame["area"].map(lambda a: fits.get(a, (np.nan, np.nan))[1])
    intercepts = intercepts.fillna(pooled_intercept)
    slopes = slopes.fillna(pooled_slope)
    positive_predictor = holdout_frame["predictor"] > 0
    with np.errstate(invalid="ignore"):
        ln_predictor = np.log(holdout_frame["predictor"].where(positive_predictor))
        predicted = np.exp(intercepts + slopes * ln_predictor)
    return predicted.to_numpy()


def _train_by_area(train_frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each country's training (year, target) pairs, sorted by year - the
    lookup carry-forward and linear-interpolation both need."""
    return {
        area: group.sort_values("year")[["year", "target"]].to_numpy()
        for area, group in train_frame.groupby("area")
    }


def _predict_carry_forward(frame: pd.DataFrame, holdout_mask: np.ndarray) -> np.ndarray:
    """The most recent *training* value strictly before the held-out year,
    per country. No prediction where a country has no earlier training
    value at all (its first observed year was held out, e.g.)."""
    train_by_area = _train_by_area(frame.loc[~holdout_mask])
    holdout_positions = frame.index[holdout_mask]
    predicted = np.full(len(holdout_positions), np.nan)
    for out_i, i in enumerate(holdout_positions):
        arr = train_by_area.get(frame.at[i, "area"])
        if arr is None:
            continue
        prior = arr[arr[:, 0] < frame.at[i, "year"]]
        if len(prior):
            predicted[out_i] = prior[-1, 1]
    return predicted


def _predict_linear_interpolation(frame: pd.DataFrame, holdout_mask: np.ndarray) -> np.ndarray:
    """Straight-line interpolation between the nearest training years
    strictly before and after the held-out year, per country. Only
    meaningful when training data exists on both sides, which the
    "last_years" holdout scheme rules out by construction (nothing trains
    after the held-out years) - callers restrict this baseline to the
    "random" scheme for that reason."""
    train_by_area = _train_by_area(frame.loc[~holdout_mask])
    holdout_positions = frame.index[holdout_mask]
    predicted = np.full(len(holdout_positions), np.nan)
    for out_i, i in enumerate(holdout_positions):
        arr = train_by_area.get(frame.at[i, "area"])
        if arr is None:
            continue
        year = frame.at[i, "year"]
        before = arr[arr[:, 0] < year]
        after = arr[arr[:, 0] > year]
        if len(before) == 0 or len(after) == 0:
            continue
        y0, v0 = before[-1]
        y1, v1 = after[0]
        predicted[out_i] = v0 + (v1 - v0) * (year - y0) / (y1 - y0)
    return predicted


def _predict_country_trend(frame: pd.DataFrame, holdout_mask: np.ndarray) -> np.ndarray:
    """Per-country OLS of the target on year, fitted on training years only
    and extrapolated to the held-out years - the natural baseline for the
    "last_years" scheme, where interpolation has no later training point to
    interpolate towards. Needs at least two distinct training years for a
    country to fit a line at all."""
    train = frame.loc[~holdout_mask]
    fits: dict[str, tuple[float, float]] = {}
    for area, group in train.groupby("area"):
        if len(group) >= 2 and group["year"].nunique() > 1:
            slope, intercept = np.polyfit(group["year"], group["target"], 1)
            fits[area] = (float(intercept), float(slope))

    holdout_positions = frame.index[holdout_mask]
    predicted = np.full(len(holdout_positions), np.nan)
    for out_i, i in enumerate(holdout_positions):
        params = fits.get(frame.at[i, "area"])
        if params is None:
            continue
        intercept, slope = params
        predicted[out_i] = intercept + slope * frame.at[i, "year"]
    return predicted


def _compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """MAE, median absolute percentage error (as a percentage, e.g. `12.5`
    for 12.5%), and coverage - the share of holdout cells the method
    produced *any* prediction for, over `actual`'s full length regardless
    of whether every one of those predictions also feeds MdAPE (a holdout
    cell where the actual value is exactly 0 is covered, but excluded from
    MdAPE alone, since a percentage error is undefined there)."""
    n_total = len(actual)
    covered = ~np.isnan(predicted)
    coverage = float(covered.sum() / n_total) if n_total else np.nan
    if not covered.any():
        return {"mae": np.nan, "mdape": np.nan, "coverage": coverage}

    cov_actual = actual[covered]
    cov_predicted = predicted[covered]
    mae = float(np.mean(np.abs(cov_predicted - cov_actual)))

    nonzero = cov_actual != 0
    if nonzero.any():
        ape = np.abs((cov_predicted[nonzero] - cov_actual[nonzero]) / cov_actual[nonzero])
        mdape = float(np.median(ape)) * 100.0
    else:
        mdape = np.nan
    return {"mae": mae, "mdape": mdape, "coverage": coverage}


def run_backtest(
    target_values: np.ndarray,
    predictor_values: np.ndarray,
    observation_keys: list[tuple[str, int]],
    *,
    scheme: str = "random",
    seed: int = DEFAULT_SEED,
    lag: int = 0,
) -> pd.DataFrame:
    """Out-of-sample backtest of one predictor for one target (review item
    B3): two models (`ratio`, `log_linear`) fitted on training cells only,
    plus the baselines applicable to `scheme` (`carry_forward` always;
    `linear_interpolation` for "random", `country_trend` for
    "last_years") - see each `_fit_*`/`_predict_*` pair's own docstring for
    how each one works. Returns one row per method, columns `method`,
    `mae`, `mdape`, `coverage` (see `_compute_metrics`).

    This is a simple, transparent benchmark for whether a candidate could
    plausibly stand in for missing target values, not the imputation
    methodology FAO's production systems use.

    An empty result (no rows) means there was nothing to hold out - the
    target has no observations at all, or the holdout draw was empty
    (only possible with too few observed cells for `RANDOM_HOLDOUT_FRACTION`
    to round up to at least one).

    `lag` (default 0) shifts the predictor so the target at year t is paired
    with the predictor's value at (area, t - lag), as for a nowcasting
    predictor that is only available with a delay."""
    if scheme not in HOLDOUT_SCHEMES:
        raise ValueError(f"Unknown holdout scheme: {scheme!r} (expected one of {HOLDOUT_SCHEMES})")

    if lag:
        # Pair the target at year t with the predictor's own value at
        # t - lag (the Explorer's candidate lag), keeping raw-level dtype.
        stacked = np.column_stack([target_values, predictor_values]).astype(np.float64)
        predictor_values = lag_candidates(stacked, observation_keys, lag, target_index=0)[:, 1]

    frame = _pair_frame(target_values, predictor_values, observation_keys)
    if frame.empty:
        return pd.DataFrame(columns=_METRIC_COLUMNS)

    holdout_mask = split_holdout(frame, scheme, seed)
    if not holdout_mask.any():
        return pd.DataFrame(columns=_METRIC_COLUMNS)

    train_frame = frame.loc[~holdout_mask]
    holdout_frame = frame.loc[holdout_mask]
    actual = holdout_frame["target"].to_numpy()

    results: list[tuple[str, np.ndarray]] = []

    ratios, global_ratio = _fit_ratio(train_frame)
    results.append(("ratio", _predict_ratio(holdout_frame, ratios, global_ratio)))

    fits, pooled = _fit_log_linear(train_frame)
    results.append(("log_linear", _predict_log_linear(holdout_frame, fits, pooled)))

    results.append(("carry_forward", _predict_carry_forward(frame, holdout_mask)))

    if scheme == "random":
        results.append(("linear_interpolation", _predict_linear_interpolation(frame, holdout_mask)))
    else:
        results.append(("country_trend", _predict_country_trend(frame, holdout_mask)))

    rows = [{"method": name, **_compute_metrics(actual, predicted)} for name, predicted in results]
    return pd.DataFrame(rows, columns=_METRIC_COLUMNS)


MODEL_METHODS = ("ratio", "log_linear")
BASELINE_LABEL = "Baseline (target only)"


def combine_backtests(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack several `run_backtest` outputs (one per candidate, keyed by the
    candidate's display label) into one comparison table without repeating
    the target-only baselines.

    The baselines (`carry_forward`, `linear_interpolation`, `country_trend`)
    never look at the predictor, so they are identical for every candidate
    tested against the same target under the same scheme and seed. They
    appear once, first, with `candidate` set to `BASELINE_LABEL`, followed by
    each candidate's own `ratio` and `log_linear` rows.

    Adds `beats_best_baseline_pp`: how many percentage points of MdAPE a row
    is below the best (lowest) baseline MdAPE - positive means the model does
    better than every baseline, negative means worse. NaN for the baseline
    rows themselves, and wherever either MdAPE is NaN."""
    columns = ["candidate", *_METRIC_COLUMNS, "beats_best_baseline_pp"]
    non_empty = {label: frame for label, frame in results.items() if not frame.empty}
    if not non_empty:
        return pd.DataFrame(columns=columns)

    first = next(iter(non_empty.values()))
    baselines = first.loc[~first["method"].isin(MODEL_METHODS)].copy()
    baselines.insert(0, "candidate", BASELINE_LABEL)

    model_rows = []
    for label, frame in non_empty.items():
        models = frame.loc[frame["method"].isin(MODEL_METHODS)].copy()
        models.insert(0, "candidate", label)
        model_rows.append(models)

    combined = pd.concat([baselines, *model_rows], ignore_index=True)
    best_baseline = baselines["mdape"].min(skipna=True) if len(baselines) else np.nan
    is_model = combined["candidate"] != BASELINE_LABEL
    combined["beats_best_baseline_pp"] = np.where(
        is_model, best_baseline - combined["mdape"].astype(float), np.nan
    )
    return combined[columns]
