from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faostat_corr.engine.backtest import (
    HOLDOUT_SCHEMES,
    MIN_COUNTRY_TRAINING_POINTS,
    _fit_ratio,
    _predict_ratio,
    run_backtest,
)

_AREAS = ["A", "B", "C", "D", "E"]
_YEARS = list(range(2000, 2020))  # 20 years -> 100 target cells, 10 holdout at 10%


def _observation_keys() -> list[tuple[str, int]]:
    return [(area, year) for area in _AREAS for year in _YEARS]


def _exact_multiple_fixture() -> tuple[np.ndarray, np.ndarray, list[tuple[str, int]]]:
    """target = k_i * predictor exactly, a different k_i per country, with
    predictor values that vary by both country and year so a per-country
    OLS/median isn't trivially degenerate."""
    keys = _observation_keys()
    ratios = {"A": 2.0, "B": 0.5, "C": 3.0, "D": 1.25, "E": 4.0}
    predictor = np.array(
        [100.0 + 5 * _AREAS.index(area) + (year - 2000) for area, year in keys]
    )
    target = np.array([ratios[area] * value for (area, _), value in zip(keys, predictor)])
    return target, predictor, keys


def test_exact_multiple_predictor_gives_near_zero_error_for_both_models():
    """review item B3's required test: a predictor that is an exact multiple
    of the target per country must be recovered almost exactly by both the
    ratio and log-linear models."""
    target, predictor, keys = _exact_multiple_fixture()

    result = run_backtest(target, predictor, keys, scheme="random", seed=0)

    ratio_row = result.loc[result["method"] == "ratio"].iloc[0]
    log_linear_row = result.loc[result["method"] == "log_linear"].iloc[0]

    assert ratio_row["coverage"] == 1.0
    assert ratio_row["mae"] < 1e-6
    assert ratio_row["mdape"] < 1e-6

    assert log_linear_row["coverage"] == 1.0
    assert log_linear_row["mae"] < 1e-4
    assert log_linear_row["mdape"] < 1e-4


def test_random_unrelated_predictor_does_worse_than_carry_forward_on_smooth_target():
    """review item B3's required test: a smooth (slowly-changing) target and
    a predictor with no real relationship to it - both predictor-driven
    models should do markedly worse than simply carrying the last observed
    value forward."""
    keys = _observation_keys()
    # Smooth: 1 unit per year within a country, offset between countries -
    # carry-forward's error is bounded by that 1-unit-per-year step.
    target = np.array(
        [100.0 + 10 * _AREAS.index(area) + (year - 2000) for area, year in keys]
    )
    # Deterministic "noise": unrelated to area/year in any systematic way,
    # built from a local RNG independent of the backtest's own seed.
    local_rng = np.random.default_rng(12345)
    predictor = local_rng.uniform(50.0, 150.0, size=len(keys))

    result = run_backtest(target, predictor, keys, scheme="random", seed=0)
    by_method = result.set_index("method")

    assert by_method.loc["ratio", "mae"] > by_method.loc["carry_forward", "mae"]
    assert by_method.loc["log_linear", "mae"] > by_method.loc["carry_forward", "mae"]


def test_same_seed_gives_identical_results_different_seed_can_differ():
    target, predictor, keys = _exact_multiple_fixture()

    first = run_backtest(target, predictor, keys, scheme="random", seed=7)
    second = run_backtest(target, predictor, keys, scheme="random", seed=7)
    pd.testing.assert_frame_equal(first, second)

    third = run_backtest(target, predictor, keys, scheme="random", seed=99)
    # The exact-multiple fixture makes ratio/log_linear's metrics identical
    # regardless of *which* cells are held out (every prediction is exact),
    # so determinism itself is checked on the holdout draw, not the metrics.
    from faostat_corr.engine.backtest import _pair_frame, split_holdout

    frame = _pair_frame(target, predictor, keys)
    mask_a = split_holdout(frame, "random", seed=7)
    mask_b = split_holdout(frame, "random", seed=99)
    assert not np.array_equal(mask_a, mask_b)
    assert third["method"].tolist() == first["method"].tolist()


def test_last_years_holdout_uses_each_countrys_own_final_years():
    """A country that stops reporting early must have its holdout drawn
    from *its own* last observed years, not the grid's overall last years."""
    from faostat_corr.engine.backtest import _pair_frame, split_holdout

    keys = [("A", y) for y in range(2000, 2010)] + [("B", y) for y in range(2000, 2005)]
    target = np.arange(len(keys), dtype=float)
    predictor = target.copy()

    frame = _pair_frame(target, predictor, keys)
    mask = split_holdout(frame, "last_years")

    held_out_years_a = sorted(frame.loc[mask & (frame["area"] == "A"), "year"])
    held_out_years_b = sorted(frame.loc[mask & (frame["area"] == "B"), "year"])
    assert held_out_years_a == [2007, 2008, 2009]
    assert held_out_years_b == [2002, 2003, 2004]


def test_scheme_specific_baselines_are_only_included_for_their_own_scheme():
    target, predictor, keys = _exact_multiple_fixture()

    random_result = run_backtest(target, predictor, keys, scheme="random", seed=0)
    last_years_result = run_backtest(target, predictor, keys, scheme="last_years")

    assert "linear_interpolation" in set(random_result["method"])
    assert "country_trend" not in set(random_result["method"])
    assert "carry_forward" in set(random_result["method"])

    assert "country_trend" in set(last_years_result["method"])
    assert "linear_interpolation" not in set(last_years_result["method"])
    assert "carry_forward" in set(last_years_result["method"])


def test_unknown_scheme_raises():
    target, predictor, keys = _exact_multiple_fixture()
    with pytest.raises(ValueError):
        run_backtest(target, predictor, keys, scheme="bogus")
    assert "bogus" not in HOLDOUT_SCHEMES


def test_missing_predictor_at_holdout_cell_reduces_coverage_not_crashes():
    target, predictor, keys = _exact_multiple_fixture()
    predictor = predictor.copy()
    # Blank out the predictor for one whole country - every holdout cell
    # drawn from it must show up as uncovered, not raise or silently skip.
    predictor[np.array([area for area, _ in keys]) == "E"] = np.nan

    result = run_backtest(target, predictor, keys, scheme="random", seed=0)
    ratio_row = result.loc[result["method"] == "ratio"].iloc[0]
    assert ratio_row["coverage"] < 1.0


def test_ratio_model_falls_back_to_pooled_median_below_min_country_training_points():
    """A country with fewer than MIN_COUNTRY_TRAINING_POINTS valid training
    ratios must use the pooled median, not its own (too-thin-to-trust)
    country-specific one."""
    # Country "thin" has only 2 valid training points with a ratio (5.0) far
    # from the rest of the pool; country "thick" has plenty at ratio 1.0,
    # which dominates the pooled median.
    rows = [{"area": "thick", "target": 1.0 * v, "predictor": v} for v in range(1, 11)]
    rows += [{"area": "thin", "target": 5.0 * v, "predictor": v} for v in (1, 2)]
    train_frame = pd.DataFrame(rows)
    assert (train_frame.groupby("area").size() < MIN_COUNTRY_TRAINING_POINTS).any()

    ratios, global_ratio = _fit_ratio(train_frame)

    assert "thick" in ratios
    assert ratios["thick"] == pytest.approx(1.0)
    assert "thin" not in ratios  # only 2 points - below the threshold
    assert global_ratio == pytest.approx(1.0)  # dominated by "thick"'s 10 points

    holdout = pd.DataFrame({"area": ["thin"], "predictor": [10.0]})
    predicted = _predict_ratio(holdout, ratios, global_ratio)
    # "thin"'s prediction uses the pooled fallback (1.0), not its own true
    # ratio (5.0), which is exactly the point of the threshold.
    assert predicted[0] == pytest.approx(10.0)


def test_empty_target_returns_empty_result():
    keys = _observation_keys()
    target = np.full(len(keys), np.nan)
    predictor = np.ones(len(keys))

    result = run_backtest(target, predictor, keys, scheme="random", seed=0)
    assert result.empty
    assert list(result.columns) == ["method", "mae", "mdape", "coverage"]


# --- lag and combine_backtests (v0.9.0) --------------------------------------


def test_run_backtest_lag_pairs_target_with_lagged_predictor():
    """A predictor that leads the target by exactly one year is a perfect
    ratio predictor only once it is lagged by one year."""
    keys = _observation_keys()
    leading = {(area, year): 100.0 + 7 * _AREAS.index(area) + (year - 2000) ** 1.5 for area, year in keys}
    predictor = np.array([leading[k] for k in keys])
    target = np.array([2.0 * leading.get((a, y - 1), np.nan) for a, y in keys])

    unlagged = run_backtest(target, predictor, keys, scheme="random", seed=1).set_index("method")
    lagged = run_backtest(target, predictor, keys, scheme="random", seed=1, lag=1).set_index("method")
    assert lagged.loc["ratio", "mdape"] == pytest.approx(0.0, abs=1e-9)
    assert unlagged.loc["ratio", "mdape"] > lagged.loc["ratio", "mdape"]


def test_combine_backtests_shows_baselines_once_and_scores_models():
    from faostat_corr.engine.backtest import BASELINE_LABEL, combine_backtests

    first = pd.DataFrame(
        {
            "method": ["ratio", "log_linear", "carry_forward", "linear_interpolation"],
            "mae": [1.0, 2.0, 3.0, 4.0],
            "mdape": [5.0, 12.0, 10.0, 8.0],
            "coverage": [1.0, 1.0, 1.0, 1.0],
        }
    )
    second = first.assign(mdape=[9.0, 7.0, 10.0, 8.0])
    combined = combine_backtests({"Cand A": first, "Cand B": second, "Empty": pd.DataFrame()})

    baseline_rows = combined[combined["candidate"] == BASELINE_LABEL]
    assert list(baseline_rows["method"]) == ["carry_forward", "linear_interpolation"]
    assert baseline_rows["beats_best_baseline_pp"].isna().all()
    assert list(combined["candidate"]) == [BASELINE_LABEL] * 2 + ["Cand A"] * 2 + ["Cand B"] * 2

    scores = combined.set_index(["candidate", "method"])["beats_best_baseline_pp"]
    # Best baseline MdAPE is 8.0.
    assert scores[("Cand A", "ratio")] == pytest.approx(3.0)
    assert scores[("Cand A", "log_linear")] == pytest.approx(-4.0)
    assert scores[("Cand B", "log_linear")] == pytest.approx(1.0)


def test_combine_backtests_empty_input_returns_empty_frame():
    from faostat_corr.engine.backtest import combine_backtests

    assert combine_backtests({}).empty
