from __future__ import annotations

import numpy as np
import pytest

from faostat_corr.engine.significance import (
    benjamini_hochberg_flags,
    fisher_z_interval,
    fisher_z_p_value,
)


def test_fisher_z_interval_matches_hand_computation():
    # Hand-computed via numpy directly: z = arctanh(0.5) = 0.549306...,
    # se = 1/sqrt(20-3) = 0.242536..., interval = tanh(z +- 1.959963984540054*se).
    r = np.array([0.5], dtype=np.float64)
    n_eff = np.array([20.0])

    lower, upper = fisher_z_interval(r, n_eff)

    assert lower[0] == pytest.approx(0.07381057440740987)
    assert upper[0] == pytest.approx(0.7717607064299188)


def test_fisher_z_interval_is_nan_below_the_n_eff_threshold():
    r = np.array([0.5, 0.5, 0.5])
    n_eff = np.array([2.0, 3.0, 4.0])  # only n_eff > 3 is valid

    lower, upper = fisher_z_interval(r, n_eff)

    assert np.isnan(lower[0]) and np.isnan(upper[0])
    assert np.isnan(lower[1]) and np.isnan(upper[1])
    assert not np.isnan(lower[2]) and not np.isnan(upper[2])


def test_fisher_z_interval_is_nan_for_nan_r():
    r = np.array([np.nan])
    n_eff = np.array([50.0])

    lower, upper = fisher_z_interval(r, n_eff)

    assert np.isnan(lower[0]) and np.isnan(upper[0])


def test_fisher_z_interval_widens_as_n_eff_shrinks():
    r = np.array([0.6, 0.6])
    n_eff = np.array([10.0, 1000.0])

    lower, upper = fisher_z_interval(r, n_eff)
    width_small_n = upper[0] - lower[0]
    width_large_n = upper[1] - lower[1]

    assert width_small_n > width_large_n


def test_fisher_z_interval_symmetric_for_opposite_sign_r():
    r = np.array([0.4, -0.4])
    n_eff = np.array([30.0, 30.0])

    lower, upper = fisher_z_interval(r, n_eff)

    assert lower[0] == pytest.approx(-upper[1])
    assert upper[0] == pytest.approx(-lower[1])


def test_fisher_z_p_value_matches_hand_computation():
    r = np.array([0.5])
    n_eff = np.array([20.0])

    p = fisher_z_p_value(r, n_eff)

    assert p[0] == pytest.approx(0.02352205451281497)


def test_fisher_z_p_value_is_nan_below_threshold_and_one_at_r_zero():
    r = np.array([0.0, 0.5])
    n_eff = np.array([50.0, 2.0])

    p = fisher_z_p_value(r, n_eff)

    assert p[0] == pytest.approx(1.0, abs=1e-9)  # r=0 -> z-stat=0 -> p=1
    assert np.isnan(p[1])  # n_eff <= 3


def test_fisher_z_p_value_decreases_as_n_eff_grows_for_fixed_r():
    r = np.array([0.3, 0.3])
    n_eff = np.array([10.0, 500.0])

    p = fisher_z_p_value(r, n_eff)

    assert p[1] < p[0]


# --- Benjamini-Hochberg ----------------------------------------------------


def test_benjamini_hochberg_matches_textbook_example():
    # Classic worked example (5 tests, q=0.05): p = [0.01, 0.02, 0.03, 0.04, 0.20].
    # Thresholds are (i/5)*0.05 = [0.01, 0.02, 0.03, 0.04, 0.05]. Every p(i)
    # equals its own threshold for i=1..4, and p(5)=0.20 > 0.05, so the
    # first four (sorted) are flagged and the fifth is not.
    p_values = np.array([0.03, 0.01, 0.20, 0.04, 0.02])

    flags = benjamini_hochberg_flags(p_values, q=0.05)

    assert list(flags) == [True, True, False, True, True]


def test_benjamini_hochberg_flags_none_when_nothing_clears_the_threshold():
    p_values = np.array([0.5, 0.6, 0.9])

    flags = benjamini_hochberg_flags(p_values, q=0.05)

    assert not flags.any()


def test_benjamini_hochberg_step_up_includes_lower_ranked_p_values_too():
    # p(3) = 0.03 clears (3/3)*0.05 = 0.05 - the step-up procedure then
    # flags p(1) and p(2) as well, even though, say, p(2) = 0.049 on its own
    # would not have cleared its own rank's threshold (2/3)*0.05 = 0.0333.
    p_values = np.array([0.001, 0.049, 0.03])

    flags = benjamini_hochberg_flags(p_values, q=0.05)

    assert flags.all()


def test_benjamini_hochberg_ignores_nan_p_values():
    p_values = np.array([0.01, np.nan, 0.5])

    flags = benjamini_hochberg_flags(p_values, q=0.05)

    # m=2 valid tests: thresholds (1/2)*0.05=0.025, (2/2)*0.05=0.05.
    # 0.01 <= 0.025 -> flagged; 0.5 > 0.05 -> not. NaN is never flagged.
    assert list(flags) == [True, False, False]
