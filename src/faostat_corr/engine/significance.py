from __future__ import annotations

import math

import numpy as np

# Review item A5: a pooled country-year `n` overstates how much independent
# information a coefficient rests on, since cells are clustered by country
# (a variable's 60 years for one country are 60 cells but nowhere near 60
# independent draws about that variable's relationship with another). Both
# functions below take n_eff - conservatively, the number of distinct
# countries in a pair's overlap (engine.correlate.count_distinct_groups_in_overlap)
# - rather than n itself, as their effective sample size.

DEFAULT_CI_LEVEL = 0.95
# Two-sided 95% critical value of the standard normal distribution
# (scipy.stats.norm.ppf(0.975), reproduced as a constant so this file has no
# SciPy dependency - see fisher_z_p_value's own docstring for why).
_CI_Z_SCORE = 1.959963984540054

# arctanh is undefined at |r| = 1; a coefficient that close is already
# suspect (an exact identity or duplicate series, most of which
# engine.relationships.classify_pair already catches) rather than a genuine
# case this clipping would misrepresent.
_MAX_ABS_R_FOR_ARCTANH = 0.999999


def _fisher_z_and_se(r: np.ndarray, n_eff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.arctanh(np.clip(r, -_MAX_ABS_R_FOR_ARCTANH, _MAX_ABS_R_FOR_ARCTANH))
        se = 1.0 / np.sqrt(n_eff - 3)
    return z, se


def fisher_z_interval(
    r: np.ndarray, n_eff: np.ndarray, level: float = DEFAULT_CI_LEVEL
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided confidence interval for r via the Fisher z-transform
    (review item A5): z = arctanh(r) is approximately normal with standard
    error 1/sqrt(n_eff - 3), so the interval is computed in z-space and
    mapped back through tanh. NaN wherever n_eff <= 3 (se undefined) or r
    itself is NaN - shown by a caller only when n_eff > 3, per the review's
    own instruction, rather than silently widening to +-1.

    Only the 95% level (the default) has its critical value precomputed;
    another level computes math.erf's inverse how fisher_z_p_value computes
    erf itself would need, which is a materially bigger lift for no use this
    project currently has - not implemented until it is.
    """
    if level != DEFAULT_CI_LEVEL:
        raise NotImplementedError(
            f"Only the {DEFAULT_CI_LEVEL:.0%} level is implemented; got {level!r}."
        )
    z, se = _fisher_z_and_se(r, n_eff)
    with np.errstate(invalid="ignore"):
        lower = np.tanh(z - _CI_Z_SCORE * se)
        upper = np.tanh(z + _CI_Z_SCORE * se)
    valid = (n_eff > 3) & ~np.isnan(r)
    return np.where(valid, lower, np.nan), np.where(valid, upper, np.nan)


def _two_sided_normal_p_value(z_stat: float) -> float:
    """P(|Z| >= |z_stat|) for a standard normal Z, via math.erf (Python's
    stdlib) rather than scipy.stats.norm.sf - this project has no SciPy
    dependency (confirmed absent; see app.plotting.recompute_r_n's own
    docstring on the same point) and a normal-theory p-value from the
    Fisher z-transform needs only the normal CDF, not a full distribution
    library. math.erf is scalar, so fisher_z_p_value below calls this once
    per candidate - negligible even at a few thousand candidates, the
    explorer's realistic scale for a single one-vs-all ranking."""
    if math.isnan(z_stat):
        return float("nan")
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z_stat) / math.sqrt(2.0))))


def fisher_z_p_value(r: np.ndarray, n_eff: np.ndarray) -> np.ndarray:
    """Two-sided p-value for the null hypothesis r = 0, from the same
    Fisher z machinery as fisher_z_interval (review item A5): under the
    null, z = arctanh(r) is approximately normal with mean 0 and standard
    error 1/sqrt(n_eff - 3), so z / se is a standard normal test statistic.
    NaN under the same conditions fisher_z_interval treats as undefined
    (n_eff <= 3, or r itself NaN)."""
    z, se = _fisher_z_and_se(r, n_eff)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_stat = z / se
    p_values = np.array([_two_sided_normal_p_value(float(zs)) for zs in z_stat])
    valid = (n_eff > 3) & ~np.isnan(r)
    return np.where(valid, p_values, np.nan)


def benjamini_hochberg_flags(p_values: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Boolean flags for which p-values are significant under the
    Benjamini-Hochberg step-up procedure at false discovery rate `q`
    (review item A5), a screening aid across the many simultaneous
    candidates a one-vs-all ranking tests, not a confirmatory result
    (README "Caveats" / architecture.md §3.5's own point about multiple
    testing).

    With m valid (non-NaN) p-values sorted ascending p(1) <= ... <= p(m),
    the largest rank i with p(i) <= (i/m)*q is found, and every p-value at
    or below that rank in sorted order is flagged - including ones whose
    own p(i) <= (i/m)*q would not individually hold, which is the point of
    the step-up procedure (a single small p-value earns its whole
    lower-ranked cohort inclusion, not just itself). NaN p-values (e.g.
    n_eff too small to compute one) are excluded from m and never flagged.
    """
    p_values = np.asarray(p_values, dtype=np.float64)
    flags = np.zeros(len(p_values), dtype=bool)

    valid = ~np.isnan(p_values)
    m = int(valid.sum())
    if m == 0:
        return flags

    valid_indices = np.flatnonzero(valid)
    order = np.argsort(p_values[valid_indices])
    sorted_p = p_values[valid_indices][order]
    thresholds = (np.arange(1, m + 1) / m) * q

    below_threshold = np.flatnonzero(sorted_p <= thresholds)
    if below_threshold.size == 0:
        return flags

    max_rank = int(below_threshold.max())
    flags[valid_indices[order[: max_rank + 1]]] = True
    return flags
