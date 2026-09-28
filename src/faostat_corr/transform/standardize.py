from __future__ import annotations

import logging
import warnings

import numpy as np

from faostat_corr.transform.wide import VariableId

logger = logging.getLogger(__name__)


def standardize_columns(
    matrix: np.ndarray, variables: list[VariableId]
) -> tuple[np.ndarray, list[VariableId]]:
    """Column-wise z-score standardisation: subtract each column's global mean
    and divide by its global standard deviation (each computed from that
    column's own non-missing values), applied once upstream of both
    masked_pearson and correlate_one_vs_all so they share a single fix for
    the float32 overflow in architecture.md §4.2, rather than diverging.

    Raw FAOSTAT production levels reach 1e8-1e9; squaring values at that
    scale and multiplying two such sums-of-squares together overflows
    float32 in the n*Sxy - Sx*Sy form well before the final ratio is taken.
    Pearson r is invariant to a per-column positive affine transform, so
    standardising first leaves pairwise-complete results unchanged while
    keeping every column's *global* sums close to order one - this removes
    the overflow outright, on its own, with no float64 needed for that part.

    It narrows but does not eliminate the catastrophic cancellation in that
    same n*Sxy - Sx*Sy form: a specific pair's pairwise-complete *subset* can
    still sit far from the columns' global means this function fixes (an
    outlier-heavy transform, or just an uneven subset), and with n in the
    thousands (architecture.md §4.3) that is enough to lose the signal in
    float32 even though nothing overflows. engine.correlate.masked_pearson_cross
    accumulates its six products in float64 for exactly this remaining case
    (review item C) - a second, narrower fix layered on top of this one,
    rather than a blanket float64 upcast of the whole O(n_vars^2) result,
    which this function's own float32 output still avoids doubling.

    Zero-variance columns (including all-missing ones, whose std is NaN) have
    undefined correlation. They are dropped here and logged, rather than
    silently dividing by zero into a NaN/inf column that would otherwise
    reach the correlation engine.
    """
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        # All-missing columns are an expected input, handled below by
        # dropping them; the "empty slice" / "degrees of freedom" warnings
        # nanmean/nanstd raise for them are noise, not a signal to surface.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(matrix, axis=0)
        std = np.nanstd(matrix, axis=0)

    keep = np.isfinite(std) & (std > 0)
    if not keep.all():
        dropped = [v for v, k in zip(variables, keep) if not k]
        logger.warning(
            "Dropping %d zero-variance or all-missing column(s) before "
            "standardisation: %s",
            len(dropped),
            dropped,
        )

    standardized = (matrix[:, keep] - mean[keep]) / std[keep]
    kept_variables = [v for v, k in zip(variables, keep) if k]
    return standardized.astype(np.float32), kept_variables
