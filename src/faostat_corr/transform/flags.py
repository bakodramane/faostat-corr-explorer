from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# review item A1: which of an observation's reported values are FAO's own
# official figures, versus values FAO (or a "receiving agency") produced by
# estimation, versus everything else (forecasts, breaks, external-source
# figures, and outright missing markers). Correlations computed without this
# distinction mix genuine co-movement with whatever rule FAO used to derive
# one series from another (e.g. production from area harvested and an
# assumed yield) - part of the correlation would then just be restating that
# rule, not a real relationship in the underlying data.
#
# Sourced from FAOSTAT's own published flag definitions (the "Flags" page
# linked from the FAOSTAT metadata glossary), supplied directly by the
# project's maintainer in this session - this environment's network policy
# blocks reaching FAOSTAT directly (faostatservices.fao.org,
# fenixservices.fao.org), so the definitions could not be fetched live or
# cross-checked against a live bulk download's own per-domain Flags.csv
# lookup file (access.fetcher._fetch_domain_bulk's docstring confirms that
# file exists and is currently ignored). If FAOSTAT's flag list has changed
# since, or a domain-specific Flags.csv carries a code not listed here,
# `classify_flag` falls back to "other" for anything unrecognised (logged
# once) rather than raising - an unclassified flag is safer treated as "not
# confirmed official" than silently folded into either real bucket.
#
# Per-flag classification and reasoning:
FLAG_DEFINITIONS: dict[str, str] = {
    "A": "Official figure / official value",
    "B": "Time series break",
    "E": "Estimated value",
    "F": "Forecast value",
    "I": "Value imputed by a receiving agency",
    "L": "Missing value; data exist but were not collected",
    "M": "Missing value; data cannot exist",
    "O": "Missing value",
    "P": "Provisional value",
    "Q": "Missing value; suppressed",
    "U": "Low reliability",
    "X": "Figure / value from external organization",
}

# "" (blank): used for official values in older data that predates flagging
# at all (review item A1's brief explicitly calls this out) - grouped with
# "A" rather than "other", since the absence of a flag here means "nothing
# flagged this as anything other than a normal reported figure", not "we
# don't know".
_OFFICIAL_FLAGS = {"", "A"}

# E/F/I: all three are values FAO (or, for I, a receiving agency) derived
# rather than directly observed - a forecast (F) is not yet an actual
# outcome, so it belongs with estimated/imputed rather than official, for
# the same reason the review finding cares about this distinction: a
# correlation partly reflects the derivation rule, not raw co-movement.
_ESTIMATED_OR_IMPUTED_FLAGS = {"E", "F", "I"}

# Everything else is "other" - deliberately not "official" and not
# "estimated_or_imputed", each for its own reason:
# - L/M/O/Q: all four are missing-value markers (data never collected, can't
#   exist, plain missing, or suppressed) - there is no value to classify as
#   official or estimated in the first place. These rows have a Value of
#   NaN regardless (transform.wide.build_wide_matrix already drops
#   NaN-Value rows), so filter_by_flag rarely needs to act on them directly,
#   but they are classified for completeness rather than left unhandled.
# - B (time series break): flags a definitional discontinuity in the series
#   at that observation, not the observation's own provenance - the
#   underlying value could be official, estimated, or anything else; without
#   a second, provenance-specific flag alongside it there is no way to tell,
#   so it is conservatively not counted as "official".
# - P (provisional): a real, FAO-reported figure pending revision, not a
#   derived one - arguably closer to "official" than "other". Classified
#   "other" here rather than "official" because a provisional figure is
#   explicitly still subject to change, and "official_only" (the strictest
#   filter setting) should mean "will not be revised further for this
#   reason", not "current best figure". This is the one genuinely debatable
#   call among these twelve; reconsider it against the live Flags.csv
#   lookup file once network access is available.
# - U (low reliability): a real reported figure, but explicitly flagged as
#   suspect - not classified "official" precisely because of that flag.
# - X (external organization): sourced from outside FAO entirely, so
#   whatever "official"/"estimated" means for FAO's own data doesn't
#   straightforwardly apply; conservatively "other" rather than assumed
#   equivalent to FAO's own official figures.
_OTHER_FLAGS = {"B", "L", "M", "O", "P", "Q", "U", "X"}

FLAG_CLASSES: dict[str, str] = {
    **{flag: "official" for flag in _OFFICIAL_FLAGS},
    **{flag: "estimated_or_imputed" for flag in _ESTIMATED_OR_IMPUTED_FLAGS},
    **{flag: "other" for flag in _OTHER_FLAGS},
}

DEFAULT_FLAG_CLASS = "other"

FLAG_FILTERS = ("all", "exclude_estimated", "official_only")
DEFAULT_FLAG_FILTER = "all"

_logged_unknown_flags: set[str] = set()


def classify_flag(flag: str) -> str:
    """One of "official", "estimated_or_imputed", or "other" for a single
    flag value (review item A1). An unrecognised flag classifies as "other"
    (logged once per distinct unknown value, not once per row) rather than
    raising - see the module docstring for why."""
    flag = (flag or "").strip()
    flag_class = FLAG_CLASSES.get(flag)
    if flag_class is not None:
        return flag_class
    if flag not in _logged_unknown_flags:
        _logged_unknown_flags.add(flag)
        logger.warning(
            "Unrecognised observation flag %r - classifying as %r. FAOSTAT's flag "
            "list may have changed; see transform.flags's module docstring.",
            flag,
            DEFAULT_FLAG_CLASS,
        )
    return DEFAULT_FLAG_CLASS


def filter_by_flag(raw: pd.DataFrame, flag_filter: str) -> pd.DataFrame:
    """Drop rows (cells) whose Flag falls outside the classes `flag_filter`
    keeps (review item A1) - a row filter, like exclude_aggregate_areas/
    filter_by_year_range/filter_by_area_codes, so the per-variable property
    (architecture.md §2.2) holds.

    - "all" (default): no filtering, every flag kept - backward compatible
      with a cache built before flag tracking existed.
    - "exclude_estimated": drops "estimated_or_imputed" rows, keeps
      "official" and "other" (including provisional, low-reliability, and
      external-source figures - genuinely reported values, just not FAO's
      own confirmed-final official ones).
    - "official_only": keeps only "official" rows.

    Raises a clear `KeyError` if `raw` has no "Flag" column at all and
    `flag_filter` isn't "all" - an older cache built before this column
    existed cannot honour any filter that actually discriminates by flag;
    rebuilding the cache (`faostat-corr build`) is the fix, not a silent
    no-op that would look like the filter had no effect.
    """
    if flag_filter not in FLAG_FILTERS:
        raise ValueError(f"Unknown flag_filter {flag_filter!r}; expected one of {FLAG_FILTERS}.")
    if flag_filter == "all":
        return raw
    if "Flag" not in raw.columns:
        raise KeyError(
            f"flag_filter={flag_filter!r} requires a 'Flag' column, which this cache "
            "doesn't have (it predates flag tracking). Rebuild the cache with "
            "`faostat-corr build` to pick this up, or use flag_filter='all'."
        )

    flag_class = raw["Flag"].map(classify_flag)
    if flag_filter == "official_only":
        keep = flag_class == "official"
    else:  # exclude_estimated
        keep = flag_class != "estimated_or_imputed"
    return raw.loc[keep].copy()
