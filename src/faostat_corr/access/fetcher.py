from __future__ import annotations

import logging
import time
import zipfile
from io import BytesIO

import faostat
import pandas as pd
import requests

from faostat_corr.access.auth import AuthManager

logger = logging.getLogger(__name__)

RAW_COLUMNS = [
    "Domain Code",
    "Domain",
    "Area Code",
    "Area",
    "Element Code",
    "Element",
    "Item Code",
    "Item",
    "Year Code",
    "Year",
    "Unit",
    "Value",
    "Flag",
]

SOURCES = ("auto", "api", "bulk")

# Pause between per-item requests in the chunked full-domain path, to stay
# reasonable towards the API across a build that can issue hundreds of calls.
ITEM_FETCH_DELAY_SECONDS = 0.5

# Number of transient per-item failures tolerated within one domain build
# before "auto" mode aborts the item-chunked path and falls back to bulk.
DEFAULT_TRANSIENT_FAILURE_THRESHOLD = 5

# Confirmed live on 2026-07-05 (see docs/architecture.md §6.1, §9): this
# static path 301-redirects to https://bulks-faostat.fao.org/production/
# datasets_E.json, an *unauthenticated* JSON index of every bulk-downloadable
# domain (no Bearer token needed - unlike the API path, this keeps working
# even if FAOSTAT_TOKEN/credentials are wrong or the auth service itself is
# down). Each entry has DatasetCode (matches the API's domain code, e.g.
# "QCL"), FileLocation (the exact zip URL - filenames are descriptive, e.g.
# "Production_Crops_Livestock_E_All_Data_(Normalized).zip" for QCL, *not* a
# fixed "{domain_code}_E_All_Data_(Normalized).zip" pattern, so the index
# must be consulted rather than the URL guessed), FileType ("csv"), and
# CompressionFormat ("zip"). FileRows is present but was observed to not
# always match the real file (RFN: metadata said 258233 rows, the actual
# downloaded file had 241859, matching the item-chunked API path's own count
# exactly) - so FileRows is logged only, never used for validation.
BULK_INDEX_URL = "https://fenixservices.fao.org/faostat/static/bulkdownloads/datasets_E.json"
BULK_REQUEST_TIMEOUT_SECONDS = 180


class TransientFailureThresholdExceeded(RuntimeError):
    """Raised by _fetch_domain_by_item when transient per-item failures
    (timeout, connection error, 5xx) exceed the configured threshold within
    one domain build, signalling the caller to abort the item-chunked path
    and fall back to bulk for the whole domain rather than continuing item
    by item."""


class DuplicateRowsError(ValueError):
    """Raised when a fetch (API or bulk) produced full-row duplicates.
    Previously seen only in the item-chunked path, when a List-aggregator
    item code was queried alongside its member items; kept as a check on
    every fetch path rather than assumed impossible for bulk data too."""


def fetch_domain(
    auth: AuthManager,
    domain_code: str,
    pars: dict | None = None,
    source: str = "auto",
    transient_failure_threshold: int = DEFAULT_TRANSIENT_FAILURE_THRESHOLD,
) -> tuple[pd.DataFrame, str]:
    """Fetch a FAOSTAT domain: a targeted single API pull when `pars` is
    given, otherwise a full-domain pull via `source`:

    - "auto" (default): item-chunked API pull, falling back to a whole-domain
      bulk download if transient failures (timeout, connection error, 5xx)
      exceed `transient_failure_threshold` within the build. This is the
      primary, proven route; bulk is the fallback, not a replacement for it.
    - "api": item-chunked only, no fallback.
    - "bulk": bulk download only, the API is never called.

    Returns (dataframe, source_used) so the caller can record the source
    that actually succeeded in the cache manifest.

    The FAOSTAT API returns every field as a string; `Value` and `Year` are
    coerced to numeric here rather than relying on the faostat package's
    strval=False path, which eval()s raw API strings.
    """
    if pars:
        df = _fetch_one(auth, domain_code, pars)
        df = _normalize_flag_column(df, domain_code, source="api")
        _check_no_duplicate_rows(df, domain_code, source="api")
        return df, "api"

    if source not in SOURCES:
        raise ValueError(f"Unknown source {source!r}; expected one of {SOURCES}.")

    if source == "bulk":
        df = _fetch_domain_bulk(domain_code)
        df = _normalize_flag_column(df, domain_code, source="bulk")
        _check_no_duplicate_rows(df, domain_code, source="bulk")
        return df, "bulk"

    if source == "api":
        df = _fetch_domain_by_item(auth, domain_code, transient_failure_threshold=None)
        df = _normalize_flag_column(df, domain_code, source="api")
        _check_no_duplicate_rows(df, domain_code, source="api")
        return df, "api"

    # auto
    try:
        df = _fetch_domain_by_item(
            auth, domain_code, transient_failure_threshold=transient_failure_threshold
        )
        df = _normalize_flag_column(df, domain_code, source="api")
        _check_no_duplicate_rows(df, domain_code, source="api")
        return df, "api"
    except TransientFailureThresholdExceeded as exc:
        logger.warning(
            "%s Falling back to bulk download for domain %s.", exc, domain_code
        )
        df = _fetch_domain_bulk(domain_code)
        df = _normalize_flag_column(df, domain_code, source="bulk")
        _check_no_duplicate_rows(df, domain_code, source="bulk")
        return df, "bulk"


def _check_no_duplicate_rows(df: pd.DataFrame, domain_code: str, source: str) -> None:
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count:
        raise DuplicateRowsError(
            f"{duplicate_count} duplicate row(s) found fetching domain "
            f"{domain_code!r} via {source}; refusing to cache. This "
            "previously happened when a List-aggregator item code was "
            "queried alongside its member items in the item-chunked path."
        )


def _fetch_one(auth: AuthManager, domain_code: str, pars: dict) -> pd.DataFrame:
    """A single API request for one filter.

    `show_flags=True` (review item A1): without it, the `faostat` package's
    own `get_data`/`get_data_df` never asks the API for the observation flag
    at all (confirmed by reading the installed package's source -
    `show_flags` defaults to `False` and gates a `show_flags` query
    parameter the API request otherwise omits entirely) - the flag was never
    merely dropped by `RAW_COLUMNS` on this path, it was never fetched. The
    resulting column's exact label is expected to be "Flag" (matching the
    bulk path's confirmed CSV header, and every other field label already
    relied upon to match verbatim between the two paths - Domain Code,
    Element Code, etc.), but this has not been confirmed against a live API
    response with `show_flags=True` actually set; `_normalize_flag_column`
    raises a clear error naming the columns actually present if that
    assumption turns out wrong, rather than silently mis-tagging every row.
    """
    df = auth.call(
        faostat.get_data_df,
        domain_code,
        pars=pars,
        strval=True,
        limit=-1,
        show_flags=True,
    )
    if df.empty:
        raise ValueError(f"No data returned for domain {domain_code!r}.")

    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    return df


def _normalize_flag_column(df: pd.DataFrame, domain_code: str, source: str) -> pd.DataFrame:
    """Ensure `df` has a "Flag" column, normalised to a plain string with a
    missing/blank flag (used for official values, and for older data with no
    flag recorded at all) represented as `""` - never NaN or `None` - so
    downstream code (`transform.flags.filter_by_flag`) has one representation
    to check regardless of which fetch path produced the row (review item
    A1). Raises a clear, actionable error if no "Flag"-like column is present
    at all, rather than silently proceeding without flag data - see
    `_fetch_one`'s docstring for why the API path's exact column label isn't
    fully confirmed."""
    if "Flag" not in df.columns:
        candidates = [c for c in df.columns if c.strip().lower() == "flag"]
        if candidates:
            df = df.rename(columns={candidates[0]: "Flag"})
        else:
            raise ValueError(
                f"No 'Flag' column found fetching domain {domain_code!r} via {source} "
                f"(columns present: {list(df.columns)}). Expected the observation flag "
                "under a column named 'Flag' - if the API or bulk schema has changed, "
                "update this normalisation rather than silently dropping flag data."
            )
    df = df.copy()
    # astype(object) after the string conversion: pandas 3.0's astype(str)
    # infers its own StringDtype rather than the plain object dtype every
    # other string column in this codebase uses (Area Code, Item Code, ...)
    # - forced back for consistency, not because StringDtype would be wrong.
    df["Flag"] = df["Flag"].fillna("").astype(str).str.strip().astype(object)
    return df


def _fetch_domain_by_item(
    auth: AuthManager,
    domain_code: str,
    transient_failure_threshold: int | None = DEFAULT_TRANSIENT_FAILURE_THRESHOLD,
) -> pd.DataFrame:
    """Full-domain pull, chunked one item at a time.

    A fully unfiltered request against this API returns a 500, and filtering
    to a single element across the whole domain still times out (504 after
    ~90s); filtering to a single item across the whole domain succeeds in a
    few seconds. Item is therefore the workable request grain for a full,
    unfiltered domain build. This is a client-side chunking workaround for
    the current API's per-request limits, not the bulk-download fallback in
    _fetch_domain_bulk, which remains the right fix for genuine API outage.

    Failure handling is confirmed against the live API rather than guessed:
    a genuinely empty item (e.g. QCL item 1022, or any nonexistent item code)
    was confirmed to raise *no exception at all* from the faostat package -
    faostat.get_data_df returns an empty DataFrame, and it is only our own
    df.empty check in _fetch_one that raises ValueError. That ValueError is
    therefore the exact, reliable signal for "genuinely empty item": it is
    skipped and logged, and does not count towards the fallback trigger.
    Everything else - requests.exceptions.RequestException (confirmed live:
    both a too-short timeout and an unreachable host raise
    requests.exceptions.ConnectionError, a subclass) and the builtin
    TimeoutError that faostat.faostat.__getresp__ raises explicitly for
    Cloudflare's 524 status - is transient and counts towards
    transient_failure_threshold. `transient_failure_threshold=None` (used by
    --source api) disables the trigger: failures are still logged and
    skipped, just never escalated to a fallback.
    """
    items = auth.call(faostat.get_par, domain_code, "item")

    # FAOSTAT's item codelist mixes real (leaf) items with "List" aggregator
    # codes, denoted by a trailing '>' (e.g. "1717>" = children of "Cereals,
    # primary"). Querying a List code returns its member items' rows tagged
    # under each member's own real code, i.e. the same rows a direct fetch of
    # that member already returns. Looping over these too would silently
    # duplicate most of the domain. Plain aggregate/"Total" codes (no '>',
    # e.g. "1717" itself) are genuinely distinct items and are kept.
    items = {label: code for label, code in items.items() if not code.endswith(">")}

    frames: list[pd.DataFrame] = []
    skipped: list[tuple[str, str]] = []
    transient_failures = 0
    for label, code in items.items():
        start = time.monotonic()
        try:
            item_df = _fetch_one(auth, domain_code, {"item": code})
        except ValueError as exc:
            logger.warning(
                "Skipping empty item %s (%s) in domain %s: %s", code, label, domain_code, exc
            )
            skipped.append((code, label))
            continue
        except (requests.exceptions.RequestException, TimeoutError) as exc:
            transient_failures += 1
            logger.warning(
                "Transient failure fetching item %s (%s) in domain %s "
                "(failure %d%s): %s",
                code,
                label,
                domain_code,
                transient_failures,
                f"/{transient_failure_threshold}" if transient_failure_threshold else "",
                exc,
            )
            skipped.append((code, label))
            if (
                transient_failure_threshold is not None
                and transient_failures > transient_failure_threshold
            ):
                raise TransientFailureThresholdExceeded(
                    f"{transient_failures} transient failures fetching domain "
                    f"{domain_code!r} item-by-item, exceeding the threshold of "
                    f"{transient_failure_threshold}."
                )
            continue
        except Exception as exc:  # noqa: BLE001
            # Not one of the confirmed cases above (e.g. the bare Exception
            # faostat.faostat.__getresp__ raises for a literal 500 "Index: 0,
            # Size: 0" response - not reproduced live against a genuinely
            # empty item, see investigation notes, but real per its source).
            # Treated as transient rather than assumed benign: it represents
            # an actual 5xx from the server, not a confirmed-empty result.
            transient_failures += 1
            logger.warning(
                "Unexpected failure fetching item %s (%s) in domain %s "
                "(failure %d%s): %s",
                code,
                label,
                domain_code,
                transient_failures,
                f"/{transient_failure_threshold}" if transient_failure_threshold else "",
                exc,
            )
            skipped.append((code, label))
            if (
                transient_failure_threshold is not None
                and transient_failures > transient_failure_threshold
            ):
                raise TransientFailureThresholdExceeded(
                    f"{transient_failures} transient failures fetching domain "
                    f"{domain_code!r} item-by-item, exceeding the threshold of "
                    f"{transient_failure_threshold}."
                )
            continue

        elapsed = time.monotonic() - start
        logger.info(
            "Fetched item %s (%s) in domain %s: %d rows in %.1fs",
            code,
            label,
            domain_code,
            len(item_df),
            elapsed,
        )
        frames.append(item_df)
        time.sleep(ITEM_FETCH_DELAY_SECONDS)

    if not frames:
        raise ValueError(f"No data returned for domain {domain_code!r}.")

    if skipped:
        logger.warning(
            "Domain %s build finished with %d skipped item(s): %s",
            domain_code,
            len(skipped),
            ", ".join(f"{code} ({label})" for code, label in skipped),
        )

    return pd.concat(frames, ignore_index=True)


def _bulk_file_location(domain_code: str) -> tuple[str, str]:
    """(zip URL, dataset label) for a domain, from FAOSTAT's public bulk
    index. See the BULK_INDEX_URL comment above for how this was confirmed."""
    response = requests.get(BULK_INDEX_URL, timeout=BULK_REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    datasets = response.json()["Datasets"]["Dataset"]
    for entry in datasets:
        if entry["DatasetCode"] == domain_code:
            return entry["FileLocation"], entry["DatasetName"]
    raise ValueError(
        f"No bulk-download entry found for domain {domain_code!r} in the "
        f"FAOSTAT bulk index ({BULK_INDEX_URL})."
    )


def _fetch_domain_bulk(domain_code: str) -> pd.DataFrame:
    """Whole-domain pull via FAOSTAT's public bulk-download zip, normalised
    to the exact schema the item-chunked API path produces (RAW_COLUMNS).

    Confirmed live on 2026-07-05 by downloading and parsing the real RFN
    bulk archive: each zip holds the main data CSV alongside small auxiliary
    AreaCodes/Elements/Flags/ItemCodes lookup files (ignored here); the main
    file is identified by its "(Normalized).csv" suffix, which the auxiliary
    files don't share. It is latin1-encoded and comma-separated with columns
    Area Code, Area Code (M49), Area, Item Code, Item, Element Code, Element,
    Year Code, Year, Unit, Value, Flag, Note - notably *no* Domain Code/
    Domain column (the whole file is one domain, added here from the bulk
    index) and *no* List-aggregator item codes (the normalised bulk file
    already contains only real/leaf items, unlike the API's item codelist),
    so no '>'-suffix exclusion is needed on this path. The duplicate-row
    check still runs on the result regardless, rather than assuming a flat
    file can't repeat rows. Files with other layouts (WCAD's census years,
    Indicator instead of Element, bilateral and survey tables) go through
    `_normalize_bulk_layout`; see the notes above it.

    This needs no FAOSTAT credentials at all: the bulk index and the zip
    download were both confirmed to work unauthenticated, which is what
    makes this a genuine fallback for an API/auth outage rather than a
    dependency on the very system that may have just failed.
    """
    file_location, domain_label = _bulk_file_location(domain_code)
    logger.info("Downloading bulk archive for domain %s from %s", domain_code, file_location)
    response = requests.get(file_location, timeout=BULK_REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()

    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        data_files = [name for name in archive.namelist() if name.endswith("(Normalized).csv")]
        if not data_files:
            raise ValueError(
                f"No normalised data CSV found in the bulk archive for domain "
                f"{domain_code!r} (files present: {archive.namelist()})."
            )
        with archive.open(data_files[0]) as f:
            header = pd.read_csv(f, encoding="latin1", nrows=0).columns
        # Fail on an unsupported layout before parsing a possibly large file.
        _check_bulk_layout_supported(header, domain_code)
        with archive.open(data_files[0]) as f:
            # Every column but Value as text: code columns keep leading zeros
            # and FAOSTAT's string codes ("FG0", "LCU"), whatever the layout.
            df = pd.read_csv(
                f,
                encoding="latin1",
                dtype={c: str for c in header if c != "Value"},
            )

    df = _normalize_bulk_layout(df, domain_code)
    df["Domain Code"] = domain_code
    df["Domain"] = domain_label
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df = df[RAW_COLUMNS]

    if df.empty:
        raise ValueError(f"Bulk download for domain {domain_code!r} returned no rows.")

    logger.info(
        "Bulk download for domain %s: %d rows from %s", domain_code, len(df), file_location
    )
    return df


# --- Bulk CSV layouts -------------------------------------------------------
#
# Most FAOSTAT bulk files use the standard layout described in
# `_fetch_domain_bulk` (Area / Element / Item / Year). Checked live on
# 2026-11-08 against the bulk index, 20 domains differ. The helpers below map
# the ones that are still a country-year panel onto RAW_COLUMNS and reject
# the others with a message saying why:
#
# - WCAD (World Census of Agriculture) has "Census Year" ("2002/03") and
#   "Census Year Code" ("200203") instead of Year, plus a "WCA Round" column.
#   The census year's first four digits become Year (a census run over an
#   agricultural year is dated by the year it started); Year Code keeps the
#   census year code. WCA Round is dropped: it is the ten-year programme
#   round the census belongs to, so it follows from the census year and adds
#   no dimension of its own. Keeping it in the variable would split each
#   variable by round, leaving every country one observation per variable.
#   The duplicate-key check below confirms this on the real file.
# - FA (food aid) names the area "Recipient Country"; it is used as the area.
# - Domains without Element and/or Item but with other dimension columns
#   (Indicator, Months, Source, Sex, Food Group, Currency, ...): Indicator
#   takes the Element role when there is no Element, and every remaining
#   dimension is folded into a composite Item, codes joined by "|" and labels
#   by " | ". Every value keeps its own (area, year, variable) key; nothing
#   is averaged together. Examples: TCLI -> Element = Indicator, Item = Item;
#   ET -> Item = Months; PE -> Item = Currency | Months; OEA -> Item =
#   Indicator | Source | Sex.
# - Domains that have Area, Year, Element and Item *and* another dimension
#   (CP, PP: Months; GCE, GF, GI, GLE, GN, GT, GV: Source; CAHD: Release;
#   SXS: Sex, Age group, ...) keep the standard mapping, matching the API
#   path: the extra column is not part of the variable, and a warning says
#   it gets averaged over.
# - Bilateral tables (TM, RFM, FT: Reporter/Partner; EA: Donor/Recipient)
#   and survey tables (FDIQ, HCES, HS, MDDW, RLIS: indexed by Survey, with no
#   area or year column) are not country-year panels and raise
#   UnsupportedBulkLayoutError.

# Column pairs (code, label) that hold the area, in order of preference.
_AREA_COLUMNS = (
    ("Area Code", "Area"),
    ("Recipient Country Code", "Recipient Country"),
)

# Column pairs (code, label) that hold the year, in order of preference.
_YEAR_COLUMNS = (
    ("Year Code", "Year"),
    ("Census Year Code", "Census Year"),
)

# Columns dropped on purpose (see the WCAD note above).
_DROPPED_DIMENSION_COLUMNS = frozenset({"WCA Round code", "WCA Round"})

# Code columns whose label column isn't simply the name minus " Code".
_LABEL_COLUMN_OVERRIDES = {"ISO Currency Code": "Currency"}

_BILATERAL_PREFIXES = ("Reporter Countr", "Partner Countr", "Donor")

# Placeholders for a layout with no column at all for the role.
_CONSTANT_ELEMENT = ("0", "Value")
_CONSTANT_ITEM = ("0", "All")


class UnsupportedBulkLayoutError(ValueError):
    """Raised when a domain's bulk CSV is not a country-year panel (a
    bilateral or survey table, or one missing an area or year column), so it
    can't be mapped onto RAW_COLUMNS without inventing data."""


def _check_bulk_layout_supported(columns, domain_code: str) -> None:
    """Raise UnsupportedBulkLayoutError naming the domain and the reason if
    `columns` (a bulk CSV header) is not a country-year panel."""
    columns = list(columns)
    present = set(columns)

    bilateral = [c for c in columns if c.startswith(_BILATERAL_PREFIXES)]
    if bilateral:
        raise UnsupportedBulkLayoutError(
            f"Domain {domain_code!r} is a bilateral table (columns {bilateral}): each "
            "value belongs to a pair of countries (reporter/partner or donor/recipient), "
            "not to one area, so it isn't a country-year panel and can't be correlated "
            "here."
        )

    if not any(code in present for code, _ in _AREA_COLUMNS):
        if "Survey Code" in present:
            raise UnsupportedBulkLayoutError(
                f"Domain {domain_code!r} is a survey table: rows are indexed by survey "
                "(e.g. 'Brazil - 2008-2009') with no Area or Year column, so it isn't "
                "a country-year panel and can't be correlated here."
            )
        raise UnsupportedBulkLayoutError(
            f"Domain {domain_code!r} has no area column (expected one of "
            f"{[code for code, _ in _AREA_COLUMNS]}; columns present: {columns}), so it "
            "isn't a country-year panel."
        )

    if not any(label in present for _, label in _YEAR_COLUMNS):
        raise UnsupportedBulkLayoutError(
            f"Domain {domain_code!r} has no year column (expected one of "
            f"{[label for _, label in _YEAR_COLUMNS]}; columns present: {columns}), so "
            "it isn't a country-year panel."
        )

    for col in ("Value", "Flag"):
        if col not in present:
            raise UnsupportedBulkLayoutError(
                f"Domain {domain_code!r} has no {col!r} column in its bulk file "
                f"(columns present: {columns})."
            )


def _dimension_columns(columns, area_code: str, year_code: str) -> list[tuple[str, str]]:
    """(code column, label column) for every dimension other than area and
    year, in file order. A dimension is a "<X> Code" column; alternative
    codings such as "Area Code (M49)" or "Item Code (CPC)" are skipped. A
    code column without a matching label column is its own label."""
    present = set(columns)
    dims = []
    for col in columns:
        if col in (area_code, year_code) or col in _DROPPED_DIMENSION_COLUMNS:
            continue
        if not col.endswith(" Code"):
            continue
        label = _LABEL_COLUMN_OVERRIDES.get(col, col[: -len(" Code")])
        dims.append((col, label if label in present else col))
    return dims


def _normalize_bulk_layout(df: pd.DataFrame, domain_code: str) -> pd.DataFrame:
    """Map a bulk CSV of any supported layout onto the standard Area / Year /
    Element / Item columns (see the notes above). The standard layout passes
    through unchanged apart from a blank Unit becoming "". Raises
    UnsupportedBulkLayoutError for layouts that aren't a country-year panel,
    and ValueError if a remapped layout would put two values under one
    (area, year, variable) key."""
    _check_bulk_layout_supported(df.columns, domain_code)
    columns = list(df.columns)
    present = set(columns)

    area_code, area_label = next(p for p in _AREA_COLUMNS if p[0] in present)
    year_code, year_label = next(p for p in _YEAR_COLUMNS if p[1] in present)
    dims = _dimension_columns(columns, area_code, year_code)
    dims_by_code = dict(dims)

    # A blank Unit (TCLI, PE) would otherwise make the registry label NaN.
    unit = df["Unit"].fillna("") if "Unit" in present else pd.Series("", index=df.index)

    if (
        area_code == "Area Code"
        and year_label == "Year"
        and "Element Code" in dims_by_code
        and "Item Code" in dims_by_code
    ):
        extra = [code for code, _ in dims if code not in ("Element Code", "Item Code")]
        if extra:
            # Kept as before, and as the API path does: these columns are
            # not part of the variable, so build_wide_matrix averages over
            # them. Changing that would change existing variable ids.
            logger.warning(
                "Domain %s has dimension column(s) %s beyond Element and Item; they are "
                "not part of the variable, so values that differ only by them are "
                "averaged together in the correlation matrix.",
                domain_code,
                extra,
            )
        df["Unit"] = unit
        return df

    out = pd.DataFrame(index=df.index)
    out["Area Code"] = df[area_code]
    out["Area"] = df[area_label] if area_label in present else df[area_code]

    out["Year Code"] = df[year_code] if year_code in present else df[year_label]
    if year_label == "Year":
        out["Year"] = df["Year"]
    else:
        # "2002/03" -> "2002": the year the census (agricultural) year started.
        out["Year"] = df[year_label].astype(str).str.extract(r"^(\d{4})", expand=False)

    if "Element Code" in dims_by_code:
        element = ("Element Code", dims_by_code["Element Code"])
    elif "Indicator Code" in dims_by_code:
        element = ("Indicator Code", dims_by_code["Indicator Code"])
    else:
        element = None

    # Item first, then Indicator, then the other dimensions in file order
    # (sorted() is stable).
    item_parts = sorted(
        (d for d in dims if element is None or d[0] != element[0]),
        key=lambda d: {"Item Code": 0, "Indicator Code": 1}.get(d[0], 2),
    )

    if element is None:
        out["Element Code"], out["Element"] = _CONSTANT_ELEMENT
    else:
        out["Element Code"] = df[element[0]]
        out["Element"] = df[element[1]]

    if item_parts:
        out["Item Code"] = _join_columns(df, [code for code, _ in item_parts], "|")
        out["Item"] = _join_columns(df, [label for _, label in item_parts], " | ")
    else:
        out["Item Code"], out["Item"] = _CONSTANT_ITEM

    out["Unit"] = unit
    out["Value"] = df["Value"]
    out["Flag"] = df["Flag"]

    logger.info(
        "Domain %s has a non-standard bulk layout: area=%r, year=%r, element=%r, item=%r",
        domain_code,
        area_code,
        year_label,
        element[0] if element else "(constant)",
        [code for code, _ in item_parts] or "(constant)",
    )
    _check_unique_panel_keys(out, domain_code)
    return out


def _join_columns(df: pd.DataFrame, cols: list[str], sep: str) -> pd.Series:
    joined = df[cols[0]].fillna("").astype(str)
    for col in cols[1:]:
        joined = joined + sep + df[col].fillna("").astype(str)
    return joined.astype(object)


def _check_unique_panel_keys(df: pd.DataFrame, domain_code: str) -> None:
    """A remapped layout must keep one value per (area, year, variable):
    downstream, build_wide_matrix would average duplicates silently."""
    key = ["Area Code", "Year", "Element Code", "Item Code"]
    duplicated = df.duplicated(subset=key, keep=False)
    if duplicated.any():
        example = df.loc[duplicated, key].iloc[0].to_dict()
        raise ValueError(
            f"Domain {domain_code!r}: mapping its bulk layout onto (area, year, element, "
            f"item) leaves {int(duplicated.sum())} row(s) sharing a key with another row "
            f"(e.g. {example}), so a column not mapped to a dimension still tells them "
            "apart. Refusing to cache rather than average them together."
        )
