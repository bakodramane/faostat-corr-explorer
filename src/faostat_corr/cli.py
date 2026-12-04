from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from faostat_corr.access.auth import AuthManager
from faostat_corr.access.catalogue import get_codes
from faostat_corr.access.fetcher import (
    DEFAULT_TRANSIENT_FAILURE_THRESHOLD,
    SOURCES,
    fetch_domain,
)
from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP
from faostat_corr.engine.relationships import (
    RelationshipLookup,
    build_relationship_lookup,
    classify_store_rows,
)
from faostat_corr.engine.threads import limit_blas_threads
from faostat_corr.engine.topk import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_MECHANICAL_MODE,
    DEFAULT_TOP_K,
    MECHANICAL_MODES,
    build_topk_blocks,
)
from faostat_corr.storage.cache import (
    DATA_DIR,
    DEFAULT_DOMAIN,
    data_dir_sync_warning,
    domain_manifest_entry,
    is_domain_stale,
    load_variable_labels,
    save_area_registry,
    save_raw,
)
from faostat_corr.storage.correlation_store import (
    CORR_STORE_PATH,
    clear_config,
    compute_config_hash,
    config_domains,
    export_store_to_parquet,
    get_config_data_vintage,
    has_config,
    list_configs,
    open_store,
    reclassify_config,
    write_topk_block,
)
from faostat_corr.storage.registry import build_area_registry, build_variable_labels
from faostat_corr.storage.snapshot import (
    SNAPSHOT_SHA256_ENV_VAR,
    SNAPSHOT_TOKEN_ENV_VAR,
    SNAPSHOT_URL_ENV_VAR,
    SnapshotError,
    fetch_snapshot,
    pack_snapshot,
    snapshot_setting,
)
from faostat_corr.transform.filters import (
    DEFAULT_MIN_VARIABLE_COVERAGE,
    area_codes_for_group,
    read_area_codes_csv,
)
from faostat_corr.transform.flags import DEFAULT_FLAG_FILTER, FLAG_FILTERS
from faostat_corr.transform.scope import build_scope
from faostat_corr.transform.standardize import standardize_columns
from faostat_corr.transform.transforms import (
    DEFAULT_WINSORIZE_LIMIT,
    TRANSFORMS,
    apply_transform,
    rank_transform,
    winsorize_columns,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_REFRESH_MAX_AGE_HOURS = 24.0


def build(
    domains: list[str],
    source: str = "auto",
    transient_failure_threshold: int = DEFAULT_TRANSIENT_FAILURE_THRESHOLD,
) -> None:
    auth = AuthManager()

    for domain in domains:
        logger.info("Fetching domain %s (source=%s)...", domain, source)
        try:
            raw, source_used = fetch_domain(
                auth,
                domain,
                source=source,
                transient_failure_threshold=transient_failure_threshold,
            )
        except Exception as exc:  # noqa: BLE001
            # Offline mode (architecture.md §9): if both the API and the bulk
            # path fail for a domain, report clearly and move on rather than
            # crashing the whole (possibly multi-domain) build. The existing
            # cache for this domain, if any, is untouched - save_raw is never
            # reached.
            logger.error(
                "Could not fetch domain %s (source=%s): %s. Leaving its existing "
                "cache (if any) untouched; check connectivity to the FAOSTAT API "
                "and to the bulk-download host, then retry.",
                domain,
                source,
                exc,
            )
            continue

        path = save_raw(domain, raw, source=source_used)
        logger.info(
            "Cached %d rows for %s to %s (source=%s)", len(raw), domain, path, source_used
        )

        try:
            logger.info("Fetching area codes for %s to flag aggregates...", domain)
            area_codes = get_codes(auth, domain, "area")
            area_registry = build_area_registry(area_codes)
            area_path = save_area_registry(domain, area_registry)
            logger.info(
                "Cached %d area codes for %s to %s", len(area_registry), domain, area_path
            )
        except Exception as exc:  # noqa: BLE001
            # The area registry has no bulk fallback of its own (it always
            # needs the authenticated API) - if that's down, the raw data
            # fetched above (possibly via bulk) is still cached; only the
            # area registry step is skipped, leaving any existing one as-is.
            logger.error(
                "Could not refresh the area registry for %s: %s. Raw data was "
                "still cached; the existing area registry (if any) is untouched.",
                domain,
                exc,
            )


def refresh(
    domains: list[str],
    max_age_hours: float = DEFAULT_REFRESH_MAX_AGE_HOURS,
    source: str = "auto",
    transient_failure_threshold: int = DEFAULT_TRANSIENT_FAILURE_THRESHOLD,
) -> None:
    """Incremental refresh (architecture.md §9): re-pull only domains whose
    manifest entry is older than max_age_hours (or missing entirely),
    skipping domains that are still fresh."""
    stale = [d for d in domains if is_domain_stale(d, max_age_hours)]
    fresh = [d for d in domains if d not in stale]

    if fresh:
        logger.info(
            "Skipping %d fresh domain(s) (pulled within %.1fh): %s",
            len(fresh),
            max_age_hours,
            fresh,
        )
    if not stale:
        logger.info("Nothing to refresh; all domains are fresh.")
        return

    logger.info("Refreshing %d stale domain(s): %s", len(stale), stale)
    build(stale, source=source, transient_failure_threshold=transient_failure_threshold)


def _data_vintage(domains: list[str]) -> str:
    """JSON-encoded {domain: pulled_at (or None if never built)} for a
    build's scope, from the cache manifest - a build's own record of *which*
    pull of each domain it was computed from, so a later run can tell
    whether the cache has moved on since (review item C)."""
    vintage = {domain: (domain_manifest_entry(domain) or {}).get("pulled_at") for domain in domains}
    return json.dumps(vintage, sort_keys=True)


def _package_version() -> str:
    try:
        return version("faostat-corr-explorer")
    except PackageNotFoundError:
        # An editable/unpackaged checkout (e.g. run straight from source
        # without `pip install -e .`) has no distribution metadata to read;
        # recorded as such rather than raising, since a missing version
        # string shouldn't block a build the way a missing FAOSTAT
        # credential would.
        return "unknown"


def correlate(
    domains: list[str],
    transform: str,
    method: str,
    min_overlap: int,
    min_variable_coverage: float,
    exclude_aggregates: bool,
    top_k: int,
    block_size: int,
    force: bool,
    winsorize: float = DEFAULT_WINSORIZE_LIMIT,
    mechanical: str = DEFAULT_MECHANICAL_MODE,
    year_from: int | None = None,
    year_to: int | None = None,
    area_codes: list[str] | None = None,
    flag_filter: str = DEFAULT_FLAG_FILTER,
    threads: int | None = None,
) -> None:
    """Build the blocked top-K correlation store from cached domains
    (architecture.md §4.1, §6.4): load -> filter -> transform -> winsorize
    -> standardise -> blocked top-K -> DuckDB, skipping recompute when this
    exact (scope, transform, method, thresholds) has already been built,
    unless --force is passed (e.g. after a domain refresh).

    year_from/year_to/area_codes (review item B4) narrow the (area, year)
    grid before anything else - a region, country-group, or year-window
    scope - and are part of config_hash like every other setting that
    changes the coefficients a build produces.

    flag_filter (review item A1) narrows the same grid by observation
    provenance (official/estimated-or-imputed/other) rather than by area or
    year; it is applied after aggregate exclusion (which operates on Area
    Code, not Flag) and before the coverage filter, so a row a flag_filter
    drops also correctly counts against variable coverage.

    threads caps the BLAS threads used by the matrix products (see
    engine.threads); None means the default, 0 the library's own. It
    changes speed only, never a coefficient, so it isn't part of
    config_hash."""
    config_hash = compute_config_hash(
        domains=domains,
        transform=transform,
        method=method,
        min_overlap=min_overlap,
        min_variable_coverage=min_variable_coverage,
        exclude_aggregates=exclude_aggregates,
        top_k=top_k,
        winsorize=winsorize,
        mechanical=mechanical,
        year_from=year_from,
        year_to=year_to,
        area_codes=area_codes,
        flag_filter=flag_filter,
    )
    data_vintage = _data_vintage(domains)
    conn = open_store()
    if has_config(conn, config_hash) and not force:
        stored_vintage = get_config_data_vintage(conn, config_hash)
        if stored_vintage is None:
            # Predates data_vintage tracking (pre-v0.2.0): staleness can't be
            # checked, so this keeps the old behaviour - skip, as a v0.1.x
            # build always did - rather than force an unrequested rebuild.
            logger.info(
                "Configuration %s already built (domains=%s, transform=%s, method=%s, "
                "min_overlap=%d); data vintage predates tracking, so staleness can't "
                "be checked. Skipping recompute. Pass --force to rebuild.",
                config_hash,
                domains,
                transform,
                method,
                min_overlap,
            )
            return
        if stored_vintage == data_vintage:
            logger.info(
                "Configuration %s already built (domains=%s, transform=%s, method=%s, "
                "min_overlap=%d) from the current cache; skipping recompute. Pass "
                "--force to rebuild anyway.",
                config_hash,
                domains,
                transform,
                method,
                min_overlap,
            )
            return
        # The finding this fixes (review item C): a `refresh` moves the
        # cache manifest on, but a stored config's has_config match would
        # otherwise keep serving results computed from the old pull until
        # someone remembers --force. Comparing vintages here means that
        # never has to be remembered.
        logger.info(
            "Configuration %s was last built from an older cache pull "
            "(stored vintage %s, current cache vintage %s); rebuilding rather "
            "than serving a stale result.",
            config_hash,
            stored_vintage,
            data_vintage,
        )
        clear_config(conn, config_hash)
    elif force:
        clear_config(conn, config_hash)

    logger.info("Loading cached raw data for domains (one at a time): %s", domains)
    scope = build_scope(
        domains,
        exclude_aggregates=exclude_aggregates,
        min_variable_coverage=min_variable_coverage,
        year_from=year_from,
        year_to=year_to,
        area_codes=area_codes,
        flag_filter=flag_filter,
        with_registry=True,
    )

    # Built from this same build's own raw data (review item A4), so the
    # classifier's item/element labels always match whatever this scope's
    # domains actually call things, rather than a table maintained
    # separately from the data it describes.
    relationship_lookup = build_relationship_lookup(scope.registry)

    wide = scope.wide
    del scope
    logger.info(
        "Wide matrix: %d country-years x %d variables (%.1f GB).",
        wide.values.shape[0],
        wide.values.shape[1],
        wide.values.nbytes / 1e9,
    )
    transformed = apply_transform(wide.values, wide.observation_keys, transform)
    transformed = winsorize_columns(transformed, winsorize)
    if method == "spearman":
        transformed = rank_transform(transformed)
    standardized, variables = standardize_columns(transformed, wide.variables)

    package_version = _package_version()
    built_at = datetime.now(timezone.utc).isoformat()
    applied_threads = limit_blas_threads(threads)
    if applied_threads:
        logger.info("Using %d BLAS threads (set --threads to change).", applied_threads)

    logger.info(
        "Building blocked top-%d correlations over %d variables "
        "(block_size=%d, min_overlap=%d, winsorize=%g, mechanical=%s)...",
        top_k,
        len(variables),
        block_size,
        min_overlap,
        winsorize,
        mechanical,
    )
    rows_written = 0
    for block in build_topk_blocks(
        standardized,
        variables,
        top_k=top_k,
        block_size=block_size,
        min_overlap=min_overlap,
        mechanical=mechanical,
        relationship_lookup=relationship_lookup,
    ):
        write_topk_block(
            conn,
            block,
            method=method,
            transform=transform,
            config_hash=config_hash,
            exclude_aggregates=exclude_aggregates,
            min_variable_coverage=min_variable_coverage,
            winsorize=winsorize,
            data_vintage=data_vintage,
            package_version=package_version,
            built_at=built_at,
            mechanical=mechanical,
            year_from=year_from,
            year_to=year_to,
            area_codes=area_codes,
            flag_filter=flag_filter,
        )
        rows_written += len(block)

    logger.info(
        "Wrote %d correlation rows to %s (config_hash=%s)",
        rows_written,
        CORR_STORE_PATH,
        config_hash,
    )


def export_store(out: str, config_hash: str | None = None) -> None:
    """Write the correlation store - optionally narrowed to one
    `--config-hash` - to a parquet file at `out` (review item B7), for
    analysis outside the app entirely; see docs/r_example.R for reading it
    from R with the `arrow` package."""
    conn = open_store()
    count = export_store_to_parquet(conn, Path(out), config_hash=config_hash)
    suffix = f" (config_hash={config_hash})" if config_hash else ""
    logger.info("Wrote %d correlation row(s) to %s%s", count, out, suffix)


def build_label_lookup(domains: list[str]) -> RelationshipLookup:
    """A relationship lookup over `domains`, from the label columns of each
    domain's cache. A domain with no cache is skipped with a warning; its
    pairs can then only be flagged by the near-identical rule."""
    frames = []
    for domain in domains:
        try:
            frames.append(build_variable_labels(load_variable_labels(domain)))
        except FileNotFoundError:
            logger.warning(
                "No cache for domain %s: its pairs are checked by |r| only. "
                "Run `faostat-corr build --domain %s` to check them by label too.",
                domain,
                domain,
            )
    columns = ["variable_id", "domain_code", "item_code", "item", "element"]
    registry = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    return build_relationship_lookup(registry[columns])


def reclassify(
    config_hash: str | None = None, replace: bool = False, dry_run: bool = False
) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Apply the current relationship rules (engine.relationships) to the
    pairs already in the correlation store, without recomputing any
    correlation: each configuration's `relationship` column is rewritten
    from the labels of the domains it was built from. Exports and any
    query of the store then carry the current classes.

    This relabels stored pairs only. In an `--mechanical exclude` build,
    pairs the older rules missed still occupy top-K slots that informative
    pairs would otherwise fill; only `correlate --force` refills them.
    Returns {config_hash: (class counts before, class counts after)}."""
    conn = open_store()
    configs = list_configs(conn)["config_hash"].tolist()
    if config_hash is not None:
        if config_hash not in configs:
            raise ValueError(f"No configuration {config_hash!r} in {CORR_STORE_PATH}.")
        configs = [config_hash]
    results = {}
    for current in configs:
        domains = config_domains(conn, current)
        lookup = build_label_lookup(domains)
        before, after = reclassify_config(
            conn,
            current,
            lambda rows: classify_store_rows(rows, lookup),
            replace=replace,
            dry_run=dry_run,
        )
        results[current] = (before, after)
        logger.info(
            "%s %s (%d domains): %s",
            "Would reclassify" if dry_run else "Reclassified",
            current,
            len(domains),
            ", ".join(
                f"{name} {int(before.get(name, 0)):,} -> {int(after.get(name, 0)):,}"
                for name in sorted(set(before.index) | set(after.index))
            ),
        )
    conn.close()
    if not configs:
        logger.info("The correlation store at %s holds no configurations.", CORR_STORE_PATH)
    return results


def pack_snapshot_command(out: str) -> None:
    """Zip the cache and correlation store for a hosted dashboard
    (docs/deployment.md)."""
    path, checksum = pack_snapshot(Path(out))
    size_mb = path.stat().st_size / 1e6
    logger.info("Wrote %s (%.1f MB), SHA-256 %s", path, size_mb, checksum)
    logger.info("Checksum also saved to %s.sha256", path)


def fetch_snapshot_command(url: str | None, sha256: str | None, force: bool) -> None:
    """Download and unpack a snapshot made by pack-snapshot into the data
    directory, falling back to the FAOSTAT_CORR_DATA_* environment
    variables for the URL and checksum."""
    url = url or snapshot_setting(SNAPSHOT_URL_ENV_VAR)
    if not url:
        raise SnapshotError(f"Give --url or set {SNAPSHOT_URL_ENV_VAR}.")
    sha256 = sha256 or snapshot_setting(SNAPSHOT_SHA256_ENV_VAR)
    fetched = fetch_snapshot(url, sha256=sha256, token=snapshot_setting(SNAPSHOT_TOKEN_ENV_VAR), force=force)
    if fetched:
        logger.info("Snapshot unpacked into %s", DATA_DIR.resolve())
    else:
        logger.info("%s already holds a cache; pass --force to replace it.", DATA_DIR.resolve())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="faostat-corr", description="FAOSTAT correlation explorer CLI"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser(
        "build", help="Fetch one or more domains from the FAOSTAT API and cache them as parquet."
    )
    build_parser.add_argument(
        "--domain",
        action="append",
        dest="domains",
        help="FAOSTAT domain code; pass --domain more than once for multiple "
        f"domains (default: {DEFAULT_DOMAIN}).",
    )
    build_parser.add_argument(
        "--source",
        choices=SOURCES,
        default="auto",
        help="'auto' (default): item-chunked API with fallback to bulk "
        "download after repeated transient failures. 'api': item-chunked "
        "only, no fallback. 'bulk': bulk download only, skips the API "
        "entirely.",
    )
    build_parser.add_argument(
        "--transient-failure-threshold",
        type=int,
        default=DEFAULT_TRANSIENT_FAILURE_THRESHOLD,
        help="Number of transient per-item failures (timeout, connection "
        "error, 5xx) tolerated within one domain before 'auto' falls back "
        "to bulk (default: %(default)s). Ignored for --source api/bulk.",
    )

    refresh_parser = subparsers.add_parser(
        "refresh",
        help="Incrementally re-pull only domains whose cache is older than "
        "--max-age-hours.",
    )
    refresh_parser.add_argument(
        "--domain",
        action="append",
        dest="domains",
        help="Domain code to consider for refresh; pass more than once for "
        f"several (default: {DEFAULT_DOMAIN}).",
    )
    refresh_parser.add_argument(
        "--max-age-hours",
        type=float,
        default=DEFAULT_REFRESH_MAX_AGE_HOURS,
        help="Re-pull a domain if its last successful pull is older than "
        "this many hours (default: %(default)s).",
    )
    refresh_parser.add_argument("--source", choices=SOURCES, default="auto")
    refresh_parser.add_argument(
        "--transient-failure-threshold", type=int, default=DEFAULT_TRANSIENT_FAILURE_THRESHOLD
    )

    correlate_parser = subparsers.add_parser(
        "correlate",
        help="Build the blocked top-K correlation store from cached domain(s).",
    )
    correlate_parser.add_argument(
        "--domain",
        action="append",
        dest="domains",
        help="Cached FAOSTAT domain code to include in scope; pass more than "
        f"once for a multi-domain (cross-domain) build (default: {DEFAULT_DOMAIN}).",
    )
    correlate_parser.add_argument(
        # "logdiff" (review item A2) is the default rather than "growth": a
        # log difference is symmetric and bounded, where growth's ratio can
        # reach several thousand percent at a small prior-year base and then
        # dominate a column's variance after standardisation. "growth" stays
        # available for anyone who wants it, or who is comparing against an
        # older (pre-0.2.0) build.
        "--transform", choices=TRANSFORMS, default="logdiff"
    )
    correlate_parser.add_argument(
        "--method", choices=("pearson", "spearman"), default="pearson"
    )
    correlate_parser.add_argument(
        "--min-overlap", type=int, default=DEFAULT_MIN_OVERLAP
    )
    correlate_parser.add_argument(
        "--min-variable-coverage", type=float, default=DEFAULT_MIN_VARIABLE_COVERAGE
    )
    correlate_parser.add_argument(
        "--winsorize",
        type=float,
        default=DEFAULT_WINSORIZE_LIMIT,
        help="Clip each transformed column at its own [limit, 1-limit] "
        "quantiles before correlating, to bound the influence of a single "
        "extreme cell (default: %(default)s). 0 disables winsorisation.",
    )
    correlate_parser.add_argument(
        "--include-aggregates",
        action="store_true",
        help="Include aggregate areas (regions, income groups, World) instead "
        "of the default exclusion.",
    )
    correlate_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    correlate_parser.add_argument(
        "--block-size",
        type=int,
        default=DEFAULT_BLOCK_SIZE,
        help="Source variables per block (default: %(default)s). Peak memory "
        "grows with block size x number of variables; halve it if a very "
        "wide build runs short of RAM.",
    )
    correlate_parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="BLAS threads for the matrix products (default: half the "
        "logical CPUs, or FAOSTAT_CORR_THREADS if set; 0 leaves the "
        "library's own default). Speed only - results are unchanged.",
    )
    correlate_parser.add_argument(
        "--mechanical",
        choices=MECHANICAL_MODES,
        default=DEFAULT_MECHANICAL_MODE,
        help="How to handle a pair related by construction (two elements of "
        "one item defined from each other, the same item across domains, an "
        "aggregate and its component or by-product, a domain derived from "
        "another, or |r| >= 0.999 - see engine/relationships.py): 'exclude' "
        "(default) drops it from top-K "
        "entirely, so an informative pair can take its slot instead; 'tag' "
        "keeps it, ranked as normal, with its class recorded in the stored "
        "'relationship' column.",
    )
    correlate_parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if this exact configuration was already built "
        "(e.g. after a domain refresh).",
    )
    correlate_parser.add_argument(
        "--year-from",
        type=int,
        default=None,
        help="Restrict to observations in this year or later (review item "
        "B4). Note: logdiff/growth/diff still lose the window's first year, "
        "since they need a prior year to difference against.",
    )
    correlate_parser.add_argument(
        "--year-to",
        type=int,
        default=None,
        help="Restrict to observations in this year or earlier (review item B4).",
    )
    correlate_parser.add_argument(
        "--areas-file",
        default=None,
        help="Path to a CSV of area codes (a column named 'Area Code', or a "
        "bare single-column list) to restrict the build to a custom set of "
        "areas (review item B4) - e.g. a region or country group exported "
        "from elsewhere. Mutually exclusive with --area-group/--area-group-file.",
    )
    correlate_parser.add_argument(
        "--area-group-file",
        default=None,
        help="Path to a FAOSTAT Country-Group CSV ('Country Group Code', "
        "'Country Group', 'Country Code' columns - the file FAO publishes "
        "region/income-group/special-group membership under) - used with "
        "--area-group to resolve a named region or group to its member area "
        "codes (review item B4). Mutually exclusive with --areas-file.",
    )
    correlate_parser.add_argument(
        "--area-group",
        default=None,
        help="A group code or name (e.g. 'Africa' or '5100') to look up in "
        "--area-group-file and scope the build to its member areas.",
    )
    correlate_parser.add_argument(
        "--flag-filter",
        choices=FLAG_FILTERS,
        default=DEFAULT_FLAG_FILTER,
        help="Restrict cells by observation flag (review item A1): 'all' "
        "(default) keeps every cell; 'exclude_estimated' drops "
        "estimated/forecast/imputed cells; 'official_only' keeps only "
        "official (or unflagged pre-flag-era) cells. Requires a cache built "
        "with flag tracking (faostat-corr build) for anything but 'all'.",
    )

    export_store_parser = subparsers.add_parser(
        "export-store",
        help="Write the correlation store to a parquet file, for analysis "
        "outside the app (e.g. from R - see docs/r_example.R).",
    )
    export_store_parser.add_argument(
        "--out", required=True, help="Destination parquet file path."
    )
    export_store_parser.add_argument(
        "--config-hash",
        default=None,
        help="Export only this configuration's rows (default: the whole store).",
    )

    reclassify_parser = subparsers.add_parser(
        "reclassify",
        help="Apply the current 'related by definition' rules to the pairs already in the "
        "correlation store, without recomputing correlations. Stop the dashboard first.",
    )
    reclassify_parser.add_argument(
        "--config-hash",
        default=None,
        help="Reclassify only this configuration (default: every configuration in the store).",
    )
    reclassify_parser.add_argument(
        "--replace",
        action="store_true",
        help="Write the current rules' answer as is, even where it un-flags a pair the store "
        "recorded as related (default: keep stored flags).",
    )
    reclassify_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the class counts before and after without writing anything.",
    )

    pack_parser = subparsers.add_parser(
        "pack-snapshot",
        help="Zip the cache and correlation store into one file for a hosted dashboard "
        "(see docs/deployment.md). Stop the dashboard first.",
    )
    pack_parser.add_argument(
        "--out", required=True, help="Destination .zip path (a .sha256 file is written beside it)."
    )

    fetch_parser = subparsers.add_parser(
        "fetch-snapshot",
        help="Download (https) or copy (local path) a snapshot made by pack-snapshot into the data directory.",
    )
    fetch_parser.add_argument(
        "--url", default=None, help=f"Snapshot URL or local path (default: ${SNAPSHOT_URL_ENV_VAR})."
    )
    fetch_parser.add_argument(
        "--sha256", default=None, help=f"Expected SHA-256 of the zip (default: ${SNAPSHOT_SHA256_ENV_VAR})."
    )
    fetch_parser.add_argument(
        "--force", action="store_true", help="Replace files even if the data directory already holds a cache."
    )

    args = parser.parse_args(argv)
    if args.command in ("build", "refresh", "correlate"):
        sync_warning = data_dir_sync_warning()
        if sync_warning:
            logger.warning(sync_warning)
    if args.command == "build":
        build(
            args.domains or [DEFAULT_DOMAIN],
            source=args.source,
            transient_failure_threshold=args.transient_failure_threshold,
        )
    elif args.command == "refresh":
        refresh(
            args.domains or [DEFAULT_DOMAIN],
            max_age_hours=args.max_age_hours,
            source=args.source,
            transient_failure_threshold=args.transient_failure_threshold,
        )
    elif args.command == "correlate":
        if args.areas_file and (args.area_group or args.area_group_file):
            parser.error("--areas-file is mutually exclusive with --area-group/--area-group-file.")
        if bool(args.area_group) != bool(args.area_group_file):
            parser.error("--area-group and --area-group-file must be given together.")
        if args.areas_file:
            area_codes = read_area_codes_csv(args.areas_file)
        elif args.area_group:
            area_codes = area_codes_for_group(args.area_group_file, args.area_group)
        else:
            area_codes = None
        correlate(
            domains=args.domains or [DEFAULT_DOMAIN],
            transform=args.transform,
            method=args.method,
            min_overlap=args.min_overlap,
            min_variable_coverage=args.min_variable_coverage,
            exclude_aggregates=not args.include_aggregates,
            top_k=args.top_k,
            block_size=args.block_size,
            force=args.force,
            winsorize=args.winsorize,
            mechanical=args.mechanical,
            year_from=args.year_from,
            year_to=args.year_to,
            area_codes=area_codes,
            flag_filter=args.flag_filter,
            threads=args.threads,
        )
    elif args.command == "export-store":
        export_store(out=args.out, config_hash=args.config_hash)
    elif args.command == "reclassify":
        try:
            reclassify(config_hash=args.config_hash, replace=args.replace, dry_run=args.dry_run)
        except ValueError as exc:
            logger.error("%s", exc)
            raise SystemExit(1) from exc
    elif args.command in ("pack-snapshot", "fetch-snapshot"):
        try:
            if args.command == "pack-snapshot":
                pack_snapshot_command(args.out)
            else:
                fetch_snapshot_command(args.url, args.sha256, args.force)
        except SnapshotError as exc:
            logger.error("%s", exc)
            raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
