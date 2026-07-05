from __future__ import annotations

import argparse
import logging

from faostat_corr.access.auth import AuthManager
from faostat_corr.access.catalogue import get_codes
from faostat_corr.access.fetcher import (
    DEFAULT_TRANSIENT_FAILURE_THRESHOLD,
    SOURCES,
    fetch_domain,
)
from faostat_corr.engine.correlate import DEFAULT_MIN_OVERLAP
from faostat_corr.engine.topk import DEFAULT_BLOCK_SIZE, DEFAULT_TOP_K, build_topk_blocks
from faostat_corr.storage.cache import (
    is_domain_stale,
    load_area_registry_multi,
    load_raw_multi,
    save_area_registry,
    save_raw,
)
from faostat_corr.storage.correlation_store import (
    CORR_STORE_PATH,
    clear_config,
    compute_config_hash,
    has_config,
    open_store,
    write_topk_block,
)
from faostat_corr.storage.registry import build_area_registry
from faostat_corr.transform.filters import (
    DEFAULT_MIN_VARIABLE_COVERAGE,
    exclude_aggregate_areas,
    filter_by_variable_coverage,
)
from faostat_corr.transform.standardize import standardize_columns
from faostat_corr.transform.transforms import TRANSFORMS, apply_transform, rank_transform
from faostat_corr.transform.wide import build_wide_matrix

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
) -> None:
    """Build the blocked top-K correlation store from cached domains
    (architecture.md §4.1, §6.4): load -> filter -> transform -> standardise
    -> blocked top-K -> DuckDB, skipping recompute when this exact
    (scope, transform, method, thresholds) has already been built, unless
    --force is passed (e.g. after a domain refresh)."""
    config_hash = compute_config_hash(
        domains=domains,
        transform=transform,
        method=method,
        min_overlap=min_overlap,
        min_variable_coverage=min_variable_coverage,
        exclude_aggregates=exclude_aggregates,
        top_k=top_k,
    )
    conn = open_store()
    if has_config(conn, config_hash) and not force:
        logger.info(
            "Configuration %s already built (domains=%s, transform=%s, method=%s, "
            "min_overlap=%d); skipping recompute. Pass --force to rebuild.",
            config_hash,
            domains,
            transform,
            method,
            min_overlap,
        )
        return
    if force:
        clear_config(conn, config_hash)

    logger.info("Loading cached raw data for domains: %s", domains)
    raw = load_raw_multi(domains)
    if exclude_aggregates:
        raw = exclude_aggregate_areas(raw, load_area_registry_multi(domains))
    raw = filter_by_variable_coverage(raw, min_variable_coverage)

    wide = build_wide_matrix(raw)
    transformed = apply_transform(wide.values, wide.observation_keys, transform)
    if method == "spearman":
        transformed = rank_transform(transformed)
    standardized, variables = standardize_columns(transformed, wide.variables)

    logger.info(
        "Building blocked top-%d correlations over %d variables "
        "(block_size=%d, min_overlap=%d)...",
        top_k,
        len(variables),
        block_size,
        min_overlap,
    )
    rows_written = 0
    for block in build_topk_blocks(
        standardized, variables, top_k=top_k, block_size=block_size, min_overlap=min_overlap
    ):
        write_topk_block(
            conn,
            block,
            method=method,
            transform=transform,
            config_hash=config_hash,
            exclude_aggregates=exclude_aggregates,
            min_variable_coverage=min_variable_coverage,
        )
        rows_written += len(block)

    logger.info(
        "Wrote %d correlation rows to %s (config_hash=%s)",
        rows_written,
        CORR_STORE_PATH,
        config_hash,
    )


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
        "domains (default: QCL).",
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
        "several (default: QCL).",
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
        "once for a multi-domain (cross-domain) build (default: QCL).",
    )
    correlate_parser.add_argument(
        "--transform", choices=TRANSFORMS, default="growth"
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
        "--include-aggregates",
        action="store_true",
        help="Include aggregate areas (regions, income groups, World) instead "
        "of the default exclusion.",
    )
    correlate_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    correlate_parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    correlate_parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if this exact configuration was already built "
        "(e.g. after a domain refresh).",
    )

    args = parser.parse_args(argv)
    if args.command == "build":
        build(
            args.domains or ["QCL"],
            source=args.source,
            transient_failure_threshold=args.transient_failure_threshold,
        )
    elif args.command == "refresh":
        refresh(
            args.domains or ["QCL"],
            max_age_hours=args.max_age_hours,
            source=args.source,
            transient_failure_threshold=args.transient_failure_threshold,
        )
    elif args.command == "correlate":
        correlate(
            domains=args.domains or ["QCL"],
            transform=args.transform,
            method=args.method,
            min_overlap=args.min_overlap,
            min_variable_coverage=args.min_variable_coverage,
            exclude_aggregates=not args.include_aggregates,
            top_k=args.top_k,
            block_size=args.block_size,
            force=args.force,
        )


if __name__ == "__main__":
    main()
