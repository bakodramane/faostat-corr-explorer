from __future__ import annotations

import argparse
import logging

from faostat_corr.access.auth import AuthManager
from faostat_corr.access.catalogue import get_codes
from faostat_corr.access.fetcher import fetch_domain
from faostat_corr.storage.cache import save_area_registry, save_raw
from faostat_corr.storage.registry import build_area_registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build(domain: str) -> None:
    auth = AuthManager()

    logger.info("Fetching domain %s from the FAOSTAT API...", domain)
    raw = fetch_domain(auth, domain)
    path = save_raw(domain, raw)
    logger.info("Cached %d rows for %s to %s", len(raw), domain, path)

    logger.info("Fetching area codes for %s to flag aggregates...", domain)
    area_codes = get_codes(auth, domain, "area")
    area_registry = build_area_registry(area_codes)
    area_path = save_area_registry(domain, area_registry)
    logger.info(
        "Cached %d area codes for %s to %s", len(area_registry), domain, area_path
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="faostat-corr", description="FAOSTAT correlation explorer CLI"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser(
        "build", help="Fetch a domain from the FAOSTAT API and cache it as parquet."
    )
    build_parser.add_argument(
        "--domain", default="QCL", help="FAOSTAT domain code (default: QCL)"
    )

    args = parser.parse_args(argv)
    if args.command == "build":
        build(args.domain)


if __name__ == "__main__":
    main()
