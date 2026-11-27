"""
Synthetic demo cache generator for docs/figures (review item 5.1).

This environment's network policy blocks both the FAOSTAT API and the bulk
download host (confirmed by `faostat-corr build --source bulk` failing with
a proxy 403 against fenixservices.fao.org), so real data cannot be obtained
to produce the user guide's and presentation's screenshots. This script
writes directly to the same parquet cache and manifest `storage/cache.py`
itself writes (bypassing `access/fetcher.py` entirely - there is nothing to
fetch), producing a small, plausible-looking, but entirely synthetic
country-year panel across two domains, so the dashboard has something
non-trivial to screenshot.

Every number this cache produces is illustrative, not real FAOSTAT data -
every figure and screenshot built from it must say so in its caption
(docs/figures/SOURCES.md tracks this).

Run from the repository root with the virtual environment active:

    python scripts/make_demo_data.py
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from faostat_corr.storage.cache import save_area_registry, save_raw  # noqa: E402
from faostat_corr.storage.registry import build_area_registry  # noqa: E402

RNG = np.random.default_rng(20260928)


def _stable_seed(*parts) -> int:
    """A per-series seed that is the same in every Python process. The
    built-in hash() of a string is randomised per process (PYTHONHASHSEED),
    which made this "deterministic" cache differ on every run."""
    return zlib.crc32("|".join(map(str, parts)).encode("utf-8"))

RAW_COLUMNS = [
    "Domain Code", "Domain", "Area Code", "Area", "Element Code", "Element",
    "Item Code", "Item", "Year Code", "Year", "Unit", "Value", "Flag",
]

# Real FAOSTAT country codes/names (illustrative *values* only - the codes
# and names are real so the dashboard reads naturally, exactly as the brief
# allows; the panel of production/trade figures behind them is fabricated).
COUNTRIES = [
    ("2", "Afghanistan", 0.35),
    ("3", "Albania", 0.25),
    ("4", "Algeria", 0.55),
    ("7", "Angola", 0.30),
    ("21", "Brazil", 2.60),
    ("22", "Canada", 1.20),
    ("40", "China, mainland", 3.10),
    ("59", "Egypt", 0.90),
    ("100", "India", 2.90),
    ("106", "Ethiopia", 0.70),
    ("109", "Italy", 0.80),
    ("231", "United States of America", 2.40),
]
WORLD_CODE, WORLD_LABEL = "5000", "World"

YEARS = list(range(2000, 2024))  # 24 years

# item_code, item, elements: (element_code, element, unit, base_yield_t_per_ha)
CROPS = {
    "15": ("Wheat", 2.6),
    "56": ("Maize", 3.4),
    "27": ("Rice, paddy", 3.9),
}
PRODUCTION = ("5510", "Production", "t")
AREA_HARVESTED = ("5312", "Area harvested", "ha")
YIELD = ("5419", "Yield", "hg/ha")

QCL_DOMAIN = ("QCL", "Crops and livestock products")
TCL_DOMAIN = ("TCL", "Crops and livestock products trade")
TRADE_ELEMENT = ("5910", "Export quantity", "t")


def _flag_for(area_code: str, item_code: str, year: int, rng: np.random.Generator) -> str:
    """Mostly official ("A"), the most recent two years estimated ("E") -
    the common FAOSTAT pattern where the latest year(s) of a series are
    provisional/estimated pending final national submissions - plus a small
    random sprinkle of other flags so the flag-filter screenshots have
    something to show beyond "everything is A"."""
    if year >= YEARS[-1] - 1:
        return "E"
    draw = rng.random()
    if draw < 0.03:
        return "F"
    if draw < 0.05:
        return "X"
    return "A"


def _area_harvested_series(size_factor: float, n_years: int, rng: np.random.Generator) -> np.ndarray:
    trend = np.linspace(1.0, 1.35, n_years)
    noise = rng.normal(loc=1.0, scale=0.04, size=n_years)
    return 200_000 * size_factor * trend * noise


def _build_qcl_rows() -> list[list]:
    rows: list[list] = []
    domain_code, domain_label = QCL_DOMAIN
    element_code_p, element_p, unit_p = PRODUCTION
    element_code_a, element_a, unit_a = AREA_HARVESTED
    element_code_y, element_y, unit_y = YIELD

    for item_code, (item_label, base_yield) in CROPS.items():
        for area_code, area_label, size_factor in COUNTRIES:
            rng = np.random.default_rng(_stable_seed(item_code, area_code))
            area_harvested = _area_harvested_series(size_factor, len(YEARS), rng)
            # Yield drifts gently upward (agronomic improvement) with its own
            # noise, independent of the area-harvested noise, so production
            # (= area x yield) correlates strongly with area harvested
            # without being a mechanical duplicate of it.
            yield_trend = np.linspace(1.0, 1.15, len(YEARS))
            yield_noise = rng.normal(loc=1.0, scale=0.05, size=len(YEARS))
            yield_t_ha = base_yield * yield_trend * yield_noise
            production = area_harvested * yield_t_ha

            # One deliberate outlier, for the residual-review screenshot: a
            # single implausible spike in Ethiopia's wheat production.
            if item_code == "15" and area_label == "Ethiopia":
                spike_year_index = YEARS.index(2018)
                production[spike_year_index] *= 2.6

            # A handful of genuinely missing cells (gap-coverage demo).
            missing_years = set(rng.choice(YEARS, size=2, replace=False))

            for i, year in enumerate(YEARS):
                flag = _flag_for(area_code, item_code, year, rng)
                if year not in missing_years:
                    rows.append(
                        [domain_code, domain_label, area_code, area_label, element_code_p,
                         element_p, item_code, item_label, str(year), year, unit_p,
                         round(float(production[i]), 1), flag]
                    )
                rows.append(
                    [domain_code, domain_label, area_code, area_label, element_code_a,
                     element_a, item_code, item_label, str(year), year, unit_a,
                     round(float(area_harvested[i]), 1), flag]
                )
                # Yield (review item A4's "derived from another" relationship:
                # yield = 10000 x production / area_harvested, FAOSTAT's own
                # convention, in hg/ha) - included so "relationships by
                # definition" has something real to classify and hide.
                yield_hgha = 10000.0 * production[i] / area_harvested[i]
                rows.append(
                    [domain_code, domain_label, area_code, area_label, element_code_y,
                     element_y, item_code, item_label, str(year), year, unit_y,
                     round(float(yield_hgha), 1), flag]
                )

        # World aggregate row (sum across countries) for aggregate-exclusion
        # screenshots - present but excluded by the app's default setting.
        rng = np.random.default_rng(_stable_seed(item_code, "world"))
        world_area = sum(
            _area_harvested_series(size_factor, len(YEARS), np.random.default_rng(_stable_seed(item_code, c)))
            for c, _, size_factor in COUNTRIES
        )
        for i, year in enumerate(YEARS):
            rows.append(
                [domain_code, domain_label, WORLD_CODE, WORLD_LABEL, element_code_a,
                 element_a, item_code, item_label, str(year), year, unit_a,
                 round(float(world_area[i]), 1), "A"]
            )

    return rows


def _build_tcl_rows() -> list[list]:
    """A small cross-domain trade series (wheat export quantity), correlated
    with QCL's wheat production with a lag and extra noise, so the
    cross-domain heatmap/leaderboard and the lagged-predictor screenshots
    have a genuine (if synthetic) relationship to show."""
    rows: list[list] = []
    domain_code, domain_label = TCL_DOMAIN
    element_code, element, unit = TRADE_ELEMENT
    item_code, (item_label, _) = "15", CROPS["15"]

    for area_code, area_label, size_factor in COUNTRIES:
        rng = np.random.default_rng(_stable_seed("trade", area_code))
        area_harvested = _area_harvested_series(size_factor, len(YEARS), rng)
        export_share = rng.uniform(0.05, 0.20)
        export_noise = rng.normal(loc=1.0, scale=0.15, size=len(YEARS))
        # Lagged one year against area harvested (this year's crop shipped
        # the following year) plus noise, for the "candidate lag" feature.
        lagged_area = np.concatenate([[area_harvested[0]], area_harvested[:-1]])
        export_qty = lagged_area * 2.6 * export_share * export_noise
        for i, year in enumerate(YEARS):
            flag = "X" if rng.random() < 0.3 else "A"  # trade data often external-sourced
            rows.append(
                [domain_code, domain_label, area_code, area_label, element_code, element,
                 item_code, item_label, str(year), year, unit, round(float(export_qty[i]), 1), flag]
            )
    return rows


def _area_codes_frame() -> pd.DataFrame:
    rows = [(code, label, "0") for code, label, _ in COUNTRIES]
    rows.append((WORLD_CODE, WORLD_LABEL, "+"))
    return pd.DataFrame(rows, columns=["code", "label", "aggregate_type"])


def main() -> None:
    qcl_raw = pd.DataFrame(_build_qcl_rows(), columns=RAW_COLUMNS)
    tcl_raw = pd.DataFrame(_build_tcl_rows(), columns=RAW_COLUMNS)

    import os

    os.chdir(REPO_ROOT)

    qcl_path = save_raw("QCL", qcl_raw, source="demo")
    tcl_path = save_raw("TCL", tcl_raw, source="demo")

    area_registry = build_area_registry(_area_codes_frame())
    save_area_registry("QCL", area_registry)
    save_area_registry("TCL", area_registry)

    print(f"Wrote {len(qcl_raw):,} synthetic QCL rows to {qcl_path}")
    print(f"Wrote {len(tcl_raw):,} synthetic TCL rows to {tcl_path}")
    print(
        "This is illustrative data only, generated by scripts/make_demo_data.py "
        "(numpy default_rng seed 20260928) - not real FAOSTAT data. Build the "
        "correlation store next: faostat-corr correlate --domain QCL --domain TCL"
    )


if __name__ == "__main__":
    main()
