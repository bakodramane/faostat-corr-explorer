from __future__ import annotations

import pandas as pd

from faostat_corr.transform.filters import (
    exclude_aggregate_areas,
    filter_by_variable_coverage,
)


def test_exclude_aggregate_areas_drops_flagged_codes():
    raw = pd.DataFrame({"Area Code": ["2", "3", "5000"], "Value": [1.0, 2.0, 3.0]})
    area_registry = pd.DataFrame(
        {"area_code": ["2", "3", "5000"], "is_aggregate": [False, False, True]}
    )

    filtered = exclude_aggregate_areas(raw, area_registry)

    assert set(filtered["Area Code"]) == {"2", "3"}


def test_exclude_aggregate_areas_is_a_noop_when_nothing_flagged():
    raw = pd.DataFrame({"Area Code": ["2", "3"], "Value": [1.0, 2.0]})
    area_registry = pd.DataFrame(
        {"area_code": ["2", "3"], "is_aggregate": [False, False]}
    )

    filtered = exclude_aggregate_areas(raw, area_registry)

    assert len(filtered) == len(raw)


def test_filter_by_variable_coverage_drops_thin_variables():
    raw = pd.DataFrame(
        [
            ("QCL", "2", "5510", "15", "2020", 2020, 100.0),
            ("QCL", "2", "5510", "15", "2021", 2021, 110.0),
            ("QCL", "3", "5510", "15", "2020", 2020, 90.0),
            ("QCL", "3", "5510", "15", "2021", 2021, 95.0),
            ("QCL", "2", "5312", "15", "2020", 2020, 50.0),
        ],
        columns=[
            "Domain Code",
            "Area Code",
            "Element Code",
            "Item Code",
            "Year Code",
            "Year",
            "Value",
        ],
    )

    # 5510 has 4/4 (area, year) combos filled -> fill rate 1.0 (kept).
    # 5312 has 1/4 -> fill rate 0.25 (dropped at threshold 0.5).
    filtered = filter_by_variable_coverage(raw, min_variable_coverage=0.5)

    assert set(filtered["Element Code"]) == {"5510"}


def test_filter_by_variable_coverage_is_a_noop_at_zero_threshold():
    raw = pd.DataFrame(
        {
            "Domain Code": ["QCL"],
            "Area Code": ["2"],
            "Element Code": ["5312"],
            "Item Code": ["15"],
            "Year": [2020],
            "Value": [50.0],
        }
    )

    filtered = filter_by_variable_coverage(raw, min_variable_coverage=0.0)

    assert len(filtered) == len(raw)
