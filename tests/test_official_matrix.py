from __future__ import annotations

import numpy as np
import pandas as pd

from faostat_corr.transform.wide import build_official_matrix, build_wide_matrix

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


def _raw(rows: list) -> pd.DataFrame:
    return pd.DataFrame(
        [
            [
                "QCL", "Crops", area_code, f"Area {area_code}", element_code, "Element",
                item_code, "Item", str(year), year, "unit", value, flag,
            ]
            for area_code, year, element_code, item_code, value, flag in rows
        ],
        columns=RAW_COLUMNS,
    )


def test_build_official_matrix_matches_value_matrix_nan_pattern():
    raw = _raw(
        [
            ("2", 2000, "5510", "15", 100.0, "A"),
            ("2", 2001, "5510", "15", 110.0, "E"),
            ("3", 2000, "5510", "15", 200.0, ""),
        ]
    )
    wide = build_wide_matrix(raw)
    official = build_official_matrix(raw, wide)

    assert official.shape == wide.values.shape
    assert np.isnan(official).sum() == np.isnan(wide.values).sum()


def test_build_official_matrix_flags_official_and_nonofficial_cells_correctly():
    raw = _raw(
        [
            ("2", 2000, "5510", "15", 100.0, "A"),  # official
            ("2", 2001, "5510", "15", 110.0, "E"),  # estimated
            ("3", 2000, "5510", "15", 200.0, ""),  # official (blank = pre-flag official)
            ("4", 2000, "5510", "15", 300.0, "X"),  # other
        ]
    )
    wide = build_wide_matrix(raw)
    official = build_official_matrix(raw, wide)

    var = ("QCL", "5510", "15")
    var_index = wide.variables.index(var)
    lookup = dict(zip(wide.observation_keys, official[:, var_index]))

    assert lookup[("2", 2000)] == 1.0
    assert lookup[("2", 2001)] == 0.0
    assert lookup[("3", 2000)] == 1.0
    assert lookup[("4", 2000)] == 0.0


def test_build_official_matrix_all_nan_when_no_flag_column():
    raw = pd.DataFrame(
        [["QCL", "Crops", "2", "Area 2", "5510", "Element", "15", "Item", "2000", 2000, "unit", 100.0]],
        columns=RAW_COLUMNS[:-1],
    )
    wide = build_wide_matrix(raw)
    official = build_official_matrix(raw, wide)

    assert np.isnan(official).all()
