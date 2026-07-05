from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faostat_corr.engine.correlate import masked_pearson
from faostat_corr.transform.wide import build_wide_matrix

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
]


def _domain_frame(domain_code, domain_label, element_code, item_code, rows):
    return pd.DataFrame(
        [
            [
                domain_code,
                domain_label,
                area_code,
                f"Area {area_code}",
                element_code,
                "Element",
                item_code,
                "Item",
                str(year),
                year,
                "unit",
                value,
            ]
            for area_code, year, value in rows
        ],
        columns=RAW_COLUMNS,
    )


def test_multi_domain_wide_matrix_alignment_and_cross_domain_correlation():
    # QCL covers areas 2, 3, 4; RL covers areas 2, 4, 5 - areas 2 and 4 are
    # shared, 3 and 5 are exclusive to one domain each.
    raw_qcl = _domain_frame(
        "QCL",
        "Crops",
        "5510",
        "15",
        [("2", 2000, 100.0), ("2", 2001, 200.0), ("3", 2000, 300.0), ("4", 2005, 400.0)],
    )
    raw_rl = _domain_frame(
        "RL",
        "Land",
        "5110",
        "6601",
        [("2", 2000, 10.0), ("2", 2001, 20.0), ("5", 2000, 50.0), ("4", 2005, 40.0)],
    )
    raw = pd.concat([raw_qcl, raw_rl], ignore_index=True)

    wide = build_wide_matrix(raw)

    assert set(wide.observation_keys) == {
        ("2", 2000),
        ("2", 2001),
        ("3", 2000),
        ("4", 2005),
        ("5", 2000),
    }
    qcl_var = ("QCL", "5510", "15")
    rl_var = ("RL", "5110", "6601")
    assert set(wide.variables) == {qcl_var, rl_var}

    r, n = masked_pearson(wide.values.astype(np.float32), min_overlap=1)
    qcl_idx = wide.variables.index(qcl_var)
    rl_idx = wide.variables.index(rl_var)

    # Shared (area, year) support is (2,2000), (2,2001), (4,2005): 3 points,
    # QCL values [100, 200, 400] vs RL values [10, 20, 40] - an exact
    # multiple, so r=1 over n=3, ignoring the domain-exclusive rows (3,2000)
    # and (5,2000) entirely.
    assert n[qcl_idx, rl_idx] == 3
    assert r[qcl_idx, rl_idx] == pytest.approx(1.0, abs=1e-6)
