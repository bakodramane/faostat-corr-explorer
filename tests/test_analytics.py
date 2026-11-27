"""v0.9.0 milestone 3: candidate filters, transform robustness, backtest
comparison chart, and cache status helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from faostat_corr.app.components import (
    SIGN_OPTIONS,
    active_filter_summary,
    cache_status_table,
    domain_has_flags,
    filter_candidates,
)
from faostat_corr.app.plotting import (
    backtest_comparison_chart,
    recompute_r_n,
    scatter_dataframe,
    transform_robustness_chart,
)
from faostat_corr.app.rebuild import (
    ROBUSTNESS_TRANSFORMS,
    rebuild_pair_series,
    robustness_note,
    transform_robustness_table,
)
from faostat_corr.engine.backtest import BASELINE_LABEL
from faostat_corr.storage.cache import save_area_registry, save_raw
from faostat_corr.storage.registry import build_area_registry

A = ("QCL", "5510", "15")
B = ("QCL", "5510", "56")


def _ranked() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "variable_id": [("QCL", "1", "1"), ("TCL", "2", "2"), ("QCL", "3", "3"), ("PP", "4", "4")],
            "label": ["[QCL] Wheat", "[TCL] Wheat imports", "[QCL] Maize", "[PP] Fertilizer price"],
            "r": [0.9, -0.6, 0.3, -0.2],
            "bh_significant": [True, True, False, None],
            "gap_fill_share": [0.9, 0.4, np.nan, 0.7],
            "official_share": [0.8, 0.95, 0.5, np.nan],
        }
    )


def test_filter_candidates_each_filter():
    ranked = _ranked()
    assert list(filter_candidates(ranked)["label"]) == list(ranked["label"])
    assert list(filter_candidates(ranked, domains=["TCL", "PP"])["r"]) == [-0.6, -0.2]
    assert list(filter_candidates(ranked, search="WHEAT")["r"]) == [0.9, -0.6]
    assert list(filter_candidates(ranked, sign=SIGN_OPTIONS[1])["r"]) == [0.9, 0.3]
    assert list(filter_candidates(ranked, sign=SIGN_OPTIONS[2])["r"]) == [-0.6, -0.2]
    assert list(filter_candidates(ranked, significant_only=True)["r"]) == [0.9, -0.6]
    assert list(filter_candidates(ranked, min_gap_fill=0.5)["r"]) == [0.9, -0.2]
    assert list(filter_candidates(ranked, min_official=0.9)["r"]) == [-0.6]
    combined = filter_candidates(ranked, domains=["QCL", "TCL"], sign=SIGN_OPTIONS[2])
    assert list(combined.index) == [0]  # index reset for row-selection mapping


def test_active_filter_summary_lists_only_non_defaults():
    assert active_filter_summary(domains=None, search="", sign="All", significant_only=False) == {}
    summary = active_filter_summary(
        domains=["TCL"], search="wheat", sign=SIGN_OPTIONS[1], significant_only=True, min_gap_fill=0.5,
        min_official=0.25,
    )
    assert summary == {
        "candidate domains": "TCL",
        "candidate search": "wheat",
        "sign": SIGN_OPTIONS[1],
        "FDR < 5% only": "yes",
        "min gap fill": "50%",
        "min official share": "25%",
    }


def _patch_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr("faostat_corr.storage.cache.DATA_DIR", data_dir)
    monkeypatch.setattr("faostat_corr.storage.cache.RAW_DIR", data_dir / "raw")
    monkeypatch.setattr("faostat_corr.storage.cache.REGISTRY_DIR", data_dir / "registry")
    monkeypatch.setattr("faostat_corr.storage.cache.MANIFEST_PATH", data_dir / "manifest.json")


def _trending_raw(with_flags: bool = True) -> pd.DataFrame:
    """Two series that share a strong upward trend and country size but whose
    year-on-year changes are independent noise - a classic levels artefact."""
    rng = np.random.default_rng(7)
    rows = []
    for k, area in enumerate(["2", "3", "4", "5", "6", "7"]):
        size = 10 ** (2 + k * 0.3)
        level_a = level_b = size
        for year in range(2000, 2020):
            level_a *= 1.05 * np.exp(rng.normal(scale=0.05))
            level_b *= 1.05 * np.exp(rng.normal(scale=0.05))
            for item, value in (("15", level_a), ("56", level_b * 2.0)):
                rows.append(
                    {
                        "Domain Code": "QCL", "Domain": "Crops", "Area Code": area, "Area": f"Country {area}",
                        "Element Code": "5510", "Element": "Production", "Item Code": item, "Item": item,
                        "Year Code": str(year), "Year": year, "Unit": "t", "Value": float(value), "Flag": "A",
                    }
                )
    df = pd.DataFrame(rows)
    return df if with_flags else df.drop(columns="Flag")


def _seed(monkeypatch, tmp_path, with_flags: bool = True):
    _patch_data_dir(monkeypatch, tmp_path)
    save_raw("QCL", _trending_raw(with_flags), source="api")
    registry = pd.DataFrame({"code": ["2", "3", "4", "5", "6", "7"], "label": ["x"] * 6, "aggregate_type": ["0"] * 6})
    save_area_registry("QCL", build_area_registry(registry))


@pytest.mark.parametrize("lag", [0, 1])
def test_transform_robustness_table_matches_pair_rebuilds(monkeypatch, tmp_path, lag):
    _seed(monkeypatch, tmp_path)
    table = transform_robustness_table(A, B, exclude_aggregates=True, winsorize=0.01, lag=lag)
    pearson = table[table["method"] == "pearson"].set_index("transform")
    assert list(pearson.index) == list(ROBUSTNESS_TRANSFORMS)
    for transform in ROBUSTNESS_TRANSFORMS:
        a, b, keys = rebuild_pair_series(
            A, B, exclude_aggregates=True, transform=transform, method="pearson", winsorize=0.01, lag=lag
        )
        r, n = recompute_r_n(scatter_dataframe(a, b, keys))
        assert pearson.loc[transform, "n"] == n
        assert pearson.loc[transform, "r"] == pytest.approx(r, abs=1e-6)
    spearman = table[table["method"] == "spearman"]
    assert set(spearman["transform"]) == {"levels", "logdiff"}


def test_transform_robustness_flags_a_trend_artefact(monkeypatch, tmp_path):
    _seed(monkeypatch, tmp_path)
    table = transform_robustness_table(A, B, exclude_aggregates=True)
    pearson = table[table["method"] == "pearson"].set_index("transform")["r"]
    assert pearson["levels"] > 0.9
    assert abs(pearson["logdiff"]) < 0.2
    assert robustness_note(table).startswith("Likely a trend or scale artefact")


def test_robustness_note_other_readings():
    def table(values):
        return pd.DataFrame(
            {"transform": list(values), "method": ["pearson"] * len(values), "r": list(values.values()), "n": 50}
        )

    assert robustness_note(table({"levels": 0.6, "logdiff": 0.55, "within_log": 0.5})).startswith("Consistent")
    assert "flips" in robustness_note(table({"levels": 0.6, "logdiff": -0.4, "within_log": 0.1}))
    assert robustness_note(table({"levels": 0.9, "logdiff": 0.4, "within_log": 0.5})).startswith("Mixed")
    assert robustness_note(table({"levels": np.nan})).startswith("Too little")
    assert robustness_note(table({"levels": 0.8, "logdiff": np.nan})).startswith("Too little")
    artefact = robustness_note(table({"levels": 0.99, "logdiff": 0.02, "within_log": -0.001}))
    assert "-0.00" not in artefact and "0.00 (within_log)" in artefact


def test_transform_robustness_chart_highlights_active_setting():
    table = pd.DataFrame(
        {"transform": ["levels", "logdiff", "logdiff"], "method": ["pearson", "pearson", "spearman"],
         "r": [0.8, 0.1, 0.2], "n": [100, 90, 90]}
    )
    spec = transform_robustness_chart(table, "logdiff", "pearson").to_dict()
    bars = spec["layer"][0]
    data = spec["datasets"][spec["data"]["name"]] if "data" in spec else spec["datasets"][bars["data"]["name"]]
    active = [row["setting"] for row in data if row["active"] == "Active setting"]
    assert active == ["logdiff · Pearson"]
    assert bars["encoding"]["x"]["scale"]["domain"] == [-1, 1]


def test_backtest_comparison_chart_draws_models_and_best_baseline():
    table = pd.DataFrame(
        {
            "candidate": [BASELINE_LABEL, BASELINE_LABEL, "Cand A", "Cand A"],
            "method": ["carry_forward", "linear_interpolation", "ratio", "log_linear"],
            "mae": [1.0, 2.0, 3.0, 4.0],
            "mdape": [12.0, 8.0, 5.0, 9.5],
            "coverage": [1.0, 1.0, 0.9, 0.8],
            "beats_best_baseline_pp": [np.nan, np.nan, 3.0, -1.5],
        }
    )
    spec = backtest_comparison_chart(table).to_dict()
    assert len(spec["layer"]) == 3
    rule = spec["layer"][2]
    assert spec["datasets"][rule["data"]["name"]][0]["mdape"] == 8.0
    assert "8.0% MdAPE" in spec["title"]["text"]
    bars_data = spec["datasets"][spec["layer"][0]["data"]["name"]]
    assert {row["method"] for row in bars_data} == {"ratio", "log_linear"}
    assert bars_data[0]["coverage_label"] == "coverage 90%"


def test_domain_has_flags_reads_schema_only(monkeypatch, tmp_path):
    _seed(monkeypatch, tmp_path, with_flags=True)
    assert domain_has_flags("QCL") is True
    save_raw("QCL", _trending_raw(with_flags=False), source="api")
    assert domain_has_flags("QCL") is False
    assert domain_has_flags("MISSING") is False


def test_cache_status_table_reports_flags_and_registry(monkeypatch, tmp_path):
    _seed(monkeypatch, tmp_path)
    save_raw("TCL", _trending_raw(with_flags=False).assign(**{"Domain Code": "TCL"}), source="bulk")
    table = cache_status_table(["QCL", "TCL"])
    assert list(table["Flags"]) == [True, False]
    assert list(table["Area registry"]) == [True, False]
    assert list(table["Source"]) == ["api", "bulk"]
