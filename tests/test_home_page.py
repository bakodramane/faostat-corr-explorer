from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

from faostat_corr.storage.cache import DEFAULT_DOMAIN, save_area_registry, save_raw  # noqa: E402
from faostat_corr.storage.registry import build_area_registry  # noqa: E402

HOME_PATH = Path(__file__).resolve().parents[1] / "src" / "faostat_corr" / "app" / "Home.py"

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

# 5 countries x 16 years - enough (area, year) overlap that logdiff-transform
# correlations clear the page's default min_overlap=30 without touching the
# sidebar widget in every test (matches tests/test_heatmap_page.py's own
# fixture shape).
_AREAS = [("2", "Country2"), ("3", "Country3"), ("4", "Country4"), ("5", "Country5"), ("6", "Country6")]
_YEARS = range(2000, 2016)


def _qcl_raw() -> pd.DataFrame:
    """Wheat area harvested and production (an identity pair, review A4) plus
    an unrelated maize production series, all in QCL."""
    rows = []
    for area_code, area_label in _AREAS:
        for i, year in enumerate(_YEARS):
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5510", "Production", "15", "Wheat", str(year), year, "t",
                    100.0 + hash((area_code, "15p")) % 50 + i * 10,
                ]
            )
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5312", "Area harvested", "15", "Wheat", str(year), year, "ha",
                    50.0 + hash((area_code, "15a")) % 20 + i * 7,
                ]
            )
            rows.append(
                [
                    "QCL", "Crops and livestock products", area_code, area_label,
                    "5510", "Production", "56", "Maize", str(year), year, "t",
                    80.0 + hash((area_code, "56p")) % 30 + i * 5,
                ]
            )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _qcl_raw_with_gap() -> pd.DataFrame:
    """_qcl_raw, with two deliberate changes for gap-coverage scoring
    (review B1) to have something other than the fully dense base fixture's
    NaN (target_missing_n=0) to measure end to end:
    - wheat production is missing for Country2 in 2010-2015 (6 cells) - the
      gap itself.
    - maize production is missing for Country2 in *every* year - a
      candidate with zero ability to cover that gap, for contrast with
      wheat area harvested (present for every area-year here, so it fully
      covers the gap).
    """
    raw = _qcl_raw()
    is_country2_wheat_production_gap = (
        (raw["Area Code"] == "2")
        & (raw["Element Code"] == "5510")
        & (raw["Item Code"] == "15")
        & (raw["Year"] >= 2010)
    )
    is_country2_maize = (raw["Area Code"] == "2") & (raw["Item Code"] == "56")
    drop = is_country2_wheat_production_gap | is_country2_maize
    return raw.loc[~drop].reset_index(drop=True)


def _rl_raw() -> pd.DataFrame:
    """A second domain, sharing item code "15" with the same "Wheat" item
    label as QCL - a genuine same_item pair (review A4) - to exercise
    cross-domain loading and domain-prefixed labels."""
    rows = []
    for area_code, area_label in _AREAS:
        for i, year in enumerate(_YEARS):
            rows.append(
                [
                    "RL", "Land, Inputs and Sustainability", area_code, area_label,
                    "5110", "Land area", "15", "Wheat", str(year), year, "ha",
                    500.0 + hash((area_code, "rl15")) % 100 + i * 3,
                ]
            )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _area_codes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "code": [code for code, _ in _AREAS],
            "label": [label for _, label in _AREAS],
            "aggregate_type": ["0"] * len(_AREAS),
        }
    )


def _patch_data_dir(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr("faostat_corr.storage.cache.DATA_DIR", data_dir)
    monkeypatch.setattr("faostat_corr.storage.cache.RAW_DIR", data_dir / "raw")
    monkeypatch.setattr("faostat_corr.storage.cache.REGISTRY_DIR", data_dir / "registry")
    monkeypatch.setattr("faostat_corr.storage.cache.MANIFEST_PATH", data_dir / "manifest.json")
    # Home.py's _registry/_standardized_matrix are cached (st.cache_data /
    # st.cache_resource) keyed on their own arguments (domains,
    # exclude_aggregates, ...), not on which monkeypatched DATA_DIR is
    # active. Two tests - in this file or another - that seed "QCL" under
    # the same argument values would otherwise collide: the second test's
    # AppTest run could silently read the first test's cached matrix,
    # computed from a different tmp_path's data that may no longer even
    # exist. Clearing both caches before seeding is what makes each test's
    # fixture data authoritative regardless of run order or what earlier
    # tests (in this file or others) cached under the same key.
    st.cache_data.clear()
    st.cache_resource.clear()
    return data_dir


def _seed_qcl_only(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    save_raw("QCL", _qcl_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))


def _seed_qcl_with_gap(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    save_raw("QCL", _qcl_raw_with_gap(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))


def _seed_qcl_and_rl(monkeypatch, tmp_path):
    _patch_data_dir(monkeypatch, tmp_path)
    save_raw("QCL", _qcl_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))
    save_raw("RL", _rl_raw(), source="api")
    save_area_registry("RL", build_area_registry(_area_codes()))


def _select_target_containing(at, needle: str):
    target_select = next(sb for sb in at.selectbox if sb.label == "Target variable")
    option = next(o for o in target_select.options if needle in o)
    target_select.select(option).run(timeout=30)
    return target_select


def _observation_count(at) -> int:
    caption = next(c.value for c in at.caption if "(area, year) observations across" in c.value)
    text = caption.split("variables over ")[1].split(" (area, year)")[0]
    return int(text.replace(",", ""))


def test_home_page_year_scope_narrows_observations(monkeypatch, tmp_path):
    """review item B4, integration check: engine/transform.filters' own unit
    tests cover filter_by_year_range's maths; this confirms the sidebar's
    Year from/Year to controls actually reach the loaded matrix."""
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    unscoped_n = _observation_count(at)

    year_from_input = next(ni for ni in at.sidebar.number_input if ni.label == "Year from")
    year_from_input.set_value(2010).run(timeout=30)
    assert not at.exception

    scoped_n = _observation_count(at)
    assert scoped_n < unscoped_n
    assert "years 2010-any" in " ".join(c.value for c in at.info)


def test_home_page_custom_area_scope_narrows_observations(monkeypatch, tmp_path):
    """review item B4, integration check: uploading a custom area-code CSV
    must actually narrow the loaded matrix to those areas - the interim
    substitute for area-group scoping while its FAOSTAT source is
    unverified (network-blocked)."""
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    unscoped_n = _observation_count(at)

    area_scope_radio = next(r for r in at.sidebar.radio if r.label == "Area scope")
    area_scope_radio.set_value("Custom area-code list").run(timeout=30)
    assert not at.exception

    uploader = next(fu for fu in at.sidebar.file_uploader if "Custom area scope" in fu.label)
    uploader.set_value(("areas.csv", b"Area Code\n2\n3\n", "text/csv")).run(timeout=30)
    assert not at.exception

    scoped_n = _observation_count(at)
    assert scoped_n < unscoped_n
    assert "2 area code(s) loaded" in " ".join(c.value for c in at.sidebar.caption)
    assert "2 custom area(s)" in " ".join(c.value for c in at.info)


def test_home_page_named_region_scope_narrows_observations(monkeypatch, tmp_path):
    """review item B4, closing the area-*group* gap: uploading a FAOSTAT
    Country-Group CSV and picking a region from the resulting selectbox must
    resolve to that region's member area codes and narrow the loaded matrix,
    the same way the plain custom-area-code-list path already does."""
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    unscoped_n = _observation_count(at)

    area_scope_radio = next(r for r in at.sidebar.radio if r.label == "Area scope")
    area_scope_radio.set_value("Named region/group").run(timeout=30)
    assert not at.exception

    group_csv = (
        '"Country Group Code","Country Group","Country Code","Country","ISO2","ISO3"\n'
        '5100,"Test Region",2,"Country2","C2","CC2"\n'
        '5100,"Test Region",3,"Country3","C3","CC3"\n'
    ).encode()
    uploader = next(fu for fu in at.sidebar.file_uploader if "Country-Group CSV" in fu.label)
    uploader.set_value(("groups.csv", group_csv, "text/csv")).run(timeout=30)
    assert not at.exception

    group_select = next(sb for sb in at.sidebar.selectbox if sb.label == "Group")
    assert list(group_select.options) == ["Test Region"]
    # Already the only (and therefore selected) option - no .set_value needed.

    scoped_n = _observation_count(at)
    assert scoped_n < unscoped_n
    assert "2 area code(s) in" in " ".join(c.value for c in at.sidebar.caption)
    assert "2 custom area(s)" in " ".join(c.value for c in at.info)


def test_home_page_falls_back_to_first_cached_domain_when_default_absent(monkeypatch, tmp_path):
    """With the default domain (WCAD) not cached, the page still renders,
    scoped to the first cached domain rather than to nothing."""
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    domain_multiselect = next(ms for ms in at.multiselect if "Domains" in ms.label)
    assert domain_multiselect.value == ["QCL"]
    assert "MB in memory" in " ".join(c.value for c in at.caption)


def test_home_page_defaults_to_wcad_when_cached(monkeypatch, tmp_path):
    """The World Census of Agriculture domain is selected by default when it
    is cached, ahead of any other domain - even one (QCL) that sorts first."""
    _patch_data_dir(monkeypatch, tmp_path)
    save_raw("QCL", _qcl_raw(), source="api")
    save_area_registry("QCL", build_area_registry(_area_codes()))
    wcad_raw = _qcl_raw()
    wcad_raw["Domain Code"] = DEFAULT_DOMAIN
    wcad_raw["Domain"] = "World Census of Agriculture"
    save_raw(DEFAULT_DOMAIN, wcad_raw, source="api")
    save_area_registry(DEFAULT_DOMAIN, build_area_registry(_area_codes()))

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    domain_multiselect = next(ms for ms in at.multiselect if "Domains" in ms.label)
    assert domain_multiselect.value == [DEFAULT_DOMAIN]
    # Options carry a short description beside the code, for users who
    # don't know every FAOSTAT domain code.
    assert "WCAD – World Census of Agriculture" in domain_multiselect.options


def test_home_page_element_filter_narrows_target_picker(monkeypatch, tmp_path):
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    element_select = next(sb for sb in at.selectbox if sb.label == "Element")
    element_select.select("Area harvested").run(timeout=30)
    assert not at.exception

    target_select = next(sb for sb in at.selectbox if sb.label == "Target variable")
    # Only the one QCL area-harvested variable (wheat) should remain.
    assert len(target_select.options) == 1
    assert "Area harvested" in target_select.options[0]


def test_home_page_item_search_narrows_target_picker(monkeypatch, tmp_path):
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    item_search = next(ti for ti in at.text_input if ti.label == "Item search")
    item_search.set_value("maize").run(timeout=30)
    assert not at.exception

    target_select = next(sb for sb in at.selectbox if sb.label == "Target variable")
    assert len(target_select.options) == 1
    assert "Maize" in target_select.options[0]


def test_home_page_ranked_labels_are_domain_prefixed(monkeypatch, tmp_path):
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    _select_target_containing(at, "Area harvested")

    ranked = at.dataframe[0].value
    assert {"label", "r", "n", "relationship"}.issubset(ranked.columns)
    assert (ranked["label"].str.startswith("[QCL]")).all()


def test_home_page_gap_coverage_columns_wired_end_to_end(monkeypatch, tmp_path):
    """review item B1, integration check: gap_coverage's own unit tests
    (tests/test_coverage.py) cover the maths; this confirms Home.py's
    join-by-variable_id actually lands the right numbers on the right rows
    when driven through the real page."""
    _seed_qcl_with_gap(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    # Wheat area harvested is an identity pair with wheat production
    # (review A4), hidden by default - switched off here since it's exactly
    # the candidate this test wants to see.
    hide_checkbox = next(
        cb for cb in at.sidebar.checkbox if "related by definition" in cb.label
    )
    hide_checkbox.set_value(False).run(timeout=30)
    assert not at.exception

    # Target = wheat production, which is missing at Country2 for 2010-2015
    # (6 years) in this fixture - a genuine, non-NaN gap to measure.
    _select_target_containing(at, "Production - Wheat")

    ranked = at.dataframe[0].value
    assert {
        "target_missing_n", "gap_fill_n", "gap_fill_share",
        "gap_fill_recent_share", "imputation_score",
    }.issubset(ranked.columns)
    assert (ranked["target_missing_n"] == 6).all()

    area_harvested_row = ranked[ranked["label"].str.contains("Area harvested")].iloc[0]
    # Wheat area harvested is present for every area-year in this fixture,
    # so it fully covers wheat production's 6-cell gap.
    assert area_harvested_row["gap_fill_n"] == 6
    assert area_harvested_row["gap_fill_share"] == 1.0
    assert area_harvested_row["imputation_score"] == pytest.approx(
        abs(area_harvested_row["r"]) * 1.0
    )

    # Maize production never reports for Country2 at all in this fixture,
    # so it cannot fill any of wheat production's Country2 gap either.
    maize_row = ranked[ranked["label"].str.contains("Maize")].iloc[0]
    assert maize_row["gap_fill_n"] == 0
    assert maize_row["gap_fill_share"] == 0.0


def test_home_page_per_country_spread_columns_wired_end_to_end(monkeypatch, tmp_path):
    """review item A6, integration check: engine/country_spread.py's own
    unit tests cover the maths; this confirms Home.py's merge-by-variable_id
    actually lands sensible numbers when driven through the real page -
    in particular the empty-candidates-under-scope merge-dtype bug caught
    while wiring this in (test_home_page_year_scope_narrows_observations
    exercises that path directly)."""
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    _select_target_containing(at, "Production - Wheat")

    ranked = at.dataframe[0].value
    assert {"median_r", "iqr_r", "same_sign_share", "n_countries"}.issubset(ranked.columns)
    # _qcl_raw's 5 areas x 16 years comfortably clears MIN_COUNTRY_YEARS=8
    # even after logdiff loses a year, so every top-50 (i.e. every, here)
    # candidate should have a real per-country breakdown, not NaN.
    assert (ranked["n_countries"] > 0).all()
    assert ranked["median_r"].between(-1.0, 1.0).all()
    assert ranked["same_sign_share"].between(0.0, 1.0).all()


def test_home_page_candidate_lag_changes_the_ranked_r(monkeypatch, tmp_path):
    """review item A7, integration check: engine/transform.transforms'
    lag_matrix has its own unit tests for the shifting maths; this confirms
    the sidebar's lag selector actually reaches the ranking, and that the
    target's own column stays unlagged (self-alignment untouched)."""
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    _select_target_containing(at, "Production - Wheat")

    ranked_unlagged = at.dataframe[0].value
    maize_r_unlagged = ranked_unlagged.loc[
        ranked_unlagged["label"].str.contains("Maize"), "r"
    ].iloc[0]

    lag_select = next(sb for sb in at.sidebar.selectbox if sb.label == "Candidate lag (years)")
    lag_select.select(2).run(timeout=30)
    assert not at.exception

    ranked_lagged = at.dataframe[0].value
    maize_r_lagged = ranked_lagged.loc[
        ranked_lagged["label"].str.contains("Maize"), "r"
    ].iloc[0]

    assert maize_r_lagged != pytest.approx(maize_r_unlagged)
    assert "Candidate lag = **2 year(s)**" in " ".join(c.value for c in at.caption)


def test_home_page_backtest_section_renders_results_for_selected_candidate(monkeypatch, tmp_path):
    """review item B3, integration check: engine/backtest.py's own unit
    tests (tests/test_backtest.py) cover the maths; this confirms the
    "Test as a predictor" section actually wires a selected candidate
    through to a results table when driven through the real page."""
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    _select_target_containing(at, "Production - Wheat")

    # Maize production, ("QCL", "5510", "56") in _qcl_raw() - unlike wheat
    # area harvested, not an identity pair with wheat production (review
    # A4), so it stays visible under the default "hide mechanical" filter
    # and needs no extra checkbox toggle here.
    maize_production = ("QCL", "5510", "56")
    candidate_multiselect = next(
        ms for ms in at.multiselect if "Candidates to test" in ms.label
    )
    candidate_multiselect.select(maize_production).run(timeout=30)
    assert not at.exception

    backtest_df = next(
        df.value for df in at.dataframe if "candidate" in df.value.columns
    )
    assert {"candidate", "method", "mae", "mdape", "coverage"}.issubset(backtest_df.columns)
    assert set(backtest_df["method"]) == {
        "ratio", "log_linear", "carry_forward", "linear_interpolation",
    }
    # Target-only baselines appear once, labelled as such; the candidate's
    # own rows are the two fitted models.
    baseline_rows = backtest_df[backtest_df["candidate"] == "Baseline (target only)"]
    model_rows = backtest_df[backtest_df["candidate"] != "Baseline (target only)"]
    assert set(baseline_rows["method"]) == {"carry_forward", "linear_interpolation"}
    assert set(model_rows["method"]) == {"ratio", "log_linear"}
    assert model_rows["candidate"].str.contains("Maize").all()
    assert "beats_best_baseline_pp" in backtest_df.columns

    # Switching to the last-years scheme swaps the scheme-specific baseline.
    scheme_radio = next(r for r in at.radio if r.label == "Holdout scheme")
    scheme_radio.set_value("last_years").run(timeout=30)
    assert not at.exception
    backtest_df_last_years = next(
        df.value for df in at.dataframe if "candidate" in df.value.columns
    )
    assert "country_trend" in set(backtest_df_last_years["method"])
    assert "linear_interpolation" not in set(backtest_df_last_years["method"])


def test_home_page_cross_domain_loads_both_domains(monkeypatch, tmp_path):
    _seed_qcl_and_rl(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    domain_multiselect = next(ms for ms in at.multiselect if "Domains" in ms.label)
    domain_multiselect.set_value(["QCL", "RL"]).run(timeout=30)
    assert not at.exception

    captions = " ".join(c.value for c in at.caption)
    assert "across 2 domain(s)" in captions

    _select_target_containing(at, "Area harvested")
    ranked = at.dataframe[0].value
    # A cross-domain scope's ranked list can include labels from either
    # loaded domain, each correctly prefixed.
    domains_seen = {label[1:label.index("]")] for label in ranked["label"]}
    assert domains_seen.issubset({"QCL", "RL"})


def test_home_page_hide_mechanical_checkbox_hides_identity_pair(monkeypatch, tmp_path):
    _seed_qcl_only(monkeypatch, tmp_path)

    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    _select_target_containing(at, "Area harvested")

    hide_checkbox = next(
        cb for cb in at.sidebar.checkbox if "related by definition" in cb.label
    )
    assert hide_checkbox.value is True  # on by default

    ranked_hidden = at.dataframe[0].value
    assert not ranked_hidden["label"].str.contains("Production - Wheat").any()

    hide_checkbox.set_value(False).run(timeout=30)
    assert not at.exception

    ranked_shown = at.dataframe[0].value
    wheat_production_rows = ranked_shown[ranked_shown["label"].str.contains("Production - Wheat")]
    assert len(wheat_production_rows) == 1
    assert wheat_production_rows.iloc[0]["relationship"] == "identity"


# --- v0.9.0 correctness fixes -------------------------------------------------


def test_home_page_rejects_inverted_year_range(monkeypatch, tmp_path):
    _seed_qcl_only(monkeypatch, tmp_path)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    year_inputs = {ni.label: ni for ni in at.sidebar.number_input}
    year_inputs["Year from"].set_value(2012)
    year_inputs["Year to"].set_value(2005).run(timeout=30)
    assert not at.exception
    assert any("Year from must be less than or equal to Year to" in w.value for w in at.warning)
    assert len(at.dataframe) == 0


def test_home_page_flag_filter_on_legacy_cache_shows_error_not_traceback(monkeypatch, tmp_path):
    """_qcl_raw has no Flag column, like a cache built before flag tracking."""
    _seed_qcl_only(monkeypatch, tmp_path)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    flag_select = next(sb for sb in at.sidebar.selectbox if sb.label == "Observation flag filter")
    flag_select.select("official_only").run(timeout=30)
    assert not at.exception
    message = " ".join(e.value for e in at.error)
    assert "faostat-corr build --domain QCL" in message


def test_home_page_target_missing_n_reported_when_ranked_is_empty(monkeypatch, tmp_path):
    _seed_qcl_with_gap(monkeypatch, tmp_path)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    overlap = next(ni for ni in at.sidebar.number_input if "min_overlap" in ni.label)
    overlap.set_value(100000).run(timeout=30)
    _select_target_containing(at, "Production - Wheat")
    assert not at.exception
    assert len(at.dataframe[0].value) == 0
    assert "Target is missing 6 " in " ".join(c.value for c in at.caption)


def test_home_page_country_spread_follows_candidate_lag(monkeypatch, tmp_path):
    """Regression: median_r / same_sign_share used the unlagged matrix while
    the pooled r they are compared with was lagged."""
    _seed_qcl_only(monkeypatch, tmp_path)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    _select_target_containing(at, "Production - Wheat")
    unlagged = at.dataframe[0].value
    lag_select = next(sb for sb in at.sidebar.selectbox if sb.label == "Candidate lag (years)")
    lag_select.select(2).run(timeout=30)
    assert not at.exception
    lagged = at.dataframe[0].value

    def maize(frame, column):
        return frame.loc[frame["label"].str.contains("Maize"), column].iloc[0]

    assert maize(lagged, "median_r") != pytest.approx(maize(unlagged, "median_r"))


def _select_ranked_row(at, row: int = 0):
    """AppTest can't click a dataframe row, but the ranked table is keyed,
    so its selection state can be set directly before the next run."""
    at.session_state["ranked_correlates"] = {"selection": {"rows": [row], "columns": [], "cells": []}}


@pytest.mark.parametrize("lag", [0, 2])
def test_home_page_detail_panel_shows_country_names_flags_and_lagged_r(monkeypatch, tmp_path, lag):
    _seed_qcl_only(monkeypatch, tmp_path)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    _select_target_containing(at, "Production - Wheat")
    if lag:
        lag_select = next(sb for sb in at.sidebar.selectbox if sb.label == "Candidate lag (years)")
        lag_select.select(lag).run(timeout=30)
    ranked_r = at.dataframe[0].value.iloc[0]["r"]

    _select_ranked_row(at, 0)
    at.run(timeout=30)
    assert not at.exception

    country = next(sb for sb in at.selectbox if sb.label.startswith("Country"))
    assert country.options[0] == "Country2 (2)"
    assert all("(" in option for option in country.options)

    review = next(df.value for df in at.dataframe if "standardized_residual" in df.value.columns)
    assert list(review.columns[:2]) == ["area_name", "area"]
    assert {"severity", "x_obs_flag", "y_obs_flag"}.issubset(review.columns)
    assert review["area_name"].str.startswith("Country").all()

    detail_caption = next(c.value for c in at.caption if c.value.startswith("transform = **"))
    detail_r = float(detail_caption.split(" - r = ")[1].split(",")[0])
    assert detail_r == pytest.approx(ranked_r, abs=1e-3)
    if lag:
        assert f"candidate lagged by **{lag} year(s)**" in detail_caption


# --- v0.9.0 milestone 3 -------------------------------------------------------


def test_home_page_candidate_filters_narrow_table_and_selection(monkeypatch, tmp_path):
    _seed_qcl_only(monkeypatch, tmp_path)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    hide = next(cb for cb in at.sidebar.checkbox if "related by definition" in cb.label)
    hide.set_value(False).run(timeout=30)
    _select_target_containing(at, "Production - Wheat")
    full = at.dataframe[0].value
    assert len(full) >= 2

    search = next(ti for ti in at.text_input if ti.label == "Candidate search")
    search.input("maize").run(timeout=30)
    assert not at.exception
    shown = at.dataframe[0].value
    assert len(shown) >= 1 and shown["label"].str.lower().str.contains("maize").all()
    # st.badge renders as badge Markdown in AppTest.
    assert any(f"Showing {len(shown)} of {len(full)} correlates" in m.value for m in at.markdown)

    # The selection maps to the filtered table's row, not the unfiltered one.
    _select_ranked_row(at, 0)
    at.run(timeout=30)
    assert not at.exception
    assert "Maize" in " ".join(m.value for m in at.markdown if "**" in m.value)

    search.input("").run(timeout=30)
    sign = next(sc for sc in at.get("segmented_control") if sc.label == "Sign")
    sign.set_value("Negative (−)").run(timeout=30)
    assert not at.exception
    assert (at.dataframe[0].value["r"] < 0).all()


def test_home_page_pair_inspector_has_transform_robustness_tab(monkeypatch, tmp_path):
    _seed_qcl_only(monkeypatch, tmp_path)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    _select_target_containing(at, "Production - Wheat")
    _select_ranked_row(at, 0)
    at.run(timeout=30)
    assert not at.exception
    assert "Transform robustness" in [t.label for t in at.tabs]
    robustness = next(df.value for df in at.dataframe if list(df.value.columns) == ["transform", "method", "r", "n"])
    assert set(robustness["transform"]) >= {"levels", "logdiff", "within_log"}


def test_home_page_backtest_chart_and_export(monkeypatch, tmp_path):
    import faostat_corr.app.export as export_module

    _seed_qcl_only(monkeypatch, tmp_path)
    captured = []
    real_build_about_sheet = export_module.build_about_sheet

    def _capturing(config, notes):
        captured.append(dict(config))
        return real_build_about_sheet(config, notes)

    monkeypatch.setattr(export_module, "build_about_sheet", _capturing)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    _select_target_containing(at, "Production - Wheat")
    candidates = next(ms for ms in at.multiselect if "Candidates to test" in ms.label)
    candidates.select(("QCL", "5510", "56")).run(timeout=30)
    assert not at.exception
    backtest_about = [c for c in captured if "holdout scheme" in c]
    assert backtest_about and backtest_about[-1]["holdout scheme"] == "random"
    assert backtest_about[-1]["seed"] == 0
    labels = [b.label for b in at.get("download_button")]
    assert labels.count("Download CSV") >= 2


def test_home_page_syncs_candidate_domain_filter_when_scope_changes(monkeypatch, tmp_path):
    """Adding a domain in the sidebar must not leave it silently hidden by a
    stale `home_filter_domains` selection cached from the previous scope."""
    _seed_qcl_and_rl(monkeypatch, tmp_path)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    # Switch off mechanical filter so RL's same-item Wheat variable is visible.
    hide = next(cb for cb in at.sidebar.checkbox if "related by definition" in cb.label)
    hide.set_value(False).run(timeout=30)

    domain_ms = next(ms for ms in at.sidebar.multiselect if "Domains" in ms.label)
    domain_ms.set_value(["QCL", "RL"]).run(timeout=30)
    assert not at.exception
    ranked = at.dataframe[0].value
    assert ranked["label"].str.startswith("[RL]").any()


def test_home_page_prunes_stale_backtest_candidate_on_target_change(monkeypatch, tmp_path):
    """Selecting a candidate for backtest and then switching the target to
    that same variable must prune the stale selection cleanly."""
    _seed_qcl_only(monkeypatch, tmp_path)
    at = AppTest.from_file(str(HOME_PATH), default_timeout=30)
    at.run()
    _select_target_containing(at, "Production - Wheat")
    candidates = next(ms for ms in at.multiselect if "Candidates to test" in ms.label)
    candidates.select(("QCL", "5510", "56")).run(timeout=30)
    assert not at.exception

    _select_target_containing(at, "Production - Maize")
    assert not at.exception
