from __future__ import annotations

import io

import pandas as pd
import pytest

from faostat_corr.transform.filters import (
    area_codes_for_group,
    exclude_aggregate_areas,
    filter_by_area_codes,
    filter_by_variable_coverage,
    filter_by_year_range,
    list_area_groups,
    read_area_codes_csv,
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


# --- Year and area-code scoping (review item B4) ---------------------------


def _years_raw() -> pd.DataFrame:
    return pd.DataFrame({"Year": [2000, 2005, 2010, 2015, 2020], "Value": range(5)})


def test_filter_by_year_range_applies_both_bounds():
    filtered = filter_by_year_range(_years_raw(), year_from=2005, year_to=2015)
    assert list(filtered["Year"]) == [2005, 2010, 2015]


def test_filter_by_year_range_supports_an_open_lower_bound():
    filtered = filter_by_year_range(_years_raw(), year_from=None, year_to=2010)
    assert list(filtered["Year"]) == [2000, 2005, 2010]


def test_filter_by_year_range_supports_an_open_upper_bound():
    filtered = filter_by_year_range(_years_raw(), year_from=2010, year_to=None)
    assert list(filtered["Year"]) == [2010, 2015, 2020]


def test_filter_by_year_range_is_a_noop_with_no_bounds():
    raw = _years_raw()
    filtered = filter_by_year_range(raw, year_from=None, year_to=None)
    assert len(filtered) == len(raw)


def test_filter_by_area_codes_keeps_only_the_given_codes():
    raw = pd.DataFrame({"Area Code": ["2", "3", "4"], "Value": [1.0, 2.0, 3.0]})
    filtered = filter_by_area_codes(raw, ["2", "4"])
    assert set(filtered["Area Code"]) == {"2", "4"}


def test_filter_by_area_codes_is_a_noop_when_none_or_empty():
    raw = pd.DataFrame({"Area Code": ["2", "3"], "Value": [1.0, 2.0]})
    assert len(filter_by_area_codes(raw, None)) == len(raw)
    assert len(filter_by_area_codes(raw, [])) == len(raw)


def test_read_area_codes_csv_reads_area_code_column(tmp_path):
    path = tmp_path / "areas.csv"
    path.write_text("Area Code,Area\n2,Afghanistan\n004,Some Country\n")

    codes = read_area_codes_csv(str(path))

    assert codes == ["2", "004"]  # leading zero preserved (dtype=str)


def test_read_area_codes_csv_falls_back_to_first_column_when_headerless(tmp_path):
    path = tmp_path / "areas.csv"
    path.write_text("2\n3\n5\n")

    codes = read_area_codes_csv(str(path))

    # pandas treats the first data row as the header by default; a
    # genuinely headerless single-column file's first value becomes the
    # (string) column name, and the remaining two become the data - which
    # is exactly why the docstring calls this a "bare single-column list"
    # fallback rather than a promise to recover every row from a truly
    # headerless file.
    assert codes == ["3", "5"]


def test_read_area_codes_csv_accepts_a_file_like_buffer():
    """The app's st.file_uploader hands back a buffer, not a path - this is
    the whole reason read_area_codes_csv is shared with the CLI's
    --areas-file rather than living in cli.py against a bare path."""
    buffer = io.StringIO("Area Code\n2\n3\n")
    codes = read_area_codes_csv(buffer)
    assert codes == ["2", "3"]


# --- Area-*group* scoping (review item B4, closing the remaining gap) ------
#
# Schema confirmed directly by the maintainer (this environment cannot reach
# FAOSTAT to verify it live): "Country Group Code","Country Group","Country
# Code","Country","ISO2","ISO3" - one row per (group, member country) pair,
# a country legitimately repeated across several groups.

_COUNTRY_GROUP_CSV = (
    '"Country Group Code","Country Group","Country Code","Country","ISO2","ISO3"\n'
    '5100,"Africa",4,"Algeria","DZ","DZA"\n'
    '5100,"Africa",7,"Angola","AO","AGO"\n'
    '5200,"Americas",21,"Brazil","BR","BRA"\n'
    '5300,"Asia",100,"India","IN","IND"\n'
    '5400,"Europe",103,"Italy","IT","ITA"\n'
    '5817,"Low Income Food Deficit Countries",116,"Cambodia","KH","KHM"\n'
    '5000,"World",4,"Algeria","DZ","DZA"\n'
    '5000,"World",100,"India","IN","IND"\n'
)


def test_area_codes_for_group_matches_by_name_case_insensitively():
    codes = area_codes_for_group(io.StringIO(_COUNTRY_GROUP_CSV), "africa")
    assert set(codes) == {"4", "7"}


def test_area_codes_for_group_matches_by_code():
    codes = area_codes_for_group(io.StringIO(_COUNTRY_GROUP_CSV), "5100")
    assert set(codes) == {"4", "7"}


def test_area_codes_for_group_strips_whitespace():
    codes = area_codes_for_group(io.StringIO(_COUNTRY_GROUP_CSV), "  Africa  ")
    assert set(codes) == {"4", "7"}


def test_area_codes_for_group_a_country_can_belong_to_several_groups():
    """India (100) sits under both "Asia" and "World" in the fixture - each
    group lookup must return only its own members, not conflate the two."""
    asia = area_codes_for_group(io.StringIO(_COUNTRY_GROUP_CSV), "Asia")
    world = area_codes_for_group(io.StringIO(_COUNTRY_GROUP_CSV), "World")
    assert set(asia) == {"100"}
    assert set(world) == {"4", "100"}


def test_area_codes_for_group_raises_with_available_groups_on_no_match():
    with pytest.raises(ValueError, match="Oceania"):
        area_codes_for_group(io.StringIO(_COUNTRY_GROUP_CSV), "Oceania")


def test_area_codes_for_group_raises_error_is_usable_on_a_consumed_buffer():
    """Regression: the error path must not re-read `path_or_buffer` (a
    file-like buffer's cursor doesn't reset itself after the first read,
    which the initial implementation got wrong and failed with an unrelated
    "No columns to parse from file" pandas error instead of naming the
    groups actually available)."""
    buffer = io.StringIO(_COUNTRY_GROUP_CSV)
    with pytest.raises(ValueError) as exc_info:
        area_codes_for_group(buffer, "Oceania")
    assert "Africa" in str(exc_info.value)


def test_list_area_groups_reports_one_row_per_distinct_group():
    groups = list_area_groups(io.StringIO(_COUNTRY_GROUP_CSV))

    assert set(groups["group_name"]) == {
        "Africa", "Americas", "Asia", "Europe",
        "Low Income Food Deficit Countries", "World",
    }
    africa_row = groups.loc[groups["group_name"] == "Africa"].iloc[0]
    assert africa_row["member_count"] == 2
    world_row = groups.loc[groups["group_name"] == "World"].iloc[0]
    assert world_row["member_count"] == 2


def test_area_codes_for_group_missing_area_code_column_raises_key_error():
    buffer = io.StringIO('"Country Group Code","Country Group"\n5100,"Africa"\n')
    with pytest.raises(KeyError):
        area_codes_for_group(buffer, "Africa")


def test_area_codes_for_group_missing_group_columns_raises_key_error():
    buffer = io.StringIO('"Country Code","Country"\n4,"Algeria"\n')
    with pytest.raises(KeyError):
        area_codes_for_group(buffer, "Africa")
