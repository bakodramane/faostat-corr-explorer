from __future__ import annotations

import io

import pandas as pd

from faostat_corr.transform.filters import (
    exclude_aggregate_areas,
    filter_by_area_codes,
    filter_by_variable_coverage,
    filter_by_year_range,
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
