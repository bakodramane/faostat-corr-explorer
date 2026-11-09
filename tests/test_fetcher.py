from __future__ import annotations

import logging
import zipfile
from io import BytesIO

import pandas as pd
import pytest
import requests

from faostat_corr.access.fetcher import (
    BULK_INDEX_URL,
    RAW_COLUMNS,
    DuplicateRowsError,
    UnsupportedBulkLayoutError,
    _normalize_flag_column,
    fetch_domain,
)


class FakeAuth:
    """Stands in for AuthManager: just calls through, no token handling."""

    def call(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


def _item_frame(item_code: str, item_label: str, n_rows: int = 2) -> pd.DataFrame:
    return pd.DataFrame(
        [
            [
                "QCL",
                "Crops and livestock products",
                "2",
                "Afghanistan",
                "5510",
                "Production",
                item_code,
                item_label,
                f"{2020 + i}",
                2020 + i,
                "t",
                str(100.0 + i),
                "A",
            ]
            for i in range(n_rows)
        ],
        columns=RAW_COLUMNS,
    )


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=RAW_COLUMNS)


class _FakeResponse:
    def __init__(self, *, json_data=None, content: bytes = b"", status_code: int = 200):
        self._json_data = json_data
        self.content = content
        self.status_code = status_code

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} error")


def _bulk_zip_bytes(csv_text: str, main_name: str) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(main_name, csv_text)
        zf.writestr("Test_E_AreaCodes.csv", "Area Code,Area\n2,Afghanistan\n")
    return buf.getvalue()


BULK_CSV = (
    "Area Code,Area Code (M49),Area,Item Code,Item,Element Code,Element,"
    "Year Code,Year,Unit,Value,Flag,Note\n"
    '"2","\'004","Afghanistan","3102","Nutrient nitrogen N (total)","5510",'
    '"Production","1974","1974","t","19117.000000","A","Official data"\n'
    '"2","\'004","Afghanistan","3102","Nutrient nitrogen N (total)","5510",'
    '"Production","1975","1975","t","14774.000000","A","Official data"\n'
)

BULK_ZIP_URL = "https://bulks-faostat.fao.org/production/Fake_E_All_Data_(Normalized).zip"


def _fake_bulk_index(domain_code: str = "RFN", file_location: str = BULK_ZIP_URL) -> dict:
    return {
        "Datasets": {
            "Dataset": [
                {
                    "DatasetCode": domain_code,
                    "DatasetName": "Land, Inputs and Sustainability: Fertilizers by Nutrient",
                    "FileLocation": file_location,
                    "FileType": "csv",
                    "CompressionFormat": "zip",
                    "FileRows": 999,
                }
            ]
        }
    }


def _install_fake_bulk_requests(monkeypatch, *, domain_code="RFN", csv_text=BULK_CSV):
    index = _fake_bulk_index(domain_code=domain_code)
    zip_bytes = _bulk_zip_bytes(csv_text, "Fake_E_All_Data_(Normalized).csv")

    def fake_get(url, timeout=None, **kwargs):
        if url == BULK_INDEX_URL:
            return _FakeResponse(json_data=index)
        if url == BULK_ZIP_URL:
            return _FakeResponse(content=zip_bytes)
        raise AssertionError(f"unexpected URL requested: {url}")

    monkeypatch.setattr("faostat_corr.access.fetcher.requests.get", fake_get)


def test_fetch_domain_chunks_by_item_and_concatenates(monkeypatch):
    items = {"Wheat": "15", "Maize": "56"}
    frames_by_item = {
        "15": _item_frame("15", "Wheat", n_rows=2),
        "56": _item_frame("56", "Maize", n_rows=3),
    }
    calls = []

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        calls.append(pars)
        return frames_by_item[pars["item"]].copy()

    def fake_get_par(domain_code, par):
        assert par == "item"
        return items

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)
    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_par", fake_get_par)
    monkeypatch.setattr("faostat_corr.access.fetcher.time.sleep", lambda *_: None)

    result, source = fetch_domain(FakeAuth(), "QCL")

    assert source == "api"
    assert len(calls) == 2
    assert calls == [{"item": "15"}, {"item": "56"}]
    assert len(result) == 5
    assert set(result["Item Code"]) == {"15", "56"}
    assert result["Value"].dtype.kind == "f"
    assert str(result["Year"].dtype) == "Int64"


def test_fetch_domain_skips_failing_item_and_continues(monkeypatch, caplog):
    items = {"Wheat": "15", "Maize": "56"}

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        if pars["item"] == "15":
            raise requests.exceptions.HTTPError("500 Server Error")
        return _item_frame("56", "Maize", n_rows=2)

    def fake_get_par(domain_code, par):
        return items

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)
    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_par", fake_get_par)
    monkeypatch.setattr("faostat_corr.access.fetcher.time.sleep", lambda *_: None)

    with caplog.at_level(logging.WARNING, logger="faostat_corr.access.fetcher"):
        result, source = fetch_domain(FakeAuth(), "QCL")

    assert source == "api"
    assert set(result["Item Code"]) == {"56"}
    assert any("15" in record.message for record in caplog.records)


def test_fetch_domain_skips_list_aggregator_item_codes(monkeypatch):
    # "1717>" is a FAOSTAT List-aggregator code (children of "1717"); querying
    # it would just re-return "15"'s rows tagged under "15", duplicating the
    # direct fetch. It must not be requested at all.
    items = {"Wheat": "15", "Cereals, primary > (List)": "1717>"}
    calls = []

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        calls.append(pars)
        return _item_frame("15", "Wheat", n_rows=2)

    def fake_get_par(domain_code, par):
        return items

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)
    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_par", fake_get_par)
    monkeypatch.setattr("faostat_corr.access.fetcher.time.sleep", lambda *_: None)

    result, source = fetch_domain(FakeAuth(), "QCL")

    assert source == "api"
    assert calls == [{"item": "15"}]
    assert len(result) == 2


def test_fetch_domain_raises_when_every_item_fails(monkeypatch):
    items = {"Wheat": "15"}

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        raise requests.exceptions.HTTPError("500 Server Error")

    def fake_get_par(domain_code, par):
        return items

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)
    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_par", fake_get_par)
    monkeypatch.setattr("faostat_corr.access.fetcher.time.sleep", lambda *_: None)

    with pytest.raises(ValueError):
        fetch_domain(FakeAuth(), "QCL")


def test_fetch_domain_with_explicit_pars_uses_single_request_path(monkeypatch):
    calls = []

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        calls.append(pars)
        return _item_frame("15", "Wheat", n_rows=4)

    def fake_get_par(domain_code, par):
        raise AssertionError("get_par should not be called when pars is given")

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)
    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_par", fake_get_par)

    result, source = fetch_domain(FakeAuth(), "QCL", pars={"item": "15"})

    assert source == "api"
    assert calls == [{"item": "15"}]
    assert len(result) == 4


def test_empty_item_does_not_raise_from_faostat_itself_only_from_our_df_empty_check(monkeypatch):
    # Confirmed live against the real API (QCL item 1022, a nonexistent item,
    # and a garbage item code): faostat.get_data_df returns an empty
    # DataFrame with no exception at all for an item that matches no rows.
    # This documents that _fetch_one's own df.empty check is the only source
    # of the ValueError "genuinely empty item" signal - nothing upstream
    # raises for this case.
    from faostat_corr.access.fetcher import _fetch_one

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        return _empty_frame()

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)

    with pytest.raises(ValueError, match="No data returned"):
        _fetch_one(FakeAuth(), "QCL", {"item": "1022"})


def test_auto_source_falls_back_to_bulk_after_transient_failure_threshold_exceeded(monkeypatch):
    items = {f"Item{i}": str(i) for i in range(5)}

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        raise requests.exceptions.ConnectionError("connection refused")

    def fake_get_par(domain_code, par):
        return items

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)
    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_par", fake_get_par)
    monkeypatch.setattr("faostat_corr.access.fetcher.time.sleep", lambda *_: None)
    _install_fake_bulk_requests(monkeypatch, domain_code="QCL")

    result, source = fetch_domain(
        FakeAuth(), "QCL", source="auto", transient_failure_threshold=2
    )

    assert source == "bulk"
    assert list(result.columns) == RAW_COLUMNS
    assert len(result) == 2


def test_auto_source_does_not_fall_back_for_genuinely_empty_items(monkeypatch):
    items = {f"Item{i}": str(i) for i in range(5)}

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        return _empty_frame()

    def fake_get_par(domain_code, par):
        return items

    def fail_if_called(*args, **kwargs):
        raise AssertionError("bulk download must not be triggered by empty items")

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)
    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_par", fake_get_par)
    monkeypatch.setattr("faostat_corr.access.fetcher.time.sleep", lambda *_: None)
    monkeypatch.setattr("faostat_corr.access.fetcher._fetch_domain_bulk", fail_if_called)

    with pytest.raises(ValueError, match="No data returned"):
        fetch_domain(FakeAuth(), "QCL", source="auto", transient_failure_threshold=2)


def test_source_api_never_falls_back_even_after_many_transient_failures(monkeypatch):
    items = {f"Item{i}": str(i) for i in range(5)}

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        raise requests.exceptions.ConnectionError("connection refused")

    def fake_get_par(domain_code, par):
        return items

    def fail_if_called(*args, **kwargs):
        raise AssertionError("--source api must never fall back to bulk")

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)
    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_par", fake_get_par)
    monkeypatch.setattr("faostat_corr.access.fetcher.time.sleep", lambda *_: None)
    monkeypatch.setattr("faostat_corr.access.fetcher._fetch_domain_bulk", fail_if_called)

    with pytest.raises(ValueError, match="No data returned"):
        fetch_domain(FakeAuth(), "QCL", source="api", transient_failure_threshold=2)


def test_source_bulk_never_calls_item_chunked_path(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("--source bulk must never call the item-chunked API path")

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fail_if_called)
    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_par", fail_if_called)
    _install_fake_bulk_requests(monkeypatch, domain_code="RFN")

    result, source = fetch_domain(FakeAuth(), "RFN", source="bulk")

    assert source == "bulk"
    assert list(result.columns) == RAW_COLUMNS


def test_fetch_domain_bulk_normalises_to_raw_columns_schema(monkeypatch):
    _install_fake_bulk_requests(monkeypatch, domain_code="RFN")

    result, source = fetch_domain(FakeAuth(), "RFN", source="bulk")

    assert source == "bulk"
    assert list(result.columns) == RAW_COLUMNS
    assert set(result["Domain Code"]) == {"RFN"}
    assert result["Domain"].iloc[0] == "Land, Inputs and Sustainability: Fertilizers by Nutrient"
    assert result["Value"].dtype.kind == "f"
    assert str(result["Year"].dtype) == "Int64"
    assert result["Area Code"].dtype != "int64"  # kept as string, not inferred int
    assert result["Area Code"].iloc[0] == "2"


def test_fetch_domain_bulk_raises_on_duplicate_rows(monkeypatch):
    duplicated_csv = BULK_CSV + BULK_CSV.splitlines()[1] + "\n"
    _install_fake_bulk_requests(monkeypatch, domain_code="RFN", csv_text=duplicated_csv)

    with pytest.raises(DuplicateRowsError):
        fetch_domain(FakeAuth(), "RFN", source="bulk")


def test_bulk_file_location_raises_for_unknown_domain(monkeypatch):
    _install_fake_bulk_requests(monkeypatch, domain_code="RFN")

    with pytest.raises(ValueError, match="No bulk-download entry"):
        fetch_domain(FakeAuth(), "SOME_OTHER_DOMAIN", source="bulk")


# --- Observation flags (review item A1) -------------------------------------


def test_fetch_one_requests_show_flags(monkeypatch):
    """Without show_flags=True, faostat.get_data_df never asks the API for
    the flag at all (confirmed by reading the installed package's source -
    it gates a query parameter the request otherwise omits), so this must
    always be passed, not merely relied on as a default."""
    from faostat_corr.access.fetcher import _fetch_one

    captured_kwargs = {}

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        captured_kwargs.update(kwargs)
        return _item_frame("15", "Wheat")

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)

    _fetch_one(FakeAuth(), "QCL", {"item": "15"})

    assert captured_kwargs.get("show_flags") is True


def test_normalize_flag_column_fills_blank_and_nan_with_empty_string():
    df = pd.DataFrame({"Flag": ["A", None, float("nan"), "E", " "]})
    result = _normalize_flag_column(df, "QCL", source="api")
    assert list(result["Flag"]) == ["A", "", "", "E", ""]


def test_normalize_flag_column_renames_a_differently_cased_flag_column():
    df = pd.DataFrame({"flag": ["A", "E"]})
    result = _normalize_flag_column(df, "QCL", source="api")
    assert "Flag" in result.columns
    assert "flag" not in result.columns
    assert list(result["Flag"]) == ["A", "E"]


def test_normalize_flag_column_raises_clearly_when_no_flag_column_present():
    df = pd.DataFrame({"Value": [1.0, 2.0]})
    with pytest.raises(ValueError, match="No 'Flag' column found"):
        _normalize_flag_column(df, "QCL", source="api")


def test_fetch_domain_api_path_normalizes_blank_and_nan_flags(monkeypatch):
    """End to end through fetch_domain (not just _normalize_flag_column
    directly): a real API response's missing/blank flag - used for official
    values and for older data with no flag recorded at all - must come out
    as "" in the cached frame, never NaN."""

    def fake_get_data_df(domain_code, pars=None, **kwargs):
        frame = _item_frame("15", "Wheat", n_rows=3)
        frame["Flag"] = ["A", None, ""]
        return frame

    def fake_get_par(domain_code, par):
        return {"Wheat": "15"}

    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_data_df", fake_get_data_df)
    monkeypatch.setattr("faostat_corr.access.fetcher.faostat.get_par", fake_get_par)
    monkeypatch.setattr("faostat_corr.access.fetcher.time.sleep", lambda *_: None)

    result, source = fetch_domain(FakeAuth(), "QCL", source="api")

    assert source == "api"
    assert list(result["Flag"]) == ["A", "", ""]
    assert result["Flag"].dtype == object


def test_fetch_domain_bulk_flag_values_pass_through(monkeypatch):
    """BULK_CSV's rows are flagged "A" (official) - the bulk path must keep
    this column (RAW_COLUMNS now includes "Flag"), not silently drop it as
    it did before this column existed there."""
    _install_fake_bulk_requests(monkeypatch, domain_code="RFN")

    result, source = fetch_domain(FakeAuth(), "RFN", source="bulk")

    assert source == "bulk"
    assert "Flag" in result.columns
    assert set(result["Flag"]) == {"A"}


# --- Non-standard bulk layouts ----------------------------------------------
#
# Headers below are copied from the real bulk files (checked 2026-11-08);
# the rows are synthetic.


def _csv(header: str, *rows: str) -> str:
    return header + "\n" + "\n".join(rows) + "\n"


WCAD_CSV = _csv(
    "Area Code,Area Code (M49),Area,Item Code,Item,Element Code,Element,WCA Round code,"
    "WCA Round,Census Year Code,Census Year,Unit,Value,Flag,Note",
    '"2","\'004","Afghanistan","27002","Holdings","60850","Number","2000","2000",'
    '"200203","2002/03","No","3044670.000000","A","n"',
    '"3","\'008","Albania","27002","Holdings","60850","Number","2000","2000",'
    '"1998","1998","No","466809.000000","A",',
    '"3","\'008","Albania","27002","Holdings","60850","Number","2010","2010",'
    '"2012","2012","No","324013.000000","A",',
)

TCLI_CSV = _csv(
    "Area Code,Area Code (M49),Area,Item Code,Item Code (CPC),Item,Indicator Code,"
    "Indicator,Year Code,Year,Unit,Value,Flag,Note",
    '"2","\'004","Afghanistan","515","\'01341","Apples","501","Import dependency ratio",'
    '"2010","2010","","0.130000","E",',
    '"2","\'004","Afghanistan","515","\'01341","Apples","502","Self-sufficiency ratio",'
    '"2010","2010","","0.870000","E",',
)

FA_CSV = _csv(
    "Recipient Country Code,Recipient Country Code (M49),Recipient Country,Item Code,Item,"
    "Element Code,Element,Year Code,Year,Unit,Value,Flag,Note",
    '"2","\'004","Afghanistan","10109","Blended And Mix","500","Food aid received",'
    '"1990","1990","t","1992.000000","X","WFP"',
)

AF_CSV = _csv(
    "Area Code,Area Code (M49),Area,Indicator Code,Indicator,Degree Code,Degree,Sex Code,"
    "Sex Code (SDG),Sex,Institution Code,Institution,Year Code,Year,Unit,Value,Flag,Note",
    '"3","\'008","Albania","8100","Researchers (FTE)","100","Total","1","_T","Total",'
    '"200","Government","2023","2023","No","291.400000","A",',
    '"3","\'008","Albania","8100","Researchers (FTE)","100","Total","2","M","Male",'
    '"200","Government","2023","2023","No","150.000000","A",',
)

ET_CSV = _csv(
    "Area Code,Area Code (M49),Area,Months Code,Months,Element Code,Element,Year Code,Year,"
    "Unit,Value,Flag",
    '"2","\'004","Afghanistan","7001","January","7271","Temperature change","1961","1961",'
    '"C","0.767000","E"',
    '"2","\'004","Afghanistan","7002","February","7271","Temperature change","1961","1961",'
    '"C","0.031000","E"',
)

PE_CSV = _csv(
    "Area Code,Area Code (M49),Area,Element Code,Element,ISO Currency Code,Currency,"
    "Year Code,Year,Months Code,Months,Unit,Value,Flag",
    '"2","\'004","Afghanistan","LCU","Local currency units per USD","AFA","Afghani","1970",'
    '"1970","7021","Annual value","","44.99","X"',
    '"2","\'004","Afghanistan","LCU","Local currency units per USD","AFA","Afghani","1970",'
    '"1970","7001","January","","38.69","X"',
)

OEA_CSV = _csv(
    "Area Code,Area Code (M49),Area,Source Code,Source,Indicator Code,Indicator,Sex Code,"
    "Sex,Element Code,Element,Year Code,Year,Unit,Value,Flag,Note",
    '"2","\'004","Afghanistan","3044","FAO Model","21160","Employment in AFS","1","Total",'
    '"6199","Value","2000","2000","1000 No","3253.94","E",',
    '"2","\'004","Afghanistan","3021","ILO survey","21160","Employment in AFS","1","Total",'
    '"6199","Value","2000","2000","1000 No","3100.00","X",',
)

SURVEY_CSV = _csv(
    "Survey Code,Survey,Geographic Level Code,Geographic Level,Food Group Code,Food Group,"
    "Indicator Code,Indicator,Element Code,Element,Unit,Value,Flag,Note",
    '"004_2020","Afghanistan - 2020","10000","National","FG0","All food groups","3302",'
    '"Energy apparent intake","6128A","Average","kcal/cap/d","2352.0","E",',
)

TRADE_MATRIX_CSV = _csv(
    "Reporter Country Code,Reporter Country Code (M49),Reporter Countries,"
    "Partner Country Code,Partner Country Code (M49),Partner Countries,Item Code,"
    "Item Code (CPC),Item,Element Code,Element,Year Code,Year,Unit,Value,Flag",
    '"2","\'004","Afghanistan","9","\'032","Argentina","341","\'21910.90","Cake",'
    '"5610","Import quantity","2017","2017","t","463.11","A"',
)

DONOR_CSV = _csv(
    "Donor Code,Donor Code (M49),Donor,Recipient Country Code,Recipient Country Code (M49),"
    "Recipient Country,Item Code,Item,Element Code,Element,Purpose Code,Purpose,Year Code,"
    "Year,Unit,Value,Flag,Note",
    '"1033","\'F1033","CGIAR","5000","\'001","World","22040","Commitment","6110",'
    '"Value US$","310","Agriculture","2022","2022","million USD","110.53","X",',
)


def _bulk(monkeypatch, domain_code: str, csv_text: str) -> pd.DataFrame:
    _install_fake_bulk_requests(monkeypatch, domain_code=domain_code, csv_text=csv_text)
    result, source = fetch_domain(FakeAuth(), domain_code, source="bulk")
    assert source == "bulk"
    assert list(result.columns) == RAW_COLUMNS
    return result


def test_bulk_wcad_maps_census_year_to_year_and_drops_wca_round(monkeypatch):
    result = _bulk(monkeypatch, "WCAD", WCAD_CSV)

    assert list(result["Year"]) == [2002, 1998, 2012]
    assert list(result["Year Code"]) == ["200203", "1998", "2012"]
    # One variable across both WCA rounds, not one per round.
    assert set(result["Item Code"]) == {"27002"}
    assert set(result["Element Code"]) == {"60850"}
    assert list(result["Area Code"]) == ["2", "3", "3"]


def test_bulk_wcad_refuses_a_census_year_collision(monkeypatch):
    """Two censuses starting in the same year for one country would share a
    key once Census Year becomes Year; that must fail, not be averaged."""
    colliding = WCAD_CSV + (
        '"3","\'008","Albania","27002","Holdings","60850","Number","2000","2000",'
        '"199899","1998/99","No","1.0","A",\n'
    )
    with pytest.raises(ValueError, match="sharing a key"):
        _bulk(monkeypatch, "WCAD", colliding)


def test_bulk_indicator_takes_the_element_role_when_there_is_no_element(monkeypatch):
    result = _bulk(monkeypatch, "TCLI", TCLI_CSV)

    assert list(result["Element Code"]) == ["501", "502"]
    assert list(result["Element"]) == ["Import dependency ratio", "Self-sufficiency ratio"]
    assert set(result["Item Code"]) == {"515"}  # the CPC code column is ignored
    assert set(result["Unit"]) == {""}  # a blank unit is "", not NaN


def test_bulk_recipient_country_is_used_as_the_area(monkeypatch):
    result = _bulk(monkeypatch, "FA", FA_CSV)

    assert list(result["Area Code"]) == ["2"]
    assert list(result["Area"]) == ["Afghanistan"]
    assert list(result["Element Code"]) == ["500"]


def test_bulk_extra_dimensions_fold_into_a_composite_item(monkeypatch):
    result = _bulk(monkeypatch, "AF", AF_CSV)

    assert list(result["Element Code"]) == ["8100", "8100"]
    assert list(result["Item Code"]) == ["100|1|200", "100|2|200"]
    assert list(result["Item"]) == ["Total | Total | Government", "Total | Male | Government"]


def test_bulk_months_become_the_item(monkeypatch):
    result = _bulk(monkeypatch, "ET", ET_CSV)

    assert list(result["Element Code"]) == ["7271", "7271"]
    assert list(result["Item Code"]) == ["7001", "7002"]
    assert list(result["Item"]) == ["January", "February"]


def test_bulk_iso_currency_code_pairs_with_currency_label(monkeypatch):
    result = _bulk(monkeypatch, "PE", PE_CSV)

    assert list(result["Element Code"]) == ["LCU", "LCU"]
    assert list(result["Item Code"]) == ["AFA|7021", "AFA|7001"]
    assert list(result["Item"]) == ["Afghani | Annual value", "Afghani | January"]


def test_bulk_indicator_leads_the_item_when_element_is_present(monkeypatch):
    result = _bulk(monkeypatch, "OEA", OEA_CSV)

    assert list(result["Element Code"]) == ["6199", "6199"]
    assert list(result["Item Code"]) == ["21160|3044|1", "21160|3021|1"]
    assert result["Item"].iloc[0] == "Employment in AFS | FAO Model | Total"


def test_bulk_standard_layout_with_an_extra_dimension_keeps_item_and_warns(monkeypatch, caplog):
    """CP/PP (Months), GCE etc. (Source): unchanged mapping, matching the
    API path, but the averaging over the extra column is logged."""
    csv_text = _csv(
        "Area Code,Area Code (M49),Area,Item Code,Item,Element Code,Element,Months Code,"
        "Months,Year Code,Year,Unit,Value,Flag",
        '"2","\'004","Afghanistan","23013","CPI","6125","Value","7001","January","2010",'
        '"2010","","100.0","X"',
        '"2","\'004","Afghanistan","23013","CPI","6125","Value","7002","February","2010",'
        '"2010","","101.0","X"',
    )
    with caplog.at_level(logging.WARNING):
        result = _bulk(monkeypatch, "CP", csv_text)

    assert set(result["Item Code"]) == {"23013"}
    assert set(result["Unit"]) == {""}
    assert "['Months Code']" in caplog.text


@pytest.mark.parametrize("domain_code", ["FDIQ", "HCES", "HS", "MDDW", "RLIS"])
def test_bulk_survey_domains_fail_with_a_clear_message(monkeypatch, domain_code):
    with pytest.raises(UnsupportedBulkLayoutError, match=rf"'{domain_code}' is a survey table"):
        _bulk(monkeypatch, domain_code, SURVEY_CSV)


@pytest.mark.parametrize(
    ("domain_code", "csv_text"),
    [
        ("TM", TRADE_MATRIX_CSV),
        ("RFM", TRADE_MATRIX_CSV),
        ("FT", TRADE_MATRIX_CSV),
        ("EA", DONOR_CSV),
    ],
)
def test_bulk_bilateral_domains_fail_with_a_clear_message(monkeypatch, domain_code, csv_text):
    with pytest.raises(UnsupportedBulkLayoutError, match=rf"'{domain_code}' is a bilateral table"):
        _bulk(monkeypatch, domain_code, csv_text)


def test_bulk_layout_without_a_year_column_fails_with_a_clear_message(monkeypatch):
    csv_text = _csv(
        "Area Code,Area,Item Code,Item,Element Code,Element,Unit,Value,Flag",
        '"2","Afghanistan","1","x","2","y","t","1.0","A"',
    )
    with pytest.raises(UnsupportedBulkLayoutError, match="has no year column"):
        _bulk(monkeypatch, "XX", csv_text)


def test_bulk_unsupported_layout_is_reported_by_build_without_crashing(monkeypatch, caplog):
    """The CLI's per-domain error handling logs the explicit reason and
    caches nothing."""
    from faostat_corr import cli

    def fail_if_called(*args, **kwargs):
        raise AssertionError("an unsupported domain must not be cached")

    _install_fake_bulk_requests(monkeypatch, domain_code="TM", csv_text=TRADE_MATRIX_CSV)
    monkeypatch.setattr(cli, "AuthManager", FakeAuth)
    monkeypatch.setattr(cli, "save_raw", fail_if_called)

    with caplog.at_level(logging.ERROR):
        cli.build(["TM"], source="bulk")

    assert "'TM' is a bilateral table" in caplog.text
