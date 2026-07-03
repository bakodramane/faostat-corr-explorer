from __future__ import annotations

import faostat
import pandas as pd

from faostat_corr.access.auth import AuthManager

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


def fetch_domain(
    auth: AuthManager, domain_code: str, pars: dict | None = None
) -> pd.DataFrame:
    """Fetch a FAOSTAT domain via the API (targeted pull when `pars` is given,
    full domain otherwise).

    The FAOSTAT API returns every field as a string; `Value` and `Year` are
    coerced to numeric here rather than relying on the faostat package's
    strval=False path, which eval()s raw API strings.
    """
    df = auth.call(
        faostat.get_data_df,
        domain_code,
        pars=pars or {},
        strval=True,
        limit=-1,
    )
    if df.empty:
        raise ValueError(f"No data returned for domain {domain_code!r}.")

    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    return df
