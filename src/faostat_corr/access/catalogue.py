from __future__ import annotations

import faostat
import pandas as pd

from faostat_corr.access.auth import AuthManager


def list_datasets(auth: AuthManager) -> pd.DataFrame:
    """All FAOSTAT domains, with codes and release metadata."""
    return auth.call(faostat.list_datasets_df)


def list_parameters(auth: AuthManager, domain_code: str) -> pd.DataFrame:
    """Filterable parameters (area, element, item, year, ...) for a domain."""
    return auth.call(faostat.list_pars_df, domain_code)


def get_codes(auth: AuthManager, domain_code: str, parameter: str) -> pd.DataFrame:
    """Available codes for one parameter/subdimension of a domain."""
    return auth.call(faostat.get_par_df, domain_code, parameter)
