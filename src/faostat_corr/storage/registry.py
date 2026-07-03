from __future__ import annotations

import pandas as pd


def build_variable_registry(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (domain_code, element_code, item_code) variable, with a
    display label and basic coverage stats, derived from the raw long-format
    cache for a domain.
    """
    grouped = raw.groupby(["Domain Code", "Element Code", "Item Code"], dropna=False)
    registry = grouped.agg(
        domain=("Domain", "first"),
        element=("Element", "first"),
        item=("Item", "first"),
        unit=("Unit", "first"),
        n_observations=("Value", "count"),
        n_areas=("Area Code", "nunique"),
        year_min=("Year", "min"),
        year_max=("Year", "max"),
    ).reset_index()

    registry = registry.rename(
        columns={
            "Domain Code": "domain_code",
            "Element Code": "element_code",
            "Item Code": "item_code",
        }
    )
    registry["variable_id"] = list(
        zip(registry["domain_code"], registry["element_code"], registry["item_code"])
    )
    registry["label"] = (
        registry["element"] + " - " + registry["item"] + " (" + registry["unit"] + ")"
    )
    return registry


def build_area_registry(area_codes: pd.DataFrame) -> pd.DataFrame:
    """Flag individual countries vs aggregate areas (regions, income groups,
    World) from the FAOSTAT area code list (label, code, aggregate_type),
    using the FAO coding convention: aggregate_type == '0' marks an
    individual country; any other value ('+' totals, '>' member lists)
    marks an aggregate.
    """
    registry = area_codes.rename(columns={"label": "area", "code": "area_code"}).copy()
    registry["is_aggregate"] = registry["aggregate_type"] != "0"
    return registry[["area_code", "area", "aggregate_type", "is_aggregate"]]
