"""Human-readable names and descriptions for FAOSTAT domain codes.

Domain drop-downs in the app show the bare code (e.g. "QCL") alongside a
short title so that users who don't know every FAOSTAT domain by heart can
still choose. The longer description is used for tooltips and the
"About these domains" panel.

Codes not listed here (new or rare domains) fall back to the bare code, so
the app never fails on an unknown domain.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DomainInfo:
    code: str
    group: str
    title: str
    description: str


_PRODUCTION = "Production"
_TRADE = "Trade"
_FOOD_BALANCES = "Food balances"
_FOOD_SECURITY = "Food security, food and diet"
_LAND = "Land, inputs and sustainability"
_EMISSIONS = "Climate change: agrifood systems emissions"
_PRICES = "Prices"
_INVESTMENT = "Investment and macro-economic indicators"
_POPULATION = "Population and employment"
_FORESTRY = "Forestry"
_OTHER = "Other domains"
_ARCHIVES = "Discontinued archives"

_ARCHIVE_NOTE = " Discontinued archive, kept for historical series only."

_DOMAINS: tuple[DomainInfo, ...] = (
    # Production
    DomainInfo(
        "QCL",
        _PRODUCTION,
        "Crops and livestock products",
        "Production since 1961: area harvested, yield and production quantity for crops. "
        "For livestock it covers stocks, producing or slaughtered animals, and production "
        "of meat, milk, eggs and honey.",
    ),
    DomainInfo(
        "QI",
        _PRODUCTION,
        "Production indices",
        "Gross and net volume index numbers (base 2014-2016 = 100), including per capita.",
    ),
    DomainInfo(
        "QV",
        _PRODUCTION,
        "Value of agricultural production",
        "Gross production value in current and constant US dollars and international "
        "dollars, plus net production value.",
    ),
    # Trade
    DomainInfo(
        "TCL",
        _TRADE,
        "Crops and livestock products trade",
        "Import and export quantity and value per reporting country against the rest of the world.",
    ),
    DomainInfo(
        "TM",
        _TRADE,
        "Detailed trade matrix",
        "Bilateral flows from a reporter to each partner country.",
    ),
    DomainInfo(
        "TI",
        _TRADE,
        "Trade indices",
        "Import and export value, quantity and unit value indices (base 2014-2016 = 100).",
    ),
    DomainInfo(
        "TCLI",
        _TRADE,
        "Trade indicators",
        "Import dependency, export shares and trade openness.",
    ),
    # Food balances
    DomainInfo(
        "FBS",
        _FOOD_BALANCES,
        "Food Balances (2010 onward)",
        "Current methodology. Supply, utilization and per capita food supply by food group or commodity.",
    ),
    DomainInfo(
        "FBSH",
        _FOOD_BALANCES,
        "Food Balances (up to 2013, old methodology)",
        "Old methodology and population. Use it only for years before 2010, and flag it "
        "clearly if it is combined with FBS.",
    ),
    DomainInfo(
        "SCL",
        _FOOD_BALANCES,
        "Supply Utilization Accounts (2010 onward)",
        "Balances for about 480 primary and processed products, finer than FBS.",
    ),
    DomainInfo(
        "CB",
        _FOOD_BALANCES,
        "Commodity Balances, non-food (2010 onward)",
        "Commodity balances for non-food products such as fibres, tobacco and rubber.",
    ),
    DomainInfo(
        "CBH",
        _FOOD_BALANCES,
        "Commodity Balances, non-food (up to 2013, old methodology)",
        "Commodity balances for non-food products under the old methodology.",
    ),
    # Food security, food and diet
    DomainInfo(
        "FS",
        _FOOD_SECURITY,
        "Suite of Food Security Indicators",
        "Undernourishment (SDG 2.1.1), food insecurity (FIES, SDG 2.1.2), dietary energy "
        "supply, child stunting, wasting and overweight, adult obesity, anaemia, "
        "breastfeeding and others. Country values for undernourishment and FIES are "
        "3-year averages.",
    ),
    DomainInfo(
        "CAHD",
        _FOOD_SECURITY,
        "Cost and Affordability of a Healthy Diet",
        "Cost per person per day, and the share and number of people unable to afford it.",
    ),
    DomainInfo(
        "SUA",
        _FOOD_SECURITY,
        "Food availability by food group",
        "Food availability by food group, from supply utilization accounts.",
    ),
    DomainInfo(
        "FDIQ",
        _FOOD_SECURITY,
        "Food intake from dietary surveys",
        "Food intake from individual quantitative dietary surveys.",
    ),
    DomainInfo(
        "HCES",
        _FOOD_SECURITY,
        "Apparent food intake from household surveys",
        "Apparent food intake from household consumption and expenditure surveys.",
    ),
    DomainInfo(
        "MDDW",
        _FOOD_SECURITY,
        "Minimum Dietary Diversity for Women",
        "Share of women meeting the minimum dietary diversity threshold.",
    ),
    # Land, inputs and sustainability
    DomainInfo(
        "RL",
        _LAND,
        "Land Use",
        "Agricultural land, cropland, pastures, forest and irrigation.",
    ),
    DomainInfo("LC", _LAND, "Land Cover", "Land cover areas from satellite products."),
    DomainInfo(
        "RFN",
        _LAND,
        "Fertilizers by nutrient",
        "Fertilizer use, production and trade by nutrient (N, P₂O₅, K₂O).",
    ),
    DomainInfo("RFB", _LAND, "Fertilizers by product", "Fertilizer statistics by product."),
    DomainInfo(
        "RFM",
        _LAND,
        "Detailed fertilizer trade matrix",
        "Bilateral fertilizer trade flows between reporter and partner countries.",
    ),
    DomainInfo("RP", _LAND, "Pesticides use", "Use of pesticides by type."),
    DomainInfo("RT", _LAND, "Pesticides trade", "Import and export of pesticides."),
    DomainInfo("ESB", _LAND, "Cropland nutrient balance", "Nutrient inputs and outputs on cropland."),
    DomainInfo(
        "EMN",
        _LAND,
        "Livestock manure",
        "Nitrogen flows from livestock manure: excreted, applied to soils and left on pastures.",
    ),
    DomainInfo(
        "EK",
        _LAND,
        "Livestock patterns",
        "Livestock units per area of agricultural land.",
    ),
    DomainInfo("BE", _LAND, "Bioenergy", "Production and use of bioenergy."),
    DomainInfo("ET", _LAND, "Temperature change on land", "Temperature change on land."),
    # Climate change: agrifood systems emissions
    DomainInfo(
        "GT",
        _EMISSIONS,
        "Emissions totals",
        "Agrifood systems emissions totals (CO₂, CH₄, N₂O and CO₂eq).",
    ),
    DomainInfo("GCE", _EMISSIONS, "Emissions from crops", "Greenhouse gas emissions from crops."),
    DomainInfo("GLE", _EMISSIONS, "Emissions from livestock", "Greenhouse gas emissions from livestock."),
    DomainInfo("GF", _EMISSIONS, "Emissions from forests", "Greenhouse gas emissions from forests."),
    DomainInfo("GI", _EMISSIONS, "Emissions from fires", "Greenhouse gas emissions from fires."),
    DomainInfo(
        "GV",
        _EMISSIONS,
        "Emissions from drained organic soils",
        "Greenhouse gas emissions from drained organic soils.",
    ),
    DomainInfo(
        "GN",
        _EMISSIONS,
        "Emissions from energy use in agriculture",
        "Greenhouse gas emissions from energy use in agriculture.",
    ),
    DomainInfo(
        "GPP",
        _EMISSIONS,
        "Emissions from pre- and post-production",
        "Greenhouse gas emissions from pre- and post-production activities.",
    ),
    DomainInfo(
        "EM",
        _EMISSIONS,
        "Emissions indicators",
        "Emissions shares and per capita emissions.",
    ),
    DomainInfo(
        "EI",
        _EMISSIONS,
        "Emissions intensities",
        "Emissions intensities (kg CO₂eq per kg of product).",
    ),
    # Prices
    DomainInfo("PP", _PRICES, "Producer prices", "Prices received by farmers for primary products."),
    DomainInfo("CP", _PRICES, "Consumer price indices", "Consumer price indices, including food."),
    DomainInfo("PD", _PRICES, "Deflators", "GDP and value-added deflators."),
    DomainInfo("PE", _PRICES, "Exchange rates", "Exchange rates against the US dollar."),
    # Investment and macro-economic indicators
    DomainInfo(
        "IG",
        _INVESTMENT,
        "Government expenditure on agriculture",
        "Government expenditure on agriculture, including the agriculture orientation index (SDG 2.a.1).",
    ),
    DomainInfo("IC", _INVESTMENT, "Credit to agriculture", "Credit to agriculture."),
    DomainInfo(
        "FDI",
        _INVESTMENT,
        "Foreign direct investment",
        "Foreign direct investment flows to agriculture, forestry and fishing.",
    ),
    DomainInfo(
        "EA",
        _INVESTMENT,
        "Development flows to agriculture",
        "Development flows to agriculture (OECD Creditor Reporting System).",
    ),
    DomainInfo(
        "MK",
        _INVESTMENT,
        "Macro indicators",
        "Macro indicators: GDP, value added and capital formation.",
    ),
    DomainInfo("CS", _INVESTMENT, "Capital stock", "Capital stock in agriculture."),
    # Population and employment
    DomainInfo(
        "OA",
        _POPULATION,
        "Annual population",
        "UN World Population Prospects, 1950-2100 including projections.",
    ),
    DomainInfo(
        "OEA",
        _POPULATION,
        "Employment in agriculture, forestry and fishing",
        "Employment in agriculture, forestry and fishing (ILO).",
    ),
    DomainInfo("OER", _POPULATION, "Rural employment indicators", "Rural employment indicators (ILO)."),
    # Forestry
    DomainInfo("FO", _FORESTRY, "Forestry production and trade", "Forestry production and trade."),
    DomainInfo("FOP", _FORESTRY, "Pulp and paper capacities", "Pulp and paper capacities survey."),
    # Other domains
    DomainInfo("SDGB", _OTHER, "SDG indicators", "SDG indicators under FAO custodianship."),
    DomainInfo(
        "WCAD",
        _OTHER,
        "World Census of Agriculture",
        "Structural data such as holdings, tenure and sex of holder. There are no regional or global aggregates.",
    ),
    DomainInfo(
        "GFDI",
        _OTHER,
        "Food value chain",
        "Value shares by industry and primary factors.",
    ),
    DomainInfo("RLIS", _OTHER, "Rural livelihoods indicators", "Rural livelihoods indicators."),
    # Discontinued archives
    DomainInfo("FA", _ARCHIVES, "Food aid shipments (WFP)", "WFP food aid shipments." + _ARCHIVE_NOTE),
    DomainInfo("FT", _ARCHIVES, "Forestry trade flows", "Forestry trade flows." + _ARCHIVE_NOTE),
    DomainInfo(
        "PA",
        _ARCHIVES,
        "Producer prices (before 1991)",
        "Producer prices, old series before 1991." + _ARCHIVE_NOTE,
    ),
    DomainInfo(
        "RA",
        _ARCHIVES,
        "Fertilizers archive (before 2002)",
        "Fertilizers archive, before 2002." + _ARCHIVE_NOTE,
    ),
    DomainInfo("RM", _ARCHIVES, "Machinery", "Agricultural machinery." + _ARCHIVE_NOTE),
    DomainInfo("RY", _ARCHIVES, "Machinery archive", "Agricultural machinery archive." + _ARCHIVE_NOTE),
    DomainInfo("HS", _ARCHIVES, "Household surveys indicators", "Household surveys indicators." + _ARCHIVE_NOTE),
    DomainInfo("AE", _ARCHIVES, "ASTI research expenditures", "ASTI research expenditures." + _ARCHIVE_NOTE),
    DomainInfo("AF", _ARCHIVES, "ASTI researchers", "ASTI researchers." + _ARCHIVE_NOTE),
)

DOMAIN_INFO: dict[str, DomainInfo] = {d.code: d for d in _DOMAINS}
DOMAIN_GROUPS: tuple[str, ...] = tuple(dict.fromkeys(d.group for d in _DOMAINS))


def domain_info(code: str) -> DomainInfo | None:
    """The catalogue entry for a domain code, or None if it isn't listed."""
    return DOMAIN_INFO.get(str(code).upper())


def domain_label(code: str) -> str:
    """Drop-down label for a domain: "QCL – Crops and livestock products".

    Unknown codes, and placeholder options such as "(any)", are returned
    unchanged.
    """
    info = domain_info(code)
    return f"{code} – {info.title}" if info else str(code)


def domain_help(codes) -> str:
    """Markdown tooltip text describing each of the given domain codes."""
    lines = []
    for code in codes:
        info = domain_info(code)
        if info:
            lines.append(f"- **{code} – {info.title}** ({info.group}): {info.description}")
    return "\n".join(lines)
