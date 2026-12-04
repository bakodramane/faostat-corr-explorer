from __future__ import annotations

import pandas as pd

from faostat_corr.engine.relationships import build_relationship_lookup, classify_pair


def _registry() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # QCL wheat: area harvested / production / yield - an identity trio.
            {
                "variable_id": ("QCL", "5312", "15"),
                "domain_code": "QCL",
                "item_code": "15",
                "item": "Wheat",
                "element": "Area harvested",
            },
            {
                "variable_id": ("QCL", "5510", "15"),
                "domain_code": "QCL",
                "item_code": "15",
                "item": "Wheat",
                "element": "Production",
            },
            {
                "variable_id": ("QCL", "5419", "15"),
                "domain_code": "QCL",
                "item_code": "15",
                "item": "Wheat",
                "element": "Yield",
            },
            # QCL maize production: same domain, same item as nothing else here,
            # different item from wheat - an ordinary, unrelated pair.
            {
                "variable_id": ("QCL", "5510", "56"),
                "domain_code": "QCL",
                "item_code": "56",
                "item": "Maize",
                "element": "Production",
            },
            # QV wheat value of production: derived_domain vs QCL wheat quantity.
            {
                "variable_id": ("QV", "152", "15"),
                "domain_code": "QV",
                "item_code": "15",
                "item": "Wheat",
                "element": "Gross Production Value",
            },
            # RL wheat area: different domain, same item code AND label as QCL
            # wheat - a genuine same_item pair.
            {
                "variable_id": ("RL", "5110", "15"),
                "domain_code": "RL",
                "item_code": "15",
                "item": "Wheat",
                "element": "Land area",
            },
            # A different domain reusing code "15" for an unrelated item - same
            # code, different label, must NOT be flagged same_item.
            {
                "variable_id": ("XY", "9999", "15"),
                "domain_code": "XY",
                "item_code": "15",
                "item": "Some unrelated thing",
                "element": "Some element",
            },
        ]
    )


def test_identity_pair_within_same_domain_and_item():
    lookup = build_relationship_lookup(_registry())
    area = ("QCL", "5312", "15")
    production = ("QCL", "5510", "15")
    yield_ = ("QCL", "5419", "15")

    assert classify_pair(area, production, lookup) == "identity"
    assert classify_pair(production, yield_, lookup) == "identity"
    assert classify_pair(area, yield_, lookup) == "identity"
    # Order must not matter.
    assert classify_pair(production, area, lookup) == "identity"


def test_same_item_and_different_item_within_domain_is_not_identity():
    lookup = build_relationship_lookup(_registry())
    wheat_production = ("QCL", "5510", "15")
    maize_production = ("QCL", "5510", "56")

    # Same domain, same element role (both "production"), different items:
    # not an identity pair (roles must differ AND item must match).
    assert classify_pair(wheat_production, maize_production, lookup) == "none"


def test_derived_domain_pair_matches_either_order():
    lookup = build_relationship_lookup(_registry())
    qcl_wheat = ("QCL", "5510", "15")
    qv_wheat = ("QV", "152", "15")

    assert classify_pair(qcl_wheat, qv_wheat, lookup) == "derived_domain"
    assert classify_pair(qv_wheat, qcl_wheat, lookup) == "derived_domain"


def test_same_item_pair_requires_matching_code_and_label():
    lookup = build_relationship_lookup(_registry())
    qcl_wheat = ("QCL", "5510", "15")
    rl_wheat = ("RL", "5110", "15")
    xy_unrelated = ("XY", "9999", "15")

    assert classify_pair(qcl_wheat, rl_wheat, lookup) == "same_item"
    # Same item_code ("15") but a different item label -> must not match,
    # since a coincidental numeric code collision is not the same item
    # (review item A4's explicit warning against assuming codes align
    # across domains).
    assert classify_pair(qcl_wheat, xy_unrelated, lookup) == "none"


def test_unknown_variable_classifies_as_none():
    lookup = build_relationship_lookup(_registry())
    known = ("QCL", "5510", "15")
    unknown = ("ZZ", "0", "0")

    assert classify_pair(known, unknown, lookup) == "none"
    assert classify_pair(unknown, known, lookup) == "none"


# --- Rules added for the full FAOSTAT catalogue -----------------------------

from faostat_corr.engine.relationships import (  # noqa: E402
    NEAR_IDENTICAL_ABS_R,
    RELATIONSHIP_CLASSES,
    classify_pairs,
)


def _lookup(rows: list[tuple[str, str, str, str, str]]):
    """(domain, element_code, element, item_code, item) rows -> lookup."""
    registry = pd.DataFrame(
        [
            {
                "variable_id": (domain, element_code, item_code),
                "domain_code": domain,
                "item_code": item_code,
                "item": item,
                "element": element,
            }
            for domain, element_code, element, item_code, item in rows
        ]
    )
    return build_relationship_lookup(registry)


def _classify(lookup, a, b, r=None):
    return classify_pair(a, b, lookup, r=r)


def test_unit_currency_and_basis_variants_are_identity():
    lookup = _lookup(
        [
            ("QV", "58", "Gross Production Value (constant 2014-2016 thousand I$)", "116", "Potatoes"),
            ("QV", "57", "Gross Production Value (constant 2014-2016 thousand US$)", "116", "Potatoes"),
            ("PP", "5532", "Producer Price (USD/tonne)", "15", "Wheat"),
            ("PP", "5539", "Producer Price Index (2014-2016 = 100)", "15", "Wheat"),
            ("PE", "LCU", "Local currency units per USD", "1", "Afghani | Annual value"),
            ("PE", "SLC", "Standard local currency units per USD", "1", "Afghani | Annual value"),
            ("MK", "6110", "Value US$", "22008", "Gross Domestic Product"),
            ("MK", "6119", "Value US$ per capita", "22008", "Gross Domestic Product"),
            ("SDGB", "6121", "Value", "1", "Indicator"),
            ("SDGB", "6132", "Confidence interval: Lower bound", "1", "Indicator"),
        ]
    )
    pairs = [
        (("QV", "58", "116"), ("QV", "57", "116")),
        (("PP", "5532", "15"), ("PP", "5539", "15")),
        (("PE", "LCU", "1"), ("PE", "SLC", "1")),
        (("MK", "6110", "22008"), ("MK", "6119", "22008")),
        (("SDGB", "6121", "1"), ("SDGB", "6132", "1")),
    ]
    for a, b in pairs:
        assert _classify(lookup, a, b) == "identity", (a, b)


def test_nutrient_and_emission_chains_are_identity():
    lookup = _lookup(
        [
            ("SCL", "261", "Calories/Year", "56", "Maize (corn)"),
            ("SCL", "5141", "Food supply quantity (tonnes)", "56", "Maize (corn)"),
            ("SCL", "674", "Fat supply quantity (g/capita/day)", "56", "Maize (corn)"),
            ("EMN", "5111", "Stocks", "1049", "Swine, market"),
            ("EMN", "72380", "Manure left on pasture (N content)", "1049", "Swine, market"),
            ("GLE", "72256", "Enteric fermentation (Emissions CH4)", "1049", "Swine, market"),
            ("GLE", "72386", "Manure management (Emissions N2O)", "1049", "Swine, market"),
            ("TI", "462", "Export Quantity Index (2014-2016 = 100)", "15", "Wheat"),
            ("TI", "465", "Export Unit/Value Index (2014-2016 = 100)", "15", "Wheat"),
            ("OA", "511", "Total Population - Both sexes", "3010", "Population - Est. & Proj."),
            ("OA", "513", "Total Population - Female", "3010", "Population - Est. & Proj."),
            ("FBS", "5301", "Domestic supply quantity", "2511", "Wheat and products"),
            ("FBS", "5511", "Production", "2511", "Wheat and products"),
        ]
    )
    pairs = [
        (("SCL", "261", "56"), ("SCL", "5141", "56")),
        (("SCL", "674", "56"), ("SCL", "261", "56")),
        (("EMN", "5111", "1049"), ("EMN", "72380", "1049")),
        (("GLE", "72256", "1049"), ("GLE", "72386", "1049")),
        (("TI", "462", "15"), ("TI", "465", "15")),
        (("OA", "511", "3010"), ("OA", "513", "3010")),
        (("FBS", "5301", "2511"), ("FBS", "5511", "2511")),
    ]
    for a, b in pairs:
        assert _classify(lookup, a, b) == "identity", (a, b)


def test_independent_elements_of_one_item_are_not_identity():
    lookup = _lookup(
        [
            ("TCL", "5610", "Import quantity", "15", "Wheat"),
            ("TCL", "5622", "Import value", "15", "Wheat"),
            ("TCL", "5910", "Export quantity", "15", "Wheat"),
            ("SCL", "5510", "Production", "15", "Wheat"),
            ("SCL", "5910", "Export quantity", "15", "Wheat"),
            ("SCL", "5520", "Feed", "15", "Wheat"),
        ]
    )
    pairs = [
        (("TCL", "5610", "15"), ("TCL", "5622", "15")),  # quantity vs value
        (("TCL", "5610", "15"), ("TCL", "5910", "15")),  # imports vs exports
        (("SCL", "5510", "15"), ("SCL", "5910", "15")),  # production vs exports
        (("SCL", "5510", "15"), ("SCL", "5520", "15")),  # production vs feed
    ]
    for a, b in pairs:
        assert _classify(lookup, a, b) == "none", (a, b)


def test_nested_items_split_series_and_siblings():
    lookup = _lookup(
        [
            ("EMN", "5111", "Stocks", "1034", "Swine"),
            ("EMN", "5111", "Stocks", "1049", "Swine, market"),
            ("EMN", "5111", "Stocks", "1048", "Swine, breeding"),
            ("SCL", "5510", "Production", "15", "Wheat"),
            ("SCL", "5520", "Feed", "17", "Bran of wheat"),
            ("PE", "LCU", "Local currency units per USD", "1", "Afghani | March"),
            ("PE", "LCU", "Local currency units per USD", "2", "Afghani | April"),
            ("PE", "LCU", "Local currency units per USD", "3", "Lek | April"),
            ("TCL", "5910", "Export quantity", "1", "Skins, pig, wet salted"),
            ("TCL", "5910", "Export quantity", "2", "Skins, calve, wet salted"),
            ("QCL", "5510", "Production", "867", "Meat of cattle with the bone, fresh or chilled"),
            ("QCL", "5510", "Production", "1035", "Meat of pig with the bone, fresh or chilled"),
        ]
    )
    assert _classify(lookup, ("EMN", "5111", "1034"), ("EMN", "5111", "1049")) == "nested_item"
    assert _classify(lookup, ("EMN", "5111", "1048"), ("EMN", "5111", "1049")) == "nested_item"
    assert _classify(lookup, ("SCL", "5510", "15"), ("SCL", "5520", "17")) == "nested_item"
    assert _classify(lookup, ("PE", "LCU", "1"), ("PE", "LCU", "2")) == "nested_item"
    # Different currencies, and different animals' skins or meat: unrelated.
    assert _classify(lookup, ("PE", "LCU", "2"), ("PE", "LCU", "3")) == "none"
    assert _classify(lookup, ("TCL", "5910", "1"), ("TCL", "5910", "2")) == "none"
    assert _classify(lookup, ("QCL", "5510", "867"), ("QCL", "5510", "1035")) == "none"


def test_derived_domain_matches_related_item_labels():
    lookup = _lookup(
        [
            ("QCL", "5111", "Stocks", "1034", "Swine / pigs"),
            ("GLE", "72256", "Enteric fermentation (Emissions CH4)", "1049", "Swine, market"),
            ("EMN", "72380", "Manure left on pasture (N content)", "960", "Cattle, dairy"),
            ("QCL", "5318", "Milk Animals", "882", "Raw milk of cattle"),
        ]
    )
    assert (
        _classify(lookup, ("QCL", "5111", "1034"), ("GLE", "72256", "1049")) == "derived_domain"
    )
    assert _classify(lookup, ("EMN", "72380", "960"), ("QCL", "5318", "882")) == "derived_domain"


def test_generic_word_does_not_make_items_the_same_across_domains():
    rows = [("CP", "6125", "Value", "23013", "Food")]
    # Enough labels containing "food" in other domains to make it generic.
    rows += [
        ("FS", "6120", "Value", str(i), f"Food indicator number {i}") for i in range(40)
    ]
    rows += [("SCL", "5510", "Production", "1", "Infant food")]
    lookup = _lookup(rows)
    assert _classify(lookup, ("CP", "6125", "23013"), ("SCL", "5510", "1")) == "none"


def test_near_identical_needs_r_and_only_fills_in_for_none():
    lookup = _lookup(
        [
            ("QCL", "5510", "Production", "15", "Wheat"),
            ("QCL", "5510", "Production", "56", "Maize"),
            ("QCL", "5312", "Area harvested", "15", "Wheat"),
        ]
    )
    wheat, maize, wheat_area = ("QCL", "5510", "15"), ("QCL", "5510", "56"), ("QCL", "5312", "15")
    assert _classify(lookup, wheat, maize) == "none"
    assert _classify(lookup, wheat, maize, r=0.95) == "none"
    assert _classify(lookup, wheat, maize, r=-NEAR_IDENTICAL_ABS_R) == "near_identical"
    assert _classify(lookup, wheat, maize, r=float("nan")) == "none"
    assert _classify(lookup, wheat, wheat_area, r=1.0) == "identity"
    assert classify_pairs([wheat, wheat], [maize, wheat_area], lookup, r=[1.0, 0.1]) == [
        "near_identical",
        "identity",
    ]
    assert set(classify_pairs([wheat], [maize], lookup)) <= set(RELATIONSHIP_CLASSES)


def test_plain_dict_lookup_still_works():
    registry = _registry()
    plain = {
        variable_id: {"domain_code": d, "item_code": i, "item": item, "element": element}
        for variable_id, d, i, item, element in zip(
            registry["variable_id"],
            registry["domain_code"],
            registry["item_code"],
            registry["item"],
            registry["element"],
        )
    }
    assert classify_pair(("QCL", "5312", "15"), ("QCL", "5510", "15"), plain) == "identity"


def test_supply_accounts_nutrient_groups_and_same_source_products():
    lookup = _lookup(
        [
            ("FBS", "5301", "Domestic supply quantity", "2655", "Wine"),
            ("FBS", "5142", "Food", "2655", "Wine"),
            ("FBS", "664", "Food supply (kcal/capita/day)", "2655", "Wine"),
            ("SUA", "6120", "Value", "1", "Iron supply | Vegetables and their products"),
            ("SUA", "6120", "Value", "2", "Zinc supply | Vegetables and their products"),
            ("SUA", "6120", "Value", "3", "Zinc supply | Fruits and their products"),
            ("QCL", "5510", "Production", "1127", "Meat of camels, fresh or chilled"),
            ("QCL", "5510", "Production", "1128", "Edible offals of camels and other camelids"),
            ("SCL", "5510", "Production", "98", "Flour of triticale"),
            ("SCL", "5510", "Production", "99", "Bran of triticale"),
            ("QCL", "5510", "Production", "882", "Raw milk of cattle"),
            ("QCL", "5510", "Production", "867", "Meat of cattle with the bone, fresh or chilled"),
        ]
    )
    assert _classify(lookup, ("FBS", "5301", "2655"), ("FBS", "5142", "2655")) == "identity"
    assert _classify(lookup, ("FBS", "5301", "2655"), ("FBS", "664", "2655")) == "identity"
    assert _classify(lookup, ("SUA", "6120", "1"), ("SUA", "6120", "2")) == "identity"
    assert _classify(lookup, ("SUA", "6120", "2"), ("SUA", "6120", "3")) == "none"
    assert _classify(lookup, ("QCL", "5510", "1127"), ("QCL", "5510", "1128")) == "nested_item"
    assert _classify(lookup, ("SCL", "5510", "98"), ("SCL", "5510", "99")) == "nested_item"
    # Milk and meat of one animal are separate products, not fixed shares.
    assert _classify(lookup, ("QCL", "5510", "882"), ("QCL", "5510", "867")) == "none"
