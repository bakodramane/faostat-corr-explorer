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
