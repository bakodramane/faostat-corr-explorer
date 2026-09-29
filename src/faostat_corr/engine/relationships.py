from __future__ import annotations

import pandas as pd

from faostat_corr.transform.wide import VariableId

RELATIONSHIP_CLASSES = ("identity", "same_item", "derived_domain", "none")

# Review item A4: many of a leaderboard's strongest pairs are related by
# construction rather than by any genuine co-movement, and crowd out
# informative pairs from a bounded top-K. Three such relationships are
# recognised here, each checked against the cached data itself (element and
# item labels) rather than an external classification table this session has
# no way to fetch or verify (docs/../improvement_prompt.md ground rule 1).

# --- identity: same domain, same item, two elements that are definitionally
# related (yield = production / area-or-stock, e.g.) ------------------------
#
# Matched on the *label text* FAOSTAT already puts in the cached data's
# Element column, not a numeric element code memorised from training data -
# the labels below are the standard FAOSTAT wording for crop and livestock
# quantity elements and are stable across domains and releases. A label is
# assigned at most one role; two elements of the *same* item are an identity
# pair exactly when their roles differ (any two of area/stock, production,
# and yield are related by division/multiplication with the third).
_IDENTITY_ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "quantity_a": ("area harvested", "producing animals", "slaughtered", "laying", "milk animals"),
    "quantity_b": ("production",),
    "ratio": ("yield", "carcass weight"),
}

# --- derived_domain: a domain computed from another domain's quantities for
# the same item -------------------------------------------------------------
#
# {derived_domain_code: source_domain_code}. Deliberately minimal: only the
# two examples the review named explicitly (QV = quantity x producer price;
# QI = a production index built from QCL quantities), not a guessed larger
# list - extending it needs either FAOSTAT's own domain documentation or
# someone who knows the catalogue, neither available in this session.
DERIVED_SOURCE_DOMAINS: dict[str, str] = {
    "QV": "QCL",  # Value of Agricultural Production
    "QI": "QCL",  # Production Indices
}


def _element_role(element_label: str | None) -> str | None:
    """Which identity role (if any) an element label plays, from its own
    text - see _IDENTITY_ROLE_KEYWORDS. None for an element not in any known
    identity group (most elements: the large majority of pairs are never
    touched by this classifier)."""
    if not element_label:
        return None
    label = element_label.strip().lower()
    for role, keywords in _IDENTITY_ROLE_KEYWORDS.items():
        if any(keyword in label for keyword in keywords):
            return role
    return None


def _is_identity_pair(element_label_a: str | None, element_label_b: str | None) -> bool:
    role_a = _element_role(element_label_a)
    role_b = _element_role(element_label_b)
    return role_a is not None and role_b is not None and role_a != role_b


def build_relationship_lookup(registry: pd.DataFrame) -> dict[VariableId, dict]:
    """A variable_id -> {domain_code, item_code, item, element} lookup from a
    variable registry (storage.registry.build_variable_registry's output, or
    the equivalent multi-domain frame), built once per build/page load so
    classify_pair can look up either side of a pair in O(1) rather than
    re-scanning the registry per pair."""
    return {
        variable_id: {"domain_code": domain_code, "item_code": item_code, "item": item, "element": element}
        for variable_id, domain_code, item_code, item, element in zip(
            registry["variable_id"],
            registry["domain_code"],
            registry["item_code"],
            registry["item"],
            registry["element"],
        )
    }


def classify_pair(
    variable_a: VariableId, variable_b: VariableId, lookup: dict[VariableId, dict]
) -> str:
    """Classify a pair of variables as related by construction - "identity"
    (same domain, same item, definitionally linked elements), "same_item"
    (same item code and item label in two different domains), or
    "derived_domain" (one domain computed from the other for the same item)
    - or "none" if neither variable is in `lookup`, or no rule matches.

    "same_item" additionally checks that both domains' own item *label* text
    agrees, not just the numeric code: a matching code with a different
    label would mean the two domains' item classifications happen to reuse a
    number for different things, not the same item (review item A4's own
    warning: "do not assume ... codes match" across domains) - checking the
    label as well as the code is how that gets verified from the data
    itself, for whichever two domains are actually in scope, rather than a
    hardcoded compatibility table for the ~75 FAOSTAT domains this session
    cannot enumerate.
    """
    info_a = lookup.get(variable_a)
    info_b = lookup.get(variable_b)
    if info_a is None or info_b is None:
        return "none"

    if info_a["domain_code"] == info_b["domain_code"]:
        if info_a["item_code"] == info_b["item_code"] and _is_identity_pair(
            info_a["element"], info_b["element"]
        ):
            return "identity"
        return "none"

    # Different domains from here on.
    domain_pair = (info_a["domain_code"], info_b["domain_code"])
    reverse_pair = (info_b["domain_code"], info_a["domain_code"])
    for derived, source in DERIVED_SOURCE_DOMAINS.items():
        if (derived, source) in (domain_pair, reverse_pair) and info_a["item_code"] == info_b[
            "item_code"
        ]:
            return "derived_domain"

    if (
        info_a["item_code"] == info_b["item_code"]
        and str(info_a["item"]).strip().lower() == str(info_b["item"]).strip().lower()
    ):
        return "same_item"

    return "none"
