"""Flag pairs of variables that are related by definition.

Many of the strongest pairs in a FAOSTAT correlation scan are related by
construction, with no genuine co-movement behind them: a value at constant
I$ against the same value at constant US$, calories against tonnes of the
same food, livestock stocks against the Tier-1 manure and emissions computed
from them, a crop against its bran or flour, an aggregate against one of its
components. Left in, they fill a leaderboard with r = +/-1 rows.

Every rule below is checked against the cached data's own labels (element
and item text, domain codes), so it works for whichever domains are in
scope. The rules, and the class each gives a pair:

identity
    Same domain, same item, two elements that are definitionally linked:
    unit, currency or price-basis variants of one series; a series and its
    per-capita, per-area, share or intensity form; production, area and
    yield; food quantity and its calorie, protein and fat equivalents; the
    livestock and crop emission inventory chain (stocks or area -> nitrogen
    -> emissions); value, quantity and unit-value trade indices; an estimate
    and its confidence bounds; population totals and their components;
    domestic supply and its supply and use components; and two nutrient
    supplies of one food group.

same_item
    Two domains, the same item: matching item code and label, or matching
    label text under two different codes.

nested_item
    One item is an aggregate, component, by-product or copy of the other,
    judged from the item labels: "Swine" and "Swine, market", "Wheat" and
    "Bran of wheat", "Camels" and "Camels and Llamas"; products estimated
    from the same animal, milk, grain or oilseed ("Meat of camels" and
    "Edible offals of camels"); or one series split by month or by sex
    ("Afghani | March" and "Afghani | April").

derived_domain
    One domain is computed from the other (QV from QCL quantities, GLE from
    QCL livestock stocks, FBS from SCL, ...) and the two items match by code
    or by label ("Swine / pigs" and "Swine, market").

near_identical
    None of the rules above applies, but |r| is at least
    NEAR_IDENTICAL_ABS_R. Across hundreds of country-years, independent
    measurements do not agree to three decimal places: a pair this close is
    almost always a unit conversion, a duplicate series or a fixed-share
    split that the label rules could not see. Only assigned where r is known.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd

from faostat_corr.transform.wide import VariableId

RELATIONSHIP_CLASSES = (
    "identity",
    "same_item",
    "nested_item",
    "derived_domain",
    "near_identical",
    "none",
)

# |r| at or above which an otherwise unflagged pair is tagged near_identical.
NEAR_IDENTICAL_ABS_R = 0.999

RELATIONSHIP_DESCRIPTIONS = {
    "identity": "Same item, two elements linked by definition (units, currency, per-capita, "
    "yield, nutrients, emission factors, ...).",
    "same_item": "The same item in two domains.",
    "nested_item": "One item contains, is derived from, or splits the other (aggregate and "
    "component, crop and by-product, monthly or by-sex series).",
    "derived_domain": "One domain is computed from the other for the same item.",
    "near_identical": f"|r| >= {NEAR_IDENTICAL_ABS_R}: numerically the same series.",
    "none": "No relationship by definition detected.",
}

# --- derived_domain ---------------------------------------------------------
#
# {derived_domain_code: source domain codes}. Each entry is a FAOSTAT domain
# documented as compiled from the listed domains' quantities for the same
# items: values and indices from crop and livestock production, livestock
# emissions and manure from livestock stocks, crop emissions from area
# harvested, food balances from the supply utilization accounts, and trade
# indices from trade quantities and values.
DERIVED_SOURCE_DOMAINS: dict[str, tuple[str, ...]] = {
    "QV": ("QCL",),  # Value of Agricultural Production
    "QI": ("QCL",),  # Production Indices
    "EK": ("QCL",),  # Livestock patterns (stocks, livestock units)
    "EMN": ("QCL", "EK"),  # Livestock manure
    "GLE": ("QCL", "EK", "EMN"),  # Emissions from livestock
    "GCE": ("QCL",),  # Emissions from crops
    "EI": ("QCL", "EMN", "GLE", "GCE", "GT"),  # Emissions intensities
    "FBS": ("SCL",),  # Food balances (from supply utilization accounts)
    "TI": ("TCL",),  # Trade indices
}

# --- identity: element families --------------------------------------------
#
# Two different elements of the same item in the same domain are an identity
# pair when they fall in the same family. Matched on the element label text
# FAOSTAT puts in the cached data, as whole-word regular expressions.
_ELEMENT_FAMILIES: dict[str, tuple[str, ...]] = {
    # Area or animal numbers, production and yield: any two give the third.
    "production": (
        r"\barea harvested\b",
        r"\bproducing animals\b",
        r"\bslaughtered\b",
        r"\blaying\b",
        r"\bmilk animals\b",
        r"^production$",
        r"\byield\b",
        r"\bcarcass weight\b",
    ),
    # Food quantity and its nutrient equivalents: fixed composition factors
    # per item, so calories, protein and fat are multiples of the quantity.
    "food_supply": (
        r"^food$",
        r"\bfood supply\b",
        r"\bprotein supply\b",
        r"\bfat supply\b",
        r"^calories/year$",
        r"^proteins/year$",
        r"^fats/year$",
    ),
    # Emission inventories: activity data (stocks, area, energy use, burned
    # area, fertilizer use) times fixed emission or nitrogen factors.
    "emissions": (
        r"\bemissions?\b",
        r"\bremovals\b",
        r"\bmanure\b",
        r"\benteric\b",
        r"\bexcreted\b",
        r"\bn content\b",
        r"\bleaches\b",
        r"\bvolatilises\b",
        r"^stocks$",
        r"\blivestock units\b",
        r"\bshare in total livestock\b",
        r"\bburned area\b",
        r"\bbiomass burned\b",
        r"\bnitrogen fertilizer\b",
        r"\bsynthetic fertilizers\b",
        r"\benergy use\b",
        r"^area harvested$",
        r"^area$",
        r"^production$",
    ),
    # An estimate and its confidence bounds.
    "estimate_interval": (r"^value\b", r"\bconfidence interval\b"),
    # Population totals and their sex and rural/urban components.
    "population": (r"\bpopulation\b",),
    # Trade indices: the unit-value index is the value index over the
    # quantity index, for each trade direction.
    "export_indices": (r"^export (quantity|value|unit/value) index\b",),
    "import_indices": (r"^import (quantity|value|unit/value) index\b",),
}

# Hub elements: related to each listed component, while the components are
# not related to one another. In a supply/utilization account, domestic
# supply is production + imports - exports - stock variation, and equals
# the sum of its uses (food and its nutrient equivalents, feed, seed,
# losses, processing, other uses, tourist consumption); residuals are what
# balances the account.
_SUPPLY_COMPONENTS = (
    r"^production$",
    r"\bimport quantity\b",
    r"\bexport quantity\b",
    r"\bstock variation\b",
    r"^opening stocks$",
    r"^feed$",
    r"^seed$",
    r"^loss(es)?$",
    r"^processed$",
    r"^processing$",
    r"\bother uses\b",
    r"\btourist consumption\b",
    r"\bdomestic supply\b",
    r"\bresiduals\b",
) + _ELEMENT_FAMILIES["food_supply"]
_HUB_ELEMENTS: tuple[tuple[re.Pattern, tuple[re.Pattern, ...]], ...] = (
    (
        re.compile(r"\b(domestic supply|residuals)\b"),
        tuple(re.compile(pattern) for pattern in _SUPPLY_COMPONENTS),
    ),
)
_COMPILED_FAMILIES = {
    family: tuple(re.compile(pattern) for pattern in patterns)
    for family, patterns in _ELEMENT_FAMILIES.items()
}

# Unit, currency, price-basis and normalisation words removed from an
# element label to get its "stem": two elements with the same stem (or one
# stem's words contained in the other's) are variants of one series.
_ELEMENT_QUALIFIERS = re.compile(
    r"standard local currency|local currency|standard|current|constant|thousand|million|"
    r"\bus\$|\$|\busd\b|\blcu\b|\bslc\b|\bi\$|\bint\$|\bint\.|\bppp\b|\bprices?\b|"
    r"\bper capita\b|\bindex number\b|\bindex\b|\bnumber\b"
)
_PARENTHESES = re.compile(r"\([^()]*\)")
_WORD = re.compile(r"[a-z0-9]+")
# Words that carry no meaning for deciding whether two labels name the same
# thing, so a label made only of these never matches anything.
_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the",
        "to", "with", "per", "total", "totals", "all", "other", "others", "nec", "nes",
        "n", "e", "c", "s", "incl", "including", "excluding", "excl", "primary",
        "product", "products", "item", "items", "equivalent", "eq",
        "1000", "100", "2015", "2014", "2016", "2017", "spp",
    }
)
# Element labels additionally ignore these, which name a normalisation of a
# series ("Share in Land area", "Exports to supply ratio") rather than a
# different quantity.
_ELEMENT_STOP_WORDS = _STOP_WORDS | {"share", "ratio"}

# Words describing a product's state or use rather than the commodity
# itself, ignored when two labels are compared for a shared commodity.
_FORM_WORDS = frozenset(
    {
        "fresh", "raw", "dry", "dried", "green", "chilled", "frozen", "preserved", "prepared",
        "processed", "concentrated", "crude", "refined", "roasted", "shelled", "unshelled",
        "husked", "milled", "whole", "skim", "skimmed", "powder", "flour", "bran", "oil",
        "cake", "juice", "meal", "fat", "meat", "offal", "edible", "bone", "shell", "seed",
        "pulp", "paste", "breeding", "market", "dairy", "non", "layer", "broiler",
        "unmanufactured", "manufactured", "sweet", "wild", "boneless", "cured", "salted",
        "smoked", "canned", "evaporated", "condensed", "liquid", "plant", "animal", "live",
        "paddy", "broken", "unginned", "ginned", "husk", "hulled", "wet", "limed", "pickled",
        "tanned", "washed", "greasy", "scoured", "chilled", "with", "without",
    }
)

# Products FAOSTAT estimates from one source's quantity with fixed factors:
# offals, fats, hides and skins from the animals slaughtered for meat;
# butter, cheese, cream, skim milk and whey from one animal's milk; flour,
# bran, germ and starch from milling one grain; oil and cake from crushing
# one oilseed. Two items of one group that name the same source are related
# by definition.
_PRODUCT_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"meat", "offal", "offals", "fat", "hide", "skin", "tallow", "lard", "carcass"}),
    frozenset({"milk", "butter", "ghee", "cheese", "cream", "whey", "yoghurt", "casein"}),
    frozenset({"flour", "bran", "germ", "gluten", "starch", "groat", "meal"}),
    frozenset({"oil", "cake"}),
)
_PRODUCT_WORDS = frozenset().union(*_PRODUCT_GROUPS)

# Last " | " segment of an item label that splits one series by period or
# by sex: "Afghani | March", "Employment in agriculture ... | Female".
_SPLIT_QUALIFIERS = frozenset(
    {
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december", "annual value",
        "male", "female", "total", "both sexes",
    }
)
_SPLIT_TOTAL_PREFIXES = ("all ", "total")


def _singular(word: str) -> str:
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _words(text: str, stop_words: frozenset[str] = _STOP_WORDS) -> frozenset[str]:
    """Meaningful words of a label, lower-cased and singular."""
    words = {_singular(word) for word in _WORD.findall(text.lower())}
    return frozenset(words - stop_words)


def _element_stem(label: str) -> frozenset[str]:
    text = _PARENTHESES.sub(" ", label.lower())
    text = _ELEMENT_QUALIFIERS.sub(" ", text)
    return _words(text, _ELEMENT_STOP_WORDS)


def _element_families(label: str) -> frozenset[str]:
    text = " ".join(label.lower().split())
    return frozenset(
        family
        for family, patterns in _COMPILED_FAMILIES.items()
        if any(pattern.search(text) for pattern in patterns)
    )


class _ElementInfo:
    __slots__ = ("label", "stem", "families")

    def __init__(self, label: str):
        self.label = " ".join(label.lower().split())
        self.stem = _element_stem(label)
        self.families = _element_families(label)


class _ItemInfo:
    __slots__ = (
        "label", "words", "compact", "segments", "head", "commodity_words", "product_groups",
    )

    def __init__(self, label: str):
        self.label = " ".join(label.lower().split())
        self.words = _words(label)
        self.compact = re.sub(r"[^a-z0-9]", "", self.label)
        self.segments = tuple(segment.strip() for segment in self.label.split("|"))
        # "Swine, breeding" -> {"swine"}: the words before the first comma,
        # for labels that qualify a head item after a comma.
        self.head = _words(self.label.split(",", 1)[0]) if "," in self.label else self.words
        self.commodity_words = self.words - _FORM_WORDS
        raw_words = {_singular(word) for word in _WORD.findall(self.label)}
        self.product_groups = frozenset(
            index
            for index, group in enumerate(_PRODUCT_GROUPS)
            if raw_words & {_singular(word) for word in group}
        )


def _hub_related(a: _ElementInfo, b: _ElementInfo) -> bool:
    for hub, components in _HUB_ELEMENTS:
        for first, second in ((a, b), (b, a)):
            if hub.search(first.label) and any(c.search(second.label) for c in components):
                return True
    return False


def _elements_related(a: _ElementInfo, b: _ElementInfo) -> bool:
    if a.label == b.label:
        return True
    if a.families & b.families:
        return True
    if _hub_related(a, b):
        return True
    if a.stem and b.stem and (a.stem <= b.stem or b.stem <= a.stem):
        return True
    return False


def _split_series(a: _ItemInfo, b: _ItemInfo) -> bool:
    """One series split by month or by sex: every segment but the last
    matches, and the last segments are period or sex qualifiers, or one of
    them is a total."""
    if len(a.segments) < 2 or len(a.segments) != len(b.segments):
        return False
    if a.segments[:-1] != b.segments[:-1]:
        return False
    last_a, last_b = a.segments[-1], b.segments[-1]
    if last_a in _SPLIT_QUALIFIERS and last_b in _SPLIT_QUALIFIERS:
        return True
    return last_a.startswith(_SPLIT_TOTAL_PREFIXES) or last_b.startswith(_SPLIT_TOTAL_PREFIXES)


def _items_same_label(a: _ItemInfo, b: _ItemInfo) -> bool:
    if a.label == b.label or (a.compact and a.compact == b.compact):
        return True
    return bool(a.words) and a.words == b.words


def _items_nested(a: _ItemInfo, b: _ItemInfo) -> bool:
    if _split_series(a, b):
        return True
    if len(a.segments) > 1 or len(b.segments) > 1:
        # Multi-part labels ("Fat supply | Fish", "Fat supply | Cereals")
        # share their leading words by design, so word containment would
        # pair every sibling; only the split rule above applies to them.
        return False
    if not a.words or not b.words:
        return False
    return a.words < b.words or b.words < a.words


def _items_conversions(a: _ItemInfo, b: _ItemInfo) -> bool:
    """Two nutrient supplies of one food group ("Iron supply | Vegetables"
    and "Zinc supply | Vegetables"): each is the group's food quantity
    times fixed composition factors."""
    return (
        len(a.segments) == 2
        and len(b.segments) == 2
        and a.segments[1] == b.segments[1]
        and a.segments[0].endswith("supply")
        and b.segments[0].endswith("supply")
    )


def _items_same_animal(a: _ItemInfo, b: _ItemInfo, generic: frozenset[str]) -> bool:
    """Two products of one group (_PRODUCT_GROUPS) from the same animal:
    "Meat of camels" and "Edible offals of camels", "Butter of buffalo milk"
    and "Ghee from buffalo milk"."""
    if not (a.product_groups & b.product_groups):
        return False
    shared = (a.commodity_words & b.commodity_words) - _PRODUCT_WORDS - generic
    return bool(shared)


def _items_siblings(a: _ItemInfo, b: _ItemInfo) -> bool:
    """Two qualified forms of one head item: "Swine, breeding" and "Swine,
    market", "Cattle, dairy" and "Cattle, non-dairy" (livestock inventories
    split by fixed shares), "Rice, paddy" and "Rice, milled"."""
    if "," not in a.label or "," not in b.label:
        return False
    if len(a.segments) > 1 or len(b.segments) > 1:
        return False
    if not a.head or a.head != b.head:
        return False
    # Only when the qualifiers describe a form or use of the head item, not
    # another commodity: "Skins, pig" and "Skins, calve" are different
    # animals' skins.
    return (a.words - a.head) <= _FORM_WORDS and (b.words - b.head) <= _FORM_WORDS


# Across domains, a containment match must rest on at least one word that
# few item labels share: "Food" is contained in hundreds of unrelated labels
# ("Food price inflation", "Cost of animal source foods", ...), while
# "Wheat" or "Swine" name one commodity and its derivatives.
_GENERIC_WORD_MIN_COUNT = 30
_GENERIC_WORD_SHARE = 0.01


class RelationshipLookup(dict):
    """variable_id -> {domain_code, item_code, item, element}, plus the
    parsed labels and per-pair caches classify_pair uses. A plain dict for
    callers that only read it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._elements: dict[str, _ElementInfo] = {}
        self._items: dict[str, _ItemInfo] = {}
        self._element_cache: dict[tuple[str, str], bool] = {}
        self._item_cache: dict[tuple[str, str, bool], str] = {}
        self._generic_words: frozenset[str] | None = None

    @staticmethod
    def _key(label) -> str:
        if label is None or (isinstance(label, float) and np.isnan(label)):
            return ""
        return str(label)

    def element_info(self, label) -> _ElementInfo:
        key = self._key(label)
        info = self._elements.get(key)
        if info is None:
            info = self._elements[key] = _ElementInfo(key)
        return info

    def item_info(self, label) -> _ItemInfo:
        key = self._key(label)
        info = self._items.get(key)
        if info is None:
            info = self._items[key] = _ItemInfo(key)
        return info

    def generic_words(self) -> frozenset[str]:
        """Words found in more item labels than _GENERIC_WORD_MIN_COUNT or
        _GENERIC_WORD_SHARE of the lookup's distinct item labels."""
        if self._generic_words is None:
            labels = {self._key(info.get("item")) for info in self.values()}
            counts: dict[str, int] = {}
            for label in labels:
                for word in self.item_info(label).words:
                    counts[word] = counts.get(word, 0) + 1
            limit = max(_GENERIC_WORD_MIN_COUNT, _GENERIC_WORD_SHARE * len(labels))
            self._generic_words = frozenset(w for w, count in counts.items() if count > limit)
        return self._generic_words

    def elements_related(self, label_a, label_b) -> bool:
        key = (self._key(label_a), self._key(label_b))
        cached = self._element_cache.get(key)
        if cached is None:
            cached = _elements_related(self.element_info(key[0]), self.element_info(key[1]))
            self._element_cache[key] = cached
            self._element_cache[(key[1], key[0])] = cached
        return cached

    def item_relation(self, label_a, label_b, cross_domain: bool = False) -> str:
        """"same", "nested", "conversion", "shared_commodity" or "none"
        for two item labels. Across domains, a containment match built only from generic
        words is "none"."""
        key = (self._key(label_a), self._key(label_b), cross_domain)
        cached = self._item_cache.get(key)
        if cached is None:
            a, b = self.item_info(key[0]), self.item_info(key[1])
            if _items_same_label(a, b):
                cached = "same"
            elif _items_nested(a, b):
                cached = "nested"
                if cross_domain and not _split_series(a, b):
                    smaller = a.words if len(a.words) <= len(b.words) else b.words
                    if smaller <= self.generic_words():
                        cached = "none"
            elif _items_conversions(a, b):
                cached = "conversion"
            elif _items_siblings(a, b) and not a.head <= self.generic_words():
                cached = "nested"
            elif _items_same_animal(a, b, self.generic_words()):
                cached = "nested"
            elif (a.commodity_words & b.commodity_words) - self.generic_words():
                # A shared commodity word ("cattle" in "Cattle, dairy" and
                # "Raw milk of cattle"): only decisive between a derived
                # domain and its source - see _classify_labels.
                cached = "shared_commodity"
            else:
                cached = "none"
            self._item_cache[key] = cached
            self._item_cache[(key[1], key[0], cross_domain)] = cached
        return cached


def build_relationship_lookup(registry: pd.DataFrame) -> RelationshipLookup:
    """A variable_id -> {domain_code, item_code, item, element} lookup from a
    variable registry (storage.registry.build_variable_registry's output, or
    the equivalent multi-domain frame), built once per build or page load so
    classify_pair can look up either side of a pair in O(1). Label parsing
    and pair decisions are cached on the lookup, so classifying millions of
    pairs costs one parse per distinct label."""
    return RelationshipLookup(
        {
            variable_id: {
                "domain_code": domain_code,
                "item_code": item_code,
                "item": item,
                "element": element,
            }
            for variable_id, domain_code, item_code, item, element in zip(
                registry["variable_id"],
                registry["domain_code"],
                registry["item_code"],
                registry["item"],
                registry["element"],
            )
        }
    )


def _as_lookup(lookup: dict[VariableId, dict]) -> RelationshipLookup:
    """`lookup` itself when it is a RelationshipLookup; otherwise a wrapped
    copy, remembered per plain dict so repeated calls share one cache."""
    if isinstance(lookup, RelationshipLookup):
        return lookup
    cached = _WRAPPED.get(id(lookup))
    if cached is not None and cached[0] is lookup:
        return cached[1]
    wrapped = RelationshipLookup(lookup)
    _WRAPPED.clear()
    _WRAPPED[id(lookup)] = (lookup, wrapped)
    return wrapped


_WRAPPED: dict[int, tuple[dict, RelationshipLookup]] = {}


def _is_derived_pair(domain_a: str, domain_b: str) -> bool:
    return domain_b in DERIVED_SOURCE_DOMAINS.get(domain_a, ()) or domain_a in (
        DERIVED_SOURCE_DOMAINS.get(domain_b, ())
    )


def classify_pair(
    variable_a: VariableId,
    variable_b: VariableId,
    lookup: dict[VariableId, dict],
    r: float | None = None,
) -> str:
    """Classify a pair of variables as related by definition (see the module
    docstring for each class), or "none". A variable missing from `lookup`
    gives "none" for the label rules. With `r` given, a pair that no label
    rule flags is "near_identical" when |r| >= NEAR_IDENTICAL_ABS_R."""
    relationship = _classify_labels(variable_a, variable_b, lookup)
    if relationship == "none" and is_near_identical(r):
        return "near_identical"
    return relationship


def is_near_identical(r) -> bool:
    if r is None:
        return False
    try:
        value = float(r)
    except (TypeError, ValueError):
        return False
    return not np.isnan(value) and abs(value) >= NEAR_IDENTICAL_ABS_R


def _classify_labels(
    variable_a: VariableId, variable_b: VariableId, lookup: dict[VariableId, dict]
) -> str:
    info_a = lookup.get(variable_a)
    info_b = lookup.get(variable_b)
    if info_a is None or info_b is None:
        return "none"
    lookup = _as_lookup(lookup)

    same_domain = info_a["domain_code"] == info_b["domain_code"]
    same_code = str(info_a["item_code"]) == str(info_b["item_code"])

    if same_domain and same_code:
        if lookup.elements_related(info_a["element"], info_b["element"]):
            return "identity"
        return "none"

    item_relation = lookup.item_relation(info_a["item"], info_b["item"], not same_domain)

    if not same_domain:
        if _is_derived_pair(info_a["domain_code"], info_b["domain_code"]) and (
            same_code or item_relation in ("nested", "shared_commodity")
        ):
            return "derived_domain"
        if item_relation == "same":
            return "same_item"
        if item_relation == "nested":
            return "nested_item"
        return "none"

    # Same domain, two item codes.
    if item_relation == "conversion" and lookup.elements_related(
        info_a["element"], info_b["element"]
    ):
        return "identity"
    if item_relation in ("same", "nested"):
        return "nested_item"
    return "none"


def classify_store_rows(rows: pd.DataFrame, lookup: dict[VariableId, dict]) -> list[str]:
    """classify_pairs over correlation-store rows: the domain_a/var_a,
    domain_b/var_b ("element_code:item_code") and r columns the store and
    its leaderboard queries return."""

    def _ids(domains, variables):
        return [(domain, *variable.split(":", 1)) for domain, variable in zip(domains, variables)]

    return classify_pairs(
        _ids(rows["domain_a"], rows["var_a"]),
        _ids(rows["domain_b"], rows["var_b"]),
        lookup,
        r=rows["r"],
    )


def classify_pairs(
    variables_a: Iterable[VariableId],
    variables_b: Iterable[VariableId],
    lookup: dict[VariableId, dict],
    r: Iterable[float] | None = None,
) -> list[str]:
    """classify_pair over parallel sequences of pairs (and optionally r)."""
    variables_a = list(variables_a)
    variables_b = list(variables_b)
    r_values = list(r) if r is not None else [None] * len(variables_a)
    lookup = _as_lookup(lookup)
    return [
        classify_pair(a, b, lookup, r=value)
        for a, b, value in zip(variables_a, variables_b, r_values)
    ]
