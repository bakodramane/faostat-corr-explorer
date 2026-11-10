from faostat_corr.domains import DOMAIN_GROUPS, DOMAIN_INFO, domain_help, domain_label


def test_label_shows_code_and_title():
    assert domain_label("QCL") == "QCL – Crops and livestock products"
    assert domain_label("WCAD") == "WCAD – World Census of Agriculture"


def test_label_falls_back_for_unknown_codes_and_placeholders():
    assert domain_label("ZZZ") == "ZZZ"
    assert domain_label("(any)") == "(any)"


def test_help_lists_only_known_domains_with_group():
    text = domain_help(["QCL", "ZZZ", "RL"])
    assert "**QCL – Crops and livestock products** (Production)" in text
    assert "**RL – Land Use** (Land, inputs and sustainability)" in text
    assert "ZZZ" not in text
    assert domain_help(["ZZZ"]) == ""


def test_every_entry_is_complete_and_grouped():
    assert len(DOMAIN_GROUPS) == 12
    for code, info in DOMAIN_INFO.items():
        assert code == info.code == code.upper()
        assert info.title and info.description and info.group in DOMAIN_GROUPS
