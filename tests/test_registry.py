"""Year-versioned attribute registry tests."""

import pytest

from src.models import registry


def test_attrs_for_year_every_game_year():
    """Regression: inherit years (23, 25) used to iterate the string
    'inherit_22' and raise TypeError."""
    for year in (22, 23, 24, 25, 26):
        attrs = registry.attrs_for_year(year)
        assert attrs, f"year {year} has no attributes"
        assert all(isinstance(a, str) and len(a) > 2 for a in attrs), f"year {year} produced garbage: {attrs}"


def test_attrs_for_year_inheritance():
    assert registry.attrs_for_year(23) == registry.attrs_for_year(22)
    assert registry.attrs_for_year(25) == registry.attrs_for_year(24)
    # Splits arrived in MLB 24; BB/9 in MLB 26.
    assert "k_per_9_r" not in registry.attrs_for_year(22)
    assert "k_per_9_r" in registry.attrs_for_year(24)
    assert "bb_per_9" not in registry.attrs_for_year(24)
    assert "bb_per_9" in registry.attrs_for_year(26)
    # Unknown future years fall back to the current schema.
    assert registry.attrs_for_year(27) == registry.attrs_for_year(26)


def test_attrs_for_position_filters_by_year():
    pitchers_26 = registry.attrs_for_position(is_hitter=False, game_year=26)
    assert "bb_per_9" in pitchers_26
    assert "k_per_9_r" in pitchers_26

    pitchers_22 = registry.attrs_for_position(is_hitter=False, game_year=22)
    assert "bb_per_9" not in pitchers_22      # did not exist in MLB 22
    assert "k_per_9_r" not in pitchers_22     # no L/R splits in MLB 22
    assert "pitch_velocity" in pitchers_22

    assert registry.attrs_for_position(is_hitter=True, game_year=26) == registry.HITTER_ATTRS


@pytest.mark.parametrize("label,canonical", [
    ("CTRL", "pitch_control"),
    ("K/9", "k_per_9"),
    ("BB/9", "bb_per_9"),
    ("bb_per_bf", "k_per_9"),        # old buggy name for K/9
    ("hr_per_bf", "hr_per_9"),
    ("steal", "speed"),
    ("CONTACT_LEFT", "contact_left"),  # case-insensitive canonical
    ("contact_left", "contact_left"),  # identity
])
def test_normalize_attr_name(label, canonical):
    assert registry.normalize_attr_name(label) == canonical


def test_normalize_attr_name_passthrough():
    assert registry.normalize_attr_name("totally_unknown_attr") == "totally_unknown_attr"
    assert registry.normalize_attr_name("") == ""
    assert registry.normalize_attr_name("  SPD  ") == "speed"


def test_canonical_name_respects_year_map():
    assert registry.canonical_name("CON R", 24) == "contact_right"
    assert registry.canonical_name("BB/9", 26) == "bb_per_9"
    assert registry.canonical_name("CON R") == "contact_right"


def test_sds_label_roundtrip():
    for label, canonical in registry._CANONICAL.items():
        assert registry.sds_label(canonical) == label
    assert registry.sds_label("not_an_attribute") == "not_an_attribute"


def test_display_label():
    assert registry.display_label("k_per_9_r") == "K/9 R"
    assert registry.display_label("mystery_attr") == "mystery_attr"


def test_split_helpers():
    assert registry.is_split_attr("k_per_9_r") is True
    assert registry.is_split_attr("h_per_9_l") is True
    assert registry.is_split_attr("k_per_9") is False
    assert registry.is_split_attr("contact_left") is False
    assert registry.split_base("k_per_9_r") == "k_per_9"
    assert registry.split_base("h_per_9_l") == "h_per_9"
    assert registry.split_base("contact_left") == "contact_left"


def test_stat_group():
    assert registry.stat_group("contact_left") == "contact"
    assert registry.stat_group("k_per_9_l") == "k_per_9"
    assert registry.stat_group("not_an_attr") == "other"


def test_year_maps_only_contain_known_labels():
    for year, entry in registry._YEAR_MAPS.items():
        if isinstance(entry, dict):
            for label in entry:
                assert label in registry._CANONICAL or year == 26, f"mlb{year}: unknown label {label}"