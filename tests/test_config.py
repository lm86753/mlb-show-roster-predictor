"""Config-level unit tests: quicksell values, rarity tiers, attribute groups."""

import math

import pytest


@pytest.mark.parametrize("ovr,expected", [
    (0, 5), (60, 5), (64, 5),          # below Bronze floor
    (65, 25), (74, 25),                # Bronze
    (75, 50), (79, 150),               # Silver
    (80, 400), (84, 1500),             # Gold
    (85, 3000), (91, 9000),            # Diamond
    (92, 10000), (99, 10000),          # capped
])
def test_quicksell_values(ovr, expected):
    from src.config import quicksell_value

    assert quicksell_value(ovr) == expected


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), None, "abc"])
def test_quicksell_value_survives_garbage(bad):
    """Regression: NaN used to raise KeyError from the OVR lookup table."""
    from src.config import quicksell_value

    assert quicksell_value(bad) == 5


def test_quicksell_garbage_warns_once(monkeypatch, caplog):
    """Garbage OVR must not silently bias backtest metrics: warn once."""
    import logging
    import src.config as config

    monkeypatch.setattr(config, "_QS_GARBAGE_WARNED", False)
    with caplog.at_level(logging.WARNING, logger="src.config"):
        assert config.quicksell_value(float("nan")) == 5
        assert config.quicksell_value(None) == 5  # second garbage: no repeat
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "unparseable OVR" in warnings[0].message


def test_quicksell_monotonic():
    from src.config import quicksell_value

    values = [quicksell_value(o) for o in range(40, 100)]
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_quicksell_value_accepts_float_ovr():
    from src.config import quicksell_value

    assert quicksell_value(85.0) == 3000


def test_rarity_tiers_cover_expected_ranges():
    from src.config import RARITY_TIERS, TIER_ORDER

    assert TIER_ORDER == ["Common", "Bronze", "Silver", "Gold", "Diamond"]
    for tier in TIER_ORDER:
        lo, hi = RARITY_TIERS[tier]
        assert lo <= hi


def test_core_attrs_are_known_attributes():
    from src.config import ATTR_GROUP, CORE_ATTRS, HITTER_ATTRS, PITCHER_ATTRS

    known = set(HITTER_ATTRS) | set(PITCHER_ATTRS)
    for group, attrs in CORE_ATTRS.items():
        assert attrs, f"{group} has no core attrs"
        for a in attrs:
            assert a in known, f"{a} not a known hitter/pitcher attribute"
            assert ATTR_GROUP[a] == group


def test_card_fields_cover_core_attrs():
    from src.config import CARD_FIELDS, CORE_ATTRS

    for attrs in CORE_ATTRS.values():
        for a in attrs:
            assert a in CARD_FIELDS, f"{a} missing from CARD_FIELDS"


def test_rating_max():
    from src.config import RATING_MAX

    assert RATING_MAX == 125