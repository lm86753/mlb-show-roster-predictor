"""Tests for SDS roster-update parsing (pure functions, no network)."""

import pytest

from src.ingest.sds_client import (
    extract_card_attributes,
    parse_attribute_changes,
    parse_delta,
    parse_update_date,
)


@pytest.mark.parametrize("name,expected", [
    ("June 18, 2026", "2026-06-18"),
    ("Jun 18, 2026", "2026-06-18"),
    ("October 3, 2026", "2026-10-03"),
    ("  March 25, 2026  ", "2026-03-25"),
    ("TBD", None),
    ("", None),
    ("2026-06-18", None),
])
def test_parse_update_date(name, expected):
    assert parse_update_date(name) == expected


@pytest.mark.parametrize("raw,expected", [
    ("+8", 8),
    ("-3", -3),
    ("0", 0),
    ("+0", 0),
    (" 12 ", 12),
    ("", 0),
    (None, 0),
    ("abc", 0),
    ("8.5", 0),
])
def test_parse_delta(raw, expected):
    assert parse_delta(raw) == expected


def test_extract_card_attributes_filters_non_attributes():
    item = {
        "uuid": "x", "name": "Some Player", "team": "LAD",
        "ovr": 99, "age": 30, "jersey_number": 17, "stars": 4, "two_way": 0,
        "series_year": 2026, "ui_anim_index": 3, "new_rank": 99,
        "active": True,                      # bool must not count as a rating
        "contact_left": 75, "stamina": 60, "k_per_bf_right": 88,
    }
    attrs = extract_card_attributes(item)
    assert attrs == {"contact_left": 75, "stamina": 60, "k_per_bf_right": 88}


def test_parse_attribute_changes_fixture():
    update_data = {
        "attribute_changes": [
            {
                "obfuscated_id": "abc123",
                "name": "Shohei Ohtani",
                "team": "LAD",
                "old_rank": 99, "current_rank": 99,
                "old_rarity": "Diamond", "current_rarity": "Diamond",
                "item": {"uuid": "abc123", "display_position": "SP", "ovr": 99, "rarity": "Diamond"},
                "changes": [
                    {"name": "K/9 R", "delta": "+3", "current_value": "88"},
                    {"name": "CLTCH", "delta": "-2", "current_value": "70"},
                ],
            },
            {
                "obfuscated_id": "def456",
                "item": {"uuid": "def456", "display_position": "1B"},
                "changes": [],                      # skipped: nothing changed
            },
            {
                "name": "Fallback UUID Card",       # no obfuscated_id → item uuid
                "item": {"uuid": "ghi789", "display_position": "RF"},
                "changes": [{"name": "SPD", "delta": "+1", "current_value": 75}],
            },
        ]
    }
    rows = parse_attribute_changes(update_data, 26, 42, "June 18, 2026")
    assert len(rows) == 3

    r = rows[0]
    assert r["attribute_name"] == "k_per_9_r"
    assert r["delta"] == 3
    assert r["rating_after"] == 88
    assert r["rating_before"] == 85               # after - delta
    assert r["is_hitter"] == 0                    # SP is a pitcher
    assert r["update_date"] == "2026-06-18"
    assert r["game_year"] == 26 and r["update_id"] == 42
    assert r["card_uuid"] == "abc123"
    assert r["player_name"] == "Shohei Ohtani"

    assert rows[1]["attribute_name"] == "batting_clutch"
    assert rows[1]["delta"] == -2
    assert rows[1]["rating_before"] == 72

    assert all(row["card_uuid"] != "def456" for row in rows)  # empty changes skipped
    assert rows[2]["card_uuid"] == "ghi789"
    assert rows[2]["attribute_name"] == "speed"
    assert rows[2]["is_hitter"] == 1