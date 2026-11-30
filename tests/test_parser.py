from datetime import date

from backend.parser import parse_request, parse_yes_no

TODAY = date(2026, 11, 28)


def test_basic_english():
    p = parse_request("chennai to bengaluru 1 ticket on 3a tomorrow night", today=TODAY)
    assert p.source == "MAS"
    assert p.destination == "SBC"
    assert p.travel_class == "3A"
    assert p.travel_date == "2026-11-29"
    assert p.time_pref == "night"
    assert p.passenger_count == 1
    assert p.missing == []


def test_tanglish_destination_marker():
    p = parse_request("madurai ku oru ticket 3a naalai", today=TODAY)
    assert p.destination == "MDU"
    assert p.source is None
    assert p.passenger_count == 1
    assert "source" in p.missing


def test_from_to_with_saved_passenger():
    p = parse_request("book a ticket for akilan tonight from bangalore to chennai 3a", today=TODAY)
    assert p.source == "SBC"
    assert p.destination == "MAS"
    assert p.passenger_names == ["Akilan"]
    assert p.travel_date == "2026-11-28"
    assert p.time_pref == "night"


def test_explicit_date_and_class():
    p = parse_request("madurai to chennai 19 november 2a", today=date(2026, 11, 10))
    assert p.source == "MDU"
    assert p.destination == "MAS"
    assert p.travel_date == "2026-11-19"
    assert p.travel_class == "2A"


def test_past_date_rolls_to_next_year():
    p = parse_request("chennai to madurai 19 november", today=TODAY)
    assert p.travel_date == "2027-11-19"


def test_yes_no():
    assert parse_yes_no("haan confirm") is True
    assert parse_yes_no("illai") is False
    assert parse_yes_no("maybe later") is None