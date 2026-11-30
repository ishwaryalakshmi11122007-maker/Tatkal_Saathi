from datetime import date

from backend.engine import Engine
from backend.providers.base import BookingProvider, Ticket, Train
from backend.providers.mock import MockProvider

TODAY = date(2026, 11, 28)


class FakeProvider(BookingProvider):
    def __init__(self, seats=10):
        self.seats = seats
        self.booked = []

    def search(self, source, destination, travel_date):
        return [Train(number="12345", name="Test Express", source=source, destination=destination,
                      departs="21:30", arrives="06:00", classes={"3A": self.seats, "SL": 5},
                      fares={"3A": 800, "SL": 300}, crowd="quiet", date=travel_date)]

    def book(self, train_number, source, destination, travel_date, travel_class, passengers):
        self.booked.append(passengers)
        return Ticket(pnr="9000000001", train_number=train_number, train_name="Test Express",
                      source=source, destination=destination, date=travel_date,
                      travel_class=travel_class,
                      passengers=[{"name": n, "coach": "B1", "seat": i + 1} for i, n in enumerate(passengers)],
                      total_fare=800 * len(passengers))


def make(seats=10):
    prov = FakeProvider(seats)
    return Engine(prov, today=lambda: TODAY), prov


def test_full_booking_flow():
    eng, prov = make()
    sess, _ = eng.start()
    r = eng.chat(sess.id, "chennai to bengaluru 1 ticket 3a tomorrow night")
    assert r.state == "options"
    r = eng.chat(sess.id, "first one for akilan")
    assert r.state == "confirm"
    assert prov.booked == []
    r = eng.chat(sess.id, "yes")
    assert r.state == "pay"
    assert prov.booked == []
    r = eng.pay(sess.id)
    assert r.state == "done"
    assert r.ticket is not None
    assert prov.booked == [["Akilan"]]


def test_ticket_has_friendly_fields():
    eng, _ = make()
    sess, _ = eng.start()
    eng.chat(sess.id, "chennai to bengaluru 1 ticket 3a tomorrow night")
    eng.chat(sess.id, "first one for akilan")
    eng.chat(sess.id, "yes")
    r = eng.pay(sess.id)
    assert r.ticket["source_name"] == "Chennai Central"
    assert r.ticket["destination_name"] == "Bengaluru City"
    assert r.ticket["date_text"] == "29 November"


def test_cannot_pay_before_confirming():
    eng, prov = make()
    sess, _ = eng.start()
    eng.chat(sess.id, "chennai to bengaluru 1 ticket 3a tomorrow")
    eng.chat(sess.id, "first")
    r = eng.pay(sess.id)
    assert r.state == "confirm"
    assert prov.booked == []


def test_sold_out_offers_other_class_and_next_day():
    eng, _ = make(seats=0)
    sess, _ = eng.start()
    r = eng.chat(sess.id, "chennai to bengaluru 1 ticket 3a tomorrow")
    assert r.state == "collect"
    assert "no 3a seats" in r.reply.lower()
    assert "SL" in r.choices
    eng.chat(sess.id, "next day")
    assert eng.get(sess.id).data["travel_date"] == "2026-11-30"


def test_asks_one_question_at_a_time():
    eng, _ = make()
    sess, _ = eng.start()
    r = eng.chat(sess.id, "chennai to madurai")
    assert r.state == "collect"
    assert "date" in r.reply.lower()


def test_buttons_appear_after_two_failed_attempts():
    eng, _ = make()
    sess, _ = eng.start()
    r = eng.chat(sess.id, "blah blah blah")
    assert r.choices == []
    r = eng.chat(sess.id, "blah blah blah")
    assert len(r.choices) > 0


def test_mock_provider_is_stable_for_any_route():
    p = MockProvider()
    a = p.search("MAS", "MDU", "2026-12-01")
    b = p.search("MAS", "MDU", "2026-12-01")
    assert [t.model_dump() for t in a] == [t.model_dump() for t in b]
    assert len(a) == 5
    assert p.search("MAS", "MAS", "2026-12-01") == []


def test_mock_booking_reduces_seats():
    p = MockProvider()
    trains = p.search("SBC", "HYB", "2026-12-02")
    train, cls = next((t, c) for t in trains for c, s in t.classes.items() if s >= 2)
    before = train.classes[cls]
    ticket = p.book(train.number, "SBC", "HYB", "2026-12-02", cls, ["A", "B"])
    after = next(t for t in p.search("SBC", "HYB", "2026-12-02") if t.number == train.number)
    assert after.classes[cls] == before - 2
    assert len(ticket.passengers) == 2


def test_add_passenger_by_voice_then_book_for_them():
    eng, prov = make()
    sess, _ = eng.start()
    r = eng.chat(sess.id, "add passenger")
    assert r.state == "addp"
    for answer in ["ravi kumar", "65", "male", "lower", "yes"]:
        eng.chat(sess.id, answer)
    assert eng.get(sess.id).saved[0]["name"] == "Ravi Kumar"
    r = eng.chat(sess.id, "chennai to bengaluru 3a tomorrow night for ravi")
    assert r.state == "options"
    r = eng.chat(sess.id, "first one for ravi")
    assert r.state == "confirm"
    assert eng.get(sess.id).passengers == ["Ravi Kumar"]


def test_add_passenger_rejects_bad_age():
    eng, _ = make()
    sess, _ = eng.start()
    eng.chat(sess.id, "add passenger")
    eng.chat(sess.id, "asha")
    r = eng.chat(sess.id, "abc")
    assert "age" in r.reply.lower()
    assert eng.get(sess.id).addp["step"] == "age"


def test_add_passenger_no_restarts_the_questions():
    eng, _ = make()
    sess, _ = eng.start()
    for answer in ["add passenger", "asha", "30", "female", "upper", "no"]:
        eng.chat(sess.id, answer)
    assert eng.get(sess.id).saved == []
    assert eng.get(sess.id).addp["step"] == "name"