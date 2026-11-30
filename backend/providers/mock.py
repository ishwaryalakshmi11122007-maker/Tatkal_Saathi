"""MOCK provider. Generates stable, varied trains for ANY station pair."""
import random
import secrets

from backend.parser import STATION_NAMES
from backend.providers.base import BookingProvider, Ticket, Train

DEPARTURES = ["05:40", "09:15", "13:30", "18:50", "22:20"]
KINDS = ["Express", "Mail", "Superfast", "Intercity", "Night Express"]
CLASS_FARE = {"SL": 1.0, "3A": 2.4, "2A": 3.4}
COACH_PREFIX = {"SL": "S", "3A": "B", "2A": "A"}
SEAT_CHOICES = [0, 0, 2, 6, 14, 30, 48]
SEATS_PER_COACH = 72


def _short(code: str) -> str:
    return STATION_NAMES.get(code, code).split()[0]


class MockProvider(BookingProvider):
    def __init__(self):
        self._booked: dict[tuple[str, str, str], int] = {}

    def search(self, source, destination, travel_date):
        if source == destination:
            return []
        route = random.Random(f"{source}|{destination}")
        base_fare = route.randint(250, 650)
        duration = route.randint(4, 14)
        day = random.Random(f"{source}|{destination}|{travel_date}")
        used: set[str] = set()
        trains = []
        for dep in DEPARTURES:
            number = str(day.randint(10000, 99999))
            while number in used:
                number = str(day.randint(10000, 99999))
            used.add(number)
            kind = day.choice(KINDS)
            h, m = map(int, dep.split(":"))
            arr = (h * 60 + m + duration * 60) % (24 * 60)
            classes, fares = {}, {}
            for cls, mult in CLASS_FARE.items():
                base_seats = day.choice(SEAT_CHOICES)
                taken = self._booked.get((number, travel_date, cls), 0)
                classes[cls] = max(0, base_seats - taken)
                fares[cls] = int(base_fare * mult)
            total = sum(classes.values())
            crowd = "busy" if total < 25 else "moderate" if total < 70 else "quiet"
            trains.append(Train(
                number=number,
                name=f"{_short(source)}-{_short(destination)} {kind}",
                source=source, destination=destination,
                departs=dep, arrives=f"{arr // 60:02d}:{arr % 60:02d}",
                classes=classes, fares=fares, crowd=crowd, date=travel_date,
            ))
        return trains

    def book(self, train_number, source, destination, travel_date, travel_class, passengers):
        train = next((t for t in self.search(source, destination, travel_date)
                      if t.number == train_number), None)
        if train is None:
            raise ValueError("Train not found")
        if train.classes.get(travel_class, 0) < len(passengers):
            raise ValueError("Not enough seats")
        key = (train_number, travel_date, travel_class)
        start = self._booked.get(key, 0)
        offset = random.Random(f"{train_number}|{travel_class}").randint(0, 150)
        seated = []
        for i, name in enumerate(passengers):
            n = offset + start + i
            coach = f"{COACH_PREFIX.get(travel_class, 'C')}{n // SEATS_PER_COACH + 1}"
            seated.append({"name": name, "coach": coach, "seat": n % SEATS_PER_COACH + 1})
        self._booked[key] = start + len(passengers)
        return Ticket(
            pnr="9" + str(secrets.randbelow(10**9)).zfill(9),
            train_number=train.number, train_name=train.name,
            source=source, destination=destination, date=travel_date,
            travel_class=travel_class, passengers=seated,
            total_fare=train.fares[travel_class] * len(passengers),
        )