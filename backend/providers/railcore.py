import os
from datetime import date
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json

from backend.providers.base import BookingProvider, Train


class RailCoreProvider(BookingProvider):
    BASE_URL = "https://ir.railcore.tech/v1/routes/trains"

    def __init__(self):
        self.api_key = os.getenv("RAILCORE_KEY")
        if not self.api_key:
            raise RuntimeError("RAILCORE_KEY is missing")

    def search(self, source, destination, travel_date):
        params = urlencode({
            "from": source,
            "to": destination,
            "date": str(travel_date),
            "quota": "GN",
            "match": "city",
        })

        request = Request(
            f"{self.BASE_URL}?{params}",
            headers={
    "X-RailCore-Key": self.api_key,
    "User-Agent": "TatkalSaathi/1.0 (train-search prototype)",
    "Accept": "application/json",
     },
        )

        with urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))

        if not payload.get("success"):
            raise RuntimeError("RailCore returned an unsuccessful response")

        trains = []

        for item in payload.get("data", {}).get("trains", []):
            classes = item.get("classes", [])
            availability = {
                entry.get("class_code"): entry
                for entry in item.get("availability_summary", [])
            }

            fares = {}
            seat_status = {}

            for cls in classes:
                entry = availability.get(cls, {})
                if entry.get("fare") is not None:
                    fares[cls] = int(entry["fare"])
                seat_status[cls] = entry.get("status", "UNKNOWN")

            trains.append({
                "number": str(item["train_number"]),
                "name": item.get("extended_train_name") or item["train_name"],
                "source": item.get("from_station_code", source),
                "destination": item.get("to_station_code", destination),
                "source_name": item.get("from_station_name", source),
                "destination_name": item.get("to_station_name", destination),
                "departs": item["departure_time"],
                "arrives": item["arrival_time"],
                "duration_minutes": item.get("duration_minutes"),
                "classes": classes,
                "fares": fares,
                "availability": seat_status,
                "availability_summary": item.get("availability_summary", []),
                "date": str(travel_date),
                "data_source": "RailCore",
            })

        return trains

    def book(self, *args, **kwargs):
        raise ValueError(
            "RailCore is a read-only data provider. Real booking is not supported."
        )
