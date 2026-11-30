"""The booking interface. Today a mock implements it; a real IRCTC-authorised
partner connection would implement the same methods later."""
from abc import ABC, abstractmethod
from typing import Optional

from pydantic import BaseModel


class Train(BaseModel):
    number: str
    name: str
    source: str
    destination: str
    departs: str
    arrives: str
    classes: dict[str, int]  # class -> seats left
    fares: dict[str, int]    # class -> fare per person in rupees
    crowd: str               # quiet / moderate / busy
    date: str


class Ticket(BaseModel):
    pnr: str
    train_number: str
    train_name: str
    source: str
    destination: str
    date: str
    travel_class: str
    passengers: list[dict]  # name, coach, seat
    total_fare: int
    demo: bool = True


class BookingProvider(ABC):
    @abstractmethod
    def search(self, source: str, destination: str, travel_date: str) -> list[Train]:
        ...

    @abstractmethod
    def book(self, train_number: str, source: str, destination: str,
             travel_date: str, travel_class: str, passengers: list[str]) -> Ticket:
        """Raise ValueError if the train is missing or seats are not enough."""

    def get_ticket(self, pnr: str) -> Optional[Ticket]:
        """Return the active ticket for this PNR, or None."""
        return None

    def quote_refund(self, pnr: str) -> int:
        raise ValueError("Cancellation is not supported by this provider")

    def cancel(self, pnr: str) -> dict:
        """Cancel a ticket. Return {"pnr", "refund", "charge"}."""
        raise ValueError("Cancellation is not supported by this provider")