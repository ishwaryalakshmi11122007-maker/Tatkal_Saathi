
import re
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from backend.parser import parse_request, parse_yes_no, STATION_NAMES
from backend.providers.base import Ticket


@dataclass
class Session:
    id: str
    state: str = "collect"
    data: dict = field(default_factory=dict)
    saved: list = field(default_factory=list)
    addp: dict = field(default_factory=dict)
    passengers: list = field(default_factory=list)
    trains: list = field(default_factory=list)
    chosen: object = None
    failures: int = 0
    ticket: object = None


class ChatResult:
    def __init__(
        self, reply, state, choices=None, ticket=None,
        understood=None, speech=None, card=None
    ):
        self.reply = reply
        self.state = state
        self.choices = choices or []
        self.ticket = ticket
        self.understood = understood or {}
        self.speech = speech or reply
        self.card = card

    def model_dump(self):
        return {
            "reply": self.reply,
            "state": self.state,
            "choices": self.choices,
            "ticket": self.ticket,
            "understood": self.understood,
            "speech": self.speech,
            "card": self.card,
        }


class Engine:
    def __init__(self, provider, today=None):
        self.provider = provider
        self.sessions = {}
        self.today = today or date.today

    def start(self):
        sess = Session(id=str(uuid.uuid4()))
        self.sessions[sess.id] = sess
        return sess, ChatResult(
            "Welcome to Tatkal Saathi! Where would you like to travel?",
            "collect",
            ["Chennai to Bengaluru", "Chennai to Madurai"],
        )

    def _result(self, sess, reply, choices=None, ticket=None, card=None):
        return ChatResult(
            reply,
            sess.state,
            choices=choices,
            ticket=ticket,
            understood=sess.data.copy(),
            card=card,
        )

    def _ask_missing(self, sess):
        questions = {
            "source": "Where will you be starting from?",
            "destination": "Where would you like to go?",
            "travel_date": "Which date would you like to travel?",
            "travel_class": "Which travel class would you prefer? For example, 3A or Sleeper.",
            "passengers": "How many passengers will be travelling?",
        }
        for field in ("source", "destination", "travel_date",
                      "travel_class", "passengers"):
            if field in sess.data.get("missing", []):
                return questions[field]
        return "Please tell me your travel details."

    
    def _search(self, sess):
        d = sess.data

        try:
            trains = self.provider.search(
                d["source"], d["destination"], d["travel_date"]
            )
        except Exception as exc:
            print(f"Train provider error: {type(exc).__name__}: {exc}")
            sess.state = "collect"
            return self._result(
                sess,
                "I'm having trouble connecting to live train data right now. "
                "Please try again in a moment."
            )

        requested_class = d["travel_class"]
        count = d.get("passenger_count") or 1

        available = []
        alternatives = set()

        for train in trains:
            if isinstance(train, dict):
                classes = train.get("classes", [])
                availability = train.get("availability", {})

                for cls in classes:
                    alternatives.add(cls)

                if requested_class in classes:
                    status = availability.get(requested_class, "UNKNOWN")
                    if status in ("AVAILABLE", "RAC", "CNF"):
                        available.append(train)
            else:
                classes = train.classes

                for cls, seats in classes.items():
                    if seats > 0:
                        alternatives.add(cls)

                if classes.get(requested_class, 0) >= count:
                    available.append(train)

        if not available:
            choices = sorted(alternatives)
            sess.state = "collect"

            if choices:
                reply = (
                    f"No confirmed availability for {requested_class}. "
                    f"These classes are offered on the searched trains: "
                    f"{', '.join(choices)}. Which would you prefer?"
                )
            else:
                reply = "No trains were returned for this route and date."

            return self._result(sess, reply, choices=choices)

        sess.trains = available
        sess.state = "options"

        choices = [
            f"{i + 1}. {self._train_name(train)}"
            for i, train in enumerate(available[:5])
        ]

        return self._result(
            sess,
            f"I found {len(available)} trains with {requested_class} availability. "
            "Choose a train.",
            choices=choices
        )

    @staticmethod
    def _train_name(train):
        return train.get("name", train.get("train_name", "Train")) if isinstance(
            train, dict
        ) else train.name

    @staticmethod
    def _train_number(train):
        return str(train.get("number", train.get("train_number", ""))) if isinstance(
            train, dict
        ) else str(train.number)

    @staticmethod
    def _train_departure(train):
        return train.get("departs", train.get("departure_time", "")) if isinstance(
            train, dict
        ) else train.departs

    def _select_train(self, sess, text):
        match = re.search(r"\b(first|1|second|2|third|3|fourth|4|fifth|5)\b", text)
        if not match:
            return self._result(
                sess, "Please choose a train from the list.",
                [f"Train {i + 1}" for i in range(len(sess.trains))]
            )

        index = {
            "first": 0, "1": 0,
            "second": 1, "2": 1,
            "third": 2, "3": 2,
            "fourth": 3, "4": 3,
            "fifth": 4, "5": 4,
        }[match.group(1)]

        if index >= len(sess.trains):
            return self._result(sess, "That train isn't in the list. Please choose again.")

        sess.chosen = sess.trains[index]

        # Accept a passenger name spoken in "for [name]" form.
        name_match = re.search(r"\bfor\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)?)", text)
        names = parse_request(text, today=self.today()).passenger_names

        if name_match:
            names = [name_match.group(1).title()]

        if not names:
            names = sess.data.get("passenger_names", [])

        if not names:
            names = ["Passenger"]

        count = sess.data.get("passenger_count") or 1
        sess.passengers = names[:count]
        while len(sess.passengers) < count:
            sess.passengers.append(f"Passenger {len(sess.passengers) + 1}")

        sess.state = "confirm"

        travel_class = sess.data["travel_class"]
        count = len(sess.passengers)
        fare = None

        if isinstance(sess.chosen, dict):
            fares = sess.chosen.get("fares") or {}
            fare = fares.get(travel_class, sess.chosen.get("fare"))
            if isinstance(fare, dict):
                fare = fare.get("amount", fare.get("fare"))
        else:
            fare = getattr(sess.chosen, "fare", None)

        try:
            fare_each = int(float(fare))
            total = fare_each * count
        except (TypeError, ValueError):
            fare_each = None
            total = None

        card = {
            "type": "confirm",
            "train": self._train_name(sess.chosen),
            "number": self._train_number(sess.chosen),
            "from": sess.data.get("source_name", sess.data["source"]),
            "to": sess.data.get("destination_name", sess.data["destination"]),
            "date": sess.data["travel_date"],
            "departs": self._train_departure(sess.chosen),
            "class": travel_class,
            "passengers": list(sess.passengers),
            "fare_each": fare_each,
            "total": total,
        }

        return self._result(
            sess,
            f"You selected {self._train_name(sess.chosen)}. "
            f"Travel date: {sess.data['travel_date']}. "
            f"Class: {travel_class}. "
            f"Passengers: {', '.join(sess.passengers)}. "
            "Please review your fare and confirm.",
            ["Yes", "No"],
            card=card,
        )

    def _add_passenger(self, sess, text):
        step = sess.addp.get("step", "name")

        if step == "name":
            name = text.strip().title()
            if len(name) < 2 or not re.fullmatch(r"[A-Za-z ]+", name):
                return self._result(sess, "Please say the passenger's full name.")
            sess.addp["name"] = name
            sess.addp["step"] = "age"
            return self._result(sess, "What is the passenger's age?")

        if step == "age":
            match = re.search(r"\b\d{1,3}\b", text)
            age = int(match.group()) if match else 0
            if not 1 <= age <= 120:
                return self._result(sess, "Please enter a valid age between 1 and 120.")
            sess.addp["age"] = age
            sess.addp["step"] = "gender"
            return self._result(sess, "What is the passenger's gender?")

        if step == "gender":
            value = text.lower()
            if "female" in value or value.strip() in ("f", "woman"):
                gender = "Female"
            elif "male" in value or value.strip() in ("m", "man"):
                gender = "Male"
            else:
                return self._result(sess, "Please say male or female.")
            sess.addp["gender"] = gender
            sess.addp["step"] = "berth"
            return self._result(
                sess, "Which berth would you prefer?",
                ["Lower", "Middle", "Upper", "Side Lower", "No preference"]
            )

        if step == "berth":
            value = text.lower()
            if "lower" in value and "side" not in value:
                berth = "Lower"
            elif "middle" in value:
                berth = "Middle"
            elif "upper" in value and "side" not in value:
                berth = "Upper"
            elif "side" in value and "lower" in value:
                berth = "Side Lower"
            elif "no" in value or "any" in value:
                berth = "No preference"
            else:
                return self._result(sess, "Please choose a berth preference.")
            sess.addp["berth"] = berth
            sess.addp["step"] = "confirm"
            return self._result(
                sess,
                f"Save {sess.addp['name']}, age {sess.addp['age']}, "
                f"{sess.addp['gender']}, {berth} berth?",
                ["Yes", "No"],
            )

        answer = parse_yes_no(text)
        if answer is None:
            return self._result(sess, "Please say yes or no.")

        if answer:
            sess.saved.append({
                "name": sess.addp["name"],
                "age": sess.addp["age"],
                "gender": sess.addp["gender"],
                "berth": sess.addp["berth"],
            })
            sess.addp = {}
            sess.state = "collect"
            return self._result(sess, "Passenger saved successfully!")

        sess.addp = {"step": "name"}
        return self._result(sess, "No problem. Let's start again. What is the passenger's name?")

    def chat(self, session_id, text):
        sess = self.sessions[session_id]
        clean = text.strip()
        lower = clean.lower()

        if lower in ("add passenger", "add a passenger", "new passenger"):
            sess.state = "addp"
            sess.addp = {"step": "name"}
            return self._result(sess, "What is the passenger's full name?")

        if sess.state == "addp":
            return self._add_passenger(sess, clean)

        if sess.state == "options":
            return self._select_train(sess, lower)

        if sess.state == "confirm":
            answer = parse_yes_no(clean)
            if answer is None:
                return self._result(sess, "Would you like to continue?", ["Yes", "No"])
            if not answer:
                sess.state = "collect"
                sess.chosen = None
                return self._result(sess, "Okay. Let's search again.")
            sess.state = "pay"
            chosen = sess.chosen
            travel_class = sess.data.get("travel_class")
            count = int(sess.data.get("passenger_count") or 1)
            fare = 0

            if isinstance(chosen, dict):
                fares = chosen.get("fares") or {}
                fare = fares.get(travel_class, chosen.get("fare", 0))
                if isinstance(fare, dict):
                    fare = fare.get("amount", fare.get("fare", 0))
            elif chosen is not None:
                fare = getattr(chosen, "fare", 0) or 0

            try:
                total = int(float(fare)) * count
            except (TypeError, ValueError):
                total = 0

            return self._result(
                sess,
                "Your details are ready. Continue to the demo payment?",
                ["Continue to demo payment", "Cancel"],
                card={"type": "pay", "total": total},
            )

        if sess.state == "pay":
            return self._result(sess, "Please use the payment button to continue.")

        # Continue an existing search or collect a new request.
        if lower in ("next day", "next date", "tomorrow"):
            current = sess.data.get("travel_date")
            if current:
                new_date = date.fromisoformat(current) + timedelta(days=1)
                sess.data["travel_date"] = new_date.isoformat()
                return self._search(sess)

        # Accept a standalone number as the passenger count.
        if not sess.data.get("passenger_count") and clean.isdigit():
            count = int(clean)
            if 1 <= count <= 6:
                sess.data["passenger_count"] = count

        parsed = parse_request(clean, today=self.today())
        for key in (
            "source", "source_name", "destination", "destination_name",
            "travel_date", "time_pref", "travel_class", "passenger_count",
            "passenger_names",
        ):
            value = getattr(parsed, key)
            if value is not None and value != []:
                sess.data[key] = value

        # A class choice can be made after an availability warning.
        if clean.upper() in ("SL", "3A", "2A", "1A", "3E", "CC", "2S"):
            sess.data["travel_class"] = clean.upper()

        missing = []
        for key in ("source", "destination", "travel_date", "travel_class"):
            if not sess.data.get(key):
                missing.append(key)
        if not sess.data.get("passenger_count"):
            missing.append("passengers")
        sess.data["missing"] = missing

        if missing:
            sess.state = "collect"
            sess.failures += 1
            choices = []
            if sess.failures >= 2:
                choices = ["Chennai to Bengaluru", "Chennai to Madurai", "Tomorrow"]
            return self._result(sess, self._ask_missing(sess), choices)

        sess.failures = 0
        return self._search(sess)

    def pay(self, session_id):
        sess = self.sessions[session_id]

        if sess.state != "pay" or sess.chosen is None:
            return self._result(
                sess, "Please select and confirm a train before payment."
            )

        if isinstance(sess.chosen, dict):
            journey = {
                "train_name": self._train_name(sess.chosen),
                "train_number": self._train_number(sess.chosen),
                "source": sess.data["source"],
                "source_name": sess.data.get("source_name", STATION_NAMES.get(sess.data["source"], sess.data["source"])),
                "destination": sess.data["destination"],
                "destination_name": sess.data.get("destination_name", STATION_NAMES.get(sess.data["destination"], sess.data["destination"])),
                "date": sess.data["travel_date"],
                "travel_class": sess.data["travel_class"],
                "passengers": list(sess.passengers),
            }
            return self._result(
                sess,
                "Live train details are ready to share. This is a journey summary, not a booking or ticket.",
                card={"type": "journey", "journey": journey},
            )

        try:
            ticket = self.provider.book(
                self._train_number(sess.chosen),
                sess.data["source"],
                sess.data["destination"],
                sess.data["travel_date"],
                sess.data["travel_class"],
                sess.passengers,
            )
        except Exception as exc:
            return self._result(
                sess, f"Demo booking could not be completed: {exc}"
            )

        if isinstance(ticket, Ticket):
            result = ticket.model_dump()
        elif hasattr(ticket, "model_dump"):
            result = ticket.model_dump()
        else:
            result = dict(ticket)

        result["source_name"] = sess.data.get(
            "source_name", STATION_NAMES.get(sess.data["source"], sess.data["source"])
        )
        result["destination_name"] = sess.data.get(
            "destination_name",
            STATION_NAMES.get(sess.data["destination"], sess.data["destination"])
        )
        result["date_text"] = datetime.strptime(
            result["date"], "%Y-%m-%d"
        ).strftime("%d %B").lstrip("0")

        sess.ticket = result
        sess.state = "done"
        return self._result(
            sess, "Your demo booking is complete! This is not a real railway ticket.",
            ticket=result,
        )

