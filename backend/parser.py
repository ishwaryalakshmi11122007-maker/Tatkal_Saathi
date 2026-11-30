"""Rule-based parser: turns a spoken transcript into booking details.

Works with no API key. Handles English plus common Hinglish and Tanglish words.
"""
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent.parent
IST = timezone(timedelta(hours=5, minutes=30))


def _load(name: str):
    with open(BASE / "data" / name, encoding="utf-8") as f:
        return json.load(f)


STATIONS = _load("stations.json")
PASSENGERS = _load("passengers.json")
STATION_NAMES = {s["code"]: s["name"] for s in STATIONS}


class ParsedRequest(BaseModel):
    transcript: str = ""
    source: Optional[str] = None
    source_name: Optional[str] = None
    destination: Optional[str] = None
    destination_name: Optional[str] = None
    travel_date: Optional[str] = None
    time_pref: Optional[str] = None
    travel_class: Optional[str] = None
    passenger_count: Optional[int] = None
    passenger_names: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)


# ---------- stations ----------
SRC_BEFORE = re.compile(r"(?:from|frm)\s*$")
DST_BEFORE = re.compile(r"\bto\s*$")
SRC_AFTER = re.compile(r"^\s*(?:se|irundhu|irunthu|இருந்து)(?:\s|$)")
DST_AFTER = re.compile(r"^\s*(?:ku|kku|ko|ke\s+liye|க்கு|கு)(?:\s|$)")


def find_stations(t: str):
    """Return [(start, end, code)] for each station mentioned, in order."""
    found = {}
    for st in STATIONS:
        for alias in st["aliases"]:
            pos = t.find(alias)
            if pos == -1:
                continue
            prev = found.get(st["code"])
            if prev is None or pos < prev[0]:
                found[st["code"]] = (pos, pos + len(alias))
    return sorted((s, e, code) for code, (s, e) in found.items())


def assign_roles(t: str, hits):
    src = dst = None
    unmarked = []
    for start, end, code in hits:
        before, after = t[:start], t[end:]
        if SRC_BEFORE.search(before) or SRC_AFTER.match(after):
            src = src or code
        elif DST_BEFORE.search(before) or DST_AFTER.match(after):
            dst = dst or code
        else:
            unmarked.append(code)
    if src is None and dst is None and len(unmarked) == 1:
        dst = unmarked[0]  # a lone station is usually the destination
    else:
        for code in unmarked:
            if src is None:
                src = code
            elif dst is None:
                dst = code
    return src, dst


# ---------- class ----------
CLASS_PATTERNS = [
    (r"\b(?:1\s?(?:a|ac)|first ac|1st ac)\b", "1A"),
    (r"\b(?:2\s?(?:a|ac)|second ac|2nd ac)\b", "2A"),
    (r"\b(?:3\s?(?:a|ac)|third ac|3rd ac)\b", "3A"),
    (r"\b(?:3e|3 economy)\b", "3E"),
    (r"\b(?:sl|sleeper)\b", "SL"),
    (r"\b(?:cc|chair car)\b", "CC"),
    (r"\b(?:2s|second sitting)\b", "2S"),
]


def parse_class(t: str) -> Optional[str]:
    for pattern, code in CLASS_PATTERNS:
        if re.search(pattern, t):
            return code
    return None


# ---------- date and time ----------
MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12, "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_M = "|".join(sorted(MONTHS, key=len, reverse=True))
DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*(?:of\s+)?({_M})\b")
MONTH_DAY = re.compile(rf"\b({_M})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b")
SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})\b")
TOMORROW = ("tomorrow", "tmrw", "naalai", "nalai", "நாளை")
TODAY = ("today", "tonight", "aaj", "inniku", "indru", "இன்று")
TIME_WORDS = {
    "night": ("night", "raat", "iravu", "இரவு"),
    "morning": ("morning", "subah", "kaalai", "காலை"),
    "afternoon": ("afternoon", "dopahar", "mathiyam"),
    "evening": ("evening", "shaam", "malai", "மாலை"),
}


def _build(day: int, month: int, today: date) -> Optional[date]:
    try:
        d = date(today.year, month, day)
    except ValueError:
        return None
    if d < today:
        try:
            d = date(today.year + 1, month, day)
        except ValueError:
            return None
    return d


def parse_date(t: str, today: date) -> Optional[date]:
    if "day after tomorrow" in t or "parso" in t:
        return today + timedelta(days=2)
    m = DAY_MONTH.search(t)
    if m:
        return _build(int(m.group(1)), MONTHS[m.group(2)], today)
    m = MONTH_DAY.search(t)
    if m:
        return _build(int(m.group(2)), MONTHS[m.group(1)], today)
    m = SLASH.search(t)
    if m:
        return _build(int(m.group(1)), int(m.group(2)), today)
    if any(w in t for w in TOMORROW):
        return today + timedelta(days=1)
    if any(w in t for w in TODAY):
        return today
    return None


def parse_time_pref(t: str) -> Optional[str]:
    for label, words in TIME_WORDS.items():
        if any(w in t for w in words):
            return label
    return None


# ---------- passengers ----------
NUM_WORDS = {
    "one": 1, "ek": 1, "oru": 1, "two": 2, "do": 2, "irandu": 2,
    "three": 3, "teen": 3, "moonu": 3, "four": 4, "char": 4, "chaar": 4,
    "five": 5, "paanch": 5, "anju": 5, "six": 6,
}
COUNT_RE = re.compile(
    r"\b(\d{1,2}|" + "|".join(NUM_WORDS) + r")\s*(?:tickets?|passengers?|seats?|people|persons?|log)\b"
)


def find_passengers(t: str) -> list[str]:
    found = []
    for p in PASSENGERS:
        for alias in p.get("aliases", [p["name"].lower()]):
            if re.search(rf"\b{re.escape(alias)}\b", t):
                found.append(p["name"])
                break
    return found


# ---------- main entry ----------
def parse_request(text: str, today: Optional[date] = None) -> ParsedRequest:
    today = today or datetime.now(IST).date()
    t = " ".join(text.lower().split())

    src, dst = assign_roles(t, find_stations(t))
    d = parse_date(t, today)
    names = find_passengers(t)

    count = None
    m = COUNT_RE.search(t)
    if m:
        raw = m.group(1)
        count = int(raw) if raw.isdigit() else NUM_WORDS[raw]
    if count is None and names:
        count = len(names)

    result = ParsedRequest(
        transcript=text,
        source=src,
        source_name=STATION_NAMES.get(src),
        destination=dst,
        destination_name=STATION_NAMES.get(dst),
        travel_date=d.isoformat() if d else None,
        time_pref=parse_time_pref(t),
        travel_class=parse_class(t),
        passenger_count=count,
        passenger_names=names,
    )
    for field in ("source", "destination", "travel_date", "travel_class"):
        if getattr(result, field) is None:
            result.missing.append(field)
    if result.passenger_count is None:
        result.missing.append("passengers")
    return result


# ---------- yes / no ----------
YES = {"yes", "yeah", "yep", "ok", "okay", "sure", "confirm", "correct",
       "haan", "han", "ha", "aamam", "aam", "ஆமாம்", "ஆம்"}
NO = {"no", "nope", "nahi", "nahin", "cancel", "illai", "illa", "venam",
      "இல்லை", "வேண்டாம்"}


def parse_yes_no(text: str) -> Optional[bool]:
    words = {w.strip(".,!?\"'") for w in text.lower().split()}
    yes, no = bool(words & YES), bool(words & NO)
    if yes == no:
        return None
    return yes