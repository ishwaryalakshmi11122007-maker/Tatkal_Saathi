"""
Builds data/rail.json from archive.zip (schedules.csv + price_data.csv) and
railways-master (stations.json), then offers trains_between() for the app.

  python data_loader.py build  <folder-with-csvs> <stations.json>   # once
  python data_loader.py demo                                        # quick test

Honest labelling for the demo:
  - Schedules, stops, running days, base fares: from a public Oct-2023 snapshot.
  - Availability: the same snapshot, REPLAYED onto upcoming dates by weekday.
    It is realistic (real WL/RAC/AVAILABLE patterns) but NOT live.
"""
import ast
import gzip
import json
import os
import re
import sys
import datetime as dt
from collections import defaultdict

DB_PATH = os.path.join(os.path.dirname(__file__), "rail.json")
GZ_PATH = DB_PATH + ".gz"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _hhmm(x):
    return x if re.match(r"^\d\d:\d\d$", x or "") else None


def build(csv_dir, stations_json):
    import pandas as pd

    sched = pd.read_csv(os.path.join(csv_dir, "schedules.csv"))
    trains, names = {}, {}
    for r in sched.itertuples():
        try:
            stops = ast.literal_eval(r.stationList)
        except Exception:
            continue
        rows = []
        for s in stops:
            names.setdefault(s["stationCode"], s["stationName"].title())
            rows.append([s["stationCode"], _hhmm(s["arrivalTime"]),
                         _hhmm(s["departureTime"]), int(s["dayCount"]),
                         int(float(s["distance"]))])
        trains[str(r.trainNumber)] = {
            "name": r.trainName.title(),
            "runs": [getattr(r, f"trainRunsOn{d}") == "Y" for d in DAYS],
            "stops": rows,
        }

    # clean names / state from the GeoJSON where available
    states = {}
    for f in json.load(open(stations_json))["features"]:
        p = f["properties"]
        if p["code"] in names and p["name"]:
            names[p["code"]] = p["name"].title()
        states[p["code"]] = p["state"]

    # fares + availability, de-duplicated to the latest snapshot per key
    price = pd.read_csv(
        os.path.join(csv_dir, "price_data.csv"),
        usecols=["trainNumber", "fromStnCode", "toStnCode", "classCode",
                 "totalFare", "availability", "timeStamp", "distance"])
    price = price.sort_values("timeStamp").drop_duplicates(
        ["trainNumber", "fromStnCode", "toStnCode", "classCode"], keep="last")
    fares = defaultdict(dict)  # train -> "FROM|TO|CLASS" -> [fare, dist, [status...]]
    per_km = defaultdict(list)
    for r in price.itertuples():
        if str(r.trainNumber) not in trains:
            continue
        try:
            av = [(a["date"], a["status"]) for a in ast.literal_eval(r.availability)]
        except Exception:
            continue
        # order statuses by weekday of their (2023) date so we can replay by weekday
        by_wd = {}
        for d, st in av:
            try:
                wd = dt.datetime.strptime(d, "%d-%m-%Y").weekday()
            except ValueError:
                continue
            by_wd[wd] = st
        fares[str(r.trainNumber)][f"{r.fromStnCode}|{r.toStnCode}|{r.classCode}"] = [
            int(r.totalFare), int(r.distance), by_wd]
        if r.distance > 0:
            per_km[r.classCode].append(r.totalFare / r.distance)

    rate = {c: sorted(v)[len(v) // 2] for c, v in per_km.items() if v}  # median Rs/km
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with gzip.open(GZ_PATH, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump({"stations": names, "states": states, "trains": trains,
                   "fares": fares, "rate_per_km": rate}, f, separators=(",", ":"))
    print("built", GZ_PATH, os.path.getsize(GZ_PATH) // 1024, "KB;",
          len(trains), "trains,", len(names), "stations,",
          sum(len(v) for v in fares.values()), "priced rows")


_DB = None


def db():
    global _DB
    if _DB is None:
        if os.path.exists(GZ_PATH):
            with gzip.open(GZ_PATH, "rt", encoding="utf-8") as f:
                _DB = json.load(f)
        else:
            _DB = json.load(open(DB_PATH, encoding="utf-8"))
    return _DB


# ---------- availability text -> structured ----------
def parse_status(s):
    s = (s or "").upper().strip()
    m = re.match(r"AVAILABLE-?(\d+)", s)
    if m:
        return {"kind": "CNF", "n": int(m.group(1))}
    m = re.search(r"(?:GN|RL|PQ|RS|TQ)?WL\s*(\d+)", s)
    if "RAC" in s:
        n = re.search(r"RAC\s*(\d+)", s)
        return {"kind": "RAC", "n": int(n.group(1)) if n else 0}
    if m:
        return {"kind": "WL", "n": int(m.group(1))}
    if "AVAILABLE" in s:
        return {"kind": "CNF", "n": 1}
    return {"kind": "NA", "n": 0}  # REGRET / CANCELLED / NOT AVAILABLE


_POOL = None


def _pool():
    """Sample of real statuses, used only to simulate trains with no priced rows."""
    global _POOL
    if _POOL is None:
        pool = []
        for rows in list(db()["fares"].values())[:300]:
            for v in rows.values():
                pool.extend(v[2].values())
        _POOL = pool or ["AVAILABLE-0010"]
    return _POOL


def _status_for(by_wd, wd):
    """Replay snapshot by weekday; if that weekday is missing use the nearest one."""
    if not by_wd:
        return None
    keys = sorted(int(k) for k in by_wd)
    best = min(keys, key=lambda k: min((k - wd) % 7, (wd - k) % 7))
    return by_wd.get(str(best)) or by_wd.get(best)


def _find_priced(train_no, a, b, klass):
    """Exact pair first, else any priced segment of the same train+class (labelled estimate)."""
    rows = db()["fares"].get(train_no, {})
    exact = rows.get(f"{a}|{b}|{klass}")
    if exact:
        return exact, False
    for k, v in rows.items():
        if k.endswith("|" + klass):
            return v, True
    return None, True


def trains_between(a, b, travel_date, klass="3A", after_hour=0):
    """All trains running a->b on travel_date, with fare + replayed availability."""
    d = db()
    wd = travel_date.weekday()
    out = []
    for no, t in d["trains"].items():
        codes = [s[0] for s in t["stops"]]
        if a not in codes or b not in codes:
            continue
        ia, ib = codes.index(a), codes.index(b)
        if ia >= ib or not t["runs"][wd]:
            continue
        seen_cls = {k.split("|")[2] for k in d["fares"].get(no, {})}
        if seen_cls and klass not in seen_cls:
            continue                      # this train has no such class in the data
        if not seen_cls and re.search(r"tejas|shatabdi|vande|double decker|intercity|jan sh", t["name"], re.I):
            continue                      # chair-car trains: don't invent berth classes
        sa, sb = t["stops"][ia], t["stops"][ib]
        dep = sa[2] or sa[1]
        arr = sb[1] or sb[2]
        if not dep or not arr:
            continue
        if int(dep[:2]) < after_hour:
            continue
        dist = sb[4] - sa[4]
        dur_h = ((sb[3] - sa[3]) * 24 * 60
                 + (int(arr[:2]) * 60 + int(arr[3:]))
                 - (int(dep[:2]) * 60 + int(dep[3:]))) / 60
        priced, estimated = _find_priced(no, a, b, klass)
        est_fare = round(dist * d["rate_per_km"].get(klass, 1.0) + 40, -1)
        simulated = False
        if priced:
            status = parse_status(_status_for(priced[2], wd))
            fare = priced[0] if not estimated else est_fare
        else:
            import random
            rng = random.Random(f"{no}{travel_date}{klass}")
            status = parse_status(rng.choice(_pool()))
            fare, estimated, simulated = est_fare, True, True
        out.append({
            "train_no": no, "name": t["name"], "from": a, "to": b,
            "dep": dep, "arr": arr, "duration_h": round(dur_h, 1),
            "distance_km": dist, "class": klass, "fare": fare,
            "status": status, "fare_is_estimate": estimated,
            "status_is_simulated": simulated,
            "night": int(int(dep[:2]) >= 20 or int(dep[:2]) < 5),
        })
    return sorted(out, key=lambda x: x["dep"])


def say_status(st):
    """Plain-language status for voice, no jargon."""
    k, n = st["kind"], st["n"]
    if k == "CNF":
        return f"{n} seats are available"
    if k == "RAC":
        return "only shared half-berths are left, which is not a full seat"
    if k == "WL":
        return f"no confirmed seat, you would be number {n} on the waiting list"
    return "this train is not bookable for that date"


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    else:
        friday = dt.date(2026, 12, 4)
        for t in trains_between("MS", "MDU", friday, "3A", after_hour=18):
            print(t["dep"], t["arr"], t["train_no"], t["name"], t["fare"],
                  t["status"], "(estimate)" if t["fare_is_estimate"] else "")
