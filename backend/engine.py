# -*- coding: utf-8 -*-
"""
Tatkal Saathi engine: English, Tamil, Hindi, Telugu, Kannada, Malayalam.

  text -> detect language -> fuzzy station match (TF-IDF char n-grams, all 3,700+
  stations + hand-written aliases in 6 scripts) -> rule-based intent + dates ->
  real trains from data/rail.json -> comfort ranking -> spoken reply in the
  user's language.

Needs: scikit-learn, data_loader.py and data/rail.json in the same folder.

IMPORTANT (say this in the demo): availability is a replayed Oct-2023 snapshot,
some fares/statuses are estimated or simulated, refunds are illustrative.
The reply templates and native-script aliases should be checked by a native
speaker of each language before you rely on them on camera.
"""
import re
import math
import datetime as dt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import data.data_loader as data_loader

LANGS = ["en", "ta", "hi", "te", "kn", "ml"]

# ============================================================================
# 1. LANGUAGE DETECTION (by script; romanised text uses keyword hints)
# ============================================================================
SCRIPT_RANGES = {"ta": (0x0B80, 0x0BFF), "hi": (0x0900, 0x097F),
                 "te": (0x0C00, 0x0C7F), "kn": (0x0C80, 0x0CFF),
                 "ml": (0x0D00, 0x0D7F)}

ROMAN_HINTS = {
    "ta": ["venum", "poganum", "irukka", "irukku", "nalaikku", "naalaikku",
           "irundhu", "vanakkam", "podhum", "illa", "aama"],
    "hi": ["chahiye", "chahie", "kal", "aaj", "jaana", "nahi", "haan",
           "neeche", "kripya", "bhaiya", "kitna"],
    "te": ["kavali", "repu", "nundi", "nunchi", "ledu", "avunu", "kindha"],
    "kn": ["beku", "nale", "inda", "illa", "houdu", "hogabeku", "kelage"],
    "ml": ["venam", "vendum", "pokanam", "ninnu", "undo", "athe", "thazhe"],
}


def detect_lang(text, hint=None):
    """Script first; then romanised hints; then the UI language hint; else English."""
    counts = {l: 0 for l in SCRIPT_RANGES}
    for ch in text:
        o = ord(ch)
        for l, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= o <= hi:
                counts[l] += 1
    best = max(counts, key=counts.get)
    if counts[best] > 0:
        return best
    toks = set(_tokens(text.lower()))
    scores = {l: sum(1 for w in ws if w in toks) for l, ws in ROMAN_HINTS.items()}
    best = max(scores, key=scores.get)
    if scores[best] > 0:
        return best
    return hint if hint in LANGS else "en"


def _tokens(text):
    return [t for t in re.split(r"[\s,.;:!?।|]+", text) if t]


# ============================================================================
# 2. STATIONS: all stations in rail.json + multilingual aliases
# ============================================================================
# {code: {lang: [names]}}  first name per language is also used when speaking.
def _a(en, ta=(), hi=(), te=(), kn=(), ml=()):
    return {"en": list(en), "ta": list(ta), "hi": list(hi),
            "te": list(te), "kn": list(kn), "ml": list(ml)}


ALIASES = {
    "MAS": _a(["chennai", "madras", "chennai central"], ["சென்னை", "சென்ட்ரல்"], ["चेन्नई"], ["చెన్నై"], ["ಚೆನ್ನೈ"], ["ചെന്നൈ"]),
    "MS": _a(["egmore", "chennai egmore"], ["எழும்பூர்"], ["एग्मोर"], ["ఎగ్మోర్"], ["ಎಗ್ಮೋರ್"], ["എഗ്മോർ"]),
    "MDU": _a(["madurai", "madura"], ["மதுரை"], ["मदुरै"], ["మదురై"], ["ಮಧುರೈ"], ["മധുര"]),
    "CBE": _a(["coimbatore", "kovai"], ["கோயம்புத்தூர்", "கோவை"], ["कोयंबटूर"], ["కోయంబత్తూరు"], ["ಕೊಯಮತ್ತೂರು"], ["കോയമ്പത്തൂർ"]),
    "TUP": _a(["tiruppur", "tirupur", "thirupur"], ["திருப்பூர்"], ["तिरुपुर"], ["తిరుప్పూర్"], ["ತಿರುಪ್ಪೂರ್"], ["തിരുപ്പൂർ"]),
    "TRT": _a(["tiruttani", "thiruthani", "tirutani"], ["திருத்தணி"], ["तिरुत्तनी"], ["తిరుత్తణి"], ["ತಿರುತ್ತಣಿ"], ["തിരുത്തണി"]),
    "TN": _a(["tuticorin", "thoothukudi", "toothukudi"], ["தூத்துக்குடி"], ["तूतुकुडी"], ["తూత్తుకుడి"], ["ತೂತುಕುಡಿ"], ["തൂത്തുക്കുടി"]),
    "TPJ": _a(["trichy", "tiruchirappalli", "tiruchi", "trichi"], ["திருச்சி", "திருச்சிராப்பள்ளி"], ["तिरुचिरापल्ली", "त्रिची"], ["తిరుచిరాపల్లి"], ["ತಿರುಚಿರಾಪಳ್ಳಿ"], ["തിരുച്ചിറപ്പള്ളി"]),
    "TEN": _a(["tirunelveli", "nellai"], ["திருநெல்வேலி", "நெல்லை"], ["तिरुनेलवेली"], ["తిరునెల్వేలి"], ["ತಿರುನೆಲ್ವೇಲಿ"], ["തിരുനെൽവേലി"]),
    "SBC": _a(["bangalore", "bengaluru", "bengalooru"], ["பெங்களூரு"], ["बेंगलुरु", "बैंगलोर"], ["బెంగళూరు"], ["ಬೆಂಗಳೂರು"], ["ബെംഗളൂരു"]),
    "NDLS": _a(["delhi", "new delhi"], ["டெல்லி"], ["दिल्ली", "नई दिल्ली"], ["ఢిల్లీ"], ["ದೆಹಲಿ"], ["ഡൽഹി"]),
    "TBM": _a(["tambaram", "thambaram"], ["தாம்பரம்"], ["ताम्बरम"], ["తాంబరం"], ["ತಾಂಬರಂ"], ["താംബരം"]),
    "SA": _a(["salem"], ["சேலம்"], ["सेलम"], ["సేలం"], ["ಸೇಲಂ"], ["സേലം"]),
    "ED": _a(["erode"], ["ஈரோடு"], ["इरोड"], ["ఈరోడ్"], ["ಈರೋಡ್"], ["ഈറോഡ്"]),
    "CAPE": _a(["kanyakumari", "kanniyakumari"], ["கன்னியாகுமரி"], ["कन्याकुमारी"], ["కన్యాకుమారి"], ["ಕನ್ಯಾಕುಮಾರಿ"], ["കന്യാകുമാരി"]),
    "RMM": _a(["rameswaram", "rameshwaram"], ["ராமேஸ்வரம்"], ["रामेश्वरम"], ["రామేశ్వరం"], ["ರಾಮೇಶ್ವರಂ"], ["രാമേശ്വരം"]),
    "KPD": _a(["katpadi"], ["காட்பாடி"]),
    "VM": _a(["villupuram", "viluppuram"], ["விழுப்புரம்"]),
    "TJ": _a(["thanjavur", "tanjore"], ["தஞ்சாவூர்"]),
    "NCJ": _a(["nagercoil"], ["நாகர்கோவில்"]),
    "ERS": _a(["ernakulam", "kochi", "cochin"], ["எர்ணாகுளம்"], ["एर्नाकुलम", "कोच्चि"], ["ఎర్నాకుళం"], ["ಎರ್ನಾಕುಳಂ"], ["എറണാകുളം", "കൊച്ചി"]),
    "TVC": _a(["trivandrum", "thiruvananthapuram"], ["திருவனந்தபுரம்"], ["तिरुवनंतपुरम"], ["తిరువనంతపురం"], ["ತಿರುವನಂತಪುರಂ"], ["തിരുവനന്തപുരം"]),
    "SC": _a(["secunderabad"], ["செகந்திராபாத்"], ["सिकंदराबाद"], ["సికింద్రాబాద్"], ["ಸಿಕಂದರಾಬಾದ್"], ["സെക്കന്തരാബാദ്"]),
    "HYB": _a(["hyderabad", "nampally"], ["ஹைதராபாத்"], ["हैदराबाद"], ["హైదరాబాద్"], ["ಹೈದರಾಬಾದ್"], ["ഹൈദരാബാദ്"]),
    "MYS": _a(["mysore", "mysuru"], ["மைசூரு"], ["मैसूर"], ["మైసూరు"], ["ಮೈಸೂರು"], ["മൈസൂരു"]),
    "CSMT": _a(["mumbai", "bombay"], ["மும்பை"], ["मुंबई"], ["ముంబై"], ["ಮುಂಬೈ"], ["മുംബൈ"]),
    "HWH": _a(["howrah", "kolkata", "calcutta"], ["ஹவுரா", "கொல்கத்தா"], ["हावड़ा", "कोलकाता"], ["హౌరా"], ["ಹೌರಾ"], ["ഹൗറ"]),
    "PUNE": _a(["pune", "poona"], ["புனே"], ["पुणे"], ["పుణె"], ["ಪುಣೆ"], ["പൂണെ"]),
    "CLT": _a(["kozhikode", "calicut"], ["கோழிக்கோடு"], ["कोझिकोड"], [], [], ["കോഴിക്കോട്"]),
    "MAQ": _a(["mangalore", "mangaluru"], [], [], [], ["ಮಂಗಳೂರು"], ["മംഗളൂരു"]),
    "BZA": _a(["vijayawada"], ["விஜயவாடா"], ["विजयवाड़ा"], ["విజయవాడ"], ["ವಿಜಯವಾಡ"], ["വിജയവാഡ"]),
    "VSKP": _a(["vizag", "visakhapatnam"], ["விசாகப்பட்டினம்"], ["विशाखापत्तनम"], ["విశాఖపట్నం"], ["ವಿಶಾಖಪಟ್ಟಣಂ"], ["വിശാഖപട്ടണം"]),
    "TPTY": _a(["tirupati"], ["திருப்பதி"], ["तिरुपति"], ["తిరుపతి"], ["ತಿರುಪತಿ"], ["തിരുപ്പതി"]),
}

_texts, _codes, _bonus = [], [], []


def _clean(name):
    n = re.sub(r"\b(jn|junction|cntl|term|cant)\b\.?", "", name.lower())
    return re.sub(r"\s+", " ", n).strip()


def _build_index():
    stations = data_loader.db()["stations"]
    for code, name in stations.items():          # every station in the dataset
        if code.startswith(("XX", "YY")):
            continue
        _texts.append(_clean(name))
        _codes.append(code)
        _bonus.append(0.0)
    for code, per_lang in ALIASES.items():       # hand-written aliases win ties
        if code not in stations:
            continue
        for names in per_lang.values():
            for n in names:
                _texts.append(n.lower())
                _codes.append(code)
                _bonus.append(0.15)


_build_index()
_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
_matrix = _vec.fit_transform(_texts)


def match_station(chunk, threshold=0.6):
    """(code, score) for the closest station name, or (None, score)."""
    if len(chunk) < 3:
        return None, 0.0
    sims = cosine_similarity(_vec.transform([chunk.lower()]), _matrix)[0]
    adj = sims + _bonus
    i = int(adj.argmax())
    return (_codes[i], float(sims[i])) if sims[i] >= threshold else (None, float(sims[i]))


# word / suffix markers that say "from X" or "to X" in each language
FROM_SUFFIX = ["யிலிருந்து", "லிருந்து", "இருந்து", "నుండి", "నుంచి", "ಯಿಂದ",
               "ನಿಂದ", "ದಿಂದ", "ಇಂದ", "irundhu"]
DEST_SUFFIX = ["க்கு", "ுக்கு", "కి", "కు", "ಗೆ", "ലേക്ക്", "ലേക്കു", "kku", "ku"]
FROM_WORDS = {"se", "से", "irundhu", "இருந்து", "nundi", "nunchi", "నుండి",
              "నుంచి", "inda", "ಇಂದ", "ninnu", "നിന്ന്", "നിന്ന"}
DEST_WORDS = {"ku", "kku", "ko", "tak", "को", "तक", "ke", "के", "ki", "కి",
              "ge", "ಗೆ"}
GO_WORDS = ["poganum", "போகணும்", "போகவேண்டும்", "jaana", "जाना", "vellali",
            "వెళ్లాలి", "hogabeku", "ಹೋಗಬೇಕು", "pokanam", "പോകണം", "going", "go to"]
STOP = {"from", "to", "ticket", "train", "for", "i", "want", "need", "book", "cancel",
        "my", "the", "a", "on", "at", "in", "night", "morning", "friday", "saturday",
        "sunday", "monday", "tuesday", "wednesday", "thursday", "today", "tomorrow",
        "please", "seat", "lower", "berth", "pnr", "status", "se", "ko", "ku", "kku",
        "tak", "irundhu", "venum", "chahiye", "kavali", "beku", "venam", "kal", "aaj",
        "ticket", "tickets", "check", "availability", "available", "wait", "not",
        "day", "after", "actually", "sorry", "no", "hello", "hi", "anna", "bhaiya",
        "arre", "and", "also", "then", "ok", "okay", "yes", "one", "two", "three"}


def find_stations(sentence):
    """[(code, role)] in order of appearance. role: 'from' / 'to' / None."""
    toks = _tokens(sentence.lower())
    found, i = [], 0
    while i < len(toks):
        best = None
        for span in (3, 2, 1):
            words = toks[i:i + span]
            if len(words) < span or any(w in STOP for w in words):
                continue
            chunk = " ".join(words)
            last = words[-1]
            cands = [chunk]
            role = None
            for suf in sorted(FROM_SUFFIX, key=len, reverse=True):
                if last.endswith(suf) and len(last) > len(suf) + 1:
                    cands.append(" ".join(words[:-1] + [last[:-len(suf)]]))
                    role = "from"
                    break
            if role is None:
                for suf in sorted(DEST_SUFFIX, key=len, reverse=True):
                    if last.endswith(suf) and len(last) > len(suf) + 3:
                        cands.append(" ".join(words[:-1] + [last[:-len(suf)]]))
                        role = "to"
                        break
            for c in cands:
                code, score = match_station(c)
                if code and (best is None or score > best[1] + 0.02):
                    best = (code, score, span, role if c != chunk else role)
        if best:
            code, _, span, role = best
            nxt = toks[i + span] if i + span < len(toks) else ""
            prv = toks[i - 1] if i > 0 else ""
            if role is None:
                if nxt in FROM_WORDS or prv == "from":
                    role = "from"
                elif nxt in DEST_WORDS or prv == "to":
                    role = "to"
            if code not in [f[0] for f in found]:
                found.append((code, role))
            i += span
        else:
            i += 1
    return found


# ============================================================================
# 3. INTENT (rule-augmented), YES/NO, BERTH, CLASS, DATE
# ============================================================================
INTENT_RULES = {
    "cancel": ["cancel", "ரத்து", "radhu", "रद्द", "raddh", "రద్దు", "క్యాన్సెల్",
               "ರದ್ದು", "റദ്ദ", "refund"],
    "pnr": ["pnr", "status", "நிலை", "स्थिति", "స్థితి", "ಸ್ಥಿತಿ", "സ്ഥിതി"],
    "book": ["book", "புக்", "बुक", "బుక్", "ಬುಕ್", "ബുക്ക്", "confirm"],
    "search": ["ticket", "train", "seat", "டிக்கெட்", "ரயில்", "टिकट", "ट्रेन",
               "టికెట్", "రైలు", "ಟಿಕೆಟ್", "ರೈಲು", "ടിക്കറ്റ്", "ട്രെയിൻ",
               "venum", "வேணும்", "chahiye", "चाहिए", "kavali", "కావాలి", "beku",
               "ಬೇಕು", "venam", "വേണം", "poganum", "jaana", "irukka", "இருக்கா",
               "available", "going"],
}
YES = {"yes", "yeah", "ok", "okay", "sure", "ஆமா", "ஆம்", "aama", "haan", "हाँ", "हां",
       "avunu", "అవును", "houdu", "ಹೌದು", "athe", "അതെ", "ശരി", "sari", "சரி"}
NO = {"no", "nope", "இல்ல", "இல்லை", "illa", "nahi", "नहीं", "kaadu", "కాదు",
      "ಇಲ್ಲ", "ഇല്ല", "ledu", "లేదు"}
LOWER = ["lower", "கீழ", "neeche", "नीचे", "kinda", "కింద", "kele", "ಕೆಳ", "thaazhe", "താഴെ"]
CLASS_WORDS = {"SL": ["sleeper", "ஸ்லீப்பர்", "स्लीपर"], "3A": ["3ac", "3 ac", "third ac"],
               "2A": ["2ac", "2 ac", "second ac"], "1A": ["1ac", "1 ac", "first ac"]}


def classify_intent(sentence):
    s = sentence.lower()
    scores = {k: sum(1 for kw in kws if kw in s) for k, kws in INTENT_RULES.items()}
    if re.search(r"\b\d{10}\b", s):
        scores["pnr"] += 2
    for k in ("cancel", "pnr", "book", "search"):    # priority order on ties
        if scores[k] > 0 and scores[k] == max(scores.values()):
            return k
    return "unknown"


def yes_no(text):
    toks = set(_tokens(text.lower()))
    if toks & YES:
        return True
    if toks & NO:
        return False
    return None


DATE_WORDS = [  # (words, offset)  ->  longest phrases first
    (["day after tomorrow", "parso", "parson", "परसों", "நாளை மறுநாள்", "நாளைமறுநாள்"], 2),
    (["tomorrow", "nalaikku", "naalaikku", "நாளை", "kal", "कल", "repu", "రేపు",
      "nale", "ನಾಳೆ", "നാളെ"], 1),
    (["today", "indru", "இன்று", "aaj", "आज", "eeroju", "ఈరోజు", "ivattu", "ಇವತ್ತು",
      "innu", "ഇന്ന്"], 0),
]
TIME_WORDS = [(["evening", "மாலை", "शाम", "సాయంత్రం", "ಸಂಜೆ", "വൈകുന്നേരം"], 16),
              (["night", "இரவு", "रात", "రాత్రి", "ರಾತ್ರಿ", "രാത്രി"], 19)]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def _word_hits(s, word):
    pat = (r"(?<![a-z])" + re.escape(word) + r"(?![a-z])") if word.isascii() else re.escape(word)
    return [(m.start(), m.end()) for m in re.finditer(pat, s)]


def parse_date(text, today):
    """Last date mentioned wins, so 'not tomorrow, day after tomorrow' works."""
    s = text.lower()
    hits = []
    for words, off in DATE_WORDS:
        for w in words:
            for a, b in _word_hits(s, w):
                hits.append((a, b, ("off", off)))
    for n, w in enumerate(WEEKDAYS):
        for a, b in _word_hits(s, w):
            hits.append((a, b, ("wd", n)))
    hits = [h for h in hits if not any(o is not h and o[0] <= h[0] and o[1] >= h[1]
                                       and (o[1] - o[0]) > (h[1] - h[0]) for o in hits)]
    if not hits:
        return today + dt.timedelta(days=1), False
    kind, val = sorted(hits)[-1][2]
    if kind == "off":
        return today + dt.timedelta(days=val), True
    delta = (val - today.weekday()) % 7 or 7
    return today + dt.timedelta(days=delta), True


def parse_request(sentence, today=None, lang_hint=None):
    today = today or dt.date.today()
    lang = detect_lang(sentence, lang_hint)
    s = sentence.lower()
    found = find_stations(sentence)
    origin = dest = None
    loose = []
    for code, role in found:
        if role == "from" and origin is None:
            origin = code
        elif role == "to" and dest is None:
            dest = code
        else:
            loose.append(code)
    go = any(w in s for w in GO_WORDS)
    for code in loose:
        if origin is None and dest is None and len(loose) == 1 and go:
            dest = code
        elif origin is None and dest is not None:
            origin = code
        elif dest is None and origin is not None:
            dest = code
        elif origin is None:
            origin = code
        elif dest is None:
            dest = code
    date, explicit = parse_date(sentence, today)
    klass = next((k for k, ws in CLASS_WORDS.items() if any(w in s for w in ws)), None)
    pnr = re.search(r"\b(\d{10})\b", s)
    after_hour = next((h for ws, h in TIME_WORDS if any(_word_hits(s, w) for w in ws)), 0)
    return {"after_hour": after_hour, "lang": lang, "intent": classify_intent(sentence), "origin": origin,
            "dest": dest, "date": date, "date_explicit": explicit,
            "berth": "LOWER" if any(w in s for w in LOWER) else None,
            "class": klass, "pnr": pnr.group(1) if pnr else None,
            "needs": [k for k, v in (("origin", origin is None), ("dest", dest is None)) if v]}


# ============================================================================
# 4. RANKING: comfort score (MCDA) + illustrative waitlist estimate
# ============================================================================
CLASS_COMFORT = {"SL": 0.3, "3A": 0.6, "2A": 0.85, "1A": 1.0, "CC": 0.6, "2S": 0.2}


def wl_confirm_chance(wl_number, days_to_departure, festival=False):
    """Hand-set logistic, NOT trained. Call it 'estimated' in the demo."""
    z = 2.5 - 0.12 * wl_number + 0.08 * days_to_departure - (1.2 if festival else 0)
    return round(1 / (1 + math.exp(-z)), 2)


def _features(opt, days_ahead):
    st = opt["status"]
    k, n = st["kind"], st["n"]
    if k == "CNF":
        avail, lower = min(n / 30, 1.0), min(n / 40, 1.0) * 0.8
    elif k == "RAC":
        avail, lower = 0.2, 0.05
    elif k == "WL":
        avail, lower = wl_confirm_chance(n, days_ahead) * 0.4, 0.05
    else:
        avail, lower = 0.0, 0.0
    return avail, lower


def comfort_score(opt, days_ahead=3, wants_lower=True):
    avail, lower = _features(opt, days_ahead)
    w = {"avail": 0.35, "lower": 0.30 if wants_lower else 0.10, "klass": 0.20, "night": 0.15}
    penalty = min(opt["duration_h"] / 24, 1) * 0.5 + 0.5 * opt.get("night", 0)
    opt["avail_ratio"] = round(avail, 2)
    return round(w["avail"] * avail + w["lower"] * lower
                 + w["klass"] * CLASS_COMFORT.get(opt["class"], 0.3)
                 - w["night"] * penalty, 3)


CITY_GROUPS = {  # people say "Chennai" and mean any Chennai station
    "MAS": ["MAS", "MS", "TBM"], "MS": ["MS", "MAS", "TBM"], "TBM": ["TBM", "MS", "MAS"],
    "SBC": ["SBC", "BNC", "YPR"], "HYB": ["HYB", "SC", "KCG"], "SC": ["SC", "HYB", "KCG"],
}


def search(origin, dest, date, klass=None, wants_lower=True, after_hour=0, today=None):
    today = today or dt.date.today()
    days_ahead = max((date - today).days, 0)
    classes = [klass] if klass else ["SL", "3A", "2A"]
    options, seen = [], set()
    for hour in ([after_hour, 0] if after_hour else [0]):   # relax time filter if empty
        for a in CITY_GROUPS.get(origin, [origin]):
            for b in CITY_GROUPS.get(dest, [dest]):
                for c in classes:
                    for o in data_loader.trains_between(a, b, date, c, hour):
                        if (o["train_no"], c) not in seen:
                            seen.add((o["train_no"], c))
                            options.append(o)
        if options:
            break
    for o in options:
        o["score"] = comfort_score(o, days_ahead, wants_lower)
        if o["status"]["kind"] == "WL":
            o["wl_chance"] = wl_confirm_chance(o["status"]["n"], days_ahead)
    options.sort(key=lambda o: o["score"], reverse=True)
    return options


def next_good_day(origin, dest, date, klass=None, tries=3, today=None):
    """Fallback policy: first following day whose best option has a confirmed seat."""
    for k in range(1, tries + 1):
        d = date + dt.timedelta(days=k)
        opts = search(origin, dest, d, klass, today=today)
        if opts and opts[0]["status"]["kind"] == "CNF":
            return d, opts[0]
    return None, None


def refund_amount(fare, klass, hours_before):
    """ILLUSTRATIVE cancellation rule, loosely modelled on IRCTC tiers."""
    flat = {"SL": 120, "3A": 180, "2A": 200, "1A": 240, "CC": 90, "2S": 60}.get(klass, 120)
    if hours_before > 48:
        cut = flat
    elif hours_before >= 12:
        cut = max(flat, 0.25 * fare)
    elif hours_before >= 4:
        cut = max(flat, 0.5 * fare)
    else:
        cut = fare
    return int(max(fare - cut, 0))


# ============================================================================
# 5. SPOKEN REPLIES (6 languages) -- have native speakers check these
# ============================================================================
T = {
    "en": {
        "ask_origin": "Where are you travelling from?",
        "ask_dest": "Where do you want to go?",
        "found": "{train} leaves at {dep} and reaches at {arr}. {cls}, fare about {fare} rupees. {status}. Shall I book it?",
        "none": "I could not find a train from {o} to {d} on that day. Shall I check tomorrow?",
        "wl_warn": "This is unlikely to confirm, only about {p} percent chance. Shall I check the next day instead?",
        "repeat": "Sorry, I did not catch that. Please say it again.",
        "cancel_ask": "Which ticket should I cancel? Please say the PNR number or the destination.",
        "pnr_ask": "Please say your 10 digit PNR number.",
        "refund": "Ticket cancelled. About {amt} rupees will be refunded. This is an illustrative amount.",
        "st_CNF": "{n} seats are available", "st_RAC": "only a shared half berth is left, not a full seat",
        "st_WL": "no confirmed seat, you would be number {n} on the waiting list",
        "st_NA": "booking is not available on this train for that date"},
    "ta": {
        "ask_origin": "எங்கிருந்து பயணம் செய்கிறீர்கள்?",
        "ask_dest": "எங்கே போக வேண்டும்?",
        "found": "{train} ரயில் {dep} மணிக்கு புறப்பட்டு {arr} மணிக்கு சேரும். {cls} வகுப்பு, கட்டணம் சுமார் {fare} ரூபாய். {status}. இதை புக் செய்யட்டுமா?",
        "none": "{o} முதல் {d} வரை அந்த நாளில் ரயில் கிடைக்கவில்லை. நாளை பார்க்கட்டுமா?",
        "wl_warn": "இது உறுதியாகும் வாய்ப்பு குறைவு, சுமார் {p} சதவீதம் மட்டுமே. அடுத்த நாளைப் பார்க்கட்டுமா?",
        "repeat": "மன்னிக்கவும், புரியவில்லை. மீண்டும் சொல்லுங்கள்.",
        "cancel_ask": "எந்த டிக்கெட்டை ரத்து செய்ய வேண்டும்? PNR எண்ணை அல்லது போகும் ஊரைச் சொல்லுங்கள்.",
        "pnr_ask": "உங்கள் 10 இலக்க PNR எண்ணைச் சொல்லுங்கள்.",
        "refund": "டிக்கெட் ரத்து செய்யப்பட்டது. சுமார் {amt} ரூபாய் திரும்ப கிடைக்கும். இது மாதிரி தொகை மட்டுமே.",
        "st_CNF": "{n} இருக்கைகள் உள்ளன", "st_RAC": "பாதி படுக்கை மட்டுமே உள்ளது, முழு இருக்கை இல்லை",
        "st_WL": "உறுதியான இருக்கை இல்லை, காத்திருப்புப் பட்டியலில் {n}வது இடம்",
        "st_NA": "அந்த நாளுக்கு இந்த ரயிலில் முன்பதிவு இல்லை"},
    "hi": {
        "ask_origin": "आप कहाँ से यात्रा करेंगे?",
        "ask_dest": "आपको कहाँ जाना है?",
        "found": "{train} {dep} बजे चलती है और {arr} बजे पहुँचती है। {cls} श्रेणी, किराया लगभग {fare} रुपये। {status}। क्या मैं बुक कर दूँ?",
        "none": "उस दिन {o} से {d} के लिए कोई ट्रेन नहीं मिली। क्या कल देखूँ?",
        "wl_warn": "इसके कन्फर्म होने की संभावना कम है, लगभग {p} प्रतिशत। क्या अगले दिन देखूँ?",
        "repeat": "माफ़ कीजिए, मैं समझ नहीं पाया। कृपया फिर से बोलिए।",
        "cancel_ask": "कौन सा टिकट रद्द करना है? PNR नंबर या गंतव्य बताइए।",
        "pnr_ask": "कृपया अपना 10 अंकों का PNR नंबर बताइए।",
        "refund": "टिकट रद्द हो गया। लगभग {amt} रुपये वापस मिलेंगे। यह केवल उदाहरण राशि है।",
        "st_CNF": "{n} सीटें उपलब्ध हैं", "st_RAC": "सिर्फ़ आधी बर्थ बची है, पूरी सीट नहीं",
        "st_WL": "पक्की सीट नहीं है, वेटिंग लिस्ट में {n} नंबर होगा",
        "st_NA": "उस तारीख़ को इस ट्रेन में बुकिंग नहीं है"},
    "te": {
        "ask_origin": "మీరు ఎక్కడి నుండి ప్రయాణిస్తున్నారు?",
        "ask_dest": "మీరు ఎక్కడికి వెళ్లాలి?",
        "found": "{train} రైలు {dep} గంటలకు బయలుదేరి {arr} గంటలకు చేరుతుంది. {cls} తరగతి, ఛార్జీ సుమారు {fare} రూపాయలు. {status}. బుక్ చేయమంటారా?",
        "none": "ఆ రోజు {o} నుండి {d} కి రైలు దొరకలేదు. రేపు చూడమంటారా?",
        "wl_warn": "ఇది కన్ఫర్మ్ అయ్యే అవకాశం తక్కువ, సుమారు {p} శాతం మాత్రమే. తర్వాతి రోజు చూడమంటారా?",
        "repeat": "క్షమించండి, అర్థం కాలేదు. దయచేసి మళ్లీ చెప్పండి.",
        "cancel_ask": "ఏ టికెట్ రద్దు చేయాలి? PNR నంబర్ లేదా గమ్యం చెప్పండి.",
        "pnr_ask": "దయచేసి మీ 10 అంకెల PNR నంబర్ చెప్పండి.",
        "refund": "టికెట్ రద్దు అయింది. సుమారు {amt} రూపాయలు తిరిగి వస్తాయి. ఇది ఉదాహరణ మొత్తం మాత్రమే.",
        "st_CNF": "{n} సీట్లు ఉన్నాయి", "st_RAC": "సగం బెర్త్ మాత్రమే ఉంది, పూర్తి సీటు కాదు",
        "st_WL": "కన్ఫర్మ్ సీటు లేదు, వెయిటింగ్ లిస్ట్‌లో {n}వ నంబర్",
        "st_NA": "ఆ తేదీకి ఈ రైలులో బుకింగ్ లేదు"},
    "kn": {
        "ask_origin": "ನೀವು ಎಲ್ಲಿಂದ ಪ್ರಯಾಣಿಸುತ್ತಿದ್ದೀರಿ?",
        "ask_dest": "ನೀವು ಎಲ್ಲಿಗೆ ಹೋಗಬೇಕು?",
        "found": "{train} ರೈಲು {dep} ಗಂಟೆಗೆ ಹೊರಟು {arr} ಗಂಟೆಗೆ ತಲುಪುತ್ತದೆ. {cls} ದರ್ಜೆ, ಟಿಕೆಟ್ ದರ ಸುಮಾರು {fare} ರೂಪಾಯಿ. {status}. ಬುಕ್ ಮಾಡಲೇ?",
        "none": "ಆ ದಿನ {o} ನಿಂದ {d} ಗೆ ರೈಲು ಸಿಗಲಿಲ್ಲ. ನಾಳೆ ನೋಡಲೇ?",
        "wl_warn": "ಇದು ಖಚಿತವಾಗುವ ಸಾಧ್ಯತೆ ಕಡಿಮೆ, ಸುಮಾರು {p} ಶೇಕಡಾ ಮಾತ್ರ. ಮುಂದಿನ ದಿನ ನೋಡಲೇ?",
        "repeat": "ಕ್ಷಮಿಸಿ, ಅರ್ಥವಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಹೇಳಿ.",
        "cancel_ask": "ಯಾವ ಟಿಕೆಟ್ ರದ್ದು ಮಾಡಬೇಕು? PNR ಸಂಖ್ಯೆ ಅಥವಾ ಗಮ್ಯಸ್ಥಾನ ಹೇಳಿ.",
        "pnr_ask": "ದಯವಿಟ್ಟು ನಿಮ್ಮ 10 ಅಂಕಿಯ PNR ಸಂಖ್ಯೆ ಹೇಳಿ.",
        "refund": "ಟಿಕೆಟ್ ರದ್ದಾಗಿದೆ. ಸುಮಾರು {amt} ರೂಪಾಯಿ ಹಿಂತಿರುಗುತ್ತದೆ. ಇದು ಉದಾಹರಣೆ ಮೊತ್ತ ಮಾತ್ರ.",
        "st_CNF": "{n} ಆಸನಗಳು ಲಭ್ಯವಿವೆ", "st_RAC": "ಅರ್ಧ ಬರ್ತ್ ಮಾತ್ರ ಇದೆ, ಪೂರ್ಣ ಸೀಟು ಅಲ್ಲ",
        "st_WL": "ಖಚಿತ ಸೀಟು ಇಲ್ಲ, ವೇಟಿಂಗ್ ಲಿಸ್ಟ್‌ನಲ್ಲಿ {n}ನೇ ಸ್ಥಾನ",
        "st_NA": "ಆ ದಿನಾಂಕಕ್ಕೆ ಈ ರೈಲಿನಲ್ಲಿ ಬುಕಿಂಗ್ ಇಲ್ಲ"},
    "ml": {
        "ask_origin": "നിങ്ങൾ എവിടെ നിന്നാണ് യാത്ര ചെയ്യുന്നത്?",
        "ask_dest": "നിങ്ങൾക്ക് എവിടേക്കാണ് പോകേണ്ടത്?",
        "found": "{train} ട്രെയിൻ {dep} ന് പുറപ്പെട്ട് {arr} ന് എത്തും. {cls} ക്ലാസ്, ടിക്കറ്റ് നിരക്ക് ഏകദേശം {fare} രൂപ. {status}. ബുക്ക് ചെയ്യട്ടെ?",
        "none": "ആ ദിവസം {o} മുതൽ {d} വരെ ട്രെയിൻ കണ്ടില്ല. നാളെ നോക്കട്ടെ?",
        "wl_warn": "ഇത് കൺഫേം ആകാനുള്ള സാധ്യത കുറവാണ്, ഏകദേശം {p} ശതമാനം മാത്രം. അടുത്ത ദിവസം നോക്കട്ടെ?",
        "repeat": "ക്ഷമിക്കണം, മനസ്സിലായില്ല. ദയവായി ഒന്നുകൂടി പറയൂ.",
        "cancel_ask": "ഏത് ടിക്കറ്റ് റദ്ദാക്കണം? PNR നമ്പറോ പോകുന്ന സ്ഥലമോ പറയൂ.",
        "pnr_ask": "ദയവായി നിങ്ങളുടെ 10 അക്ക PNR നമ്പർ പറയൂ.",
        "refund": "ടിക്കറ്റ് റദ്ദാക്കി. ഏകദേശം {amt} രൂപ തിരികെ കിട്ടും. ഇത് ഉദാഹരണ തുക മാത്രമാണ്.",
        "st_CNF": "{n} സീറ്റുകൾ ഉണ്ട്", "st_RAC": "പകുതി ബർത്ത് മാത്രമേ ഉള്ളൂ, പൂർണ്ണ സീറ്റ് അല്ല",
        "st_WL": "കൺഫേം സീറ്റ് ഇല്ല, വെയിറ്റിംഗ് ലിസ്റ്റിൽ {n}-ാം സ്ഥാനം",
        "st_NA": "ആ തീയതിക്ക് ഈ ട്രെയിനിൽ ബുക്കിംഗ് ഇല്ല"},
}
CLASS_LABEL = {"SL": "Sleeper", "3A": "3 AC", "2A": "2 AC", "1A": "1 AC", "CC": "Chair car", "2S": "Second sitting"}


def place_name(code, lang):
    """Native-script name if we have one, else the dataset's English name."""
    names = ALIASES.get(code, {}).get(lang) or ALIASES.get(code, {}).get("en")
    return names[0].title() if (names and lang == "en") else (
        names[0] if names else data_loader.db()["stations"].get(code, code))


def say_status(st, lang):
    t = T[lang]
    return t["st_" + st["kind"]].format(n=st["n"])


def _speak_option(o, lang):
    fare = int(o["fare"]) if o.get("fare") else "—"
    return T[lang]["found"].format(
        train=o["name"], dep=o["dep"], arr=o["arr"], cls=CLASS_LABEL.get(o["class"], o["class"]),
        fare=fare, status=say_status(o["status"], lang))


# ============================================================================
# 6. ONE ENTRY POINT FOR THE APP
# ============================================================================
def handle(utterance, lang_hint=None, today=None):
    """Returns everything the UI needs: parsed fields, ranked options, spoken reply."""
    today = today or dt.date.today()
    p = parse_request(utterance, today, lang_hint)
    lang, t = p["lang"], T[p["lang"]]
    out = {**p, "options": [], "alt_date": None, "reply": t["repeat"], "action": "repeat"}

    if p["intent"] == "cancel":
        # a station mentioned here is a hint for which ticket (e.g. "my Madurai ticket")
        out["ticket_hint"] = p["dest"] or p["origin"]
        out["action"] = "cancel_lookup" if (p["pnr"] or out["ticket_hint"]) else "ask"
        if out["action"] == "ask":
            out["reply"] = t["cancel_ask"]
        else:
            out["reply"] = None   # app finds the ticket, then speaks T[lang]["refund"]
    elif p["intent"] == "pnr":
        out["action"] = "pnr_lookup" if p["pnr"] else "ask"
        out["reply"] = None if p["pnr"] else t["pnr_ask"]
    elif p["intent"] in ("search", "book", "unknown") and (p["origin"] or p["dest"]):
        if p["origin"] is None:
            out["reply"], out["action"] = t["ask_origin"], "ask"
        elif p["dest"] is None:
            out["reply"], out["action"] = t["ask_dest"], "ask"
        else:
            opts = search(p["origin"], p["dest"], p["date"], p["class"],
                          wants_lower=True, after_hour=p["after_hour"], today=today)
            out["options"] = opts[:5]
            out["action"] = "search"
            if not opts:
                out["reply"] = t["none"].format(o=place_name(p["origin"], lang),
                                                d=place_name(p["dest"], lang))
            else:
                best = opts[0]
                reply = _speak_option(best, lang)
                if best["status"]["kind"] in ("WL", "RAC", "NA") or best["avail_ratio"] < 0.2:
                    d2, _ = next_good_day(p["origin"], p["dest"], p["date"], p["class"], today=today)
                    out["alt_date"] = d2
                    if best.get("wl_chance") is not None:
                        reply += " " + t["wl_warn"].format(p=int(best["wl_chance"] * 100))
                out["reply"] = reply
    return out


if __name__ == "__main__":
    today = dt.date(2026, 11, 29)
    tests = [
        "I want a ticket from Tirupur to Thoothukudi tomorrow",
        "Friday night Madurai ku ticket venum, Chennai irundhu",
        "நாளைக்கு மதுரைக்கு டிக்கெட் வேணும், சென்னையிலிருந்து",
        "चेन्नई से मदुरै कल टिकट चाहिए, नीचे वाली सीट",
        "చెన్నై నుండి మదురై రేపు టికెట్ కావాలి",
        "ಚೆನ್ನೈಯಿಂದ ಮೈಸೂರಿಗೆ ನಾಳೆ ಟಿಕೆಟ್ ಬೇಕು",
        "ചെന്നൈയിൽ നിന്ന് മധുരയിലേക്ക് നാളെ ടിക്കറ്റ് വേണം",
        "wait not tomorrow, check day after tomorrow Chennai to Coimbatore",
        "cancel my Madurai ticket",
        "PNR status 4521890123",
    ]
    for s in tests:
        r = handle(s, today=today)
        print(f"\n> {s}\n  lang={r['lang']} intent={r['intent']} "
              f"{r['origin']}->{r['dest']} date={r['date']} berth={r['berth']} needs={r['needs']}")
        print("  action:", r["action"], "| reply:", (r["reply"] or "")[:110])
        from backend.session_engine import Engine