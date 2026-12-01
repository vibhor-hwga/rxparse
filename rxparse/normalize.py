"""Map prescription shorthand to plain English: frequency, form, duration, route."""

from __future__ import annotations

import re

_COUNT_WORDS = {1: "once daily", 2: "twice daily", 3: "three times daily", 4: "four times daily"}

FREQUENCY_ABBREVIATIONS = {
    "od": "once daily",
    "qd": "once daily",
    "bd": "twice daily",
    "bid": "twice daily",
    "tds": "three times daily",
    "tid": "three times daily",
    "qid": "four times daily",
    "qds": "four times daily",
    "hs": "at bedtime",
    "qhs": "at bedtime",
    "sos": "as needed",
    "prn": "as needed",
    "stat": "immediately",
    "qam": "every morning",
    "qpm": "every evening",
    "once daily": "once daily",
    "once a day": "once daily",
    "twice daily": "twice daily",
    "twice a day": "twice daily",
    "thrice daily": "three times daily",
    "thrice a day": "three times daily",
}

FORM_ABBREVIATIONS = {
    "tab": "tablet",
    "tabs": "tablet",
    "tablet": "tablet",
    "tablets": "tablet",
    "cap": "capsule",
    "caps": "capsule",
    "capsule": "capsule",
    "capsules": "capsule",
    "syp": "syrup",
    "syr": "syrup",
    "syrup": "syrup",
    "susp": "suspension",
    "suspension": "suspension",
    "inj": "injection",
    "injection": "injection",
    "oint": "ointment",
    "ointment": "ointment",
    "cream": "cream",
    "gel": "gel",
    "drop": "drops",
    "drops": "drops",
    "inhaler": "inhaler",
    "sachet": "sachet",
    "lotion": "lotion",
}

ROUTE_ABBREVIATIONS = {
    "po": "oral",
    "p.o": "oral",
    "oral": "oral",
    "orally": "oral",
    "by mouth": "oral",
    "iv": "intravenous",
    "im": "intramuscular",
    "sc": "subcutaneous",
    "s/c": "subcutaneous",
    "subcut": "subcutaneous",
    "sl": "sublingual",
    "topical": "topical",
    "topically": "topical",
    "local": "topical",
    "inhaled": "inhalation",
    "nasal": "nasal",
}

# Default route implied by a dosage form when no route is written.
ROUTE_FROM_FORM = {
    "tablet": "oral",
    "capsule": "oral",
    "syrup": "oral",
    "suspension": "oral",
    "sachet": "oral",
    "ointment": "topical",
    "cream": "topical",
    "gel": "topical",
    "lotion": "topical",
    "inhaler": "inhalation",
}

_DOSE_PART = r"(?:\d+(?:\.\d+)?|\d/\d|½)"
_DOSE_PATTERN = re.compile(rf"^{_DOSE_PART}(?:\s*-\s*{_DOSE_PART}){{2,3}}$")
_EVERY_HOURS = re.compile(
    r"^q\s*(\d{1,2})\s*h(?:rs?|ourly)?$|^every\s+(\d{1,2})\s*h(?:ours?|rs?)?$"
)
_TIMES_A_DAY = re.compile(r"^(\d)\s*(?:x|times)\s*(?:a|per|/)?\s*day$")
_DD = re.compile(r"^(\d)\s*d\.?d\.?(?:\s*\d)?$")  # "3 dd 1" = three times daily, one unit


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower().rstrip("."))


def normalize_frequency(text: str | None) -> str | None:
    """'1-0-1' -> 'twice daily', 'BD' -> 'twice daily', 'q8h' -> 'every 8 hours'."""
    if not text:
        return None
    key = _key(text)
    if key in FREQUENCY_ABBREVIATIONS:
        return FREQUENCY_ABBREVIATIONS[key]
    if _DOSE_PATTERN.match(key):
        parts = [p.strip() for p in key.split("-")]
        doses = sum(1 for p in parts if p not in ("0", "0.0"))
        return _COUNT_WORDS.get(doses, f"{doses} times daily") if doses else None
    if m := _EVERY_HOURS.match(key):
        hours = int(m.group(1) or m.group(2))
        return _COUNT_WORDS[24 // hours] if hours in (6, 8, 12, 24) else f"every {hours} hours"
    if m := _TIMES_A_DAY.match(key) or _DD.match(key):
        return _COUNT_WORDS.get(int(m.group(1)), f"{m.group(1)} times daily")
    return None


def normalize_form(text: str | None) -> str | None:
    """'Tab.' -> 'tablet', 'Cap' -> 'capsule'."""
    return FORM_ABBREVIATIONS.get(_key(text)) if text else None


def normalize_route(text: str | None) -> str | None:
    return ROUTE_ABBREVIATIONS.get(_key(text)) if text else None


def route_from_form(form: str | None) -> str | None:
    return ROUTE_FROM_FORM.get(form) if form else None


_DURATION = re.compile(r"(\d+)\s*(d|day|days|w|wk|wks|week|weeks|m|mo|month|months)\b")
_FRACTION_DURATION = re.compile(r"(\d{1,2})\s*/\s*(7|52|12)\b")
_UNIT = {"d": "day", "w": "week", "wk": "week", "m": "month", "mo": "month"}


def normalize_duration(text: str | None) -> str | None:
    """'x 5d' -> '5 days', 'for 2 wks' -> '2 weeks'."""
    if not text:
        return None
    key = _key(text)
    if m := _FRACTION_DURATION.search(key):  # 5/7 = 5 days, 2/52 = 2 weeks, 3/12 = 3 months
        n, unit = int(m.group(1)), {"7": "day", "52": "week", "12": "month"}[m.group(2)]
        return f"{n} {unit}{'' if n == 1 else 's'}"
    m = _DURATION.search(key)
    if not m:
        return None
    n = int(m.group(1))
    unit = m.group(2).rstrip("s")
    unit = _UNIT.get(unit, unit)
    return f"{n} {unit}{'' if n == 1 else 's'}"


_STRENGTH = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|µg|ug|g|gm|ml|iu|units?|%)", re.IGNORECASE)
_STRENGTH_UNIT = {"ug": "mcg", "µg": "mcg", "gm": "g", "iu": "IU", "unit": "units"}


def normalize_strength(text: str | None) -> str | None:
    """'500MG' -> '500 mg', '0.125mg' -> '0.125 mg'."""
    if not text:
        return None
    m = _STRENGTH.search(text)
    if not m:
        return text.strip() or None
    unit = m.group(2).lower()
    return f"{m.group(1)} {_STRENGTH_UNIT.get(unit, unit)}"
