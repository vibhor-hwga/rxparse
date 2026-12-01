import pytest

from rxparse.normalize import (
    normalize_duration,
    normalize_form,
    normalize_frequency,
    normalize_route,
    normalize_strength,
    route_from_form,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1-0-1", "twice daily"),
        ("1-1-1", "three times daily"),
        ("0-0-1", "once daily"),
        ("1-1-1-1", "four times daily"),
        ("1/2-0-1/2", "twice daily"),
        ("1 - 0 - 1", "twice daily"),
        ("OD", "once daily"),
        ("BD", "twice daily"),
        ("b.d.", "twice daily"),
        ("q.i.d.", "four times daily"),
        ("daily", "once daily"),
        ("TDS", "three times daily"),
        ("QID", "four times daily"),
        ("HS", "at bedtime"),
        ("SOS", "as needed"),
        ("q8h", "three times daily"),
        ("every 6 hours", "four times daily"),
        ("q4h", "every 4 hours"),
        ("2 times a day", "twice daily"),
        ("1 dd 1", "once daily"),
        ("3 d.d. 1", "three times daily"),
        ("twice a day", "twice daily"),
        ("0-0-0", None),
        ("", None),
        (None, None),
        ("banana", None),
    ],
)
def test_normalize_frequency(raw, expected):
    assert normalize_frequency(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Tab.", "tablet"),
        ("cap", "capsule"),
        ("Syp", "syrup"),
        ("Inj.", "injection"),
        ("tablets", "tablet"),
        ("T.", "tablet"),
        ("C.", "capsule"),
        ("xyz", None),
    ],
)
def test_normalize_form(raw, expected):
    assert normalize_form(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("x 5 days", "5 days"),
        ("x5d", "5 days"),
        ("for 2 wks", "2 weeks"),
        ("1 month", "1 month"),
        ("5/7", "5 days"),
        ("2/52", "2 weeks"),
        ("3/12", "3 months"),
        ("soon", None),
    ],
)
def test_normalize_duration(raw, expected):
    assert normalize_duration(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("500MG", "500 mg"),
        ("0.125mg", "0.125 mg"),
        ("250 mcg", "250 mcg"),
        ("100 ug", "100 mcg"),
        ("1000 IU", "1000 IU"),
        ("2%", "2 %"),
        ("50 milligram", "50 mg"),
        ("250 mg/5 ml", "250 mg/5 ml"),
        ("125mg/5mL", "125 mg/5 ml"),
        ("5ml/250mg", "250 mg/5 ml"),
    ],
)
def test_normalize_strength(raw, expected):
    assert normalize_strength(raw) == expected


def test_routes():
    assert normalize_route("p.o.") == "oral"
    assert normalize_route("IV") == "intravenous"
    assert route_from_form("capsule") == "oral"
    assert route_from_form("ointment") == "topical"
    assert route_from_form("injection") is None  # IV vs IM is not implied by the form
