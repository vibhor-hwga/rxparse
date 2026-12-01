"""Public-demo guards: per-visitor rate limits, daily cap, store caps and reset, proxy IPs."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.limits import DailyCap, RateLimiter, client_ip
from api.main import create_app
from rxparse.config import load_settings
from rxparse.pipeline import Pipeline
from rxparse.store import add_patient, connect, counts, max_ids, reset_to
from tests.test_bot import SAVE_RESULT, db  # noqa: F401 - db is a fixture
from tests.test_pipeline import FakeEngine, blank_png


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_rate_limiter_window():
    clock = Clock()
    rl = RateLimiter(clock)
    rl.hit("saves", "a", 2)
    rl.hit("saves", "a", 2)
    with pytest.raises(HTTPException) as exc:
        rl.hit("saves", "a", 2)
    assert exc.value.status_code == 429 and "Retry-After" in exc.value.headers
    rl.hit("saves", "b", 2)  # other visitors are counted separately
    clock.t += 3601
    rl.hit("saves", "a", 2)  # the window has passed
    rl.hit("saves", "a", None)  # None = unlimited


def test_daily_cap_resets_each_day():
    day = ["2024-05-01"]
    cap = DailyCap(today=lambda: day[0])
    cap.take(1, "Gemini")
    with pytest.raises(HTTPException):
        cap.take(1, "Gemini")
    day[0] = "2024-05-02"
    cap.take(1, "Gemini")


class FakeRequest:
    def __init__(self, xff=None, host="10.0.0.1"):
        self.headers = {"x-forwarded-for": xff} if xff else {}
        self.client = type("C", (), {"host": host})()


def test_client_ip_ignores_spoofable_entries():
    assert client_ip(FakeRequest("1.1.1.1"), 0) == "10.0.0.1"  # header not trusted
    # The visitor sent "6.6.6.6" themselves; the proxy appended the real address.
    assert client_ip(FakeRequest("6.6.6.6, 203.0.113.9"), 1) == "203.0.113.9"
    assert client_ip(FakeRequest("6.6.6.6, 203.0.113.9, 10.1.1.1"), 2) == "203.0.113.9"
    assert client_ip(FakeRequest(None), 1) == "10.0.0.1"


def test_reset_to_removes_only_visitor_rows(db):  # noqa: F811
    conn = connect(db)
    baseline = max_ids(conn)
    before = counts(conn)
    from rxparse.schema import ExtractionResult
    from rxparse.store import save_result

    new = add_patient(conn, "Visitor")
    save_result(conn, ExtractionResult(**SAVE_RESULT), patient_id=new, prescribed_on="2024-01-01")
    save_result(conn, ExtractionResult(**SAVE_RESULT), patient_id=1, prescribed_on="2024-01-02")
    assert counts(conn)["prescriptions"] == before["prescriptions"] + 2
    assert reset_to(conn, baseline) == 2
    assert counts(conn) == before


def _public_app(db, **overrides):  # noqa: F811
    s = load_settings()
    s.paths.db_path = db
    s.correction.enabled = False
    for key, value in overrides.items():
        section, name = key.split("__")
        setattr(getattr(s, section), name, value)
    engine = FakeEngine(["Rx", "Tab. Paracetamol 500mg 1-0-1 x 5 days"])
    return create_app(pipeline=Pipeline(s, engine=engine), settings=s)


def _save(client, **body):
    body = {"prescribed_on": "2024-05-01", "result": SAVE_RESULT, **body}
    return client.post("/prescriptions", json=body)


def test_extract_limit_per_visitor(db):  # noqa: F811
    app = _public_app(db, limits__extract_per_hour=1)
    with TestClient(app) as client:
        files = {"image": ("x.png", blank_png(), "image/png")}
        assert client.post("/extract", files=files).status_code == 200
        second = client.post("/extract", files=files)
    assert second.status_code == 429 and "per hour" in second.json()["detail"]


def test_save_limits_and_caps(db):  # noqa: F811
    app = _public_app(db, limits__save_per_hour=3, store__max_patients=3)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["demo_limits"]["save_per_hour"] == 3 and health["visitor"]
        assert _save(client, new_patient={"name": "A"}).status_code == 201  # 3rd patient
        full = _save(client, new_patient={"name": "B"})
        assert full.status_code == 409 and "3 patients" in full.json()["detail"]
        # Existing patients can still get prescriptions. Rejected attempts count toward the
        # per-visitor limit too, so hammering the endpoint doesn't help.
        assert _save(client, patient_id=1).status_code == 201
        assert _save(client, patient_id=1).status_code == 429


def test_store_resets_after_period(db, monkeypatch):  # noqa: F811
    import api.main as main

    clock = Clock()
    monkeypatch.setattr(main.time, "monotonic", clock)
    app = _public_app(db, store__reset_every_hours=1.0)
    with TestClient(app) as client:
        assert _save(client, new_patient={"name": "Visitor"}).status_code == 201
        assert len(client.get("/patients").json()) == 3
        clock.t += 3601
        names = [p["name"] for p in client.get("/patients").json()]
    assert names == ["Asha Verma", "Rohan Iyer"]


def test_public_limits_are_off_by_default():
    s = load_settings()
    assert s.limits.extract_per_hour is None and s.store.reset_every_hours is None


def test_gemini_without_key_degrades_gracefully(db, monkeypatch):  # noqa: F811
    import api.main as main

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(main.importlib.util, "find_spec", lambda name: None)  # slim image
    s = load_settings()
    s.paths.db_path = db
    s.ocr.engine, s.ner.extractor = "gemini", "llm"
    with TestClient(create_app(settings=s)) as client:
        assert client.get("/health").json()["ocr_engine"] == "unavailable"
        r = client.post("/extract", files={"image": ("x.png", blank_png(), "image/png")})
        assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]
        assert len(client.get("/patients").json()) == 2  # the rest of the app still works
