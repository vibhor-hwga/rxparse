"""API smoke tests with a fake OCR engine (no model downloads)."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from rxparse.config import load_settings
from rxparse.pipeline import Pipeline
from rxparse.schema import ExtractionResult
from tests.test_pipeline import FakeEngine


@pytest.fixture
def client():
    settings = load_settings()
    settings.correction.enabled = False
    engine = FakeEngine(["Rx", "Tab. Paracetamol 500mg 1-0-1 x 5 days"])
    with TestClient(create_app(Pipeline(settings, engine=engine))) as c:
        yield c


def png_bytes() -> bytes:
    return cv2.imencode(".png", np.full((120, 200, 3), 255, np.uint8))[1].tobytes()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["ocr_engine"] == "fake"
    assert body["extractor"] == "rules"


def test_extract_returns_schema(client):
    resp = client.post("/extract", files={"image": ("rx.png", png_bytes(), "image/png")})
    assert resp.status_code == 200
    result = ExtractionResult.model_validate(resp.json())
    [med] = result.medications
    assert (med.drug, med.strength, med.frequency_normalized) == (
        "Paracetamol",
        "500 mg",
        "twice daily",
    )


def test_extract_debug_has_boxes_and_entities(client):
    resp = client.post("/extract/debug", files={"image": ("rx.png", png_bytes(), "image/png")})
    body = resp.json()
    assert body["words"] and body["entities"]
    assert {e["label"] for e in body["entities"]} >= {"DRUG", "STRENGTH", "FREQUENCY"}


def test_bad_image_is_400(client):
    resp = client.post("/extract", files={"image": ("x.png", b"not an image", "image/png")})
    assert resp.status_code == 400


def test_empty_upload_is_400(client):
    resp = client.post("/extract", files={"image": ("x.png", b"", "image/png")})
    assert resp.status_code == 400
