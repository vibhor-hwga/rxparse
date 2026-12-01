"""Gemini engine + llm extractor, with a fake client so tests need no API key or network."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from rxparse.config import load_settings
from rxparse.ner.llm import locate_entities
from rxparse.pipeline import Pipeline
from tests.test_pipeline import blank_png

pytest.importorskip("google.genai")  # the SDK is in requirements-ml.txt, not in CI

from rxparse.ocr.gemini_engine import GeminiEngine  # noqa: E402

READING = {
    "transcription": ["Tab. Dolo 650 mg 1-0-1 x 5 days", "Syp Ambroxol 15mg/5ml BD"],
    "medications": [
        {"drug": "Dolo", "strength": "650 mg", "form": "Tab.", "frequency": "1-0-1",
         "duration": "x 5 days", "route": None},
        {"drug": "Ambroxol", "strength": "15mg/5ml", "form": "Syp", "frequency": "BD",
         "duration": None, "route": None},
    ],
    "doctor": "Dr. R Mehta",
    "date": "12/03/2024",
}  # fmt: skip


class FakeModels:
    def __init__(self):
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, contents, config))
        return SimpleNamespace(text=json.dumps(READING))


def fake_engine() -> GeminiEngine:
    return GeminiEngine(model="test-model", client=SimpleNamespace(models=FakeModels()))


def test_engine_returns_transcription_and_extraction():
    engine = fake_engine()
    ocr = engine.read(np.full((50, 80), 255, np.uint8))
    assert ocr.text == "\n".join(READING["transcription"])
    assert ocr.extraction["medications"][0]["drug"] == "Dolo"
    assert ocr.confidence is None  # an LLM gives no confidence
    model, contents, config = engine.client.models.calls[0]
    assert model == "test-model"
    assert config.response_mime_type == "application/json"


def _settings(extractor: str):
    s = load_settings()
    s.correction.enabled = False
    s.ner.extractor = extractor
    return s


def test_llm_extractor_uses_gemini_medications():
    result = Pipeline(_settings("llm"), engine=fake_engine()).run(blank_png())
    dolo, ambroxol = result.medications
    assert (dolo.drug, dolo.form, dolo.frequency_normalized, dolo.duration, dolo.route) == (
        "Dolo", "tablet", "twice daily", "5 days", "oral"
    )  # fmt: skip
    assert ambroxol.strength == "15 mg/5 ml"
    assert result.doctor == "Dr. R Mehta"
    assert result.ocr_confidence is None


def test_rules_extractor_on_gemini_transcription():
    result = Pipeline(_settings("rules"), engine=fake_engine()).run(blank_png())
    assert [m.drug for m in result.medications] == ["Dolo", "Ambroxol"]


def test_llm_extractor_requires_gemini_engine():
    s = _settings("llm")
    s.ocr.engine = "easyocr"
    with pytest.raises(ValueError, match="gemini"):
        Pipeline(s)


def test_busy_model_falls_back_to_next():
    from google.genai import errors

    class BusyFirst(FakeModels):
        def generate_content(self, *, model, contents, config):
            if model == "busy":
                raise errors.ServerError(503, {"error": {"message": "high demand"}})
            return super().generate_content(model=model, contents=contents, config=config)

    engine = GeminiEngine("busy", ["spare"], client=SimpleNamespace(models=BusyFirst()))
    ocr = engine.read(np.full((50, 80), 255, np.uint8))
    assert ocr.extraction["model"] == "spare"


def test_locate_entities_finds_spans():
    text = "\n".join(READING["transcription"])
    ents = locate_entities(text, READING["medications"])
    assert ("DRUG", "Dolo") in [(e.label, e.text) for e in ents]
    assert ("FREQUENCY", "BD") in [(e.label, e.text) for e in ents]
    assert all(text[e.start : e.end] == e.text for e in ents)
