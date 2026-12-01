"""Google Gemini as a vision "OCR" engine: one API call per image.

The model returns a transcription of the prescription body *and* the medications it read, as
JSON constrained to `GeminiReading`. The transcription feeds the usual text extractors (rules,
transformer); the medications are used directly by the `llm` extractor (rxparse.ner.llm).

Needs `pip install google-genai` and an API key in GEMINI_API_KEY (or GOOGLE_API_KEY). On the
free tier Google may use inputs to improve its products: don't send real patient documents.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from rxparse.ocr.base import OCREngine, OCRResult, OCRWord

DEFAULT_MODEL = "gemini-3.5-flash-lite"

PROMPT = """\
This is a photo or scan of a medical prescription, often handwritten.

1. transcription: copy the prescription body line by line, exactly as written, keeping
   abbreviations and spelling (e.g. "Tab. Dolo 650 mg 1-0-1 x 5 days"). Leave out the
   letterhead, the patient's name, address and phone number, and signatures.
2. medications: one entry per medicine. Copy each field as written on the page, without
   expanding abbreviations: drug (name only), strength (e.g. "500 mg"), form (e.g. "Tab.",
   "Syp"), frequency (e.g. "1-0-1", "BD", "q8h"), duration (e.g. "x 5 days", "5/7"),
   route (e.g. "PO"). Use null for anything not written.
3. doctor and date, if written.

If a word is illegible, give your best reading. If the image is not a prescription, return an
empty medications list."""


class GeminiMedication(BaseModel):
    drug: str
    strength: str | None = None
    form: str | None = None
    frequency: str | None = None
    duration: str | None = None
    route: str | None = None


class GeminiReading(BaseModel):
    transcription: list[str] = Field(description="Prescription body, one item per written line.")
    medications: list[GeminiMedication]
    doctor: str | None = None
    date: str | None = None


class GeminiEngine(OCREngine):
    name = "gemini"

    def __init__(
        self, model: str = DEFAULT_MODEL, fallback_models: list[str] | None = None, client=None
    ) -> None:
        if client is None:
            from google import genai
            from google.genai import types

            # A short retry for blips; a busy model (503) or used-up quota (429) moves on to the
            # next fallback model instead of waiting minutes.
            retry = types.HttpRetryOptions(attempts=2, initial_delay=2, max_delay=10)
            client = genai.Client(
                http_options=types.HttpOptions(timeout=60_000, retry_options=retry)
            )
        self.client = client
        self.model = model
        self.models = [model, *(m for m in fallback_models or [] if m != model)]

    def read(self, image: np.ndarray) -> OCRResult:
        reading, model = self.read_structured(image)
        # No word boxes from an LLM: one pseudo-word per line, with an empty box.
        lines = [[OCRWord(line, (0, 0, 0, 0), 1.0)] for line in reading.transcription if line]
        extraction = {**reading.model_dump(), "model": model}  # which model answered
        return OCRResult(lines=lines, extraction=extraction, has_confidence=False)

    def read_structured(self, image: np.ndarray) -> tuple[GeminiReading, str]:
        from google.genai import errors, types

        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise ValueError("Could not encode image")
        contents = [types.Part.from_bytes(data=jpeg.tobytes(), mime_type="image/jpeg"), PROMPT]
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=GeminiReading.model_json_schema(),
            temperature=0,
        )
        last_error: Exception | None = None
        for model in self.models:
            try:
                response = self.client.models.generate_content(
                    model=model, contents=contents, config=config
                )
            except errors.APIError as exc:
                if exc.code == 429 or exc.code >= 500:  # busy or out of quota: try the next one
                    last_error = exc
                    continue
                raise
            if not response.text:
                raise RuntimeError(f"Gemini returned no text (model {model})")
            return GeminiReading.model_validate_json(response.text), model
        raise RuntimeError(f"All Gemini models busy or out of quota: {self.models}") from last_error
