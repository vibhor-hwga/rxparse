"""Pydantic models for the pipeline's JSON output."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Medication(_Strict):
    """One medication line extracted from a prescription."""

    drug: str = Field(min_length=1, description="Drug name after lexicon correction.")
    drug_raw_ocr: str | None = Field(None, description="Drug token as read by OCR.")
    match_score: float | None = Field(None, ge=0.0, le=1.0, description="Lexicon match score.")
    strength: str | None = None
    form: str | None = None
    frequency: str | None = Field(None, description="Frequency as written, e.g. '1-0-1', 'BD'.")
    frequency_normalized: str | None = Field(None, description="e.g. 'twice daily'.")
    duration: str | None = None
    route: str | None = None


class Timings(_Strict):
    """Per-stage wall-clock time in milliseconds."""

    preprocess: float = Field(0.0, ge=0.0)
    ocr: float = Field(0.0, ge=0.0)
    ner: float = Field(0.0, ge=0.0)


class ExtractionResult(_Strict):
    """Full pipeline output for one prescription image."""

    medications: list[Medication] = Field(default_factory=list)
    doctor: str | None = None
    date: str | None = None
    raw_text: str = ""
    ocr_confidence: float | None = Field(None, ge=0.0, le=1.0)
    timings_ms: Timings = Field(default_factory=Timings)
