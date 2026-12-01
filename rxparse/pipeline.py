"""Wires the stages together: preprocess -> OCR -> NER -> normalize -> JSON."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rxparse.config import Settings, load_settings
from rxparse.correct import Lexicon, LexiconMatcher, correct_medications
from rxparse.ner import Entity, build_extractor, extract_metadata, to_medications
from rxparse.ner.llm import LLMExtractor
from rxparse.ocr import OCREngine, OCRResult, build_engine
from rxparse.preprocess import load_image, preprocess
from rxparse.schema import ExtractionResult, Timings


@dataclass
class PipelineRun:
    """The final result plus intermediate outputs, for the demo and for debugging."""

    result: ExtractionResult
    image: np.ndarray
    ocr: OCRResult
    entities: list[Entity] = field(default_factory=list)


class Pipeline:
    """Load models once, then call `run` per image."""

    def __init__(self, settings: Settings | None = None, engine: OCREngine | None = None) -> None:
        self.settings = settings or load_settings()
        if (
            self.settings.ner.extractor == "llm"
            and engine is None
            and self.settings.ocr.engine != "gemini"
        ):
            raise ValueError("ner.extractor 'llm' needs ocr.engine 'gemini'")
        self.engine = engine or build_engine(self.settings.ocr)
        corr = self.settings.correction
        self.lexicon = (
            Lexicon.load(corr.lexicon_path)
            if corr.enabled and Path(corr.lexicon_path).exists()
            else None
        )
        matcher = LexiconMatcher(self.lexicon, corr.detect_cutoff) if self.lexicon else None
        self.extractor = build_extractor(self.settings.ner, drug_matcher=matcher)

    def run(self, source: str | bytes | np.ndarray) -> ExtractionResult:
        return self.run_detailed(source).result

    def run_detailed(self, source: str | bytes | np.ndarray) -> PipelineRun:
        t0 = time.perf_counter()
        image = preprocess(load_image(source), self.settings.preprocess)
        t1 = time.perf_counter()
        ocr = self.engine.read(image)
        t2 = time.perf_counter()
        result, entities = self.parse_text(ocr.text, ocr.confidence, ocr.extraction)
        t3 = time.perf_counter()
        result.timings_ms = Timings(
            preprocess=round((t1 - t0) * 1000, 1),
            ocr=round((t2 - t1) * 1000, 1),
            ner=round((t3 - t2) * 1000, 1),
        )
        return PipelineRun(result=result, image=image, ocr=ocr, entities=entities)

    def parse_text(
        self, text: str, ocr_confidence: float | None = None, extraction: dict | None = None
    ) -> tuple[ExtractionResult, list[Entity]]:
        """Run the stages after OCR (NER, lexicon correction, normalization).

        `extraction` is the structured output of an LLM engine; the `llm` extractor uses it
        instead of reading the text.
        """
        doctor, date = extract_metadata(text)
        if isinstance(self.extractor, LLMExtractor):
            if extraction is None:
                raise ValueError("The llm extractor needs output from the gemini OCR engine")
            medications, entities = self.extractor.from_reading(text, extraction)
            doctor = extraction.get("doctor") or doctor
            date = extraction.get("date") or date
        else:
            entities = self.extractor.extract(text)
            medications = to_medications(text, entities)
        if self.lexicon:
            medications = correct_medications(
                medications, self.lexicon, self.settings.correction.score_cutoff
            )
        result = ExtractionResult(
            medications=medications,
            doctor=doctor,
            date=date,
            raw_text=text,
            ocr_confidence=None if ocr_confidence is None else round(ocr_confidence, 3),
        )
        return result, entities
