"""Wires the stages together: preprocess -> OCR -> NER -> normalize -> JSON."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from rxparse.config import Settings, load_settings
from rxparse.ner import Entity, build_extractor, extract_metadata, to_medications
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
        self.engine = engine or build_engine(self.settings.ocr)
        self.extractor = build_extractor(self.settings.ner)

    def run(self, source: str | bytes | np.ndarray) -> ExtractionResult:
        return self.run_detailed(source).result

    def run_detailed(self, source: str | bytes | np.ndarray) -> PipelineRun:
        t0 = time.perf_counter()
        image = preprocess(load_image(source), self.settings.preprocess)
        t1 = time.perf_counter()
        ocr = self.engine.read(image)
        t2 = time.perf_counter()
        result, entities = self.parse_text(ocr.text, ocr.confidence)
        t3 = time.perf_counter()
        result.timings_ms = Timings(
            preprocess=round((t1 - t0) * 1000, 1),
            ocr=round((t2 - t1) * 1000, 1),
            ner=round((t3 - t2) * 1000, 1),
        )
        return PipelineRun(result=result, image=image, ocr=ocr, entities=entities)

    def parse_text(
        self, text: str, ocr_confidence: float | None = None
    ) -> tuple[ExtractionResult, list[Entity]]:
        """Run the text-only stages (NER + normalization). Used by eval on gold OCR text."""
        entities = self.extractor.extract(text)
        doctor, date = extract_metadata(text)
        result = ExtractionResult(
            medications=to_medications(text, entities),
            doctor=doctor,
            date=date,
            raw_text=text,
            ocr_confidence=None if ocr_confidence is None else round(ocr_confidence, 3),
        )
        return result, entities
