"""OCR engines behind a common interface. Use `build_engine` to pick one from config."""

from __future__ import annotations

from rxparse.config import OCRConfig
from rxparse.ocr.base import OCREngine, OCRResult, OCRWord, UnavailableEngine, group_into_lines

__all__ = [
    "OCREngine",
    "OCRResult",
    "OCRWord",
    "UnavailableEngine",
    "build_engine",
    "group_into_lines",
]


def build_engine(cfg: OCRConfig) -> OCREngine:
    if cfg.engine == "easyocr":
        from rxparse.ocr.easyocr_engine import EasyOCREngine

        return EasyOCREngine(cfg.languages, gpu=cfg.gpu)
    if cfg.engine == "trocr":
        from rxparse.ocr.trocr_engine import TrOCREngine

        return TrOCREngine(cfg.trocr_model, cfg.languages, gpu=cfg.gpu)
    if cfg.engine == "gemini":
        from rxparse.ocr.gemini_engine import GeminiEngine

        return GeminiEngine(cfg.gemini_model, cfg.gemini_fallback_models)
    raise ValueError(f"OCR engine not available yet: {cfg.engine}")
