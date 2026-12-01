"""Common OCR interface: every engine returns words with boxes, grouped into lines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class OCRWord:
    text: str
    box: tuple[int, int, int, int]  # x0, y0, x1, y1
    confidence: float


@dataclass
class OCRResult:
    lines: list[list[OCRWord]] = field(default_factory=list)
    # Structured output from engines that also extract medications (the Gemini engine).
    extraction: dict | None = None
    # False when word confidences are placeholders (an LLM gives none).
    has_confidence: bool = True

    @property
    def words(self) -> list[OCRWord]:
        return [w for line in self.lines for w in line]

    @property
    def text(self) -> str:
        return "\n".join(" ".join(w.text for w in line) for line in self.lines)

    @property
    def confidence(self) -> float | None:
        """Mean word confidence weighted by word length."""
        words = [w for w in self.words if w.text.strip()]
        if not words or not self.has_confidence:
            return None
        total = sum(len(w.text) for w in words)
        return sum(w.confidence * len(w.text) for w in words) / total


def group_into_lines(words: list[OCRWord]) -> list[list[OCRWord]]:
    """Group word boxes into reading-order lines by vertical overlap."""
    if not words:
        return []
    words = sorted(words, key=lambda w: (w.box[1] + w.box[3]) / 2)
    lines: list[list[OCRWord]] = []
    for w in words:
        cy = (w.box[1] + w.box[3]) / 2
        if lines:
            last = lines[-1]
            top = min(x.box[1] for x in last)
            bottom = max(x.box[3] for x in last)
            # Same line if this word's centre falls inside the current line's band.
            if top <= cy <= bottom:
                last.append(w)
                continue
        lines.append([w])
    return [sorted(line, key=lambda w: w.box[0]) for line in lines]


class OCREngine(ABC):
    name: str

    @abstractmethod
    def read(self, image: np.ndarray) -> OCRResult:
        """Run OCR on a grayscale or BGR image."""


class UnavailableEngine(OCREngine):
    """Stands in when no OCR engine can run (e.g. Gemini without an API key and no EasyOCR
    installed), or when only the text stages are needed. Reading an image raises RuntimeError."""

    name = "unavailable"

    def __init__(self, reason: str = "Image reading is unavailable") -> None:
        self.reason = reason

    def read(self, image: np.ndarray) -> OCRResult:
        raise RuntimeError(self.reason)
