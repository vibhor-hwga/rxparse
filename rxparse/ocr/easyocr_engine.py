"""EasyOCR baseline engine."""

from __future__ import annotations

import numpy as np

from rxparse.ocr.base import OCREngine, OCRResult, OCRWord, group_into_lines


class EasyOCREngine(OCREngine):
    name = "easyocr"

    def __init__(self, languages: list[str] | None = None, gpu: bool = False) -> None:
        import easyocr  # heavy import; keep it out of module import time

        self._reader = easyocr.Reader(languages or ["en"], gpu=gpu, verbose=False)

    def read(self, image: np.ndarray) -> OCRResult:
        raw = self._reader.readtext(image, paragraph=False)
        words = []
        for points, text, conf in raw:
            xs = [int(p[0]) for p in points]
            ys = [int(p[1]) for p in points]
            words.append(OCRWord(text, (min(xs), min(ys), max(xs), max(ys)), float(conf)))
        return OCRResult(lines=group_into_lines(words))
