"""Pipeline tests with a fake OCR engine, so CI doesn't need EasyOCR or model downloads."""

import cv2
import numpy as np

from rxparse.config import load_settings
from rxparse.ocr import OCREngine, OCRResult, OCRWord, group_into_lines
from rxparse.pipeline import Pipeline
from rxparse.preprocess import estimate_skew, load_image, preprocess


class FakeEngine(OCREngine):
    name = "fake"

    def __init__(self, lines: list[str]):
        self.lines = lines

    def read(self, image):
        return OCRResult(
            lines=[
                [OCRWord(text, (0, 20 * i, 100, 20 * i + 15), 0.8)]
                for i, text in enumerate(self.lines)
            ]
        )


def blank_png() -> bytes:
    img = np.full((200, 300, 3), 255, np.uint8)
    cv2.putText(img, "Rx", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
    return cv2.imencode(".png", img)[1].tobytes()


def test_pipeline_end_to_end_with_fake_ocr():
    engine = FakeEngine(["Dr. A Kumar", "Cap. Amoxycillin 500 mg 1-0-1 x 5 days"])
    settings = load_settings()
    settings.correction.enabled = False  # the lexicon file is built locally, not in CI
    result = Pipeline(settings, engine=engine).run(blank_png())
    assert result.doctor == "Dr. A Kumar"
    [m] = result.medications
    assert m.drug == "Amoxycillin"
    assert m.frequency_normalized == "twice daily"
    assert result.ocr_confidence == 0.8
    assert result.timings_ms.preprocess >= 0
    assert "Amoxycillin" in result.raw_text


def test_preprocess_outputs_single_channel():
    img = load_image(blank_png())
    out = preprocess(img, load_settings().preprocess)
    assert out.ndim == 2


def test_skew_estimate_recovers_rotation():
    img = np.full((400, 600), 255, np.uint8)
    for y in range(60, 360, 40):
        cv2.line(img, (60, y), (540, y), 0, 6)
    m = cv2.getRotationMatrix2D((300, 200), 5, 1.0)
    rotated = cv2.warpAffine(img, m, (600, 400), borderValue=255)
    assert abs(abs(estimate_skew(rotated)) - 5) < 1.5


def test_group_into_lines_orders_words():
    words = [
        OCRWord("500mg", (120, 2, 180, 18), 0.9),
        OCRWord("BD", (0, 30, 20, 45), 0.9),
        OCRWord("Tab", (0, 0, 30, 20), 0.9),
        OCRWord("X", (40, 3, 60, 19), 0.9),
    ]
    lines = group_into_lines(words)
    assert [[w.text for w in line] for line in lines] == [["Tab", "X", "500mg"], ["BD"]]
