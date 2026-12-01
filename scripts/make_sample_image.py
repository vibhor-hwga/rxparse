"""Render a synthetic prescription image for the README and demo (no real patient data).

python -m scripts.make_sample_image   # -> samples/synthetic_rx.png, samples/synthetic_rx_2.png
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "samples" / "synthetic_rx.png"
OUT_2 = OUT.with_name("synthetic_rx_2.png")

HEADER = ["SAMPLE CLINIC (synthetic example)", "Dr. Demo Practitioner, MBBS"]
BODY = [
    "Date: 12/03/2024",
    "Rx",
    "1. Tab. Paracetamol 500 mg 1-0-1 x 5 days",
    "2. Cap. Amoxicillin 500 mg TDS x 7 days",
    "3. Syp. Ambroxol 15 mg/5 ml 5 ml BD",
    "4. Tab. Pantoprazole 40 mg OD before food",
]


HEADER_2 = ["CITY HEALTH CENTRE (synthetic example)", "Dr. L. Fernandes, MD"]
BODY_2 = [
    "Date: 04/09/2024",
    "Rx",
    "1. Tab. Azithromycin 500 mg OD x 3 days",
    "2. Tab. Cetirizine 10 mg 0-0-1 x 5 days",
    "3. Tab. Montelukast 10 mg HS x 10 days",
]


def render(header: list[str], body: list[str], seed: int = 7) -> np.ndarray:
    """Draw a printed letterhead and handwriting-style body lines on paper, slightly rotated."""
    rng = np.random.default_rng(seed)
    h = max(900, 330 + 95 * len(body))
    w = 1200
    paper = np.full((h, w, 3), (236, 244, 248), np.uint8)
    paper = cv2.add(paper, rng.integers(0, 10, (h, w, 1), dtype=np.uint8).repeat(3, axis=2))

    y = 70
    for i, line in enumerate(header):
        scale = 1.1 if i == 0 else 0.8
        cv2.putText(paper, line, (60, y), cv2.FONT_HERSHEY_DUPLEX, scale, (60, 40, 20), 2)
        y += 45
    cv2.line(paper, (50, y - 10), (w - 50, y - 10), (60, 40, 20), 2)
    y += 60

    ink = (140, 50, 20)  # blue-ish ballpoint (BGR)
    for line in body:
        x = 70 + int(rng.integers(-6, 6))
        cv2.putText(paper, line, (x, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.35, ink, 2, cv2.LINE_AA)
        y += 95 + int(rng.integers(-8, 8))

    # A slight rotation, like a phone photo.
    angle = float(rng.uniform(-2, 2)) if seed != 7 else 1.5
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(paper, m, (w, h), borderValue=(200, 200, 200))


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT), render(HEADER, BODY))
    cv2.imwrite(str(OUT_2), render(HEADER_2, BODY_2, seed=11))
    print(f"-> {OUT}, {OUT_2}")


if __name__ == "__main__":
    main()
