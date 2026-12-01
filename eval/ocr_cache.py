"""Cache OCR output per (engine, preprocessing, image) so evals don't re-run slow OCR.

The cache lives under data/cache/ (git-ignored) because it contains transcribed personal text.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rxparse.config import PreprocessConfig, Settings
from rxparse.ocr import OCREngine, OCRResult, OCRWord
from rxparse.preprocess import load_image, preprocess

PREPROCESS_OFF = PreprocessConfig(
    grayscale=False, deskew=False, denoise=False, threshold=False, resize_max_side=1600
)


def _key(engine: str, cfg: PreprocessConfig, image: Path) -> str:
    raw = json.dumps([engine, cfg.model_dump(), image.name, image.stat().st_size])
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def cached_ocr(
    engine: OCREngine, settings: Settings, cfg: PreprocessConfig, image: Path
) -> OCRResult:
    cache_dir = Path(settings.paths.data_dir) / "cache" / "ocr"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{engine.name}-{image.stem}-{_key(engine.name, cfg, image)}.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return OCRResult(
            lines=[[OCRWord(w["text"], tuple(w["box"]), w["conf"]) for w in line] for line in data]
        )
    result = engine.read(preprocess(load_image(image), cfg))
    data = [
        [{"text": w.text, "box": list(w.box), "conf": w.confidence} for w in line]
        for line in result.lines
    ]
    path.write_text(json.dumps(data), encoding="utf-8")
    return result
