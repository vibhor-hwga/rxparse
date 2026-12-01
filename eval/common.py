"""Gold annotation loading and shared helpers for the eval scripts.

Gold file: data/annotations/test.jsonl, one JSON object per image:
    {
      "image": "1.jpg",
      "status": "draft" | "reviewed",
      "text": "full transcription, one line per written line",
      "entities": [["DRUG", "Digoxin"], ["STRENGTH", "0.125 mg"], ...],   # in reading order
      "medications": [{"drug": "Digoxin", "strength": "0.125 mg", ...}]
    }
Entity strings are resolved to character offsets by searching forward from the previous entity.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from rxparse.config import Settings
from rxparse.ner import Entity
from rxparse.ocr import OCREngine
from rxparse.pipeline import Pipeline

MED_FIELDS = ("drug", "strength", "form", "frequency_normalized", "duration", "route")


@dataclass
class GoldRecord:
    image: str
    status: str
    text: str
    entities: list[Entity]
    medications: list[dict] = field(default_factory=list)


def resolve_entities(text: str, pairs: list[list[str]]) -> list[Entity]:
    entities, cursor = [], 0
    for label, snippet in pairs:
        start = text.find(snippet, cursor)
        if start == -1:
            start = text.find(snippet)
        if start == -1:
            raise ValueError(f"Entity {label}:{snippet!r} not found in gold text")
        entities.append(Entity(label, start, start + len(snippet), snippet))
        cursor = start + len(snippet)
    return entities


def load_gold(settings: Settings, name: str = "test.jsonl") -> list[GoldRecord]:
    path = settings.paths.annotations_dir / name
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("exclude"):  # e.g. illegible to the annotator; kept in the file for the record
            continue
        try:
            entities = resolve_entities(row["text"], row.get("entities", []))
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no} ({row['image']}): {exc}") from exc
        records.append(
            GoldRecord(
                image=row["image"],
                status=row.get("status", "draft"),
                text=row["text"],
                entities=entities,
                medications=row.get("medications", []),
            )
        )
    return records


def normalize_for_cer(text: str) -> str:
    """Lowercase and collapse whitespace so layout differences don't count as OCR errors."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def canon(value: str | None) -> str:
    """Canonical form for comparing extracted field values."""
    return re.sub(r"[^a-z0-9.%]+", "", (value or "").lower())


def write_results(settings: Settings, name: str, payload: dict) -> Path:
    out = Path(settings.paths.results_dir) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


class NoEngine(OCREngine):
    """Stands in for OCR when evaluating on gold text, so no OCR model is loaded."""

    name = "none"

    def read(self, image):  # pragma: no cover
        raise RuntimeError("OCR is disabled in this evaluation")


def make_pipeline(settings: Settings, system: str, engine: OCREngine | None = None) -> Pipeline:
    """Build a pipeline for a system name like 'rules', 'rules+lexicon' or 'transformer+lexicon'."""
    extractor, _, extra = system.partition("+")
    s = settings.model_copy(deep=True)
    s.ner.extractor = extractor
    s.correction.enabled = extra == "lexicon"
    return Pipeline(s, engine=engine or NoEngine())
