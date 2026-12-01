"""Use the medications a vision LLM already read from the image (see rxparse.ocr.gemini_engine).

The LLM copies each field as written ("BD", "Tab.", "x 5 days"); this module runs the same
normalization as the other extractors, so all systems are scored on equal terms. Entity spans
for the demo's highlighting are found by searching the transcription for each field value.
"""

from __future__ import annotations

from rxparse import normalize as nz
from rxparse.ner.base import Entity, Extractor
from rxparse.schema import Medication

FIELD_LABELS = {
    "drug": "DRUG",
    "strength": "STRENGTH",
    "form": "FORM",
    "frequency": "FREQUENCY",
    "duration": "DURATION",
    "route": "ROUTE",
}


class LLMExtractor(Extractor):
    name = "llm"

    def extract(self, text: str) -> list[Entity]:
        raise RuntimeError(
            "The llm extractor reads medications from the image; use it with ocr.engine: gemini"
        )

    def from_reading(self, text: str, reading: dict) -> tuple[list[Medication], list[Entity]]:
        meds = [_to_medication(m) for m in reading.get("medications", []) if m.get("drug")]
        return meds, locate_entities(text, reading.get("medications", []))


def _to_medication(m: dict) -> Medication:
    form = nz.normalize_form(m.get("form"))
    return Medication(
        drug=m["drug"].strip(),
        drug_raw_ocr=m["drug"].strip(),
        strength=nz.normalize_strength(m.get("strength")),
        form=form,
        frequency=m.get("frequency"),
        frequency_normalized=nz.normalize_frequency(m.get("frequency")),
        duration=nz.normalize_duration(m.get("duration")),
        route=nz.normalize_route(m.get("route")) or nz.route_from_form(form),
    )


def locate_entities(text: str, medications: list[dict]) -> list[Entity]:
    """Find each field value in the text, searching forward from its drug name."""
    lower = text.lower()
    found: list[Entity] = []
    cursor = 0

    def place(label: str, value: str | None, start_at: int) -> int | None:
        if not value or not value.strip():
            return None
        needle = value.strip().lower()
        i = lower.find(needle, start_at)
        if i == -1:
            i = lower.find(needle)
        if i == -1 or any(i < e.end and e.start < i + len(needle) for e in found):
            return None
        found.append(Entity(label, i, i + len(needle), text[i : i + len(needle)]))
        return i

    for med in medications:
        drug_at = place("DRUG", med.get("drug"), cursor)
        start = cursor if drug_at is None else drug_at
        for key, label in FIELD_LABELS.items():
            if key != "drug":
                place(label, med.get(key), start)
        if drug_at is not None:
            cursor = drug_at
    return sorted(found, key=lambda e: e.start)
