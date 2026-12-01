"""Common extractor interface and the shared entity -> medication grouping step."""

from __future__ import annotations

import bisect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol

from rxparse import normalize as nz
from rxparse.schema import Medication

LABELS = ("DRUG", "STRENGTH", "FORM", "FREQUENCY", "DURATION", "ROUTE")


@dataclass(frozen=True)
class Entity:
    label: str
    start: int  # character offsets into the text, end exclusive
    end: int
    text: str


class DrugMatcher(Protocol):
    """Finds drug names in text by lexicon lookup (see rxparse.correct)."""

    def find(self, text: str) -> list[Entity]: ...


class Extractor(ABC):
    name: str

    @abstractmethod
    def extract(self, text: str) -> list[Entity]:
        """Return non-overlapping entities sorted by start offset."""


def _line_index(text: str) -> list[int]:
    starts = [0]
    starts += [i + 1 for i, ch in enumerate(text) if ch == "\n"]
    return starts


def assign_to_drugs(text: str, entities: list[Entity]) -> list[tuple[Entity, list[Entity]]]:
    """Attach each attribute entity to a DRUG entity.

    On a line with drugs, an attribute goes to the closest preceding drug on that line, except a
    FORM written directly before a drug ("Tab. Amoxicillin"), which goes to the drug after it.
    Attributes on a line with no drug continue the most recent medication ("1-0-1 x 5 days"
    written on the next line). Attributes before the first drug in the document are dropped.
    """
    line_starts = _line_index(text)
    by_line: dict[int, list[Entity]] = {}
    for e in sorted(entities, key=lambda e: e.start):
        by_line.setdefault(bisect.bisect_right(line_starts, e.start) - 1, []).append(e)

    groups: list[tuple[Entity, list[Entity]]] = []
    for line in sorted(by_line):
        ents = by_line[line]
        drug_positions = [i for i, e in enumerate(ents) if e.label == "DRUG"]
        if not drug_positions:
            if groups:
                groups[-1][1].extend(ents)
            continue
        line_groups = {i: (ents[i], []) for i in drug_positions}
        for i, e in enumerate(ents):
            if e.label == "DRUG":
                continue
            next_is_drug = i + 1 < len(ents) and ents[i + 1].label == "DRUG"
            if e.label == "FORM" and next_is_drug:
                owner = i + 1
            else:
                before = [d for d in drug_positions if d < i]
                owner = before[-1] if before else drug_positions[0]
            line_groups[owner][1].append(e)
        groups.extend(line_groups[i] for i in drug_positions)
    return groups


def to_medications(text: str, entities: list[Entity]) -> list[Medication]:
    """Group entities into medications and normalize each field. The first value seen wins."""
    meds = []
    for drug, attrs in assign_to_drugs(text, entities):
        fields: dict[str, str] = {}
        for e in attrs:
            fields.setdefault(e.label, e.text)
        form = nz.normalize_form(fields.get("FORM"))
        frequency = fields.get("FREQUENCY")
        meds.append(
            Medication(
                drug=drug.text,
                drug_raw_ocr=drug.text,
                strength=nz.normalize_strength(fields.get("STRENGTH")),
                form=form,
                frequency=frequency,
                frequency_normalized=nz.normalize_frequency(frequency),
                duration=nz.normalize_duration(fields.get("DURATION")),
                route=nz.normalize_route(fields.get("ROUTE")) or nz.route_from_form(form),
            )
        )
    return meds
