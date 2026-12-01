"""Post-OCR correction: find and fix drug names using a medicine lexicon and fuzzy matching."""

from __future__ import annotations

import re
from pathlib import Path

from rapidfuzz import fuzz, process

from rxparse.ner.base import Entity
from rxparse.ner.rules import NOT_DRUG
from rxparse.schema import Medication

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-]*")


class Lexicon:
    def __init__(self, names: list[str]) -> None:
        self.names = sorted({n.strip().lower() for n in names if n.strip()})
        self._set = set(self.names)

    @classmethod
    def load(cls, path: str | Path) -> Lexicon:
        return cls(Path(path).read_text(encoding="utf-8").splitlines())

    def __contains__(self, name: str) -> bool:
        return name.lower() in self._set

    def __len__(self) -> int:
        return len(self.names)

    def best(self, query: str, cutoff: float) -> tuple[str, float] | None:
        """Closest lexicon name and its similarity (0-100), or None below the cutoff."""
        q = query.lower().strip()
        if q in self._set:
            return q, 100.0
        hit = process.extractOne(q, self.names, scorer=fuzz.ratio, score_cutoff=cutoff)
        return (hit[0], float(hit[1])) if hit else None


class LexiconMatcher:
    """Finds drug names in free text: exact matches of 1-3 word phrases, or close fuzzy matches."""

    def __init__(self, lexicon: Lexicon, cutoff: float = 90, min_fuzzy_len: int = 5) -> None:
        self.lexicon = lexicon
        self.cutoff = cutoff
        self.min_fuzzy_len = min_fuzzy_len

    def find(self, text: str) -> list[Entity]:
        found: list[Entity] = []
        for line_match in re.finditer(r"[^\n]+", text):
            words = list(_WORD_RE.finditer(line_match.group()))
            offset = line_match.start()
            used: set[int] = set()
            for n in (3, 2, 1):
                for i in range(len(words) - n + 1):
                    span = range(i, i + n)
                    if used & set(span):
                        continue
                    chunk = words[i : i + n]
                    if any(w.group().lower() in NOT_DRUG or len(w.group()) < 3 for w in chunk):
                        continue
                    start, end = chunk[0].start(), chunk[-1].end()
                    phrase = line_match.group()[start:end]
                    if not self._matches(phrase, n):
                        continue
                    used |= set(span)
                    found.append(Entity("DRUG", offset + start, offset + end, phrase))
        return sorted(found, key=lambda e: e.start)

    def _matches(self, phrase: str, n_words: int) -> bool:
        if phrase in self.lexicon:
            return True
        # Fuzzy matching only for single words long enough that a near miss is meaningful.
        return (
            n_words == 1
            and len(phrase) >= self.min_fuzzy_len
            and self.lexicon.best(phrase, self.cutoff) is not None
        )


def correct_medications(
    meds: list[Medication], lexicon: Lexicon, cutoff: float
) -> list[Medication]:
    """Replace each drug with its closest lexicon name when similar enough; keep the raw token."""
    out = []
    for med in meds:
        hit = lexicon.best(med.drug, cutoff)
        if hit is None:
            out.append(med)
            continue
        name, score = hit
        corrected = med.drug if score == 100 else name.title()
        out.append(med.model_copy(update={"drug": corrected, "match_score": round(score / 100, 3)}))
    return out
