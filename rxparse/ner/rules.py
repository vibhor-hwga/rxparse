"""Regex-based entity extractor (baseline)."""

from __future__ import annotations

import re
from collections.abc import Iterable

from rxparse.ner.base import DrugMatcher, Entity, Extractor
from rxparse.normalize import FORM_ABBREVIATIONS, FREQUENCY_ABBREVIATIONS, STRENGTH_UNITS

_I = re.IGNORECASE

_FORM_WORDS = "|".join(sorted(FORM_ABBREVIATIONS, key=len, reverse=True))
FORM_RE = re.compile(rf"\b(?:{_FORM_WORDS})\b\.?", _I)
# "T. Dolo", "C. Neurokind": capital letter + dot before a word, at the start of an item.
SHORT_FORM_RE = re.compile(r"(?:^|(?<=[\s\-(>*]))[TC]\.(?=\s*[A-Za-z])", re.MULTILINE)

_NUM = r"(?<![\w.])\d+(?:\.\d+)?"
STRENGTH_RE = re.compile(
    rf"{_NUM}\s*ml\s*/\s*\d+(?:\.\d+)?\s*(?:mg|mcg|g)(?![A-Za-z])"  # 5ml/100mg
    rf"|{_NUM}\s*{STRENGTH_UNITS}(?:\s*/\s*\d*\s*(?:ml|g))?(?![A-Za-z])",  # 500mg, 400 mg/5 ml
    _I,
)

_DOSE = r"(?:\d(?:\.\d)?|\d/\d|½)"
# Abbreviations may be written with dots between letters too: b.d., q.i.d., t.d.s.
_ABBREV = "|".join(
    r"\.?".join(map(re.escape, k))
    for k in sorted(FREQUENCY_ABBREVIATIONS, key=len, reverse=True)
    if " " not in k
)
FREQUENCY_RE = re.compile(
    "|".join(
        [
            rf"(?<![\d/\-.]){_DOSE}(?:\s*-\s*{_DOSE}){{2,3}}(?![\d/\-])",  # 1-0-1, 1-1-1-1
            rf"\b(?:{_ABBREV})\b\.?",  # OD, BD, TDS, HS, SOS
            r"\b(?:once|twice|thrice)\s+(?:daily|a\s+day)\b",
            r"\b\d\s*(?:x|times)\s*(?:a|per|/)\s*day\b",
            r"\bq\s?\d{1,2}\s?h(?:rs?|ourly)?\b",
            r"\bevery\s+\d{1,2}\s*h(?:ours?|rs?)?\b",
            r"\b\d\s*d\.?d\.?(?:\s*\d)?\b",  # Dutch/Latin "1 dd 1"
        ]
    ),
    _I,
)

DURATION_RE = re.compile(
    "|".join(
        [
            r"(?:\bx|×|\bfor)\s*\d+\s*(?:days?|d|weeks?|wks?|w|months?|mo)\b",
            r"\b\d+\s*(?:days?|weeks?|wks?|months?)\b",
            r"(?<![\d/])\d{1,2}\s*/\s*(?:7|52|12)(?![\d/])",  # 5/7 = five days
        ]
    ),
    _I,
)

# Short routes (IV/IM/SC/SL) are case-sensitive so "im"/"sc" inside sentences don't match.
ROUTE_RE_I = re.compile(r"\b(?:p\.?o\.?|orally|oral|by mouth|topical(?:ly)?|nasal|subcut)\b", _I)
ROUTE_RE_CS = re.compile(r"\b(?:IV|IM|SC|SL|I\.V\.|I\.M\.)(?![\w])")

# Words that are never drug names even when they sit next to a strength or after "Tab.".
_STOPWORDS = {
    "rx", "r", "sig", "s", "take", "give", "dose", "doses", "the", "of", "and", "or", "for",
    "with", "after", "before", "food", "meal", "meals", "daily", "day", "days", "each", "every",
    "morning", "night", "evening", "noon", "once", "twice", "thrice", "times", "a", "an", "to",
    "in", "on", "at", "no", "x", "mg", "ml", "dr", "date", "age", "name", "patient", "sex",
    "weight", "total", "qty", "quantity", "per", "if", "needed", "pain", "fever", "disp",
    "dispense", "refill", "refills", "signature", "adv", "advice", "plan",
}  # fmt: skip
NOT_DRUG = _STOPWORDS | set(FORM_ABBREVIATIONS) | set(FREQUENCY_ABBREVIATIONS)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]*")


def _is_drug_word(word: str) -> bool:
    return len(word) >= 3 and word.lower().rstrip(".") not in NOT_DRUG


def _spans(pattern: re.Pattern[str], text: str, label: str) -> list[Entity]:
    out = []
    for m in pattern.finditer(text):
        start, end = m.start(), m.end()
        # Trim whitespace and a trailing full stop that belongs to the sentence.
        while end > start and text[end - 1] in " \t":
            end -= 1
        out.append(Entity(label, start, end, text[start:end]))
    return out


def _drug_after_form(text: str, form: Entity, blocked: list[Entity]) -> Entity | None:
    """Up to 3 words after a form prefix: 'Tab. Amoxicillin Clav 625mg' -> 'Amoxicillin Clav'."""
    line_end = text.find("\n", form.end)
    line_end = len(text) if line_end == -1 else line_end
    words = []
    for m in _WORD_RE.finditer(text, form.end, line_end):
        between = text[(words[-1].end() if words else form.end) : m.start()]
        if any(b.start < m.end() and m.start() < b.end for b in blocked):
            break
        if words and between.strip():  # punctuation or digits between words ends the name
            break
        if not words and between.strip(" .:-"):
            break
        if not _is_drug_word(m.group()):
            break
        words.append(m)
        if len(words) == 3:
            break
    if not words:
        return None
    return Entity(
        "DRUG", words[0].start(), words[-1].end(), text[words[0].start() : words[-1].end()]
    )


def _drug_before_strength(text: str, strength: Entity, blocked: list[Entity]) -> Entity | None:
    """Up to 2 words right before a strength: 'Digoxin 0.125 mg' -> 'Digoxin'."""
    line_start = text.rfind("\n", 0, strength.start) + 1
    candidates = list(_WORD_RE.finditer(text, line_start, strength.start))
    words = []
    end = strength.start
    for m in reversed(candidates):
        if text[m.end() : end].strip(" .:-"):
            break
        if any(b.start < m.end() and m.start() < b.end for b in blocked):
            break
        if not _is_drug_word(m.group()):
            break
        words.insert(0, m)
        end = m.start()
        if len(words) == 2:
            break
    if not words:
        return None
    return Entity(
        "DRUG", words[0].start(), words[-1].end(), text[words[0].start() : words[-1].end()]
    )


def _remove_overlaps(entities: Iterable[Entity]) -> list[Entity]:
    """Keep the longest entity when spans overlap; earlier start wins ties."""
    kept: list[Entity] = []
    for e in sorted(entities, key=lambda e: (-(e.end - e.start), e.start)):
        if all(e.end <= k.start or e.start >= k.end for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: e.start)


class RuleExtractor(Extractor):
    """Regex extractor. Drugs are found next to a form prefix or a strength, or from a lexicon."""

    name = "rules"

    def __init__(self, drug_matcher: DrugMatcher | None = None) -> None:
        self.drug_matcher = drug_matcher

    def extract(self, text: str) -> list[Entity]:
        attrs = _remove_overlaps(
            _spans(STRENGTH_RE, text, "STRENGTH")
            + _spans(FREQUENCY_RE, text, "FREQUENCY")
            + _spans(DURATION_RE, text, "DURATION")
            + _spans(ROUTE_RE_I, text, "ROUTE")
            + _spans(ROUTE_RE_CS, text, "ROUTE")
            + _spans(FORM_RE, text, "FORM")
            + _spans(SHORT_FORM_RE, text, "FORM")
        )
        drugs: list[Entity] = []
        for e in attrs:
            if e.label == "FORM":
                d = _drug_after_form(text, e, attrs)
            elif e.label == "STRENGTH":
                d = _drug_before_strength(text, e, attrs)
            else:
                continue
            if d:
                drugs.append(d)
        if self.drug_matcher:
            drugs += self.drug_matcher.find(text)
        # Attributes take precedence over drugs, then drugs are de-duplicated among themselves.
        drugs = [d for d in drugs if all(d.end <= a.start or d.start >= a.end for a in attrs)]
        return sorted(attrs + _remove_overlaps(drugs), key=lambda e: e.start)


_DATE_RE = re.compile(
    r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"
    r"|\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?,?\s+\d{2,4}\b"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}\b",
    _I,
)
# Name words are an initial ("A", "A.") or Capitalized; all-caps credentials (MBBS, MD) end it.
_NAME_WORD = r"[A-Z](?:[a-z]+|\.)?"
_DOCTOR_RE = re.compile(rf"\bDr\.?[ \t]*({_NAME_WORD}(?:[ \t]+{_NAME_WORD}){{0,3}})\b")


def extract_metadata(text: str) -> tuple[str | None, str | None]:
    """Return (doctor, date) found in the text, or None for each."""
    doctor = _DOCTOR_RE.search(text)
    date = _DATE_RE.search(text)
    return (
        f"Dr. {doctor.group(1).strip()}" if doctor else None,
        date.group(0) if date else None,
    )
