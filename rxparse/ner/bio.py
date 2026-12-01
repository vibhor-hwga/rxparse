"""Tokenization and BIO conversion shared by evaluation, label conversion and training."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rxparse.ner.base import Entity

# Keeps dosing tokens whole: "1-0-1", "0.125", "500mg", "5/7", "b.d".
_TOKEN_RE = re.compile(r"\w+(?:[.\-/]\w+)*|[^\w\s]")


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    return [Token(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def entities_to_bio(tokens: list[Token], entities: list[Entity]) -> list[str]:
    """Label each token B-X/I-X if it overlaps entity X, else O."""
    tags = ["O"] * len(tokens)
    for e in entities:
        first = True
        for i, t in enumerate(tokens):
            if t.end > e.start and t.start < e.end and tags[i] == "O":
                tags[i] = f"{'B' if first else 'I'}-{e.label}"
                first = False
    return tags


def bio_to_entities(text: str, tokens: list[Token], tags: list[str]) -> list[Entity]:
    """Inverse of entities_to_bio. An I- tag without a matching B- starts a new entity."""
    entities: list[Entity] = []
    label, start, end = None, 0, 0
    for tok, tag in zip(tokens, tags, strict=True):
        prefix, _, kind = tag.partition("-")
        if prefix == "I" and kind == label:
            end = tok.end
            continue
        if label:
            entities.append(Entity(label, start, end, text[start:end]))
        label, start, end = (kind, tok.start, tok.end) if prefix in ("B", "I") else (None, 0, 0)
    if label:
        entities.append(Entity(label, start, end, text[start:end]))
    return entities
