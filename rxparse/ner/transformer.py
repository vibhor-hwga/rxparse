"""Transformer token-classification extractor (BioBERT fine-tuned on synthetic prescriptions)."""

from __future__ import annotations

from rxparse.ner.base import Entity, Extractor
from rxparse.ner.bio import Token, bio_to_entities, tokenize

MAX_WORDS = 150  # words per model call; longer texts are split at line boundaries


class TransformerExtractor(Extractor):
    name = "transformer"

    def __init__(self, model_id: str, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForTokenClassification.from_pretrained(model_id)
        self.model.to(self.device).eval()
        self.id2label = self.model.config.id2label

    def extract(self, text: str) -> list[Entity]:
        tokens = tokenize(text)
        tags: list[str] = []
        for chunk in _chunks(text, tokens):
            tags += self._tag([t.text for t in chunk])
        return bio_to_entities(text, tokens, tags)

    def _tag(self, words: list[str]) -> list[str]:
        if not words:
            return []
        enc = self.tokenizer(
            words, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt"
        )
        with self._torch.inference_mode():
            logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits[0]
        pred = logits.argmax(-1).tolist()
        tags = ["O"] * len(words)
        seen = set()
        for pos, word_id in enumerate(enc.word_ids()):
            if word_id is not None and word_id not in seen:
                seen.add(word_id)
                tags[word_id] = self.id2label[pred[pos]]
        return tags


def _chunks(text: str, tokens: list[Token]) -> list[list[Token]]:
    """Group tokens into chunks of whole lines, each at most MAX_WORDS tokens."""
    chunks: list[list[Token]] = [[]]
    line_start = 0
    current_line: list[Token] = []
    for tok in tokens:
        if "\n" in text[line_start : tok.start] and current_line:
            if len(chunks[-1]) + len(current_line) > MAX_WORDS:
                chunks.append([])
            chunks[-1] += current_line
            current_line = []
        line_start = tok.end
        current_line.append(tok)
        if len(current_line) >= MAX_WORDS:  # a single very long line
            chunks.append(current_line)
            chunks.append([])
            current_line = []
    if current_line:
        if len(chunks[-1]) + len(current_line) > MAX_WORDS:
            chunks.append([])
        chunks[-1] += current_line
    return [c for c in chunks if c]
