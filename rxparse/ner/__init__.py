"""Entity extractors behind a common interface. Use `build_extractor` to pick one from config."""

from __future__ import annotations

from rxparse.config import NERConfig
from rxparse.ner.base import LABELS, Entity, Extractor, to_medications
from rxparse.ner.rules import RuleExtractor, extract_metadata

__all__ = [
    "LABELS",
    "Entity",
    "Extractor",
    "RuleExtractor",
    "build_extractor",
    "extract_metadata",
    "to_medications",
]


def build_extractor(cfg: NERConfig, drug_matcher=None) -> Extractor:
    if cfg.extractor == "rules":
        return RuleExtractor(drug_matcher=drug_matcher)
    if cfg.extractor == "transformer":
        from rxparse.ner.transformer import TransformerExtractor

        return TransformerExtractor(cfg.model_id)
    if cfg.extractor == "llm":
        from rxparse.ner.llm import LLMExtractor

        return LLMExtractor()
    raise ValueError(f"Extractor not available yet: {cfg.extractor}")
