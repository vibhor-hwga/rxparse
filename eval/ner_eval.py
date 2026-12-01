"""Entity-level P/R/F1 (seqeval) on gold transcriptions, so OCR errors don't count here.

python -m eval.ner_eval --extractors rules transformer
"""

from __future__ import annotations

import argparse

from seqeval.metrics import classification_report

from eval.common import load_gold, write_results
from rxparse.config import NERConfig, load_settings
from rxparse.ner import build_extractor
from rxparse.ner.bio import entities_to_bio, tokenize


def evaluate(extractor, gold) -> dict:
    y_true, y_pred = [], []
    for g in gold:
        tokens = tokenize(g.text)
        y_true.append(entities_to_bio(tokens, g.entities))
        y_pred.append(entities_to_bio(tokens, extractor.extract(g.text)))
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        label: {k: round(float(v), 4) for k, v in scores.items()}
        for label, scores in report.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extractors", nargs="+", default=["rules"])
    args = parser.parse_args()

    settings = load_settings()
    gold = load_gold(settings)
    results: dict = {"n_images": len(gold), "n_reviewed": sum(g.status == "reviewed" for g in gold)}
    for name in args.extractors:
        cfg = NERConfig.model_validate({**settings.ner.model_dump(), "extractor": name})
        extractor = build_extractor(cfg)
        results[name] = evaluate(extractor, gold)
        m = results[name]["micro avg"]
        print(f"{name:12s} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1-score']:.3f}")
    print("->", write_results(settings, "ner.json", results))


if __name__ == "__main__":
    main()
