"""End-to-end field accuracy: raw image -> final JSON, compared with gold medications.

Each gold medication is paired with at most one predicted medication (greedy by drug-name
similarity). Field accuracy = correct fields / all non-empty gold fields, so a missed medication
counts every one of its fields as wrong. This is the headline number.

    python -m eval.e2e_eval --engine easyocr --extractor rules
"""

from __future__ import annotations

import argparse
import json

from rapidfuzz import fuzz

from eval.common import MED_FIELDS, canon, load_gold, write_results
from eval.ocr_cache import cached_ocr
from rxparse.config import load_settings
from rxparse.ocr import build_engine
from rxparse.pipeline import Pipeline

PAIR_THRESHOLD = 70  # drug-name similarity needed to treat two medications as the same line


def pair_medications(gold: list[dict], pred: list[dict]) -> list[tuple[dict, dict | None]]:
    candidates = sorted(
        (
            (fuzz.ratio(canon(g["drug"]), canon(p["drug"])), gi, pi)
            for gi, g in enumerate(gold)
            for pi, p in enumerate(pred)
        ),
        reverse=True,
    )
    used_g, used_p, pairs = set(), set(), {}
    for score, gi, pi in candidates:
        if score < PAIR_THRESHOLD or gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        pairs[gi] = pred[pi]
    return [(g, pairs.get(gi)) for gi, g in enumerate(gold)]


def score(gold_records, predictions) -> dict:
    per_field = {f: [0, 0] for f in MED_FIELDS}  # correct, total
    n_gold = n_pred = n_paired = n_exact = 0
    for g, pred in zip(gold_records, predictions, strict=True):
        n_gold += len(g.medications)
        n_pred += len(pred)
        for gm, pm in pair_medications(g.medications, pred):
            n_paired += pm is not None
            all_right = pm is not None
            for f in MED_FIELDS:
                if not gm.get(f):
                    continue
                ok = pm is not None and canon(pm.get(f)) == canon(gm[f])
                per_field[f][0] += ok
                per_field[f][1] += 1
                all_right &= ok
            n_exact += all_right
    correct = sum(c for c, _ in per_field.values())
    total = sum(t for _, t in per_field.values())
    return {
        "field_accuracy": round(correct / total, 4) if total else None,
        "per_field": {f: round(c / t, 4) if t else None for f, (c, t) in per_field.items()},
        "medication_recall": round(n_paired / n_gold, 4) if n_gold else None,
        "medication_precision": round(n_paired / n_pred, 4) if n_pred else None,
        "fully_correct_medications": round(n_exact / n_gold, 4) if n_gold else None,
        "n_gold_medications": n_gold,
        "n_pred_medications": n_pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default=None, help="OCR engine (default: from config)")
    parser.add_argument("--extractor", default=None, help="NER extractor (default: from config)")
    parser.add_argument("--gold-text", action="store_true", help="Use gold text instead of OCR")
    args = parser.parse_args()

    settings = load_settings()
    if args.engine:
        settings.ocr.engine = args.engine
    if args.extractor:
        settings.ner.extractor = args.extractor
    engine = None if args.gold_text else build_engine(settings.ocr)
    pipeline = Pipeline(settings, engine=engine or _NoEngine())

    gold = load_gold(settings)
    predictions = []
    for g in gold:
        if args.gold_text:
            text, conf = g.text, None
        else:
            ocr = cached_ocr(
                engine, settings, settings.preprocess, settings.paths.raw_dir / g.image
            )
            text, conf = ocr.text, ocr.confidence
        result, _ = pipeline.parse_text(text, conf)
        predictions.append([m.model_dump() for m in result.medications])

    source = "gold_text" if args.gold_text else settings.ocr.engine
    key = f"{source}+{settings.ner.extractor}"
    scores = score(gold, predictions)
    print(f"{key}: field accuracy {scores['field_accuracy']}  per field {scores['per_field']}")

    out = settings.paths.results_dir / "e2e.json"
    existing = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    existing[key] = scores
    existing["n_images"] = len(gold)
    existing["n_reviewed"] = sum(g.status == "reviewed" for g in gold)
    print("->", write_results(settings, "e2e.json", existing))


class _NoEngine:
    """Placeholder so Pipeline doesn't load a real OCR model in --gold-text mode."""

    name = "none"

    def read(self, image):  # pragma: no cover
        raise RuntimeError("OCR disabled in --gold-text mode")


if __name__ == "__main__":
    main()
