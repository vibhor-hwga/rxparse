"""OCR quality per engine and preprocessing variant, on the gold test subset.

Gold transcriptions cover the prescription body only (letterheads and patient details are left
out), so a whole-page CER would count every letterhead word as an error. Instead each gold line is
aligned to its best-matching span of the OCR output and errors are counted on that span:

- body CER / WER: character / word edit distance over aligned spans, divided by gold length
- drug recall: share of gold drug names found in the OCR text with similarity >= 80

    python -m eval.ocr_eval --engines easyocr trocr
"""

from __future__ import annotations

import argparse
import json

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from eval.common import load_gold, normalize_for_cer, write_results
from eval.ocr_cache import PREPROCESS_OFF, cached_ocr
from rxparse.config import OCRConfig, PreprocessConfig, load_settings
from rxparse.ocr import build_engine

VARIANTS = {
    "raw": PREPROCESS_OFF,
    "light": PreprocessConfig(grayscale=True, deskew=True, denoise=False, threshold=False),
    "full": PreprocessConfig(grayscale=True, deskew=True, denoise=True, threshold=True),
}


def aligned_errors(gold_line: str, ocr_text: str) -> tuple[int, int]:
    """(char edits, word edits) between a gold line and its best-matching OCR span."""
    if not ocr_text:
        return len(gold_line), len(gold_line.split())
    al = fuzz.partial_ratio_alignment(gold_line, ocr_text)
    window = ocr_text[al.dest_start : al.dest_end] if al.score > 0 else ""
    return (
        Levenshtein.distance(gold_line, window),
        Levenshtein.distance(gold_line.split(), window.split()),
    )


def score_engine(gold, ocr_texts: list[str]) -> dict:
    chars = words = char_err = word_err = drugs = drugs_found = 0
    for g, raw in zip(gold, ocr_texts, strict=True):
        hyp = normalize_for_cer(raw)
        for line in filter(None, (normalize_for_cer(x) for x in g.text.splitlines())):
            c, w = aligned_errors(line, hyp)
            char_err, word_err = char_err + c, word_err + w
            chars, words = chars + len(line), words + len(line.split())
        for e in g.entities:
            if e.label == "DRUG":
                drugs += 1
                drugs_found += fuzz.partial_ratio(e.text.lower(), hyp) >= 80
    return {
        "body_cer": round(char_err / chars, 4),
        "body_wer": round(word_err / words, 4),
        "drug_recall": round(drugs_found / drugs, 4) if drugs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", nargs="+", default=["easyocr"])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args()

    settings = load_settings()
    gold = load_gold(settings)
    # Merge into earlier runs so evaluating one engine/variant doesn't drop the others.
    out = settings.paths.results_dir / "ocr.json"
    results: dict = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    results["n_images"] = len(gold)
    results["n_reviewed"] = sum(g.status == "reviewed" for g in gold)

    for name in args.engines:
        engine = build_engine(OCRConfig(engine=name, languages=settings.ocr.languages))
        for variant in args.variants:
            cfg = VARIANTS[variant]
            texts = [
                cached_ocr(engine, settings, cfg, settings.paths.raw_dir / g.image).text
                for g in gold
            ]
            key = f"{name}/{variant}"
            results[key] = score_engine(gold, texts)
            r = results[key]
            print(
                f"{key:22s} CER {r['body_cer']:.3f}  WER {r['body_wer']:.3f}  "
                f"drug recall {r['drug_recall']:.3f}"
            )

    print("->", write_results(settings, "ocr.json", results))


if __name__ == "__main__":
    main()
