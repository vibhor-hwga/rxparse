"""CER/WER per OCR engine, with and without preprocessing, on the gold test subset.

python -m eval.ocr_eval --engines easyocr paddleocr
"""

from __future__ import annotations

import argparse

import jiwer

from eval.common import load_gold, normalize_for_cer, write_results
from eval.ocr_cache import PREPROCESS_OFF, cached_ocr
from rxparse.config import OCRConfig, load_settings
from rxparse.ocr import build_engine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", nargs="+", default=["easyocr"])
    args = parser.parse_args()

    settings = load_settings()
    gold = load_gold(settings)
    variants = {"raw": PREPROCESS_OFF, "preprocessed": settings.preprocess}
    results: dict = {"n_images": len(gold), "n_reviewed": sum(g.status == "reviewed" for g in gold)}

    for name in args.engines:
        engine = build_engine(OCRConfig(engine=name, languages=settings.ocr.languages))
        for variant, cfg in variants.items():
            refs, hyps = [], []
            for g in gold:
                ocr = cached_ocr(engine, settings, cfg, settings.paths.raw_dir / g.image)
                refs.append(normalize_for_cer(g.text))
                hyps.append(normalize_for_cer(ocr.text))
            key = f"{name}/{variant}"
            results[key] = {
                "cer": round(jiwer.cer(refs, hyps), 4),
                "wer": round(jiwer.wer(refs, hyps), 4),
            }
            print(f"{key:28s} CER {results[key]['cer']:.3f}  WER {results[key]['wer']:.3f}")

    print("->", write_results(settings, "ocr.json", results))


if __name__ == "__main__":
    main()
