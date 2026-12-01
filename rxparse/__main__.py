"""CLI: python -m rxparse <image> [--config FILE] [--engine NAME] [--extractor NAME]"""

from __future__ import annotations

import argparse
import sys

from rxparse.config import load_settings
from rxparse.pipeline import Pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rxparse", description=__doc__)
    parser.add_argument("image", help="Path to a prescription image")
    parser.add_argument("--config", help="YAML config file (default: configs/default.yaml)")
    parser.add_argument("--engine", help="OCR engine, overrides config")
    parser.add_argument("--extractor", help="NER extractor, overrides config")
    parser.add_argument("--no-preprocess", action="store_true", help="Skip all preprocessing")
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    if args.engine:
        settings.ocr.engine = args.engine
    if args.extractor:
        settings.ner.extractor = args.extractor
    if args.no_preprocess:
        p = settings.preprocess
        p.grayscale = p.deskew = p.denoise = p.threshold = False

    result = Pipeline(settings).run(args.image)
    sys.stdout.write(result.model_dump_json(indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
