"""CLI: python -m rxparse <image> [--config FILE] [--engine NAME] [--extractor NAME]

With --save --patient-id N, the result is also stored in the prescription database (M7).
"""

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
    parser.add_argument("--save", action="store_true", help="Store the result in the database")
    parser.add_argument("--patient-id", type=int, help="Patient to file it under (with --save)")
    parser.add_argument("--date", help="Prescription date, YYYY-MM-DD (default: today)")
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    if args.engine:
        settings.ocr.engine = args.engine
    if args.extractor:
        settings.ner.extractor = args.extractor
    if args.no_preprocess:
        p = settings.preprocess
        p.grayscale = p.deskew = p.denoise = p.threshold = False

    if args.save and args.patient_id is None:
        parser.error("--save needs --patient-id")

    result = Pipeline(settings).run(args.image)
    if args.save:
        from datetime import date

        from rxparse.store import connect, init_db, save_result

        conn = connect(settings.paths.db_path)
        init_db(conn)
        rx_id = save_result(
            conn,
            result,
            patient_id=args.patient_id,
            prescribed_on=args.date or date.today().isoformat(),
            source_image=args.image,
            ocr_engine=settings.ocr.engine,
            extractor=settings.ner.extractor,
        )
        sys.stderr.write(f"saved as Rx-{rx_id}\n")
    sys.stdout.write(result.model_dump_json(indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
