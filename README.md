# RxParse — Prescription OCR + NER Pipeline

Takes a photo or scan of a medical prescription and returns structured JSON: medicines, strength,
dosage form, frequency, duration and route. Built around Indian prescription conventions
(`1-0-1`, `BD/TDS`, `Tab./Cap./Syp.`).

> **Disclaimer:** Portfolio/research project. Not a medical device; outputs must not be used for
> dispensing or clinical decisions.

**Status:** M0 (scaffold). Pipeline, evaluation results and demo come in later milestones.

## Development

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && pytest
```

Configuration lives in `configs/default.yaml`. Override any value with an environment variable,
e.g. `RXPARSE_OCR__ENGINE=paddleocr`.
