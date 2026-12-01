# RxParse — Prescription OCR + NER Pipeline

## What this project is
An end-to-end pipeline that takes a photo/scan of a medical prescription and returns structured JSON:
medicines, strength, dosage form, frequency, duration, route, plus doctor/patient metadata where present.

Built as an AI/ML portfolio project. Priorities, in order:
1. **Measured results**: every stage has an evaluation script and a number in the README.
2. **Deployed**: a public demo link and an HTTP API.
3. **Clean, readable code** that a reviewer can skim in five minutes.

The author already prototyped this in Google Colab (EasyOCR + spaCy + regex + BioBERT/ClinicalBERT) on a real
prescription dataset. Reuse that logic where it works; this repo turns it into a proper, tested, deployable project.

## Target output schema
```json
{
  "medications": [
    {
      "drug": "Amoxicillin",
      "drug_raw_ocr": "Amoxcilin",
      "match_score": 0.91,
      "strength": "500 mg",
      "form": "capsule",
      "frequency": "1-0-1",
      "frequency_normalized": "twice daily",
      "duration": "5 days",
      "route": "oral"
    }
  ],
  "doctor": null,
  "date": null,
  "raw_text": "...",
  "ocr_confidence": 0.78,
  "timings_ms": {"preprocess": 0, "ocr": 0, "ner": 0}
}
```
Handle Indian prescription conventions: `1-0-1` / `1-1-1` / `0-0-1` patterns, `OD/BD/TDS/QID/HS/SOS`,
`x 5 days`, `Tab./Cap./Syp./Inj.` prefixes.

## Architecture
```
image ─► preprocess ─► OCR ─► post-OCR correction ─► NER ─► normalization ─► JSON
         (OpenCV)     (pluggable)  (fuzzy drug lexicon)  (rules | transformer)
```

### Stages
1. **Preprocess** (`rxparse/preprocess.py`): grayscale, deskew, denoise, adaptive threshold, resize. Each step toggleable.
2. **OCR** (`rxparse/ocr/`): common `OCREngine` interface. Implement EasyOCR first (baseline), then at least one
   alternative (PaddleOCR or TrOCR-handwritten) so engines can be compared on the same eval set.
3. **Post-OCR correction** (`rxparse/correct.py`): fuzzy-match candidate drug tokens against a medicine lexicon
   with `rapidfuzz`; keep raw OCR token + score alongside the corrected one.
4. **NER** (`rxparse/ner/`): common `Extractor` interface with two implementations:
   - `RuleExtractor`: regex + spaCy rules (baseline; port from the Colab prototype).
   - `TransformerExtractor`: BioBERT or ClinicalBERT fine-tuned for token classification
     (labels: DRUG, STRENGTH, FORM, FREQUENCY, DURATION, ROUTE; BIO scheme).
5. **Normalize** (`rxparse/normalize.py`): map `BD` → twice daily, `1-0-1` → twice daily, etc.
6. **Pipeline** (`rxparse/pipeline.py`): wires the stages together; engine and extractor chosen by config.

## Data
- Raw images go in `data/raw/` and are **git-ignored**. Prescriptions contain patient names and other personal
  details; never commit real images or unredacted text. Sample images used in the README/demo must be synthetic
  or redacted.
- Annotations live in `data/annotations/`: OCR ground-truth text for an eval subset, plus entity labels
  (Label Studio JSON export, converted to BIO by `scripts/convert_labels.py`).
- Splits: fixed train/val/test with a seed; test set never used for tuning.
- Drug lexicon in `data/lexicon/` (built by `scripts/build_lexicon.py` from a public medicine-name list).

## Evaluation (required; numbers go in README)
- `eval/ocr_eval.py`: CER and WER per OCR engine, with and without preprocessing.
- `eval/ner_eval.py`: entity-level precision/recall/F1 (`seqeval`), per entity type, rules vs transformer.
- `eval/bot_eval.py` (M7): query-bot answer accuracy, citation precision/recall, refusal accuracy
  and false-refusal rate on a fixed 40-question set; expected answers computed from the seeded DB.
- `eval/e2e_eval.py`: field-level accuracy on the final JSON (was each medication's drug/strength/frequency right?),
  run on raw images, so OCR errors propagate. This is the headline number.
- Results written to `results/*.json`; `scripts/make_results_table.py` renders the README table.

## Serving
- **API**: FastAPI, `POST /extract` (multipart image → JSON above), `GET /health`. Pydantic models for the schema.
- **Demo**: Streamlit or Gradio app showing the image, OCR boxes overlay, highlighted entities, and JSON.
- **Docker**: one Dockerfile; models loaded once at startup.
- **Deploy**: Hugging Face Spaces (demo). Fine-tuned model pushed to the Hugging Face Hub.

## Repo layout
```
rxparse/            # package: preprocess, ocr/, correct, ner/, normalize, pipeline, schema,
                    #   store (SQLite), bot/ (query bot, M7)
api/                # FastAPI app
app/                # Streamlit/Gradio demo
eval/               # evaluation scripts
scripts/            # data prep, label conversion, lexicon build, training
notebooks/          # exploration only; no logic that the package depends on
tests/              # pytest
data/ results/      # git-ignored except small samples / results JSON
```

## Conventions
- Python 3.11, `uv` or `pip` + `requirements.txt`, `ruff` for lint/format, `pytest` for tests.
- Type hints on public functions. Config via a single YAML/pydantic-settings file, not hard-coded paths.
- Tests: normalization rules, regex extractor on hand-written strings, schema validation, API smoke test.
- Small commits per milestone. Don't add features outside the current milestone without asking.

## Milestones
- **M0 – Scaffold**: repo layout, config, schema, `.gitignore` for data, ruff/pytest set up, CI (GitHub Actions: lint + tests).
- **M1 – Baseline pipeline**: preprocess + EasyOCR + RuleExtractor + normalize → JSON, CLI: `python -m rxparse <image>`.
- **M2 – Eval harness**: annotate eval subset; OCR CER/WER + rule-based NER F1 + end-to-end field accuracy.
- **M3 – Better OCR**: second OCR engine + drug-lexicon correction; compare in eval table.
- **M4 – Transformer NER**: fine-tune BioBERT/ClinicalBERT (Colab/Kaggle GPU is fine; training script must run
  from the repo), compare to rules, push model to HF Hub.
- **M5 – Serve**: FastAPI + Docker + demo app, deployed to HF Spaces.
- **M6 – Polish**: README with architecture diagram, results table, demo GIF, limitations section
  (handwriting quality, unseen drug names, not for clinical use).
- **M7 – Prescription store + query bot**: save pipeline output to SQLite (patients, prescriptions,
  medications; patient names and dates are synthetic, never from real images). A query bot answers
  questions using LLM tool calling with read-only tools only, cites prescription IDs in every
  answer, and refuses medical-advice questions. Eval: 40 questions with expected answers
  (`eval/bot_eval.py`), scored on answer accuracy, citation accuracy and refusal accuracy.

## Disclaimer to keep in README and demo
Portfolio/research project. Not a medical device; outputs must not be used for dispensing or clinical decisions.
