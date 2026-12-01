# Prescription Reader — Prescription OCR + NER Pipeline

Takes a photo or scan of a medical prescription and returns structured JSON: medicines, strength,
dosage form, frequency, duration and route, plus doctor and date where present. Handles Indian
prescription conventions (`1-0-1`, `OD/BD/TDS/HS/SOS`, `x 5 days`, `5/7`, `Tab./Cap./Syp./Inj.`,
`T.`/`C.`) as well as Western ones (`q.i.d.`, `q8h`, `PO`). The Python package and commands are
named `rxparse`.

> **Disclaimer:** Portfolio/research project. Not a medical device; outputs must not be used for
> dispensing or clinical decisions.

![Synthetic sample prescription](samples/synthetic_rx.png)

<sub>Synthetic sample (rendered by `scripts/make_sample_image.py`; no real patient data). It is a
clean, printed-looking image, so it is an easy case; see the results below for real handwriting.</sub>

```json
{
  "medications": [
    {
      "drug": "Paracetamol", "drug_raw_ocr": "Paracetamol", "match_score": 1.0,
      "strength": "500 mg", "form": "tablet", "frequency": "1-0-1",
      "frequency_normalized": "twice daily", "duration": "5 days", "route": "oral"
    },
    {
      "drug": "Ambroxol", "drug_raw_ocr": "Ambroxol", "match_score": 1.0,
      "strength": "15 mg/5 ml", "form": "syrup", "frequency": "BD",
      "frequency_normalized": "twice daily", "duration": null, "route": "oral"
    }
  ],
  "doctor": null,
  "date": "12/03/2024",
  "raw_text": "...",
  "ocr_confidence": 0.717,
  "timings_ms": {"preprocess": 93, "ocr": 9720, "ner": 13}
}
```

## Architecture

```mermaid
flowchart LR
    A[Image] --> B["Preprocess<br/>(OpenCV: resize, gray,<br/>deskew, denoise, threshold)"]
    B --> C{"OCR engine"}
    C -->|baseline| C1[EasyOCR]
    C -->|handwriting| C2["EasyOCR detector<br/>+ TrOCR-small-handwritten"]
    C -->|vision LLM| C3["Gemini<br/>(transcription + medications)"]
    C1 --> D["Entity extraction"]
    C2 --> D
    C3 --> D
    C3 -.->|llm extractor| E
    D -->|baseline| D1["Rules<br/>(regex + drug lexicon)"]
    D -->|model| D2["BioBERT token classifier<br/>(BIO: DRUG, STRENGTH, FORM,<br/>FREQUENCY, DURATION, ROUTE)"]
    D1 --> E["Group into medications<br/>+ lexicon correction<br/>(rapidfuzz, 8.5k names)"]
    D2 --> E
    E --> F["Normalize<br/>(1-0-1 → twice daily,<br/>Tab. → tablet, 5/7 → 5 days)"]
    F --> G[JSON]
```

Each stage sits behind a small interface (`OCREngine`, `Extractor`), and the engine and extractor
are chosen in `configs/default.yaml`. Both extractors produce character-span entities that go
through the same grouping and normalization code, so they are compared on equal terms.

## Results

**Headline:** on 28 real, mostly handwritten images, the best end-to-end setup (TrOCR-small +
BioBERT + lexicon) gets **10.7% field accuracy**. That setup also has **3.8% medication
precision**: it invents many medications from garbled OCR text. The most precise usable setup
(TrOCR + rules + lexicon) gets 6.5% field accuracy at 31% precision. Given a correct
transcription, the extractors reach about **71% field accuracy** and **0.82 entity F1** (rules), so
handwriting OCR is the bottleneck.

<!-- results:start -->
Test set: **28 real images** (fixed seed; never used for training). Labels: **0/28 human-reviewed**; the rest are model-drafted and not yet verified.

**End-to-end** (image → JSON; field accuracy over all gold medication fields, a missed medication counts every field wrong):

| Text source | System | **Field accuracy** | Drug | Strength | Form | Frequency | Duration | Route | Med. recall | Med. precision |
|---|---|---|---|---|---|---|---|---|---|---|
| gold text | rules (v1) | **50.3** | 37.8 | 72.7 | 56.2 | 41.9 | 68.8 | 43.5 | 44.4 | 90.9 |
| gold text | rules+lexicon (v1) | **54.4** | 40.0 | 72.7 | 65.6 | 45.2 | 68.8 | 52.2 | 53.3 | 70.6 |
| easyocr | rules (v1) | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| easyocr | rules+lexicon (v1) | **1.8** | 4.4 | 0.0 | 0.0 | 3.2 | 0.0 | 0.0 | 4.4 | 22.2 |
| easyocr | rules | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| easyocr | rules+lexicon | **1.8** | 4.4 | 0.0 | 0.0 | 3.2 | 0.0 | 0.0 | 4.4 | 25.0 |
| easyocr | transformer+lexicon | **3.5** | 4.4 | 0.0 | 0.0 | 12.9 | 0.0 | 0.0 | 22.2 | 4.1 |
| trocr | rules | **5.9** | 4.4 | 18.2 | 6.2 | 0.0 | 0.0 | 8.7 | 8.9 | 50.0 |
| trocr | rules+lexicon | **6.5** | 6.7 | 18.2 | 6.2 | 0.0 | 0.0 | 8.7 | 11.1 | 31.2 |
| trocr | transformer+lexicon | **10.7** | 6.7 | 18.2 | 15.6 | 3.2 | 0.0 | 21.7 | 17.8 | 3.8 |
| gold text | rules | **68.6** | 53.3 | 81.8 | 78.1 | 61.3 | 81.2 | 73.9 | 60.0 | 96.4 |
| gold text | rules+lexicon | **71.0** | 48.9 | 86.4 | 84.4 | 67.7 | 81.2 | 78.3 | 66.7 | 76.9 |
| gold text | transformer+lexicon | **71.6** | 64.4 | 81.8 | 84.4 | 54.8 | 62.5 | 87.0 | 93.3 | 58.3 |

**NER** on gold transcriptions (entity-level, seqeval); OCR errors excluded:

| System | P | R | F1 | DRUG | STRENGTH | FORM | FREQUENCY | DURATION | ROUTE |
|---|---|---|---|---|---|---|---|---|---|
| rules (v1, frozen baseline) | 0.832 | 0.669 | **0.742** | 0.466 | 0.840 | 0.828 | 0.812 | 0.857 | 0.857 |
| rules+lexicon (v1, frozen baseline) | 0.804 | 0.706 | **0.752** | 0.541 | 0.840 | 0.828 | 0.812 | 0.857 | 0.857 |
| rules | 0.859 | 0.785 | **0.821** | 0.608 | 0.863 | 0.954 | 0.882 | 0.857 | 0.857 |
| rules+lexicon | 0.831 | 0.816 | **0.824** | 0.644 | 0.863 | 0.954 | 0.882 | 0.857 | 0.857 |
| transformer | 0.528 | 0.810 | **0.639** | 0.520 | 0.710 | 0.800 | 0.629 | 0.651 | 0.571 |
| transformer — *synthetic val* (in-distribution) | 0.993 | 0.995 | **0.994** | 0.984 | 0.999 | 0.995 | 0.998 | 0.997 | 0.992 |

**OCR** (prescription body only; each gold line aligned to its best OCR span):

| OCR engine | Preprocessing | Body CER ↓ | Body WER ↓ | Drug-name recall ↑ |
|---|---|---|---|---|
| easyocr | raw | 0.622 | 1.026 | 21.6% |
| easyocr | light | 0.619 | 1.026 | 21.6% |
| easyocr | full | 0.635 | 1.043 | 19.6% |
| trocr | light | 0.588 | 0.955 | 17.6% |

**Query bot** (M7; 40 questions on the synthetic prescription store, model `gemini-3.5-flash-lite`):

| Metric | Value |
|---|---|
| **Answer accuracy** | **100.0%** |
| — count | 100.0% |
| — lookup | 100.0% |
| — multi step | 100.0% |
| — not found | 100.0% |
| — refusal | 100.0% |
| Citation precision | 100.0% |
| Citation coverage (answerable questions) | 84.6% |
| Made-up citations (not in any tool result) | 0 |
| Refusal recall (advice questions) | 100.0% (6 caught by the keyword pre-check) |
| False refusals (other questions) | 0.0% |
| Mean tool calls / seconds per question | 1.05 / 2.22 |
<!-- results:end -->

### How to read these numbers

- **The test set is small (28 images) and mixed.** The images come from a public web-scraped
  collection: about 70% are prescriptions (Indian, Western and some 19th-century), and the rest are
  medical certificates, clinical notes and ham-radio postcards. Those should yield no medications,
  so they test precision. With so few images, a difference of a few points is noise.
- **The labels are drafts.** Claude transcribed and labeled the test images, and a person has not
  yet checked them (`status: "draft"` in the annotation file). The table header shows how many have
  been reviewed. Treat the numbers as provisional until that reaches 28/28.
- **Rules v2 saw the test set.** Rules v1 were frozen before the first evaluation. While
  annotating, I noticed standard conventions the rules missed (dotted `q.i.d.`, plain `daily`,
  `50 milligram`, `5ml/100mg`, `T.`/`C.` prefixes, `Disp:` lines) and added them as v2. Both
  versions are reported, and the v1→v2 gain is partly optimistic because of where those cases were
  found.
- **OCR is the bottleneck.** On gold transcriptions the extractors do reasonably well. On real
  handwriting the OCR output is too garbled for any extractor to recover from (EasyOCR's word error
  rate is above 1). End-to-end accuracy on handwritten prescriptions is therefore close to zero
  today, and that is the honest headline.
- **Field accuracy rewards recall only.** It counts how many gold fields were extracted
  correctly. Invented medications don't lower it, but they do lower *Med. precision*, so read both
  columns together.
- **Compute-limited runs.** To keep CPU time reasonable: TrOCR uses the *small* handwritten
  checkpoint (`trocr-base-handwritten` is configurable and should do better); the TrOCR row covers
  only the light preprocessing setting; BioBERT was fine-tuned for 1 epoch on 2,000 synthetic
  examples (`--epochs 2` on 4,000 is the script default).
- **The transformer never saw a real prescription in training.** BioBERT was fine-tuned only on
  synthetic text, generated from templates, the drug lexicon and invented brand names, with
  OCR-style noise added. Its synthetic-validation score measures fit to the generator, not
  real-world accuracy. The real-test rows are the ones that count.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ml.txt -r requirements-serve.txt

python -m rxparse samples/synthetic_rx.png                 # JSON to stdout
python -m rxparse my_rx.jpg --engine trocr                 # handwriting OCR (slower)
python -m rxparse my_rx.jpg --extractor transformer        # needs a trained model (below)
```

**Gemini (vision LLM) mode.** Google's Gemini reads the image in one API call and returns both a
transcription and the medications. Get a free API key at [Google AI Studio](https://aistudio.google.com/apikey), then:

```bash
export GEMINI_API_KEY=...                                  # PowerShell: $env:GEMINI_API_KEY="..."
python -m rxparse my_rx.jpg --engine gemini                # Gemini transcribes, rules extract
python -m rxparse my_rx.jpg --engine gemini --extractor llm   # Gemini extracts too
```

Both modes run the same normalization and lexicon correction as the local pipeline, so the
evaluation compares them on equal terms. Gemini gives no word boxes or confidence scores, so
`ocr_confidence` is `null` and the demo shows no box overlay. **Privacy:** on the free tier, Google
may use what you send to improve its products. Use synthetic or redacted images only.

**API + demo page**

```bash
uvicorn api.main:app --port 8000
# open http://localhost:8000 for the demo (image, OCR boxes, highlighted entities, JSON)
curl -F "image=@samples/synthetic_rx.png" http://localhost:8000/extract
curl http://localhost:8000/health
```

**Public demo (Render, free).** `Dockerfile.public` is a slim image for the public site: Gemini
does the reading and the bot, so it has no PyTorch or EasyOCR (a few hundred MB instead of
several GB) and fits a free web service. The synthetic store is seeded at build time and the
visitor limits below are switched on. `render.yaml` describes the service.

1. Push the repo to GitHub.
2. On [render.com](https://render.com): *New → Blueprint*, pick the repo and branch. Render reads
   `render.yaml` and asks for `GEMINI_API_KEY`; paste your key there (it's stored as a secret on
   Render, never in git).
3. When the build finishes, open the service URL. Free services sleep after a period without
   visitors and take about a minute to wake.

Without `GEMINI_API_KEY` the slim app still starts, but image reading and the bot report
themselves as unavailable.

```bash
docker build -f Dockerfile.public -t prescription-reader .        # run it yourself
docker run -p 10000:10000 -e GEMINI_API_KEY=... prescription-reader   # http://localhost:10000
```

**Full image.** `Dockerfile` adds PyTorch and EasyOCR (EasyOCR fallback when there's no key, and
TrOCR / BioBERT if configured), with the same public-demo settings. Hugging Face Docker Spaces
can run it, but they now need a PRO subscription on the free CPU tier;
`python -m scripts.deploy_space --space <username>/<name>` uploads it (after `hf auth login`).

**Public-demo protections** (set in both Dockerfiles; all off when running locally):

| Guard | Setting | Value |
|---|---|---|
| Image reads per visitor per hour | `limits.extract_per_hour` | 15 |
| Bot questions per visitor per hour | `limits.ask_per_hour` | 30 |
| Saved prescriptions per visitor per hour | `limits.save_per_hour` | 5 |
| Gemini-backed requests per day, all visitors | `limits.gemini_daily_cap` | 300 |
| Patients / prescriptions in the store | `store.max_patients`, `store.max_prescriptions` | 150 / 300 |
| Visitor data cleared (back to the seeded store) | `store.reset_every_hours` | 24 |

- The Gemini key lives only on the server, as a secret on the host; the page never sees it.
- Visitors are told the limits on the page. Over a limit they get a plain message
  (HTTP 429/409), not an error page.
- Visitors are identified by IP. Behind the host's proxy the IP comes from `X-Forwarded-For`,
  using only the entry the proxy itself adds (`limits.trusted_proxy_hops`), so a visitor can't
  dodge the limits by sending a fake header. `GET /health` shows the IP the limits see: after
  deploying, check it shows your own address, not a proxy's.
- Limits are kept in memory (one worker), so they reset if the service restarts. The disk isn't
  persistent on free hosts either: a restart also rebuilds the store from the seed.
- Uploaded images are never stored. Sample buttons let visitors try the demo without uploading
  anything. On Gemini's free tier, Google may use uploads to improve its products, which is why
  the page asks for synthetic images only.

Any config value can be overridden with an environment variable, e.g.
`RXPARSE_LIMITS__ASK_PER_HOUR=10` or `RXPARSE_STORE__ALLOW_WRITES=false` for a read-only demo.

## Prescription store and query bot (M7)

Pipeline output can be saved to SQLite (`patients`, `prescriptions`, `medications`) and queried in
plain English. All patients, doctors and dates in the store are **synthetic**: the seed script
renders invented prescriptions as images, runs them through the real pipeline, and stores what the
pipeline read. No real image is ever linked to a name.

```bash
python -m scripts.seed_db                     # 20 patients, 60 prescriptions (EasyOCR, ~10 min CPU)
python -m scripts.seed_db --source text       # faster: skip rendering and OCR
python -m rxparse my_rx.png --save --patient-id 3 --date 2024-05-01   # store one result

python -m rxparse.bot "Which drugs was Anya Pillai prescribed in April 2024?"
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How many prescriptions include Amoxicillin?"}'
```

**Saving from the demo page.** After reading an image, the page shows a *Save to records* form:
pick an existing patient or create a new one, check the prescription date and doctor (filled in
from the image when the pipeline found them), and save. The new prescription gets an `Rx-N` id the
bot can answer questions about straight away. The patient's name is never read from the image;
you type it. In the public demo, saving is limited per visitor, the store has a size cap, and
visitor data is cleared every 24 hours (see the protections table above); `store.allow_writes`
turns saving off entirely. Saving changes the database the bot's
eval questions were built from, so `eval.bot_eval` will ask you to re-seed before it runs.

How the bot works:

- **Tool calling with read-only tools only.** Gemini chooses from five tools (`find_patients`,
  `list_prescriptions`, `get_prescription`, `search_medications`, `drug_counts`). Each runs one
  fixed, parameterized query; the model never writes SQL. The database is opened in SQLite's
  read-only mode, so even a buggy tool can't change it.
- **Citations.** Every answer cites the prescriptions it relies on (`[Rx-17]`). After answering,
  each cited id is checked against the ids the tools actually returned for that question; any
  that weren't are flagged as unverified.
- **No medical advice.** Questions about whether to take, stop or change a medicine, safety, side
  effects, interactions or alternatives get a fixed refusal. A keyword pre-check catches obvious
  cases without calling the model; the system prompt covers the rest. Factual questions about what
  a prescription says are still answered.
- **Evaluation.** `eval/bot_questions.jsonl` holds 40 questions (12 lookups, 8 counts, 6
  multi-step, 6 with no answer in the records, 8 medical-advice). Expected answers are computed by
  SQL from the seeded database, and scoring is deterministic (no LLM judge). Results are in the
  table above.

How to read the bot numbers: the questions come from templates over clean synthetic data (EasyOCR
read all 156 seeded medications correctly), so this measures tool use, citation and refusal
behaviour, not robustness to messy real-world questions. The weak spot is citation coverage: when
asked how many prescriptions a patient has, the model gives the right count but often cites none.
The prompt was not tuned on these 40 questions; doing so would need a separate held-out set.

## Reproducing the evaluation

Raw images and annotations are not in the repo, because prescriptions contain personal data.
Put the images in `data/raw/` and the annotation file at `data/annotations/test.jsonl`, then run:

```bash
python -m scripts.make_splits                              # seeded test split, duplicates removed
python -m scripts.build_lexicon path/to/ndc/product.txt   # optional: lexicon is committed
python -m eval.ocr_eval --engines easyocr trocr
python -m eval.ner_eval --systems rules rules+lexicon transformer
python -m eval.e2e_eval --engine easyocr --system rules+lexicon   # one row per run
python -m eval.e2e_eval --gold-text --system rules+lexicon
python -m eval.ocr_eval --engines gemini --variants light       # needs GEMINI_API_KEY
python -m eval.e2e_eval --engine gemini --system llm+lexicon    # one cached API call per image
python -m scripts.make_bot_questions                     # after seeding: 40 questions + expected answers
python -m eval.bot_eval                                    # query bot, needs GEMINI_API_KEY
python -m scripts.make_results_table                       # rewrites the tables above
```

Annotation format (one JSON object per image): the transcription of the prescription body (no
letterhead, no patient name), entities as `[label, text]` pairs in reading order, and the expected
medications. See `eval/common.py`.

**Training the transformer** (CPU works in about an hour; a Colab/Kaggle GPU takes minutes):

```bash
python -m scripts.make_synthetic --n-train 4000 --n-val 500
python -m scripts.train_ner --epochs 2
python -m scripts.train_ner --epochs 2 --push-to-hub <user>/rxparse-ner   # after huggingface-cli login
```

## Project layout

```
rxparse/            package: preprocess, ocr/, ner/, correct, normalize, pipeline, schema, config,
                    store (SQLite), bot/ (query bot)
api/                FastAPI app (also serves the demo page)
app/static/         demo page (plain HTML/JS, no build step)
eval/               OCR, NER and end-to-end evaluation
scripts/            splits, lexicon, synthetic data, training, results table, sample image,
                    store seeding, bot questions
tests/              pytest: normalization, rules, schema, config, pipeline, API
configs/            default.yaml
data/lexicon/       drug-name lexicon (public domain, FDA NDC); all other data/ is git-ignored
results/            metric JSONs (aggregate numbers only)
```

## Limitations

- **Handwriting.** Neither OCR engine reliably reads doctors' handwriting, and the extraction stages
  can't fix text the OCR never produced. This is the main reason end-to-end accuracy is low.
- **Unseen drug names.** The lexicon comes from the US FDA NDC directory, so most Indian brand names
  (and many generics as spelled in India) are missing. The rules find drugs from context
  (`Tab. X`, `X 500 mg`). The transformer was trained to do the same with invented brand names, but
  a drug written with no form or strength next to it is often missed.
- **Small, unreviewed test set.** 28 images with draft labels (see above).
- **Layout.** Lines are rebuilt from word boxes by vertical overlap. Two-column pages, tables and
  margin notes can get interleaved.
- **Scope.** No dose quantity ("1 tab", "5 ml"), no instructions such as "after food", no
  patient-name extraction (deliberately, for privacy), English only.

## Disclaimer

Portfolio/research project. Not a medical device; outputs must not be used for dispensing or
clinical decisions.
