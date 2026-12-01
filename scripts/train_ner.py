"""Fine-tune BioBERT for prescription token classification on the synthetic data.

    python -m scripts.make_synthetic
    python -m scripts.train_ner --epochs 2                       # CPU: ~20-40 min
    python -m scripts.train_ner --push-to-hub <user>/rxparse-ner # after `huggingface-cli login`

Labels: BIO over DRUG, STRENGTH, FORM, FREQUENCY, DURATION, ROUTE, on the same word tokenization
the evaluation uses (rxparse.ner.bio.tokenize). Validation uses drug names unseen in training.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from seqeval.metrics import classification_report, f1_score

from rxparse.config import load_settings
from rxparse.ner.base import LABELS, Entity
from rxparse.ner.bio import entities_to_bio, tokenize

TAGS = ["O"] + [f"{p}-{label}" for label in LABELS for p in ("B", "I")]
TAG2ID = {t: i for i, t in enumerate(TAGS)}


def load_examples(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines()[:limit]:
        row = json.loads(line)
        tokens = tokenize(row["text"])
        ents = [Entity(lb, s, e, row["text"][s:e]) for s, e, lb in row["entities"]]
        rows.append({"words": [t.text for t in tokens], "tags": entities_to_bio(tokens, ents)})
    return rows


def encode(rows: list[dict], tokenizer, max_length: int) -> list[dict]:
    """Tokenize into subwords; label the first subword of each word, ignore the rest (-100)."""
    encoded = []
    for row in rows:
        enc = tokenizer(
            row["words"], is_split_into_words=True, truncation=True, max_length=max_length
        )
        labels, previous = [], None
        for word_id in enc.word_ids():
            if word_id is None or word_id == previous:
                labels.append(-100)
            else:
                labels.append(TAG2ID[row["tags"][word_id]])
            previous = word_id
        enc["labels"] = labels
        encoded.append(dict(enc))
    return encoded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="dmis-lab/biobert-base-cased-v1.2")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--limit", type=int, default=None, help="Use only N train examples")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out", default=None, help="Output dir (default: ner.model_id)")
    parser.add_argument("--push-to-hub", default=None, metavar="REPO_ID")
    args = parser.parse_args()

    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    settings = load_settings()
    out_dir = Path(args.out or settings.ner.model_id)
    data_dir = Path(settings.paths.data_dir) / "synthetic"

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    train = encode(load_examples(data_dir / "train.jsonl", args.limit), tokenizer, args.max_length)
    val_rows = load_examples(data_dir / "val.jsonl")
    val = encode(val_rows, tokenizer, args.max_length)

    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model,
        num_labels=len(TAGS),
        id2label=dict(enumerate(TAGS)),
        label2id=TAG2ID,
    )

    def compute_metrics(pred):
        logits, labels = pred
        ids = np.argmax(logits, axis=-1)
        y_true, y_pred = [], []
        for p_row, l_row in zip(ids, labels, strict=True):
            keep = l_row != -100
            y_true.append([TAGS[i] for i in l_row[keep]])
            y_pred.append([TAGS[i] for i in p_row[keep]])
        return {"f1": f1_score(y_true, y_pred)}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out_dir / "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=32,
            learning_rate=args.lr,
            weight_decay=0.01,
            warmup_steps=max(1, int(0.1 * args.epochs * math.ceil(len(train) / args.batch_size))),
            eval_strategy="epoch",
            save_strategy="no",
            logging_steps=25,
            report_to=[],
            seed=args.seed,
        ),
        train_dataset=train,
        eval_dataset=val,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    pred = trainer.predict(val)
    ids = np.argmax(pred.predictions, axis=-1)
    y_true, y_pred = [], []
    for p_row, l_row in zip(ids, pred.label_ids, strict=True):
        keep = l_row != -100
        y_true.append([TAGS[i] for i in l_row[keep]])
        y_pred.append([TAGS[i] for i in p_row[keep]])
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    summary = {
        "base_model": args.base_model,
        "train_examples": len(train),
        "epochs": args.epochs,
        "synthetic_val": {
            k: {m: round(float(v), 4) for m, v in s.items()} for k, s in report.items()
        },
    }
    results = Path(settings.paths.results_dir) / "ner_train.json"
    results.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"synthetic val micro F1 {report['micro avg']['f1-score']:.3f} -> {out_dir}")

    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)
        print(f"pushed to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
