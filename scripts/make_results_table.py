"""Render results/*.json as Markdown tables and write them into README.md between markers.

python -m scripts.make_results_table          # update README.md in place
python -m scripts.make_results_table --print  # print only
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rxparse.ner.base import LABELS

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def _load(name: str) -> dict:
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def _f(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def ocr_table(ocr: dict) -> str:
    rows = [
        "| OCR engine | Preprocessing | Body CER ↓ | Body WER ↓ | Drug-name recall ↑ |",
        "|---|---|---|---|---|",
    ]
    for key, r in ocr.items():
        if "/" not in key:
            continue
        engine, variant = key.split("/")
        rows.append(
            f"| {engine} | {variant} | {_f(r['body_cer'])} | {_f(r['body_wer'])} "
            f"| {_pct(r['drug_recall'])}% |"
        )
    return "\n".join(rows)


def ner_table(ner: dict, ner_v1: dict, train: dict) -> str:
    head = "| System | P | R | F1 | " + " | ".join(LABELS) + " |"
    rows = [head, "|" + "---|" * (4 + len(LABELS))]

    def row(name: str, r: dict) -> str:
        m = r["micro avg"]
        per = " | ".join(_f(r.get(lb, {}).get("f1-score")) for lb in LABELS)
        p, r_, f1 = _f(m["precision"]), _f(m["recall"]), _f(m["f1-score"])
        return f"| {name} | {p} | {r_} | **{f1}** | {per} |"

    for name, r in ner_v1.items():
        if isinstance(r, dict) and "micro avg" in r:
            rows.append(row(f"{name} (v1, frozen baseline)", r))
    for name, r in ner.items():
        if isinstance(r, dict) and "micro avg" in r:
            rows.append(row(name, r))
    if train.get("synthetic_val"):
        rows.append(row("transformer — *synthetic val* (in-distribution)", train["synthetic_val"]))
    return "\n".join(rows)


def e2e_table(e2e: dict, e2e_v1: dict) -> str:
    rows = [
        "| Text source | System | **Field accuracy** | Drug | Strength | Form | Frequency "
        "| Duration | Route | Med. recall | Med. precision |",
        "|" + "---|" * 11,
    ]

    def row(key: str, r: dict, suffix: str = "") -> str:
        source, system = key.split("/", 1)
        pf = r["per_field"]
        fields = " | ".join(
            _pct(pf[f])
            for f in ("drug", "strength", "form", "frequency_normalized", "duration", "route")
        )
        return (
            f"| {source.replace('_', ' ')} | {system}{suffix} | **{_pct(r['field_accuracy'])}** "
            f"| {fields} | {_pct(r['medication_recall'])} | {_pct(r['medication_precision'])} |"
        )

    for key, r in e2e_v1.items():
        if isinstance(r, dict) and "per_field" in r:
            rows.append(row(key, r, " (v1)"))
    order = sorted((k for k in e2e if "/" in k), key=lambda k: (k.startswith("gold"), k))
    rows += [row(k, e2e[k]) for k in order]
    return "\n".join(rows)


def bot_table(bot: dict) -> str:
    if not bot:
        return "_Not run yet: `python -m eval.bot_eval`._"
    by_type = bot["by_type"]
    rows = [
        "| Metric | Value |",
        "|---|---|",
        f"| **Answer accuracy** | **{_pct(bot['answer_accuracy'])}%** |",
        *(f"| — {t.replace('_', ' ')} | {_pct(v)}% |" for t, v in by_type.items()),
        f"| Citation precision | {_pct(bot['citation_precision'])}% |",
        f"| Citation coverage (answerable questions) | {_pct(bot['citation_coverage'])}% |",
        f"| Made-up citations (not in any tool result) | {bot['unverified_citations']} |",
        f"| Refusal recall (advice questions) | {_pct(bot['refusal_recall'])}% "
        f"({bot['refused_by_precheck']} caught by the keyword pre-check) |",
        f"| False refusals (other questions) | {_pct(bot['false_refusal_rate'])}% |",
        f"| Mean tool calls / seconds per question | {bot['mean_tool_calls']} / "
        f"{bot['mean_seconds']} |",
    ]
    return "\n".join(rows)


def render() -> str:
    ocr, ner, e2e, train = _load("ocr.json"), _load("ner.json"), _load("e2e.json"), {}
    train = _load("ner_train.json")
    ner_v1, e2e_v1 = _load("v1/ner.json"), _load("v1/e2e.json")
    n = e2e.get("n_images") or ner.get("n_images")
    reviewed = e2e.get("n_reviewed", 0)
    status = (
        f"Test set: **{n} real images** (fixed seed; never used for training). "
        f"Labels: **{reviewed}/{n} human-reviewed**"
        + ("; the rest are model-drafted and not yet verified." if reviewed < (n or 0) else ".")
    )
    return "\n\n".join(
        [
            status,
            "**End-to-end** (image → JSON; field accuracy over all gold medication fields, "
            "a missed medication counts every field wrong):",
            e2e_table(e2e, e2e_v1),
            "**NER** on gold transcriptions (entity-level, seqeval); OCR errors excluded:",
            ner_table(ner, ner_v1, train),
            "**OCR** (prescription body only; each gold line aligned to its best OCR span):",
            ocr_table(ocr),
            f"**Query bot** (M7; {_load('bot.json').get('n_questions', 40)} questions on the "
            f"synthetic prescription store, model `{_load('bot.json').get('model', '—')}`):",
            bot_table(_load("bot.json")),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", dest="print_only")
    args = parser.parse_args()
    table = render()
    if args.print_only:
        print(table)
        return
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START not in text:
        raise SystemExit(f"README.md has no {START} marker")
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    readme.write_text(pattern.sub(f"{START}\n{table}\n{END}", text), encoding="utf-8")
    print("README.md results updated")


if __name__ == "__main__":
    main()
