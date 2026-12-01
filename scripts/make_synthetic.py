"""Generate synthetic prescription text with entity labels, for training the transformer NER.

Real labeled prescriptions are too few to train on, so the model learns from generated text and is
tested on the real hand-labeled images. Generation is template-based:
- drug names: the lexicon (generic + brand) plus invented brand-style names, so the model has to
  rely on context rather than memorising a list
- Indian and Western dosing conventions: 1-0-1, BD/TDS, q8h, x 5 days, 5/7, Tab./Cap./Syp./Inj.
- distractor lines: dates, complaints, vitals, lab values, advice
- OCR-style noise on a fraction of examples (o/0, l/1, rn/m swaps, dropped spaces, case changes)

    python -m scripts.make_synthetic --n-train 4000 --n-val 500
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rxparse.config import load_settings
from rxparse.correct import Lexicon

FORMS = {
    "tablet": ["Tab.", "Tab", "TAB", "T.", "Tablet", "tab"],
    "capsule": ["Cap.", "Cap", "CAP", "C.", "Capsule", "cap"],
    "syrup": ["Syp.", "Syp", "Syr.", "SYP", "Syrup"],
    "injection": ["Inj.", "Inj", "INJ", "Injection"],
    "ointment": ["Oint.", "Oint", "Ointment"],
    "drops": ["Drops", "Drop", "drops"],
    "cream": ["Cream"],
    "gel": ["Gel"],
}
UNITS = ["mg", "mg", "mg", "mcg", "g", "ml", "IU", "%", "MG"]
STRENGTH_VALUES = [
    "5",
    "10",
    "20",
    "25",
    "40",
    "50",
    "75",
    "100",
    "150",
    "200",
    "250",
    "300",
    "400",
    "500",
    "625",
    "650",
    "1000",
    "0.5",
    "0.25",
    "2.5",
    "1",
    "2",
    "4",
    "8",
]
FREQUENCIES = [
    "1-0-1",
    "1-1-1",
    "0-0-1",
    "1-0-0",
    "0-1-0",
    "1-1-1-1",
    "1/2-0-1/2",
    "1 - 0 - 1",
    "1-0-1",
    "OD",
    "BD",
    "TDS",
    "QID",
    "HS",
    "SOS",
    "BID",
    "TID",
    "QD",
    "PRN",
    "STAT",
    "od",
    "bd",
    "tds",
    "once daily",
    "twice daily",
    "thrice daily",
    "twice a day",
    "once a day",
    "q8h",
    "q6h",
    "q12h",
    "every 8 hours",
    "every 6 hours",
    "3 times a day",
    "2 times a day",
    "1 dd 1",
]
DURATIONS = [
    "x 5 days",
    "x 3 days",
    "x 7 days",
    "x 10 days",
    "x5d",
    "x 2 wks",
    "for 5 days",
    "for 1 week",
    "for 2 weeks",
    "x 1 month",
    "x 3 months",
    "5/7",
    "7/7",
    "3/7",
    "2/52",
    "for 14 days",
    "x 15 days",
    "5 days",
    "1 month",
    "x 30 days",
]
ROUTES = ["PO", "IV", "IM", "SC", "orally", "by mouth", "p.o.", "topically", "SL"]
DISTRACTORS = [
    "Rx",
    "Adv:",
    "Advice:",
    "Plan:",
    "Sig:",
    "Date: {date}",
    "{date}",
    "C/O fever x 3 days",
    "C/O cough and cold",
    "C/O headache",
    "BP 130/80 mmHg",
    "Pulse 84/min",
    "Wt 62 kg",
    "Hb 9.8 g/dl",
    "TLC 11000",
    "Review after 1 week",
    "Review SOS",
    "Avoid oily food",
    "Plenty of oral fluids",
    "Diagnosis: URTI",
    "K/C/O DM, HTN",
    "Follow up after 5 days",
    "CBC, LFT, KFT",
    "Age: {age} yrs",
    "Dr. {doctor}",
    "Signature",
    "Refill 0 1 2 3",
    "Dispense #30",
    "Steam inhalation",
    "Gargles with warm saline",
    "Bed rest for 2 days",
]
DOCTOR_NAMES = ["A. Kumar", "S. Rao", "P. Mehta", "R. Singh", "J. Smith", "M. Khan", "L. Brown"]
SYLLABLES_A = [
    "Pan",
    "Dol",
    "Azi",
    "Cef",
    "Mon",
    "Lev",
    "Ome",
    "Ran",
    "Ond",
    "Dex",
    "Cal",
    "Neu",
    "Vit",
    "Zer",
    "Ami",
    "Ato",
    "Glu",
    "Met",
    "Telm",
    "Rosu",
    "Clo",
    "Fex",
]
SYLLABLES_B = ["o", "a", "i", "e", "ro", "ra", "ri", "to", "ta", "ze", "li", "va", "ne"]
SYLLABLES_C = [
    "cid",
    "mox",
    "zole",
    "pril",
    "tac",
    "dem",
    "sone",
    "fen",
    "kind",
    "zid",
    "flam",
    "cal",
    "max",
    "gard",
    "pod",
    "lin",
    "vir",
    "cin",
    "sal",
    "dil",
    "fast",
    "ex",
]


class Builder:
    """Accumulates text and records entity spans as pieces are appended."""

    def __init__(self) -> None:
        self.text = ""
        self.entities: list[list] = []

    def add(self, piece: str, label: str | None = None) -> None:
        if label:
            self.entities.append([len(self.text), len(self.text) + len(piece), label])
        self.text += piece


def invented_brand(rng: random.Random) -> str:
    name = rng.choice(SYLLABLES_A) + rng.choice(SYLLABLES_B) + rng.choice(SYLLABLES_C)
    suffix = rng.choice(["", "", "", " Plus", " DSR", " SR", " Forte", " MR", " LS", " 500"])
    return name + suffix


def drug_name(rng: random.Random, lexicon_names: list[str]) -> str:
    if rng.random() < 0.45:
        return invented_brand(rng)
    name = rng.choice(lexicon_names)
    style = rng.random()
    return name.upper() if style < 0.2 else name.title() if style < 0.8 else name


def medication_line(b: Builder, rng: random.Random, lexicon_names: list[str]) -> None:
    form = rng.choice(list(FORMS))
    has_form = rng.random() < 0.75
    if rng.random() < 0.3:
        b.add(rng.choice(["1. ", "2) ", "- ", "-> ", "* ", "(1) "]))
    if has_form:
        b.add(rng.choice(FORMS[form]), "FORM")
        b.add(" ")
    b.add(drug_name(rng, lexicon_names), "DRUG")
    parts = []
    if rng.random() < 0.8:
        value, unit = rng.choice(STRENGTH_VALUES), rng.choice(UNITS)
        sep = rng.choice(["", " ", " "])
        strength = f"{value}{sep}{unit}"
        if form == "syrup" and rng.random() < 0.5:
            strength += rng.choice(["/5ml", "/5 ml", " /5ml"])
        parts.append(("STRENGTH", strength))
    if rng.random() < 0.15:
        parts.append(("ROUTE", rng.choice(ROUTES)))
    if rng.random() < 0.85:
        parts.append(("FREQUENCY", rng.choice(FREQUENCIES)))
    if rng.random() < 0.6:
        parts.append(("DURATION", rng.choice(DURATIONS)))
    if rng.random() < 0.15:
        parts.append((None, rng.choice(["after food", "before food", "AF", "BF", "with milk"])))
    # Strength stays next to the drug; the rest may wrap onto a continuation line.
    wrap_at = rng.randint(1, len(parts)) if parts and rng.random() < 0.3 else None
    for i, (label, piece) in enumerate(parts):
        b.add(
            "\n" + " " * rng.randint(0, 6) if i == wrap_at else rng.choice([" ", " ", "  ", " - "])
        )
        b.add(piece, label)
    b.add("\n")


def distractor(rng: random.Random) -> str:
    year = rng.choice(["21", "2022", "19", "2023"])
    return rng.choice(DISTRACTORS).format(
        date=f"{rng.randint(1, 28)}/{rng.randint(1, 12)}/{year}",
        age=rng.randint(2, 85),
        doctor=rng.choice(DOCTOR_NAMES),
    )


_OCR_SWAPS = [
    ("o", "0"),
    ("O", "0"),
    ("l", "1"),
    ("I", "l"),
    ("rn", "m"),
    ("m", "rn"),
    ("e", "c"),
    ("a", "o"),
    ("S", "5"),
    ("g", "q"),
    ("i", "j"),
    ("t", "f"),
]


def add_ocr_noise(text: str, entities: list[list], rng: random.Random, rate: float = 0.03):
    """Character-level substitutions/deletions that keep entity offsets valid."""
    out, mapping = [], []
    i = 0
    while i < len(text):
        ch = text[i]
        r = rng.random()
        if ch != "\n" and r < rate:
            for src, dst in rng.sample(_OCR_SWAPS, len(_OCR_SWAPS)):
                if text.startswith(src, i):
                    for k, c in enumerate(dst):
                        out.append(c)
                        mapping.append(i + min(k, len(src) - 1))
                    i += len(src)
                    break
            else:
                if ch == " " and r < rate / 2:  # dropped space
                    i += 1
                    continue
                out.append(ch.swapcase() if ch.isalpha() else ch)
                mapping.append(i)
                i += 1
            continue
        out.append(ch)
        mapping.append(i)
        i += 1
    new_text = "".join(out)
    new_entities = []
    for start, end, label in entities:
        idx = [j for j, m in enumerate(mapping) if start <= m < end]
        if idx:
            new_entities.append([idx[0], idx[-1] + 1, label])
    return new_text, new_entities


def example(rng: random.Random, lexicon_names: list[str]) -> dict:
    b = Builder()
    for _ in range(rng.randint(0, 3)):
        b.add(distractor(rng) + "\n")
    if rng.random() < 0.5:
        b.add(rng.choice(["Rx\n", "Adv:\n", "R/\n", "Rx:\n"]))
    for _ in range(rng.randint(1, 5)):
        medication_line(b, rng, lexicon_names)
        if rng.random() < 0.15:
            b.add(distractor(rng) + "\n")
    for _ in range(rng.randint(0, 2)):
        b.add(distractor(rng) + "\n")
    text, entities = b.text.rstrip("\n"), b.entities
    if rng.random() < 0.5:
        text, entities = add_ocr_noise(text, entities, rng)
    return {"text": text, "entities": entities}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-train", type=int, default=4000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    settings = load_settings()
    names = [n for n in Lexicon.load(settings.correction.lexicon_path).names if len(n) <= 30]
    rng = random.Random(args.seed)
    rng.shuffle(names)
    # Disjoint drug vocabularies for train and val, so val measures generalisation to new names.
    split = int(len(names) * 0.85)
    out_dir = Path(settings.paths.data_dir) / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, n, vocab in [
        ("train", args.n_train, names[:split]),
        ("val", args.n_val, names[split:]),
    ]:
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for _ in range(n):
                f.write(json.dumps(example(rng, vocab)) + "\n")
        print(f"{n} examples -> {path}")


if __name__ == "__main__":
    main()
