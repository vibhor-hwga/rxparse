"""Build the drug-name lexicon from the FDA National Drug Code (NDC) product file.

Source (public domain): https://www.accessdata.fda.gov/cder/ndctext.zip -> product.txt

    python -m scripts.build_lexicon path/to/product.txt

Writes one lowercase name per line to data/lexicon/drugs.txt: active ingredients, generic names
and brand names. The NDC list is US-centric, so a few international (INN/BAN) synonyms are added
and Indian brand names are mostly absent; that limitation is reported in the README.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

from rxparse.config import load_settings

KEEP_TYPES = {"HUMAN PRESCRIPTION DRUG", "HUMAN OTC DRUG"}

# International names that the US list spells differently.
INTERNATIONAL_SYNONYMS = [
    "paracetamol", "salbutamol", "adrenaline", "noradrenaline", "frusemide", "glibenclamide",
    "lignocaine", "amoxycillin", "cephalexin", "rifampicin", "thyroxine", "levothyroxine",
    "bendrofluazide", "chlorpheniramine", "dothiepin", "oxpentifylline", "phenobarbitone",
    "isoprenaline", "mesalazine", "sodium cromoglycate", "beclomethasone", "ciclosporin",
    "ondansetron", "pantoprazole", "rabeprazole", "domperidone", "levocetirizine", "aceclofenac",
    "nimesulide", "serratiopeptidase", "drotaverine", "racecadotril", "ofloxacin", "ornidazole",
    "cefixime", "cefpodoxime", "cefuroxime", "deflazacort", "montelukast", "ambroxol",
]  # fmt: skip

# Brand names that are ordinary words would match normal sentences ("Clear", "Relief").
GENERIC_WORDS = {
    "allergy", "relief", "pain", "cold", "cough", "sleep", "night", "day", "clear", "care",
    "health", "plus", "max", "extra", "strength", "formula", "original", "regular", "advanced",
    "sinus", "flu", "multi", "symptom", "children", "childrens", "infant", "infants", "adult",
    "junior", "baby", "kids", "complete", "daily", "repair", "protect", "protection", "therapy",
    "skin", "hand", "face", "body", "lotion", "cream", "gel", "spray", "wash", "soap", "oil",
    "water", "aqua", "first", "aid", "good", "neighbor", "pharmacy", "equate", "family", "wellness",
    "natural", "fresh", "cool", "warm", "hot", "ice", "mint", "lemon", "cherry", "orange", "honey",
    "sport", "active", "ultra", "light", "dry", "eye", "eyes", "nasal", "oral", "rapid", "fast",
    "and", "with", "for", "the", "of", "in", "to", "a", "an", "or", "medicated", "tablets",
    "tablet", "capsules", "capsule", "solution", "suspension", "injection", "syrup", "drops",
    "ointment",
}  # fmt: skip

_CLEAN = re.compile(r"[^a-z0-9\- ]+")


def clean(name: str) -> str:
    name = _CLEAN.sub(" ", name.lower())
    return re.sub(r"\s+", " ", name).strip()


def usable(name: str, brand: bool) -> bool:
    if len(name) < 4 or not re.search(r"[a-z]{3}", name) or re.search(r"\d", name):
        return False
    words = name.split()
    if len(words) > 3 or name in GENERIC_WORDS:
        return False
    if brand and (len(words) > 2 or all(w in GENERIC_WORDS for w in words)):
        return False
    return not any(w in GENERIC_WORDS for w in words[:1]) if brand else True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product_file", type=Path)
    args = parser.parse_args()

    csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)
    names: set[str] = set(INTERNATIONAL_SYNONYMS)
    with args.product_file.open(encoding="latin-1", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if (
                row["PRODUCTTYPENAME"] not in KEEP_TYPES
                or "HOMEOPATHIC" in row["MARKETINGCATEGORYNAME"].upper()
            ):
                continue
            prescription = row["PRODUCTTYPENAME"] == "HUMAN PRESCRIPTION DRUG"
            for part in re.split(r";|,| and ", row["SUBSTANCENAME"] or ""):
                if usable(n := clean(part), brand=False):
                    names.add(n)
            for part in re.split(r",| and ", row["NONPROPRIETARYNAME"] or ""):
                if usable(n := clean(part), brand=False):
                    names.add(n)
            # OTC brand names are mostly store brands and marketing phrases; skip them.
            if prescription and usable(n := clean(row["PROPRIETARYNAME"] or ""), brand=True):
                names.add(n)

    out = load_settings().correction.lexicon_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(sorted(names)) + "\n", encoding="utf-8")
    print(f"{len(names)} names -> {out}")


if __name__ == "__main__":
    main()
