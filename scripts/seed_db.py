"""Build the prescription store from synthetic prescriptions run through the real pipeline.

Each prescription is generated from a seed (patient, doctor, date, 1-4 medications), rendered as
an image, read by the pipeline, and the pipeline's output is stored. Patients, doctors and dates
are invented; no real image or name is used. What was actually written on each image is saved to
data/synthetic_rx/truth.jsonl, so the stored output can be checked against it.

    python -m scripts.seed_db                    # images + EasyOCR (about 10 s per image on CPU)
    python -m scripts.seed_db --source text      # skip rendering/OCR: parse the written text
    python -m scripts.seed_db --engine gemini --extractor llm   # sends synthetic images to Gemini
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta

import cv2

from rxparse.config import load_settings
from rxparse.ocr import UnavailableEngine
from rxparse.pipeline import Pipeline
from rxparse.store import add_patient, connect, init_db, save_result
from scripts.make_sample_image import render

FIRST = {
    "F": ["Asha", "Priya", "Meera", "Kavya", "Sara", "Nisha", "Fatima", "Grace", "Lakshmi", "Anya"],
    "M": ["Rohan", "Arjun", "Imran", "Vikram", "Kabir", "Daniel", "Suresh", "Arun", "Farhan"],
}
LAST = ["Verma", "Iyer", "Khan", "Nair", "Mehta", "Das", "Pillai", "Joshi", "Thomas", "Rao", "Sen"]
DOCTORS = ["Dr. N. Kapoor", "Dr. S. Menon", "Dr. A. Qureshi", "Dr. L. Fernandes", "Dr. P. Bhat"]

# drug -> (written form, strengths)
DRUGS = {
    "Paracetamol": ("Tab.", ["500 mg", "650 mg"]),
    "Amoxicillin": ("Cap.", ["250 mg", "500 mg"]),
    "Azithromycin": ("Tab.", ["250 mg", "500 mg"]),
    "Cetirizine": ("Tab.", ["10 mg"]),
    "Pantoprazole": ("Tab.", ["40 mg"]),
    "Omeprazole": ("Cap.", ["20 mg"]),
    "Metformin": ("Tab.", ["500 mg", "1000 mg"]),
    "Amlodipine": ("Tab.", ["5 mg", "10 mg"]),
    "Atorvastatin": ("Tab.", ["10 mg", "20 mg"]),
    "Ibuprofen": ("Tab.", ["400 mg"]),
    "Ambroxol": ("Syp.", ["15 mg/5 ml"]),
    "Montelukast": ("Tab.", ["10 mg"]),
    "Losartan": ("Tab.", ["50 mg"]),
    "Doxycycline": ("Cap.", ["100 mg"]),
    "Ciprofloxacin": ("Tab.", ["500 mg"]),
    "Metronidazole": ("Tab.", ["400 mg"]),
    "Ondansetron": ("Tab.", ["4 mg"]),
    "Domperidone": ("Tab.", ["10 mg"]),
    "Prednisolone": ("Tab.", ["5 mg", "10 mg"]),
    "Cefixime": ("Tab.", ["200 mg"]),
    "Telmisartan": ("Tab.", ["40 mg"]),
    "Fluconazole": ("Tab.", ["150 mg"]),
}
FREQUENCIES = ["1-0-1", "1-1-1", "0-0-1", "1-0-0", "OD", "BD", "TDS", "HS", "SOS"]
DURATIONS = ["x 3 days", "x 5 days", "x 7 days", "x 10 days", "x 1 month", None]


def make_patients(rng: random.Random, n: int) -> list[dict]:
    patients, seen = [], set()
    while len(patients) < n:
        sex = rng.choice("FM")
        name = f"{rng.choice(FIRST[sex])} {rng.choice(LAST)}"
        if name in seen:
            continue
        seen.add(name)
        dob = date(1950, 1, 1) + timedelta(days=rng.randrange(365 * 65))
        patients.append({"name": name, "date_of_birth": dob.isoformat(), "sex": sex})
    return patients


def make_prescription(rng: random.Random) -> dict:
    day = date(2024, 1, 1) + timedelta(days=rng.randrange(366))
    meds = []
    for drug in rng.sample(sorted(DRUGS), rng.randint(1, 4)):
        form, strengths = DRUGS[drug]
        meds.append(
            {
                "drug": drug,
                "form": form,
                "strength": rng.choice(strengths),
                "frequency": rng.choice(FREQUENCIES),
                "duration": rng.choice(DURATIONS),
            }
        )
    return {"doctor": rng.choice(DOCTORS), "date": day.isoformat(), "medications": meds}


def body_lines(rx: dict) -> list[str]:
    d = date.fromisoformat(rx["date"])
    lines = [f"Date: {d:%d/%m/%Y}", "Rx"]
    for i, m in enumerate(rx["medications"], 1):
        parts = [f"{i}.", m["form"], m["drug"], m["strength"], m["frequency"], m["duration"]]
        lines.append(" ".join(p for p in parts if p))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-patients", type=int, default=20)
    parser.add_argument("--n-prescriptions", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source", choices=["images", "text"], default="images")
    parser.add_argument("--engine", help="OCR engine (default: from config)")
    parser.add_argument("--extractor", help="Extractor (default: from config)")
    args = parser.parse_args()

    settings = load_settings()
    if args.engine:
        settings.ocr.engine = args.engine
    if args.extractor:
        settings.ner.extractor = args.extractor
    # Text mode needs no OCR engine (and no model downloads or API key).
    engine = UnavailableEngine("text mode") if args.source == "text" else None
    pipeline = Pipeline(settings, engine=engine)

    db_path = settings.paths.db_path
    db_path.unlink(missing_ok=True)  # generated file: always rebuilt from the seed
    conn = connect(db_path)
    init_db(conn)
    out_dir = settings.paths.data_dir / "synthetic_rx"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    patient_ids = [add_patient(conn, **p) for p in make_patients(rng, args.n_patients)]
    # Uneven visits: some patients have many prescriptions, a few have none.
    weights = [rng.choice([0, 1, 1, 2, 3, 5]) for _ in patient_ids]
    truth = []
    for i in range(args.n_prescriptions):
        rx = make_prescription(rng)
        patient_id = rng.choices(patient_ids, weights)[0]
        body = body_lines(rx)
        image_name = f"rx_{i + 1:03d}.png"
        if args.source == "images":
            header = ["SAMPLE CLINIC (synthetic example)", rx["doctor"]]
            image = render(header, body, seed=args.seed * 1000 + i)
            cv2.imwrite(str(out_dir / image_name), image)
            result = pipeline.run(image)
            engine = settings.ocr.engine
        else:
            result, _ = pipeline.parse_text("\n".join(body))
            engine, image_name = None, None
        rx_id = save_result(
            conn,
            result,
            patient_id=patient_id,
            prescribed_on=rx["date"],
            doctor=rx["doctor"],
            source_image=image_name,
            ocr_engine=engine,
            extractor=settings.ner.extractor,
        )
        truth.append({"prescription_id": rx_id, "patient_id": patient_id, **rx})
        drugs = ", ".join(m.drug for m in result.medications) or "(none read)"
        print(f"Rx-{rx_id:<3} patient {patient_id:<3} {rx['date']}  {drugs}")

    (out_dir / "truth.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in truth), encoding="utf-8"
    )
    print(f"-> {db_path}  ({len(patient_ids)} patients, {len(truth)} prescriptions)")


if __name__ == "__main__":
    main()
