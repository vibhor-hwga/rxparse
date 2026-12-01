"""SQLite store for pipeline output: patients, prescriptions, medications.

Patient names and dates are synthetic (see scripts/seed_db.py); real prescription images are never
linked to a name. The database file is git-ignored.

    conn = connect("data/rxparse.db")
    init_db(conn)
    pid = add_patient(conn, "Asha Verma", "1988-04-02", "F")
    rx_id = save_result(conn, result, patient_id=pid, prescribed_on="2024-03-12")

`connect(path, read_only=True)` opens the file in SQLite's read-only mode, which the query bot uses:
any write fails at the database level, whatever the calling code does.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

from rxparse.schema import ExtractionResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    id            INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    date_of_birth TEXT,             -- ISO date
    sex           TEXT CHECK (sex IN ('F', 'M', 'X'))
);
CREATE TABLE IF NOT EXISTS prescriptions (
    id             INTEGER PRIMARY KEY,
    patient_id     INTEGER NOT NULL REFERENCES patients(id),
    doctor         TEXT,
    prescribed_on  TEXT NOT NULL,   -- ISO date
    source_image   TEXT,            -- file name only
    ocr_engine     TEXT,
    extractor      TEXT,
    ocr_confidence REAL,
    raw_text       TEXT,
    created_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS medications (
    id                   INTEGER PRIMARY KEY,
    prescription_id      INTEGER NOT NULL REFERENCES prescriptions(id),
    position             INTEGER NOT NULL,  -- order on the prescription, from 1
    drug                 TEXT NOT NULL,
    drug_raw_ocr         TEXT,
    match_score          REAL,
    strength             TEXT,
    form                 TEXT,
    frequency            TEXT,
    frequency_normalized TEXT,
    duration             TEXT,
    route                TEXT
);
CREATE INDEX IF NOT EXISTS idx_rx_patient ON prescriptions(patient_id);
CREATE INDEX IF NOT EXISTS idx_rx_date ON prescriptions(prescribed_on);
CREATE INDEX IF NOT EXISTS idx_med_rx ON medications(prescription_id);
CREATE INDEX IF NOT EXISTS idx_med_drug ON medications(drug COLLATE NOCASE);
"""

MED_COLUMNS = (
    "drug",
    "drug_raw_ocr",
    "match_score",
    "strength",
    "form",
    "frequency",
    "frequency_normalized",
    "duration",
    "route",
)


def connect(path: str | Path, read_only: bool = False) -> sqlite3.Connection:
    path = Path(path)
    if read_only:
        if not path.exists():
            raise FileNotFoundError(f"No prescription database at {path}; run scripts.seed_db")
        # Read-only, so sharing it across the API's worker threads is safe.
        conn = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False
        )
        conn.execute("PRAGMA query_only = ON")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def add_patient(
    conn: sqlite3.Connection, name: str, date_of_birth: str | None = None, sex: str | None = None
) -> int:
    cur = conn.execute(
        "INSERT INTO patients (name, date_of_birth, sex) VALUES (?, ?, ?)",
        (name, date_of_birth, sex),
    )
    conn.commit()
    return int(cur.lastrowid)


def save_result(
    conn: sqlite3.Connection,
    result: ExtractionResult,
    *,
    patient_id: int,
    prescribed_on: str,
    doctor: str | None = None,
    source_image: str | None = None,
    ocr_engine: str | None = None,
    extractor: str | None = None,
) -> int:
    """Store one pipeline result and its medications; return the prescription id."""
    with conn:  # one transaction
        cur = conn.execute(
            "INSERT INTO prescriptions (patient_id, doctor, prescribed_on, source_image, "
            "ocr_engine, extractor, ocr_confidence, raw_text, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                patient_id,
                doctor or result.doctor,
                prescribed_on,
                Path(source_image).name if source_image else None,
                ocr_engine,
                extractor,
                result.ocr_confidence,
                result.raw_text,
                datetime.now(UTC).isoformat(timespec="seconds"),
            ),
        )
        rx_id = int(cur.lastrowid)
        conn.executemany(
            f"INSERT INTO medications (prescription_id, position, {', '.join(MED_COLUMNS)}) "
            f"VALUES (?, ?, {', '.join('?' * len(MED_COLUMNS))})",
            [
                (rx_id, i, *(getattr(m, c) for c in MED_COLUMNS))
                for i, m in enumerate(result.medications, 1)
            ],
        )
    return rx_id


def rx_label(prescription_id: int) -> str:
    """How prescriptions are cited: Rx-17."""
    return f"Rx-{prescription_id}"


def list_patients(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT p.id, p.name, p.date_of_birth, p.sex, COUNT(r.id) AS n_prescriptions "
        "FROM patients p LEFT JOIN prescriptions r ON r.patient_id = p.id "
        "GROUP BY p.id ORDER BY p.name"
    ).fetchall()
    return [dict(r) for r in rows]


_DMY = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2}|\d{4})\s*$")
_ISO = re.compile(r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})\s*$")


def parse_rx_date(text: str | None) -> str | None:
    """A date as written on a prescription -> ISO, or None.

    Numeric dates are read day first ("12/03/2024" is 12 March), the Indian and British
    convention this project targets. Anything that isn't a valid date gives None.
    """
    if not text:
        return None
    if m := _ISO.match(text):
        y, mo, d = (int(g) for g in m.groups())
    elif m := _DMY.match(text):
        d, mo, y = (int(g) for g in m.groups())
        y += 2000 if y < 100 else 0
    else:
        return None
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


TABLES = ("patients", "prescriptions", "medications")


def max_ids(conn: sqlite3.Connection) -> dict[str, int]:
    """Highest id per table: a baseline to reset back to (see reset_to)."""
    return {t: conn.execute(f"SELECT COALESCE(MAX(id), 0) FROM {t}").fetchone()[0] for t in TABLES}


def counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}


def reset_to(conn: sqlite3.Connection, baseline: dict[str, int]) -> int:
    """Delete every row added after `baseline` (from max_ids). Returns prescriptions removed."""
    with conn:
        conn.execute(
            "DELETE FROM medications WHERE id > ? OR prescription_id > ?",
            (baseline["medications"], baseline["prescriptions"]),
        )
        n = conn.execute(
            "DELETE FROM prescriptions WHERE id > ? OR patient_id > ?",
            (baseline["prescriptions"], baseline["patients"]),
        ).rowcount
        conn.execute("DELETE FROM patients WHERE id > ?", (baseline["patients"],))
    return n
