"""Read-only tools the query bot can call. Each runs one fixed, parameterized query.

The model never writes SQL; it only chooses a tool and its arguments. The connection is opened
read-only (rxparse.store.connect), so a write would fail even if a tool had a bug. Every result
that refers to a prescription carries its citation label ("Rx-17").
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rxparse.store import rx_label

MAX_ROWS = 50
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RX_ID = re.compile(r"^(?:rx-?)?(\d+)$", re.I)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema for the arguments
    fn: Callable[..., Any]


def _date(value: str | None, field: str) -> str | None:
    if value in (None, ""):
        return None
    if not _DATE.match(value):
        raise ValueError(f"{field} must be YYYY-MM-DD, got {value!r}")
    return value


def _rx_id(value: int | str) -> int:
    m = _RX_ID.match(str(value).strip())
    if not m:
        raise ValueError(f"Not a prescription id: {value!r} (expected e.g. 17 or 'Rx-17')")
    return int(m.group(1))


def _meds(conn: sqlite3.Connection, rx_ids: list[int]) -> dict[int, list[dict]]:
    if not rx_ids:
        return {}
    rows = conn.execute(
        f"SELECT prescription_id, drug, strength, form, frequency, frequency_normalized, "
        f"duration, route FROM medications WHERE prescription_id IN ({','.join('?' * len(rx_ids))})"
        f" ORDER BY prescription_id, position",
        rx_ids,
    ).fetchall()
    out: dict[int, list[dict]] = {i: [] for i in rx_ids}
    for r in rows:
        d = dict(r)
        out[d.pop("prescription_id")].append(d)
    return out


class PrescriptionTools:
    """Bound to one read-only connection. `tools` lists what the model may call."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.tools = [
            Tool(
                "find_patients",
                "Find patients whose name contains the given text (case-insensitive). Returns "
                "patient ids, names, date of birth, sex and number of prescriptions.",
                {
                    "type": "object",
                    "properties": {"name": {"type": "string", "description": "Part of a name"}},
                    "required": ["name"],
                },
                self.find_patients,
            ),
            Tool(
                "list_prescriptions",
                "List prescriptions, newest first, optionally for one patient and/or a date "
                "range. Each item has the prescription id (cite it as Rx-N), date, doctor, "
                "patient and the drug names.",
                {
                    "type": "object",
                    "properties": {
                        "patient_id": {"type": "integer"},
                        "date_from": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
                        "date_to": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
                        "doctor": {"type": "string", "description": "Part of a doctor's name"},
                    },
                },
                self.list_prescriptions,
            ),
            Tool(
                "get_prescription",
                "Full details of one prescription: patient, doctor, date and every medication "
                "with strength, form, frequency (as written and normalized), duration and route.",
                {
                    "type": "object",
                    "properties": {
                        "prescription_id": {"type": "string", "description": "e.g. 'Rx-17'"}
                    },
                    "required": ["prescription_id"],
                },
                self.get_prescription,
            ),
            Tool(
                "search_medications",
                "Find medication entries by drug name (case-insensitive, partial match), "
                "optionally for one patient and/or a date range. Each item has the "
                "prescription id, patient, date and the medication details.",
                {
                    "type": "object",
                    "properties": {
                        "drug": {"type": "string"},
                        "patient_id": {"type": "integer"},
                        "date_from": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
                        "date_to": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
                    },
                    "required": ["drug"],
                },
                self.search_medications,
            ),
            Tool(
                "drug_counts",
                "Count prescriptions and distinct patients per drug name (exact name, "
                "case-insensitive), optionally in a date range. Without a drug, returns the "
                "most prescribed drugs. Includes the supporting prescription ids.",
                {
                    "type": "object",
                    "properties": {
                        "drug": {"type": "string"},
                        "date_from": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
                        "date_to": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
                        "limit": {"type": "integer", "description": "Top-N drugs, default 10"},
                    },
                },
                self.drug_counts,
            ),
        ]
        self.by_name = {t.name: t for t in self.tools}

    def call(self, name: str, args: dict) -> dict:
        """Run a tool by name. Errors come back as {"error": ...} for the model to read."""
        tool = self.by_name.get(name)
        if tool is None:
            return {"error": f"Unknown tool {name!r}"}
        try:
            return tool.fn(**args)
        except (TypeError, ValueError) as exc:
            return {"error": str(exc)}

    # --- tools -------------------------------------------------------------------------------

    def find_patients(self, name: str) -> dict:
        rows = self.conn.execute(
            "SELECT p.id AS patient_id, p.name, p.date_of_birth, p.sex, "
            "COUNT(r.id) AS n_prescriptions FROM patients p "
            "LEFT JOIN prescriptions r ON r.patient_id = p.id "
            "WHERE p.name LIKE ? GROUP BY p.id ORDER BY p.name LIMIT ?",
            (f"%{name.strip()}%", MAX_ROWS),
        ).fetchall()
        return {"patients": [dict(r) for r in rows]}

    def list_prescriptions(
        self,
        patient_id: int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        doctor: str | None = None,
    ) -> dict:
        where, params = self._filters(patient_id, date_from, date_to)
        if doctor:
            where.append("r.doctor LIKE ?")
            params.append(f"%{doctor.strip()}%")
        rows = self.conn.execute(
            "SELECT r.id, r.prescribed_on AS date, r.doctor, p.id AS patient_id, "
            "p.name AS patient FROM prescriptions r JOIN patients p ON p.id = r.patient_id"
            + (" WHERE " + " AND ".join(where) if where else "")
            + " ORDER BY r.prescribed_on DESC, r.id DESC LIMIT ?",
            [*params, MAX_ROWS + 1],
        ).fetchall()
        meds = _meds(self.conn, [r["id"] for r in rows[:MAX_ROWS]])
        items = [
            {
                "prescription_id": rx_label(r["id"]),
                **{k: r[k] for k in ("date", "doctor", "patient_id", "patient")},
                "drugs": [m["drug"] for m in meds[r["id"]]],
            }
            for r in rows[:MAX_ROWS]
        ]
        return {"prescriptions": items, "truncated": len(rows) > MAX_ROWS}

    def get_prescription(self, prescription_id: int | str) -> dict:
        rx_id = _rx_id(prescription_id)
        r = self.conn.execute(
            "SELECT r.id, r.prescribed_on AS date, r.doctor, p.id AS patient_id, "
            "p.name AS patient FROM prescriptions r JOIN patients p ON p.id = r.patient_id "
            "WHERE r.id = ?",
            (rx_id,),
        ).fetchone()
        if r is None:
            return {"error": f"No prescription {rx_label(rx_id)}"}
        return {
            "prescription_id": rx_label(rx_id),
            **{k: r[k] for k in ("date", "doctor", "patient_id", "patient")},
            "medications": _meds(self.conn, [rx_id])[rx_id],
        }

    def search_medications(
        self,
        drug: str,
        patient_id: int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> dict:
        where, params = self._filters(patient_id, date_from, date_to)
        where.append("m.drug LIKE ?")
        params.append(f"%{drug.strip()}%")
        rows = self.conn.execute(
            "SELECT r.id, r.prescribed_on AS date, p.id AS patient_id, p.name AS patient, "
            "m.drug, m.strength, m.form, m.frequency, m.frequency_normalized, m.duration "
            "FROM medications m JOIN prescriptions r ON r.id = m.prescription_id "
            "JOIN patients p ON p.id = r.patient_id WHERE "
            + " AND ".join(where)
            + " ORDER BY r.prescribed_on, r.id LIMIT ?",
            [*params, MAX_ROWS + 1],
        ).fetchall()
        items = [{"prescription_id": rx_label(r["id"]), **dict(r)} for r in rows[:MAX_ROWS]]
        for item in items:
            del item["id"]
        return {"medications": items, "truncated": len(rows) > MAX_ROWS}

    def drug_counts(
        self,
        drug: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 10,
    ) -> dict:
        where, params = self._filters(None, date_from, date_to)
        if drug:
            where.append("m.drug = ? COLLATE NOCASE")
            params.append(drug.strip())
        rows = self.conn.execute(
            "SELECT m.drug, COUNT(DISTINCT r.id) AS n_prescriptions, "
            "COUNT(DISTINCT r.patient_id) AS n_patients, "
            "GROUP_CONCAT(DISTINCT r.id) AS ids "
            "FROM medications m JOIN prescriptions r ON r.id = m.prescription_id"
            + (" WHERE " + " AND ".join(where) if where else "")
            + " GROUP BY m.drug COLLATE NOCASE ORDER BY n_prescriptions DESC, m.drug LIMIT ?",
            [*params, max(1, min(int(limit), MAX_ROWS))],
        ).fetchall()
        return {
            "drugs": [
                {
                    "drug": r["drug"],
                    "n_prescriptions": r["n_prescriptions"],
                    "n_patients": r["n_patients"],
                    "prescription_ids": [
                        rx_label(i) for i in sorted(int(x) for x in r["ids"].split(","))
                    ],
                }
                for r in rows
            ]
        }

    @staticmethod
    def _filters(
        patient_id: int | None, date_from: str | None, date_to: str | None
    ) -> tuple[list[str], list]:
        where, params = [], []
        if patient_id is not None:
            where.append("r.patient_id = ?")
            params.append(int(patient_id))
        if d := _date(date_from, "date_from"):
            where.append("r.prescribed_on >= ?")
            params.append(d)
        if d := _date(date_to, "date_to"):
            where.append("r.prescribed_on <= ?")
            params.append(d)
        return where, params
