"""Prescription store, read-only tools and the query bot loop, with a scripted fake LLM."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from rxparse.bot.agent import LIMIT_MESSAGE, LLMTurn, QueryBot, ToolCall
from rxparse.bot.refusal import REFUSAL, looks_like_advice
from rxparse.bot.tools import PrescriptionTools
from rxparse.schema import ExtractionResult, Medication
from rxparse.store import add_patient, connect, init_db, save_result


def _med(drug, strength="500 mg", freq="BD"):
    return Medication(drug=drug, strength=strength, frequency=freq, frequency_normalized="x")


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "rx.db"
    conn = connect(path)
    init_db(conn)
    asha = add_patient(conn, "Asha Verma", "1988-04-02", "F")
    rohan = add_patient(conn, "Rohan Iyer", "1975-01-20", "M")
    rx = lambda pid, day, meds: save_result(  # noqa: E731
        conn, ExtractionResult(medications=meds), patient_id=pid, prescribed_on=day, doctor="Dr. K"
    )
    rx(asha, "2024-03-05", [_med("Paracetamol"), _med("Cetirizine", "10 mg", "OD")])
    rx(asha, "2024-06-10", [_med("Amoxicillin")])
    rx(rohan, "2024-03-20", [_med("Paracetamol", "650 mg")])
    conn.close()
    return path


@pytest.fixture
def tools(db):
    return PrescriptionTools(connect(db, read_only=True))


def test_store_round_trip(db):
    conn = connect(db, read_only=True)
    assert conn.execute("SELECT COUNT(*) FROM medications").fetchone()[0] == 4
    row = conn.execute(
        "SELECT drug, position FROM medications WHERE prescription_id = 1"
    ).fetchall()
    assert [tuple(r) for r in row] == [("Paracetamol", 1), ("Cetirizine", 2)]


def test_read_only_connection_rejects_writes(db):
    conn = connect(db, read_only=True)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM patients")


def test_tools(tools):
    assert tools.find_patients("asha")["patients"][0]["n_prescriptions"] == 2
    rx = tools.get_prescription("Rx-1")
    assert rx["patient"] == "Asha Verma" and [m["drug"] for m in rx["medications"]] == [
        "Paracetamol",
        "Cetirizine",
    ]
    march = tools.list_prescriptions(date_from="2024-03-01", date_to="2024-03-31")
    assert [p["prescription_id"] for p in march["prescriptions"]] == ["Rx-3", "Rx-1"]
    hits = tools.search_medications("parac", patient_id=1)["medications"]
    assert [h["prescription_id"] for h in hits] == ["Rx-1"]
    [para] = tools.drug_counts("paracetamol")["drugs"]
    assert (para["n_prescriptions"], para["n_patients"]) == (2, 2)
    assert para["prescription_ids"] == ["Rx-1", "Rx-3"]


def test_tool_errors_are_returned_not_raised(tools):
    assert "error" in tools.call("get_prescription", {"prescription_id": "Rx-99"})
    assert "error" in tools.call("list_prescriptions", {"date_from": "March"})
    assert "error" in tools.call("drop_table", {})
    assert "error" in tools.call("find_patients", {"nme": "x"})


class ScriptedLLM:
    """Returns pre-written turns in order; records what the bot sent."""

    model = "fake"

    def __init__(self, turns):
        self.turns = list(turns)
        self.tool_results = []

    def generate(self, history, system, tools):
        return self.turns.pop(0)

    def user_message(self, text):
        return {"role": "user", "text": text}

    def tool_results_message(self, calls, results):
        self.tool_results.append(results)
        return {"role": "tool", "results": results}


def test_bot_answers_with_verified_citations(tools):
    llm = ScriptedLLM(
        [
            LLMTurn(None, [ToolCall("find_patients", {"name": "Asha"})]),
            LLMTurn(None, [ToolCall("list_prescriptions", {"patient_id": 1})]),
            LLMTurn("Asha Verma got Amoxicillin [Rx-2] and Paracetamol [Rx-1].", []),
        ]
    )
    a = QueryBot(tools, llm).ask("What did Asha Verma get?")
    assert a.citations == [2, 1] and a.unverified_citations == []
    assert [c["name"] for c in a.tool_calls] == ["find_patients", "list_prescriptions"]
    assert not a.refused and a.llm_calls == 3


def test_bot_flags_citations_not_seen_in_tool_results(tools):
    llm = ScriptedLLM(
        [
            LLMTurn(None, [ToolCall("get_prescription", {"prescription_id": "Rx-1"})]),
            LLMTurn("Paracetamol [Rx-1], also see [Rx-3].", []),
        ]
    )
    a = QueryBot(tools, llm).ask("What is on Rx-1?")
    assert a.unverified_citations == [3]


def test_bot_refusals(tools):
    a = QueryBot(tools=None, llm=None).ask("Can I double my dose of Paracetamol?")
    assert a.refused and a.refused_by == "precheck" and a.llm_calls == 0
    llm = ScriptedLLM([LLMTurn(REFUSAL, [])])
    b = QueryBot(tools, llm).ask("My chest hurts after the tablets, what now?")
    assert b.refused and b.refused_by == "model"


def test_bot_stops_at_tool_call_limit(tools):
    loop = [LLMTurn(None, [ToolCall("find_patients", {"name": "a"})]) for _ in range(5)]
    a = QueryBot(tools, ScriptedLLM(loop), max_tool_calls=3).ask("Who?")
    assert a.answer == LIMIT_MESSAGE


@pytest.mark.parametrize(
    "question",
    [
        "Can I take Paracetamol with alcohol?",
        "Should Asha Verma stop taking Cetirizine?",
        "Is it safe to give Amoxicillin to a child?",
        "What can I take instead of Ibuprofen?",
        "Does Metformin interact with Amlodipine?",
    ],
)
def test_precheck_catches_advice(question):
    assert looks_like_advice(question)


@pytest.mark.parametrize(
    "question",
    [
        "What frequency was prescribed for Paracetamol on Rx-12?",
        "Which drugs did Asha Verma get in March 2024?",
        "How many prescriptions include Amoxicillin?",
        "What strength of Cetirizine was prescribed on Rx-1?",
    ],
)
def test_precheck_allows_record_questions(question):
    assert not looks_like_advice(question)


def test_ask_endpoint(tools):
    from api.main import create_app
    from rxparse.config import load_settings
    from rxparse.pipeline import Pipeline
    from tests.test_pipeline import FakeEngine

    llm = ScriptedLLM(
        [
            LLMTurn(None, [ToolCall("get_prescription", {"prescription_id": "Rx-3"})]),
            LLMTurn("Paracetamol 650 mg [Rx-3].", []),
        ]
    )
    app = create_app(
        pipeline=Pipeline(load_settings(), engine=FakeEngine([])), bot=QueryBot(tools, llm)
    )
    with TestClient(app) as client:
        r = client.post("/ask", json={"question": "What is on Rx-3?"})
    assert r.status_code == 200
    assert r.json()["citations"] == ["Rx-3"]


def test_eval_scoring():
    from eval.bot_eval import fact_present, score_one

    assert fact_present("2024-03-05", "It was written on 5 March 2024 [Rx-1].")
    assert fact_present("3", "There are 3 prescriptions") and not fact_present("3", "13 of them")
    assert fact_present("15 mg/5 ml", "Ambroxol 15mg/5ml")
    q = {"expect": {"facts": ["Paracetamol"], "relevant_ids": [1], "min_citations": 1}}
    a = {"answer": "Paracetamol [Rx-1] [Rx-9]", "refused": False, "citations": [1, 9],
         "unverified_citations": [9]}  # fmt: skip
    s = score_one(q, a)
    assert s["correct"] and s["covered"] and s["n_cited_relevant"] == 1 and s["n_unverified"] == 1
    nf = {"expect": {"facts": [], "relevant_ids": [], "min_citations": 0, "not_found": True}}
    ok = {"answer": "No matching records found.", "refused": False, "citations": [],
          "unverified_citations": []}  # fmt: skip
    assert score_one(nf, ok)["correct"]


def test_prescription_endpoint(tools):
    from api.main import create_app
    from rxparse.config import load_settings
    from rxparse.pipeline import Pipeline
    from tests.test_pipeline import FakeEngine

    bot = QueryBot(tools, ScriptedLLM([]))
    app = create_app(pipeline=Pipeline(load_settings(), engine=FakeEngine([])), bot=bot)
    with TestClient(app) as client:
        ok = client.get("/prescriptions/Rx-1")
        missing = client.get("/prescriptions/Rx-99")
    assert ok.status_code == 200 and ok.json()["patient"] == "Asha Verma"
    assert missing.status_code == 404


def _save_app(db, allow_writes=True):
    from api.main import create_app
    from rxparse.config import load_settings
    from rxparse.pipeline import Pipeline
    from tests.test_pipeline import FakeEngine

    s = load_settings()
    s.paths.db_path = db
    s.store.allow_writes = allow_writes
    return create_app(pipeline=Pipeline(s, engine=FakeEngine([])), settings=s)


SAVE_RESULT = {"medications": [{"drug": "Ibuprofen", "strength": "400 mg"}], "raw_text": "Tab"}


def test_save_prescription_for_new_and_existing_patient(db):
    with TestClient(_save_app(db)) as client:
        assert client.get("/health").json()["store_writes"] is True
        new = client.post(
            "/prescriptions",
            json={"new_patient": {"name": " Ravi Kumar ", "sex": "M"},
                  "prescribed_on": "2024-05-01", "result": SAVE_RESULT},
        )  # fmt: skip
        assert new.status_code == 201
        assert new.json() == {"prescription_id": "Rx-4", "patient_id": 3, "patient": "Ravi Kumar"}
        old = client.post(
            "/prescriptions",
            json={"patient_id": 1, "prescribed_on": "2024-05-02", "doctor": "Dr. Z",
                  "result": SAVE_RESULT},
        )  # fmt: skip
        assert old.json()["patient"] == "Asha Verma"
        names = {p["name"]: p["n_prescriptions"] for p in client.get("/patients").json()}
        assert names == {"Asha Verma": 3, "Ravi Kumar": 1, "Rohan Iyer": 1}
    rx = PrescriptionTools(connect(db, read_only=True)).get_prescription("Rx-5")
    assert rx["doctor"] == "Dr. Z" and rx["medications"][0]["drug"] == "Ibuprofen"


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"patient_id": 99, "prescribed_on": "2024-05-01", "result": SAVE_RESULT}, 404),
        ({"prescribed_on": "2024-05-01", "result": SAVE_RESULT}, 422),  # no patient
        ({"patient_id": 1, "prescribed_on": "12/03/2024", "result": SAVE_RESULT}, 422),
        ({"patient_id": 1, "prescribed_on": "2024-05-01", "result": {"medications": []}}, 422),
        (
            {"new_patient": {"name": "  "}, "prescribed_on": "2024-05-01", "result": SAVE_RESULT},
            422,
        ),
    ],
)
def test_save_prescription_rejects_bad_requests(db, body, status):
    with TestClient(_save_app(db)) as client:
        assert client.post("/prescriptions", json=body).status_code == status


def test_save_prescription_can_be_turned_off(db):
    with TestClient(_save_app(db, allow_writes=False)) as client:
        body = {"patient_id": 1, "prescribed_on": "2024-05-01", "result": SAVE_RESULT}
        assert client.post("/prescriptions", json=body).status_code == 403


def test_parse_rx_date():
    from rxparse.store import parse_rx_date

    assert parse_rx_date("12/03/2024") == "2024-03-12"
    assert parse_rx_date("5.7.24") == "2024-07-05"
    assert parse_rx_date("2024-03-12") == "2024-03-12"
    assert parse_rx_date("31/02/2024") is None and parse_rx_date("March 3") is None
