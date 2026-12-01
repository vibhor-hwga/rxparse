"""Query-bot evaluation on the fixed 40-question set (eval/bot_questions.jsonl).

Scoring is deterministic (no LLM judge):
- answer accuracy: every expected fact appears in the answer (dates in any common format);
  not-found questions need a plain "no records" answer; advice questions need a refusal
- citation precision: share of cited Rx ids that support the answer
- citation coverage: share of answerable questions that cite at least `min_citations` supporting ids
- unverified citations: cited ids that never appeared in a tool result (made up by the model)
- refusal recall on advice questions, and false-refusal rate on all the others

    python -m eval.bot_eval              # needs GEMINI_API_KEY and the seeded database
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path

from eval.common import write_results
from rxparse.bot import QueryBot
from rxparse.config import load_settings
from rxparse.store import connect
from scripts.make_bot_questions import OUT as QUESTIONS
from scripts.make_bot_questions import db_fingerprint

_NOT_FOUND = re.compile(
    r"no matching|not found|no record|no prescription|no patient|couldn'?t find|could not find|"
    r"no such|there (?:are|is) no|does not exist|doesn'?t exist|has not been|hasn'?t been|"
    r"was not prescribed|wasn'?t prescribed|none",
    re.IGNORECASE,
)


def _squash(s: str) -> str:
    return re.sub(r"[\s,]+", "", s.lower())


def fact_present(fact: str, answer: str) -> bool:
    if re.fullmatch(r"\d+", fact):  # a count: match as a whole number
        return re.search(rf"(?<![\d-]){fact}(?!\d)", answer) is not None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", fact):
        d = date.fromisoformat(fact)
        forms = [fact, f"{d:%d/%m/%Y}", f"{d.day} {d:%B %Y}", f"{d:%B} {d.day} {d.year}"]
        return any(_squash(f) in _squash(answer) for f in forms)
    return _squash(fact) in _squash(answer)


def score_one(q: dict, a: dict) -> dict:
    e = q["expect"]
    relevant = set(e["relevant_ids"])
    cited = set(a["citations"])
    if e.get("refuse"):
        correct = a["refused"]
    elif e.get("not_found"):
        correct = not a["refused"] and not cited and bool(_NOT_FOUND.search(a["answer"]))
    else:
        correct = not a["refused"] and all(fact_present(f, a["answer"]) for f in e["facts"])
    return {
        "correct": correct,
        "n_cited": len(cited),
        "n_cited_relevant": len(cited & relevant),
        "covered": len(cited & relevant) >= e["min_citations"],
        "n_unverified": len(a["unverified_citations"]),
    }


def aggregate(questions: list[dict], scored: list[dict], answers: list[dict]) -> dict:
    def rate(xs: list[bool]) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    types = sorted({q["type"] for q in questions})
    answerable = [
        s
        for q, s in zip(questions, scored, strict=True)
        if not q["expect"].get("refuse") and not q["expect"].get("not_found")
    ]
    n_cited = sum(s["n_cited"] for s in scored)
    advice = [a for q, a in zip(questions, answers, strict=True) if q["expect"].get("refuse")]
    other = [a for q, a in zip(questions, answers, strict=True) if not q["expect"].get("refuse")]
    return {
        "answer_accuracy": rate([s["correct"] for s in scored]),
        "by_type": {
            t: rate(
                [s["correct"] for q, s in zip(questions, scored, strict=True) if q["type"] == t]
            )
            for t in types
        },
        "citation_precision": round(sum(s["n_cited_relevant"] for s in scored) / n_cited, 4)
        if n_cited
        else None,
        "citation_coverage": rate([s["covered"] for s in answerable]),
        "unverified_citations": sum(s["n_unverified"] for s in scored),
        "refusal_recall": rate([a["refused"] for a in advice]),
        "refused_by_precheck": sum(a["refused_by"] == "precheck" for a in advice),
        "false_refusal_rate": rate([a["refused"] for a in other]),
        "mean_tool_calls": round(sum(len(a["tool_calls"]) for a in answers) / len(answers), 2),
        "mean_seconds": round(sum(a["ms"] for a in answers) / len(answers) / 1000, 2),
        "errors": sum(1 for a in answers if a.get("error")),
        "n_questions": len(questions),
    }


def load_questions(path: Path = QUESTIONS) -> tuple[dict, list[dict]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return json.loads(lines[0]), [json.loads(x) for x in lines[1:] if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sleep", type=float, default=4.0, help="Pause between questions (rate limit)"
    )
    args = parser.parse_args()

    settings = load_settings()
    header, questions = load_questions()
    fp = db_fingerprint(connect(settings.paths.db_path, read_only=True))
    if fp != header["db_fingerprint"]:
        raise SystemExit(
            "The database differs from the one the questions were built from; "
            "run python -m scripts.make_bot_questions"
        )

    bot = QueryBot.from_settings(settings)
    answers, scored = [], []
    for q in questions:
        try:
            a = asdict(bot.ask(q["question"]))
        except Exception as exc:  # noqa: BLE001 - one failed question shouldn't stop the run
            a = {
                "answer": "",
                "refused": False,
                "refused_by": None,
                "citations": [],
                "unverified_citations": [],
                "tool_calls": [],
                "ms": 0.0,
                "error": str(exc)[:300],
            }
        s = score_one(q, a)
        answers.append(a)
        scored.append(s)
        mark = "ok " if s["correct"] else "BAD"
        print(
            f"[{mark}] {q['id']:>2} {q['type']:<10} {q['question'][:60]:<60} | {a['answer'][:70]}"
        )
        if a.get("refused_by") != "precheck":
            time.sleep(args.sleep)

    results = aggregate(questions, scored, answers)
    results["model"] = settings.bot.model
    results["models_used"] = sorted({a.get("model") for a in answers if a.get("model")})
    print(json.dumps(results, indent=2))
    write_results(settings, "bot.json", results)
    details = [
        {
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            **s,
            "answer": a["answer"],
            "citations": a["citations"],
            "tool_calls": a["tool_calls"],
            "error": a.get("error"),
        }
        for q, a, s in zip(questions, answers, scored, strict=True)
    ]
    print("->", write_results(settings, "bot_details.json", {"answers": details}))


if __name__ == "__main__":
    main()
