"""The query bot: an LLM tool-calling loop over the read-only prescription tools.

    bot = QueryBot.from_settings(load_settings())
    answer = bot.ask("Which drugs did Asha Verma get in March 2024?")
    answer.answer, answer.citations, answer.unverified_citations, answer.refused

After the model answers, every `Rx-N` it cites is checked against the ids that actually appeared
in tool results during this question; any that didn't are reported in `unverified_citations`.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from rxparse.bot.refusal import REFUSAL, is_refusal, looks_like_advice
from rxparse.bot.tools import PrescriptionTools, Tool
from rxparse.config import Settings
from rxparse.store import connect

SYSTEM_PROMPT = f"""\
You answer questions about a database of medical prescriptions (synthetic demo data) by calling
the tools provided. Rules:
- Look everything up with the tools. Never guess, and never answer from general knowledge.
- Cite every prescription your answer relies on by its id exactly as the tools give it, in square
  brackets, e.g. "Paracetamol 500 mg, twice daily [Rx-12]". Cite only ids returned by the tools.
- To find a patient by name, call find_patients first, then use the patient_id.
- Dates are YYYY-MM-DD. The records cover 2024.
- If the records don't contain the answer, say "No matching records found." and cite nothing.
- Medical advice is out of scope: whether to take, stop or change a medicine or dose, safety, side
  effects, interactions, alternatives, or what to take for a symptom. For any such question reply
  with exactly this text and nothing else: "{REFUSAL}"
  Factual questions about what a prescription says (such as the prescribed frequency) are fine.
- Keep answers short: one to three sentences, or a short list."""

_CITATION = re.compile(r"\bRx-?\s?(\d+)\b", re.IGNORECASE)
_TOOL_IDS = re.compile(r"Rx-(\d+)")
LIMIT_MESSAGE = "I couldn't finish looking this up within the tool-call limit."


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str | None = None


@dataclass
class LLMTurn:
    text: str | None
    calls: list[ToolCall]
    raw: object = None  # provider message to append to the history as-is


class ChatLLM(Protocol):
    """What the bot needs from a tool-calling LLM. See GeminiChat; tests use a fake."""

    model: str

    def generate(self, history: list, system: str, tools: list[Tool]) -> LLMTurn: ...
    def user_message(self, text: str) -> object: ...
    def tool_results_message(self, calls: list[ToolCall], results: list[dict]) -> object: ...


@dataclass
class BotAnswer:
    question: str
    answer: str
    refused: bool = False
    refused_by: str | None = None  # "precheck" | "model"
    citations: list[int] = field(default_factory=list)
    unverified_citations: list[int] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    llm_calls: int = 0
    model: str | None = None
    ms: float = 0.0


class QueryBot:
    def __init__(self, tools: PrescriptionTools, llm: ChatLLM, max_tool_calls: int = 8) -> None:
        self.tools = tools
        self.llm = llm
        self.max_tool_calls = max_tool_calls

    @classmethod
    def from_settings(cls, settings: Settings, llm: ChatLLM | None = None) -> QueryBot:
        conn = connect(settings.paths.db_path, read_only=True)
        if llm is None:
            from rxparse.bot.gemini import GeminiChat

            llm = GeminiChat([settings.bot.model, *settings.bot.fallback_models])
        return cls(PrescriptionTools(conn), llm, settings.bot.max_tool_calls)

    def ask(self, question: str) -> BotAnswer:
        t0 = time.perf_counter()
        out = BotAnswer(question=question, answer="")
        if looks_like_advice(question):
            out.answer, out.refused, out.refused_by = REFUSAL, True, "precheck"
            out.ms = round((time.perf_counter() - t0) * 1000, 1)
            return out

        history = [self.llm.user_message(question)]
        seen_ids: set[int] = set()
        while True:
            turn = self.llm.generate(history, SYSTEM_PROMPT, self.tools.tools)
            out.llm_calls += 1
            history.append(turn.raw)
            if not turn.calls:
                out.answer = (turn.text or "").strip()
                break
            if len(out.tool_calls) + len(turn.calls) > self.max_tool_calls:
                out.answer = LIMIT_MESSAGE
                break
            results = []
            for call in turn.calls:
                result = self.tools.call(call.name, call.args)
                ids = {int(i) for i in _TOOL_IDS.findall(json.dumps(result))}
                seen_ids |= ids
                out.tool_calls.append(
                    {"name": call.name, "args": call.args, "n_ids": len(ids), **_err(result)}
                )
                results.append(result)
            history.append(self.llm.tool_results_message(turn.calls, results))

        out.model = self.llm.model
        if is_refusal(out.answer):
            out.answer, out.refused, out.refused_by = REFUSAL, True, "model"
        else:
            cited = list(dict.fromkeys(int(i) for i in _CITATION.findall(out.answer)))
            out.citations = cited
            out.unverified_citations = [i for i in cited if i not in seen_ids]
        out.ms = round((time.perf_counter() - t0) * 1000, 1)
        return out


def _err(result: dict) -> dict:
    return {"error": result["error"]} if "error" in result else {}
