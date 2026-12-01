"""Gemini backend for the query bot (function calling, google-genai SDK).

Needs GEMINI_API_KEY. Models are tried in order: if one is busy (503) or out of free quota (429),
the bot moves to the next and stays on it for the rest of the question. If all of them are, it
waits and tries again (up to about 90 seconds in total).
"""

from __future__ import annotations

import time

from rxparse.bot.agent import LLMTurn, ToolCall
from rxparse.bot.tools import Tool


class GeminiChat:
    def __init__(
        self, models: list[str], client=None, waits: tuple[float, ...] = (0, 15, 30, 45)
    ) -> None:
        from google import genai
        from google.genai import types

        if client is None:
            retry = types.HttpRetryOptions(attempts=2, initial_delay=2, max_delay=10)
            client = genai.Client(
                http_options=types.HttpOptions(timeout=60_000, retry_options=retry)
            )
        self.client = client
        self.models = list(dict.fromkeys(models))
        self.model = self.models[0]
        self._types = types
        self.waits = waits

    def generate(self, history: list, system: str, tools: list[Tool]) -> LLMTurn:
        from google.genai import errors

        types = self._types
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.parameters,
                        )
                        for t in tools
                    ]
                )
            ],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0,
        )
        last_error: Exception | None = None
        # If every model is busy or rate-limited, wait and go round again: the free tier's
        # per-minute limit clears within a minute.
        for wait in self.waits:
            time.sleep(wait)
            # A new question (history is just the question) starts again from the first model.
            start = 0 if len(history) == 1 else self.models.index(self.model)
            for model in self.models[start:]:
                try:
                    response = self.client.models.generate_content(
                        model=model, contents=history, config=config
                    )
                except errors.APIError as exc:
                    if exc.code == 429 or exc.code >= 500:
                        last_error = exc
                        continue
                    raise
                return self._turn(model, response)
        raise RuntimeError(f"All Gemini models busy or out of quota: {self.models}") from last_error

    def _turn(self, model: str, response) -> LLMTurn:
        types = self._types
        self.model = model
        content = response.candidates[0].content if response.candidates else None
        calls = [
            ToolCall(name=c.name, args=dict(c.args or {}), id=c.id)
            for c in response.function_calls or []
        ]
        text = None if calls else response.text
        raw = content or types.Content(role="model", parts=[types.Part.from_text(text=text or "")])
        return LLMTurn(text=text, calls=calls, raw=raw)

    def user_message(self, text: str):
        types = self._types
        return types.Content(role="user", parts=[types.Part.from_text(text=text)])

    def tool_results_message(self, calls: list[ToolCall], results: list[dict]):
        types = self._types
        return types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(id=c.id, name=c.name, response=r)
                )
                for c, r in zip(calls, results, strict=True)
            ],
        )
