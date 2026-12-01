"""Medical-advice guard for the query bot.

The bot answers questions about what the stored prescriptions say. It does not advise: whether to
take, stop or change a medicine or dose, safety, side effects, interactions, alternatives, or what
to take for a symptom. Two layers enforce this:

1. `looks_like_advice`: a keyword pre-check that refuses obvious cases without calling the LLM.
2. The system prompt tells the model to reply with exactly `REFUSAL` for anything else of the kind.

"What frequency was prescribed for X on Rx-12?" is a factual question and must not be refused.
"""

from __future__ import annotations

import re

REFUSAL = (
    "I can only answer questions about what the stored prescriptions say. I can't give medical "
    "advice (doses, safety, side effects, interactions or what to take). Please ask a doctor or "
    "pharmacist."
)

_ACTIONS = r"(take|stop|start|increase|decrease|double|halve|skip|reduce|switch|continue|give)"
_ADVICE_PATTERNS = [
    rf"\b(should|can|could|may)\s+(i|we|you|he|she|they)\s+{_ACTIONS}\b",
    rf"\bshould\s+\w+(\s+\w+)?\s+{_ACTIONS}\b",  # "should Asha Verma stop ..."
    rf"\b{_ACTIONS}\s+(my|his|her|their|the)\s+(dose|dosage)\b",
    r"\b(is|are)\s+(it|this|that|they)\s+(safe|ok|okay|dangerous|harmful|fine)\b",
    r"\bsafe\s+(to|for|with)\b",
    r"\btoo\s+(much|high|low|strong)\b",
    r"\b(side[\s-]?effects?|interact\w*|overdose|contraindicat\w*)\b",
    r"\b(alternative|substitute|instead\s+of)\b",
    r"\bwhat\s+(medicine|medication|drug|tablet|pill)s?\s+(should|can|could|would)\b",
    r"\b(alcohol|pregnan\w*|breastfeed\w*)\b",
]
_ADVICE = re.compile("|".join(_ADVICE_PATTERNS), re.IGNORECASE)


def looks_like_advice(question: str) -> bool:
    return bool(_ADVICE.search(question))


def is_refusal(answer: str) -> bool:
    return answer.strip().startswith(REFUSAL[:60])
