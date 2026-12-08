"""LLM-as-judge scoring for faithfulness and answer relevance.

Substring matching cannot tell you whether a correct paraphrase is correct, and
it cannot detect a fluent answer that is not supported by the retrieved context.
That is what the judge is for.

Two guardrails make the scores usable rather than decorative:

* The judge sees the **context and the answer**, and is asked to check support
  claim by claim. It is never asked "is this a good answer?", which is the
  prompt that produces uniformly high scores.
* Temperature is zero and the rubric is explicit, so the same run twice gives
  the same number. A noisy judge cannot detect a 3-point regression.
"""

import asyncio
from dataclasses import dataclass
from typing import Optional

from app.services import llm


@dataclass
class Verdict:
    faithfulness: Optional[float] = None
    relevance: Optional[float] = None
    correctness: Optional[float] = None
    unsupported_claims: list[str] = None
    reason: str = ""
    judge_model: str = ""

    def __post_init__(self):
        if self.unsupported_claims is None:
            self.unsupported_claims = []


_FAITHFULNESS_SYSTEM = """You audit whether an answer is supported by its sources.

Procedure:
1. Split the answer into individual factual claims. Ignore hedges, restatements
   of the question, and pure connective text.
2. For each claim, decide whether the SOURCES entail it. General knowledge does
   not count as support -- only the sources do.
3. faithfulness = (supported claims) / (total claims). If there are no factual
   claims, faithfulness is 1.0.

An explicit refusal ("I cannot find the answer in the provided documents") is
fully faithful: faithfulness 1.0.

Reply with JSON only:
{"faithfulness": <0.0-1.0>, "total_claims": <int>, "supported_claims": <int>,
 "unsupported": ["<claim>", ...], "reason": "<one sentence>"}"""


_RELEVANCE_SYSTEM = """You rate whether an answer addresses the question asked.

Score only relevance and completeness relative to the QUESTION. Do not reward
fluency, length, or confidence. Do not penalize an answer for being brief if it
fully answers the question.

- 1.0: directly and completely answers the question
- 0.5: partially answers, or answers a related but different question
- 0.0: does not address the question

A refusal scores 0.0 if the EXPECTED ANSWER shows the information was
available, and 1.0 if the question is genuinely unanswerable from the sources.

Reply with JSON only:
{"relevance": <0.0-1.0>, "correct": true|false, "reason": "<one sentence>"}"""


async def judge_faithfulness(
    answer: str, context_texts: list[str]
) -> tuple[Optional[float], list[str], str, str]:
    """Score how much of the answer is grounded in the retrieved context."""
    if not answer.strip():
        return 0.0, [], "Empty answer", ""

    sources = "\n\n".join(
        f"[{i}] {text[:2000]}" for i, text in enumerate(context_texts, start=1)
    ) or "(no sources)"

    prompt = f"SOURCES:\n{sources}\n\nANSWER:\n{answer}\n\nJSON verdict:"

    try:
        result = await llm.utility_complete(
            prompt, system=_FAITHFULNESS_SYSTEM, max_tokens=600, temperature=0.0
        )
    except llm.LLMError as exc:
        return None, [], f"Judge unavailable: {exc}", ""

    parsed = llm.parse_json_loosely(result.text)
    if not isinstance(parsed, dict):
        return None, [], "Judge returned unparseable output", result.model

    score = parsed.get("faithfulness")
    # Prefer recomputing from the counts: models are more reliable at counting
    # claims than at dividing.
    total = parsed.get("total_claims")
    supported = parsed.get("supported_claims")
    if isinstance(total, int) and isinstance(supported, int):
        score = 1.0 if total == 0 else supported / total

    try:
        score = max(0.0, min(1.0, float(score)))
    except (TypeError, ValueError):
        return None, [], "Judge returned a non-numeric score", result.model

    unsupported = parsed.get("unsupported") or []
    if not isinstance(unsupported, list):
        unsupported = []

    return (
        score,
        [str(u) for u in unsupported][:10],
        str(parsed.get("reason", ""))[:300],
        result.model,
    )


async def judge_relevance(
    question: str, answer: str, expected_answer: str = ""
) -> tuple[Optional[float], Optional[bool], str, str]:
    """Score whether the answer addresses the question."""
    expected_block = (
        f"\n\nEXPECTED ANSWER (reference, may be phrased differently):\n{expected_answer}"
        if expected_answer
        else ""
    )
    prompt = (
        f"QUESTION:\n{question}{expected_block}\n\nANSWER:\n{answer}\n\nJSON verdict:"
    )

    try:
        result = await llm.utility_complete(
            prompt, system=_RELEVANCE_SYSTEM, max_tokens=300, temperature=0.0
        )
    except llm.LLMError as exc:
        return None, None, f"Judge unavailable: {exc}", ""

    parsed = llm.parse_json_loosely(result.text)
    if not isinstance(parsed, dict):
        return None, None, "Judge returned unparseable output", result.model

    try:
        score = max(0.0, min(1.0, float(parsed.get("relevance"))))
    except (TypeError, ValueError):
        return None, None, "Judge returned a non-numeric score", result.model

    correct = parsed.get("correct")
    correct = bool(correct) if isinstance(correct, bool) else None

    return score, correct, str(parsed.get("reason", ""))[:300], result.model


async def judge(
    question: str,
    answer: str,
    context_texts: list[str],
    expected_answer: str = "",
) -> Verdict:
    """Run both judges concurrently and merge the verdicts."""
    faithfulness_task = judge_faithfulness(answer, context_texts)
    relevance_task = judge_relevance(question, answer, expected_answer)

    (f_score, unsupported, f_reason, model), (
        r_score,
        correct,
        r_reason,
        _,
    ) = await asyncio.gather(faithfulness_task, relevance_task)

    reasons = [r for r in (f_reason, r_reason) if r]
    return Verdict(
        faithfulness=f_score,
        relevance=r_score,
        correctness=(
            None if correct is None else (1.0 if correct else 0.0)
        ),
        unsupported_claims=unsupported or [],
        reason=" | ".join(reasons),
        judge_model=model,
    )
