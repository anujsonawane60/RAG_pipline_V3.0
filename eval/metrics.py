"""Retrieval and generation metrics.

Retrieval and generation are measured **separately** on purpose. A low score on
a combined metric cannot tell you whether retrieval failed to find the evidence
or the model failed to use it, and those have opposite fixes. Every number here
is computed from the pipeline's own output, so a config change produces a
directly comparable number.
"""

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional


# ------------------------------------------------------------- retrieval


def recall_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant documents present in the top k.

    The headline retrieval number: if the evidence is not in the context, no
    amount of prompt engineering can produce a grounded answer.
    """
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    top = set(retrieved[:k])
    return len(top & relevant_set) / len(relevant_set)


def precision_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the top k that is relevant -- i.e. how much is noise."""
    relevant_set = set(relevant)
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant_set) / len(top)


def hit_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant document is in the top k."""
    relevant_set = set(relevant)
    return 1.0 if any(item in relevant_set for item in retrieved[:k]) else 0.0


def mean_reciprocal_rank(retrieved: list[str], relevant: Iterable[str]) -> float:
    """1/rank of the first relevant hit.

    Sensitive to ordering in a way recall is not: moving the right answer from
    position 5 to position 1 does not change recall@5 at all, but it changes
    what the model actually reads first.
    """
    relevant_set = set(relevant)
    for index, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / index
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    """Normalized discounted cumulative gain with binary relevance."""
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0

    dcg = sum(
        1.0 / math.log2(index + 1)
        for index, item in enumerate(retrieved[:k], start=1)
        if item in relevant_set
    )
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def context_precision(
    retrieved_texts: list[str], answer_fragments: Iterable[str]
) -> float:
    """Share of retrieved blocks that contain any expected answer fragment.

    A substring proxy for "was this context actually useful?" -- cheap, exact,
    and with no LLM in the loop, so it never drifts between runs.
    """
    fragments = [f.strip().lower() for f in answer_fragments if f and f.strip()]
    if not fragments or not retrieved_texts:
        return 0.0

    useful = 0
    for text in retrieved_texts:
        lowered = (text or "").lower()
        if any(fragment in lowered for fragment in fragments):
            useful += 1
    return useful / len(retrieved_texts)


# ------------------------------------------------------------ generation


def contains_expected(answer: str, fragments: Iterable[str]) -> float:
    """Fraction of expected fragments that appear in the answer.

    A blunt but deterministic correctness signal. Use it alongside the LLM
    judge, not instead of it -- a correct paraphrase scores zero here.
    """
    fragments = [f.strip().lower() for f in fragments if f and f.strip()]
    if not fragments:
        return 0.0
    lowered = (answer or "").lower()
    return sum(1 for f in fragments if f in lowered) / len(fragments)


def citation_validity(citations: list[dict], available_sources: int) -> float:
    """Share of emitted citations that point at a real source.

    Catches the specific failure where a model invents "[7]" for a context that
    only had four sources.
    """
    if not citations:
        return 0.0
    valid = sum(
        1
        for c in citations
        if isinstance(c.get("number"), int) and 1 <= c["number"] <= available_sources
    )
    return valid / len(citations)


def abstained_correctly(abstained: bool, should_abstain: bool) -> float:
    """1.0 when the pipeline's refusal matches the expectation.

    Scored explicitly because a system that answers everything confidently
    looks great on recall and is useless in production. The golden set should
    include unanswerable questions for exactly this reason.
    """
    return 1.0 if abstained == should_abstain else 0.0


# --------------------------------------------------------------- summary


@dataclass
class MetricAccumulator:
    """Collects per-question values and reports means."""

    values: dict[str, list[float]] = field(default_factory=dict)

    def add(self, name: str, value: Optional[float]) -> None:
        if value is None:
            return
        self.values.setdefault(name, []).append(float(value))

    def mean(self, name: str) -> Optional[float]:
        series = self.values.get(name)
        if not series:
            return None
        return sum(series) / len(series)

    def summary(self) -> dict[str, float]:
        return {
            name: round(sum(series) / len(series), 4)
            for name, series in sorted(self.values.items())
            if series
        }

    def count(self, name: str) -> int:
        return len(self.values.get(name, []))


def compare(
    baseline: dict[str, float], current: dict[str, float]
) -> list[tuple[str, Optional[float], float, Optional[float]]]:
    """Join two metric summaries into (name, baseline, current, delta) rows."""
    names = sorted(set(baseline) | set(current))
    rows = []
    for name in names:
        before = baseline.get(name)
        after = current.get(name)
        if after is None:
            continue
        delta = None if before is None else round(after - before, 4)
        rows.append((name, before, after, delta))
    return rows
