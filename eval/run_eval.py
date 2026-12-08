"""Golden-set evaluation runner.

Runs the real pipeline over a labelled question set and prints a metrics table.
This is the piece that turns "I added reranking" into "recall@5 went from 0.61
to 0.89" -- without it, every other improvement in this repo is unverifiable.

Usage
-----
    # Ingest the corpus for a chatbot, then:
    python -m eval.run_eval --chatbot my-bot

    # Compare against a saved baseline
    python -m eval.run_eval --chatbot my-bot --baseline eval/results/baseline.json

    # Save this run as the new baseline
    python -m eval.run_eval --chatbot my-bot --save eval/results/baseline.json

    # Sweep a config: ablate reranking to measure its contribution
    HYBRID_SEARCH=false USE_RERANK=false python -m eval.run_eval --chatbot my-bot \
        --save eval/results/dense-only.json

    # Retrieval only -- no generation calls, so it is fast and nearly free
    python -m eval.run_eval --chatbot my-bot --retrieval-only
"""

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

# Allow `python eval/run_eval.py` as well as `python -m eval.run_eval`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import Config  # noqa: E402
from app.observability import Trace  # noqa: E402
from app.services.chatbot_manager import ChatbotManager  # noqa: E402
from app.services.retrieval import (  # noqa: E402
    ABSTAIN_MESSAGE,
    RetrievalEngine,
    extract_citations,
)
from app.services.service_manager import get_service_manager  # noqa: E402
from eval import judge as judge_module  # noqa: E402
from eval import metrics as M  # noqa: E402


@dataclass
class GoldenQuestion:
    """One labelled example.

    ``relevant_sources`` is the coarse label (which files answer this) and
    ``answer_fragments`` is the fine one (strings that must appear in the right
    context). Fragments are what make retrieval metrics meaningful without
    hand-labelling every chunk ID.
    """

    id: str
    question: str
    expected_answer: str = ""
    relevant_sources: list[str] = field(default_factory=list)
    answer_fragments: list[str] = field(default_factory=list)
    should_abstain: bool = False
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict, index: int) -> "GoldenQuestion":
        return cls(
            id=str(data.get("id") or f"q{index}"),
            question=data["question"],
            expected_answer=data.get("expected_answer", ""),
            relevant_sources=list(data.get("relevant_sources") or []),
            answer_fragments=list(data.get("answer_fragments") or []),
            should_abstain=bool(data.get("should_abstain", False)),
            tags=list(data.get("tags") or []),
        )


@dataclass
class QuestionResult:
    id: str
    question: str
    answer: str = ""
    abstained: bool = False
    retrieved_sources: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    error: Optional[str] = None
    judge_reason: str = ""


def load_golden_set(path: str) -> list[GoldenQuestion]:
    """Load JSON array or JSONL."""
    with open(path, "r", encoding="utf-8") as fh:
        content = fh.read().strip()

    if not content:
        raise SystemExit(f"Golden set {path} is empty")

    if content.startswith("["):
        raw = json.loads(content)
    else:
        raw = [json.loads(line) for line in content.splitlines() if line.strip()]

    questions = []
    for index, item in enumerate(raw):
        if "question" not in item:
            raise SystemExit(f"Entry {index} in {path} has no 'question' field")
        questions.append(GoldenQuestion.from_dict(item, index))
    return questions


def config_snapshot() -> dict:
    """Record the knobs that affect quality, so a result is reproducible."""
    return {
        "embed_model": Config.EMBED_MODEL,
        "child_chunk_tokens": Config.CHILD_CHUNK_TOKENS,
        "child_chunk_overlap_tokens": Config.CHILD_CHUNK_OVERLAP_TOKENS,
        "parent_chunk_tokens": Config.PARENT_CHUNK_TOKENS,
        "contextual_retrieval": Config.CONTEXTUAL_RETRIEVAL,
        "hybrid_search": Config.HYBRID_SEARCH,
        "dense_top_k": Config.DENSE_TOP_K,
        "sparse_top_k": Config.SPARSE_TOP_K,
        "use_rerank": Config.USE_RERANK,
        "rerank_model": Config.RERANK_MODEL,
        "rerank_top_n": Config.RERANK_TOP_N,
        "relevance_threshold": Config.RELEVANCE_THRESHOLD,
        "parent_expansion": Config.PARENT_EXPANSION,
        "query_condensation": Config.QUERY_CONDENSATION,
        "multi_query": Config.MULTI_QUERY,
        "use_hyde": Config.USE_HYDE,
        "corrective_rag": Config.CORRECTIVE_RAG,
    }


async def evaluate_question(
    engine: RetrievalEngine,
    question: GoldenQuestion,
    provider: str,
    retrieval_only: bool,
    use_judge: bool,
    k_values: list[int],
) -> QuestionResult:
    result = QuestionResult(id=question.id, question=question.question)
    trace = Trace(operation="eval")
    started = time.perf_counter()

    try:
        # History is deliberately empty: each golden question is evaluated
        # standalone so runs are comparable and order-independent.
        outcome = await engine.retrieve(question.question, history=[], trace=trace)
    except Exception as exc:
        result.error = f"retrieval failed: {type(exc).__name__}: {exc}"
        result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return result

    context_texts = [block.text for block in outcome.context]
    # Retrieval is scored at the source level, since the golden set labels
    # files rather than chunk IDs.
    retrieved_sources: list[str] = []
    for block in outcome.context:
        if block.source not in retrieved_sources:
            retrieved_sources.append(block.source)
    result.retrieved_sources = retrieved_sources

    scores: dict = {}
    if question.relevant_sources:
        for k in k_values:
            scores[f"recall@{k}"] = M.recall_at_k(
                retrieved_sources, question.relevant_sources, k
            )
            scores[f"precision@{k}"] = M.precision_at_k(
                retrieved_sources, question.relevant_sources, k
            )
            scores[f"hit@{k}"] = M.hit_at_k(
                retrieved_sources, question.relevant_sources, k
            )
            scores[f"ndcg@{k}"] = M.ndcg_at_k(
                retrieved_sources, question.relevant_sources, k
            )
        scores["mrr"] = M.mean_reciprocal_rank(
            retrieved_sources, question.relevant_sources
        )

    if question.answer_fragments:
        scores["context_precision"] = M.context_precision(
            context_texts, question.answer_fragments
        )
        scores["context_recall"] = (
            1.0
            if any(
                fragment.strip().lower() in " ".join(context_texts).lower()
                for fragment in question.answer_fragments
                if fragment.strip()
            )
            else 0.0
        )

    result.abstained = outcome.abstained
    scores["abstention_correct"] = M.abstained_correctly(
        outcome.abstained, question.should_abstain
    )

    if retrieval_only:
        result.scores = scores
        result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        result.cost_usd = round(trace.cost_usd, 6)
        return result

    # --- generation ----------------------------------------------------
    if outcome.abstained and not outcome.context:
        answer = ABSTAIN_MESSAGE
        citations: list[dict] = []
    else:
        try:
            generated = await engine.generate(
                outcome.condensed_query, outcome.context, provider, [], trace
            )
            answer = generated.text or ABSTAIN_MESSAGE
            citations = extract_citations(answer, outcome.context)
        except Exception as exc:
            result.error = f"generation failed: {type(exc).__name__}: {exc}"
            result.scores = scores
            result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return result

    result.answer = answer
    refused = answer.strip().startswith(ABSTAIN_MESSAGE[:30])

    if question.answer_fragments:
        scores["answer_fragment_match"] = M.contains_expected(
            answer, question.answer_fragments
        )
    if outcome.context:
        scores["citation_validity"] = M.citation_validity(
            citations, len(outcome.context)
        )
        scores["cited_any"] = 1.0 if citations else 0.0

    scores["refused"] = 1.0 if refused else 0.0
    if question.should_abstain:
        # For an unanswerable question, refusing *is* the correct answer.
        scores["abstention_correct"] = 1.0 if refused else 0.0

    if use_judge:
        verdict = await judge_module.judge(
            question.question, answer, context_texts, question.expected_answer
        )
        if verdict.faithfulness is not None:
            scores["faithfulness"] = verdict.faithfulness
        if verdict.relevance is not None:
            scores["answer_relevance"] = verdict.relevance
        if verdict.correctness is not None:
            scores["judged_correct"] = verdict.correctness
        result.judge_reason = verdict.reason

    result.scores = scores
    result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
    result.cost_usd = round(trace.cost_usd, 6)
    return result


async def run(args) -> dict:
    questions = load_golden_set(args.golden_set)
    if args.limit:
        questions = questions[: args.limit]

    manager = ChatbotManager()
    if not manager.exists(args.chatbot):
        available = ", ".join(manager.chatbots.keys()) or "(none)"
        raise SystemExit(
            f"Chatbot {args.chatbot!r} not found. Available: {available}"
        )

    engine = RetrievalEngine(
        location=manager.location(args.chatbot),
        chunk_store=manager.chunk_store(args.chatbot),
        sparse_store=manager.sparse_store(args.chatbot),
        service_manager=get_service_manager(),
    )

    k_values = sorted({int(k) for k in args.k})
    print(
        f"Evaluating {len(questions)} questions against '{args.chatbot}' "
        f"({'retrieval only' if args.retrieval_only else f'provider={args.provider}'})"
    )
    print(f"Config: {json.dumps(config_snapshot())}\n")

    # Bounded concurrency: enough to finish quickly, not enough to trip the
    # provider rate limits mid-run and pollute the numbers with errors.
    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    completed = 0

    async def guarded(question):
        nonlocal completed
        async with semaphore:
            outcome = await evaluate_question(
                engine,
                question,
                args.provider,
                args.retrieval_only,
                not args.no_judge and not args.retrieval_only,
                k_values,
            )
            completed += 1
            marker = "!" if outcome.error else "."
            print(marker, end="", flush=True)
            if completed % 50 == 0:
                print(f" {completed}/{len(questions)}", flush=True)
            return outcome

    started = time.perf_counter()
    results = await asyncio.gather(*(guarded(q) for q in questions))
    elapsed = time.perf_counter() - started
    print(f"\nFinished in {elapsed:.1f}s\n")

    accumulator = M.MetricAccumulator()
    for item in results:
        for name, value in item.scores.items():
            accumulator.add(name, value)
        accumulator.add("latency_ms", item.latency_ms)
        accumulator.add("cost_usd", item.cost_usd)

    errors = [r for r in results if r.error]
    summary = accumulator.summary()

    report = {
        "chatbot": args.chatbot,
        "questions": len(results),
        "errors": len(errors),
        "provider": None if args.retrieval_only else args.provider,
        "retrieval_only": args.retrieval_only,
        "judged": not args.no_judge and not args.retrieval_only,
        "elapsed_seconds": round(elapsed, 2),
        "config": config_snapshot(),
        "metrics": summary,
        "results": [asdict(r) for r in results],
    }

    print_report(report, args.baseline)

    if errors:
        print(f"\n{len(errors)} question(s) errored:")
        for item in errors[:10]:
            print(f"  [{item.id}] {item.error}")

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nSaved results to {args.save}")

    return report


def print_report(report: dict, baseline_path: Optional[str]) -> None:
    metrics = report["metrics"]

    baseline_metrics: dict = {}
    if baseline_path:
        try:
            with open(baseline_path, "r", encoding="utf-8") as fh:
                baseline_metrics = json.load(fh).get("metrics", {})
        except (OSError, ValueError) as exc:
            print(f"Could not read baseline {baseline_path}: {exc}\n")

    retrieval_names = [
        n
        for n in metrics
        if n.startswith(("recall@", "precision@", "hit@", "ndcg@"))
        or n in {"mrr", "context_precision", "context_recall"}
    ]
    generation_names = [
        n
        for n in metrics
        if n
        in {
            "faithfulness",
            "answer_relevance",
            "judged_correct",
            "answer_fragment_match",
            "citation_validity",
            "cited_any",
            "abstention_correct",
            "refused",
        }
    ]
    operational_names = [n for n in metrics if n in {"latency_ms", "cost_usd"}]

    def section(title: str, names: list[str]) -> None:
        if not names:
            return
        print(title)
        print("-" * 72)
        if baseline_metrics:
            print(f"{'metric':<28}{'baseline':>12}{'current':>12}{'delta':>12}")
        else:
            print(f"{'metric':<28}{'value':>12}")

        for name in sorted(names):
            current = metrics[name]
            if baseline_metrics:
                before = baseline_metrics.get(name)
                if before is None:
                    print(f"{name:<28}{'--':>12}{current:>12.4f}{'--':>12}")
                else:
                    delta = current - before
                    arrow = "+" if delta > 0 else ""
                    print(
                        f"{name:<28}{before:>12.4f}{current:>12.4f}"
                        f"{arrow + format(delta, '.4f'):>12}"
                    )
            else:
                print(f"{name:<28}{current:>12.4f}")
        print()

    print("=" * 72)
    print(
        f"EVALUATION: {report['questions']} questions, "
        f"{report['errors']} errors, {report['elapsed_seconds']}s"
    )
    print("=" * 72 + "\n")

    section("RETRIEVAL", retrieval_names)
    section("GENERATION", generation_names)
    section("OPERATIONAL", operational_names)

    total_cost = metrics.get("cost_usd", 0.0) * report["questions"]
    print(f"Estimated total run cost: ${total_cost:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG pipeline against a golden question set."
    )
    parser.add_argument(
        "--chatbot", required=True, help="Chatbot ID holding the ingested corpus"
    )
    parser.add_argument(
        "--golden-set",
        default="eval/golden_set.json",
        help="Path to the labelled question set (JSON array or JSONL)",
    )
    parser.add_argument(
        "--provider",
        default=Config.DEFAULT_PROVIDER,
        help="LLM provider for generation",
    )
    parser.add_argument(
        "--k",
        nargs="+",
        default=[1, 3, 5],
        help="k values for recall/precision/ndcg (default: 1 3 5)",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip generation and judging -- fast and nearly free",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Generate answers but skip LLM-as-judge scoring",
    )
    parser.add_argument("--baseline", help="Baseline results JSON to diff against")
    parser.add_argument("--save", help="Write this run's results to this path")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N questions")
    parser.add_argument(
        "--concurrency", type=int, default=4, help="Concurrent questions (default: 4)"
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        help=(
            "Exit non-zero if the primary metric falls below this value. "
            "Use in CI to block retrieval regressions."
        ),
    )
    parser.add_argument(
        "--fail-metric",
        default="recall@5",
        help="Which metric --fail-under applies to (default: recall@5)",
    )

    args = parser.parse_args()
    report = asyncio.run(run(args))

    if args.fail_under is not None:
        value = report["metrics"].get(args.fail_metric)
        if value is None:
            print(
                f"\nFAIL: metric {args.fail_metric!r} was not produced by this run"
            )
            raise SystemExit(2)
        if value < args.fail_under:
            print(
                f"\nFAIL: {args.fail_metric} = {value:.4f} < threshold "
                f"{args.fail_under:.4f}"
            )
            raise SystemExit(1)
        print(f"\nPASS: {args.fail_metric} = {value:.4f} >= {args.fail_under:.4f}")


if __name__ == "__main__":
    main()
