"""The retrieval pipeline.

The original was three lines: embed the raw question, take ``top_k=3`` by cosine
similarity, concatenate. This replaces it with:

1. **Query condensation** -- rewrite a follow-up into a standalone question, so
   "what about the second one?" retrieves something meaningful.
2. **Query expansion** -- paraphrases (multi-query) and optionally a
   hypothetical answer (HyDE), since questions and answers occupy different
   regions of embedding space.
3. **Hybrid search** -- dense vectors plus BM25, fused with Reciprocal Rank
   Fusion.
4. **Reranking** -- a cross-encoder scores each candidate against the query.
5. **Thresholding and abstention** -- weak context is dropped, and if nothing
   clears the bar the pipeline says so instead of guessing.
6. **Parent expansion** -- small chunks match, larger sections get read.
7. **Corrective RAG** -- grade the context, retry once with a rewritten query
   if it is inadequate.
8. **Citations** -- numbered sources, with the model instructed to attribute
   every claim.
"""

import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

from app.config import Config
from app.observability import Trace
from app.services import llm
from app.services.chunk_store import ChunkStore
from app.services.service_manager import Location, ServiceManager
from app.services.sparse_index import SparseIndexStore


class RetrievalError(Exception):
    pass


ABSTAIN_MESSAGE = (
    "I cannot find the answer in the provided documents."
)


@dataclass
class Candidate:
    """One retrieved chunk, with provenance for debugging and citations."""

    id: str
    text: str
    source: str
    parent_id: Optional[str] = None
    page: Optional[int] = None
    heading: Optional[str] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    fused_score: float = 0.0
    rerank_score: Optional[float] = None
    retrieved_by: set[str] = field(default_factory=set)

    @property
    def final_score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.fused_score

    def citation(self) -> str:
        if self.page is not None:
            return f"{self.source}, p.{self.page}"
        return self.source


@dataclass
class ContextBlock:
    """A numbered source as presented to the model."""

    number: int
    text: str
    source: str
    citation: str
    score: float
    page: Optional[int] = None
    heading: Optional[str] = None
    chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "number": self.number,
            "source": self.source,
            "citation": self.citation,
            "page": self.page,
            "heading": self.heading,
            "score": round(self.score, 4),
            "text": self.text,
        }


@dataclass
class RetrievalOutcome:
    query: str
    condensed_query: str
    query_variants: list[str]
    candidates: list[Candidate]
    context: list[ContextBlock]
    abstained: bool
    grade: Optional[str] = None
    retries: int = 0

    @property
    def top_score(self) -> float:
        return max((c.final_score for c in self.candidates), default=0.0)


# ------------------------------------------------------------------ prompts

_CONDENSE_SYSTEM = (
    "Rewrite the user's latest message as a standalone question that can be "
    "understood without the conversation. Resolve pronouns and references using "
    "the history. Keep the original wording and language where possible. If the "
    "message is already standalone, return it unchanged. Return only the "
    "question, with no preamble."
)

_MULTI_QUERY_SYSTEM = (
    "You generate alternative phrasings of a search query to improve document "
    "retrieval. Vary the vocabulary and specificity; preserve the intent. Return "
    "a JSON array of strings and nothing else."
)

_HYDE_SYSTEM = (
    "Write a short, plausible passage that would answer the question if it "
    "appeared in a reference document. Be specific and factual in tone. Two to "
    "four sentences. This text is used only as a retrieval probe, so do not "
    "hedge or mention that you are speculating."
)

_GRADE_SYSTEM = (
    "You judge whether retrieved excerpts contain enough information to answer a "
    "question. Reply with JSON only: "
    '{"sufficient": true|false, "reason": "<one short sentence>", '
    '"better_query": "<an improved search query, or empty string>"}'
)

_ANSWER_SYSTEM = (
    "You are a precise document question-answering assistant.\n"
    "\n"
    "Rules:\n"
    "1. Answer using ONLY the numbered sources provided. Do not use outside "
    "knowledge and do not guess.\n"
    "2. Cite the source number in square brackets after every claim, e.g. "
    "\"Revenue grew 12% [2].\" Cite multiple sources as [1][3] when relevant.\n"
    "3. If the sources do not contain the answer, reply exactly: "
    f"\"{ABSTAIN_MESSAGE}\" and nothing else.\n"
    "4. If the sources conflict, say so and cite each side.\n"
    "5. Be concise. Do not repeat the question or describe your process."
)


# --------------------------------------------------------------- the engine


class RetrievalEngine:
    """Owns one chatbot's retrieval configuration and stores."""

    def __init__(
        self,
        location: Location,
        chunk_store: ChunkStore,
        sparse_store: SparseIndexStore,
        service_manager: ServiceManager,
    ):
        self.location = location
        self.chunk_store = chunk_store
        self.sparse_store = sparse_store
        self.service_manager = service_manager

    # --------------------------------------------------- query understanding

    async def condense_query(
        self, query: str, history: list[dict], trace: Optional[Trace] = None
    ) -> str:
        """Rewrite a context-dependent follow-up into a standalone question.

        Without this the raw follow-up is embedded directly, so retrieval for
        "and the second one?" is effectively random -- while the pasted history
        makes the answer *look* coherent. That combination is the worst case:
        wrong retrieval, confident output.
        """
        if not Config.QUERY_CONDENSATION or not history:
            return query

        turns = history[-Config.HISTORY_TURNS_IN_PROMPT :]
        transcript = "\n".join(
            f"User: {turn.get('query', '')}\nAssistant: {turn.get('answer', '')}"
            for turn in turns
        )
        prompt = f"Conversation:\n{transcript}\n\nLatest message: {query}\n\nStandalone question:"

        try:
            result = await llm.utility_complete(
                prompt, system=_CONDENSE_SYSTEM, max_tokens=150
            )
        except llm.LLMError:
            return query  # Degrade to the raw query rather than failing.

        if trace is not None:
            trace.record_usage(result.model, result.input_tokens, result.output_tokens)

        rewritten = result.text.strip().strip('"')
        # Guard against a model that returns an explanation or an empty string.
        if not rewritten or len(rewritten) > 4 * len(query) + 200:
            return query
        return rewritten

    async def expand_query(
        self, query: str, trace: Optional[Trace] = None
    ) -> list[str]:
        """Return the query plus paraphrases and (optionally) a HyDE probe."""
        variants = [query]

        tasks = []
        if Config.MULTI_QUERY and Config.MULTI_QUERY_COUNT > 0:
            tasks.append(("multi", self._multi_query(query)))
        if Config.USE_HYDE:
            tasks.append(("hyde", self._hyde(query)))

        if not tasks:
            return variants

        results = await asyncio.gather(
            *(coro for _, coro in tasks), return_exceptions=True
        )

        for (kind, _), result in zip(tasks, results):
            if isinstance(result, BaseException):
                continue
            texts, usage = result
            if usage and trace is not None:
                trace.record_usage(*usage)
            for text in texts:
                if text and text not in variants:
                    variants.append(text)

        return variants

    async def _multi_query(self, query: str):
        prompt = (
            f"Query: {query}\n\n"
            f"Generate {Config.MULTI_QUERY_COUNT} alternative phrasings as a JSON array."
        )
        result = await llm.utility_complete(
            prompt, system=_MULTI_QUERY_SYSTEM, max_tokens=250
        )
        parsed = llm.parse_json_loosely(result.text)
        texts: list[str] = []
        if isinstance(parsed, list):
            texts = [
                str(item).strip()
                for item in parsed[: Config.MULTI_QUERY_COUNT]
                if str(item).strip()
            ]
        usage = (result.model, result.input_tokens, result.output_tokens)
        return texts, usage

    async def _hyde(self, query: str):
        result = await llm.utility_complete(
            f"Question: {query}\n\nPassage:", system=_HYDE_SYSTEM, max_tokens=200
        )
        text = result.text.strip()
        usage = (result.model, result.input_tokens, result.output_tokens)
        return ([text] if text else []), usage

    # ------------------------------------------------------------- retrieval

    async def _dense_search(
        self, queries: list[str]
    ) -> tuple[dict[str, Candidate], list[list[str]]]:
        """Dense search over every query variant.

        Returns the candidates keyed by chunk ID plus one ranked ID list per
        variant, which is what Reciprocal Rank Fusion consumes. Returning the
        ranked lists rather than stashing them on ``self`` keeps the engine
        safe to share across concurrent requests.
        """
        vectors = await self.service_manager.embed_queries(queries)

        searches = await asyncio.gather(
            *(
                self.service_manager.query(
                    vector, self.location, top_k=Config.DENSE_TOP_K
                )
                for vector in vectors
            ),
            return_exceptions=True,
        )

        ranked_lists: list[list[str]] = []
        candidates: dict[str, Candidate] = {}

        for search in searches:
            if isinstance(search, BaseException):
                # One failed variant should not sink the query.
                continue
            order: list[str] = []
            for match in search:
                chunk_id = match.get("id")
                if not chunk_id:
                    continue
                metadata = match.get("metadata") or {}
                order.append(chunk_id)
                score = match.get("score", 0.0)
                existing = candidates.get(chunk_id)
                if existing is None:
                    candidates[chunk_id] = Candidate(
                        id=chunk_id,
                        text=metadata.get("text", ""),
                        source=metadata.get("source", "unknown"),
                        parent_id=metadata.get("parent_id"),
                        page=metadata.get("page"),
                        heading=metadata.get("heading"),
                        dense_score=score,
                        retrieved_by={"dense"},
                    )
                else:
                    existing.dense_score = max(existing.dense_score or 0.0, score)
                    existing.retrieved_by.add("dense")
            if order:
                ranked_lists.append(order)

        return candidates, ranked_lists

    def _sparse_search(self, queries: list[str]) -> tuple[dict[str, float], list[list[str]]]:
        """BM25 over every query variant."""
        scores: dict[str, float] = {}
        ranked_lists: list[list[str]] = []

        for query in queries:
            hits = self.sparse_store.search(query, Config.SPARSE_TOP_K)
            if not hits:
                continue
            ranked_lists.append([chunk_id for chunk_id, _ in hits])
            for chunk_id, score in hits:
                scores[chunk_id] = max(scores.get(chunk_id, 0.0), score)

        return scores, ranked_lists

    @staticmethod
    def _reciprocal_rank_fusion(
        ranked_lists: list[list[str]], k: int
    ) -> dict[str, float]:
        """Fuse ranked lists by 1/(k + rank).

        RRF is used instead of score normalization because BM25 scores and
        cosine similarities are not on comparable scales, and rank is robust to
        that without needing per-corpus calibration.
        """
        fused: dict[str, float] = {}
        for ranked in ranked_lists:
            for rank, chunk_id in enumerate(ranked, start=1):
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
        return fused

    async def retrieve(
        self,
        query: str,
        history: Optional[list[dict]] = None,
        trace: Optional[Trace] = None,
    ) -> RetrievalOutcome:
        """Run the full retrieval pipeline, including one corrective retry."""
        span = trace.span if trace else _null_span
        history = history or []

        with span("condense") as attrs:
            condensed = await self.condense_query(query, history, trace)
            attrs["rewritten"] = condensed != query

        outcome = await self._retrieve_once(condensed, trace)

        retries = 0
        if Config.CORRECTIVE_RAG and not outcome.abstained:
            for _ in range(max(0, Config.CORRECTIVE_MAX_RETRIES)):
                with span("grade") as attrs:
                    grade, better_query = await self._grade_context(
                        condensed, outcome.context, trace
                    )
                    attrs["grade"] = grade
                outcome.grade = grade
                if grade == "sufficient" or not better_query:
                    break

                retries += 1
                with span("corrective_retry", query=better_query):
                    retry_outcome = await self._retrieve_once(better_query, trace)

                # Keep the retry only if it actually scored better.
                if retry_outcome.top_score > outcome.top_score:
                    retry_outcome.condensed_query = condensed
                    retry_outcome.query = query
                    outcome = retry_outcome
                    outcome.grade = grade
                break

        outcome.query = query
        outcome.condensed_query = condensed
        outcome.retries = retries
        return outcome

    async def _retrieve_once(
        self, query: str, trace: Optional[Trace] = None
    ) -> RetrievalOutcome:
        span = trace.span if trace else _null_span

        with span("expand") as attrs:
            variants = await self.expand_query(query, trace)
            attrs["variants"] = len(variants)

        with span("dense_search", variants=len(variants)) as attrs:
            try:
                candidates, dense_ranked = await self._dense_search(variants)
            except Exception as exc:
                # Hybrid search means BM25 can still answer if Pinecone is down.
                candidates, dense_ranked = {}, []
                attrs["error"] = f"{type(exc).__name__}: {exc}"
            attrs["hits"] = len(candidates)
            if trace is not None:
                trace.record_usage(
                    Config.EMBED_MODEL, sum(len(v) // 4 for v in variants), 0
                )

        sparse_ranked: list[list[str]] = []
        if Config.HYBRID_SEARCH:
            with span("sparse_search", variants=len(variants)) as attrs:
                sparse_scores, sparse_ranked = await asyncio.to_thread(
                    self._sparse_search, variants
                )
                attrs["hits"] = len(sparse_scores)

                # BM25 can surface chunks dense search missed entirely -- that
                # is the whole point of the sparse channel. Those need to be
                # promoted to real candidates, with text pulled from the
                # sparse corpus, or hybrid search would silently degrade to
                # dense-only reordering.
                missing = [
                    chunk_id for chunk_id in sparse_scores if chunk_id not in candidates
                ]
                records = (
                    await asyncio.to_thread(self.sparse_store.get_documents, missing)
                    if missing
                    else {}
                )
                attrs["sparse_only"] = len(records)

                for chunk_id, score in sparse_scores.items():
                    existing = candidates.get(chunk_id)
                    if existing is not None:
                        existing.sparse_score = score
                        existing.retrieved_by.add("sparse")
                        continue

                    record = records.get(chunk_id)
                    if record is None:
                        continue
                    candidates[chunk_id] = Candidate(
                        id=chunk_id,
                        text=record.get("text", ""),
                        source=record.get("source", "unknown"),
                        parent_id=record.get("parent_id"),
                        page=record.get("page"),
                        heading=record.get("heading"),
                        sparse_score=score,
                        retrieved_by={"sparse"},
                    )

        with span("fuse") as attrs:
            fused = self._reciprocal_rank_fusion(
                dense_ranked + sparse_ranked, Config.RRF_K
            )
            for chunk_id, score in fused.items():
                candidate = candidates.get(chunk_id)
                if candidate is not None:
                    candidate.fused_score = score

            ordered = sorted(
                candidates.values(), key=lambda c: c.fused_score, reverse=True
            )
            attrs["candidates"] = len(ordered)

        if not ordered:
            return RetrievalOutcome(
                query=query,
                condensed_query=query,
                query_variants=variants,
                candidates=[],
                context=[],
                abstained=True,
            )

        # --- rerank ----------------------------------------------------
        shortlist = ordered[: Config.RERANK_CANDIDATES]
        if Config.USE_RERANK and shortlist:
            with span("rerank", candidates=len(shortlist)) as attrs:
                try:
                    ranked = await self.service_manager.rerank(
                        query,
                        [c.text for c in shortlist],
                        top_n=Config.RERANK_TOP_N,
                    )
                except Exception:
                    # Reranking is an improvement, not a dependency: fall back
                    # to fusion order rather than failing the request.
                    ranked = []
                    attrs["fallback"] = "fusion_order"

                if ranked:
                    reranked: list[Candidate] = []
                    for index, score in ranked:
                        if 0 <= index < len(shortlist):
                            shortlist[index].rerank_score = score
                            reranked.append(shortlist[index])
                    shortlist = reranked
                    attrs["kept"] = len(shortlist)
                else:
                    shortlist = shortlist[: Config.RERANK_TOP_N]
        else:
            shortlist = shortlist[: Config.RERANK_TOP_N]

        # --- threshold and abstain -------------------------------------
        top_score = max((c.final_score for c in shortlist), default=0.0)
        abstained = top_score < Config.ABSTAIN_THRESHOLD

        if Config.USE_RERANK:
            kept = [c for c in shortlist if c.final_score >= Config.RELEVANCE_THRESHOLD]
            # Always keep at least the best chunk so the model can say the
            # document is silent on the topic, rather than seeing nothing.
            selected = kept or shortlist[:1]
        else:
            selected = shortlist

        with span("build_context", selected=len(selected)) as attrs:
            context = await asyncio.to_thread(self._build_context, selected)
            attrs["blocks"] = len(context)

        return RetrievalOutcome(
            query=query,
            condensed_query=query,
            query_variants=variants,
            candidates=selected,
            context=context,
            abstained=abstained or not context,
        )

    def _build_context(self, candidates: list[Candidate]) -> list[ContextBlock]:
        """Turn candidates into numbered source blocks.

        With parent expansion on, each candidate is replaced by its parent
        section and duplicate parents are merged -- so two chunks from the same
        section become one source, not two copies of the same text.
        """
        if not Config.PARENT_EXPANSION:
            return [
                ContextBlock(
                    number=i,
                    text=c.text,
                    source=c.source,
                    citation=c.citation(),
                    score=c.final_score,
                    page=c.page,
                    heading=c.heading,
                    chunk_ids=[c.id],
                )
                for i, c in enumerate(candidates, start=1)
            ]

        parent_ids = [c.parent_id for c in candidates if c.parent_id]
        parents = self.chunk_store.get_parents(parent_ids) if parent_ids else {}

        blocks: list[ContextBlock] = []
        seen_parents: dict[str, ContextBlock] = {}

        for candidate in candidates:
            parent = parents.get(candidate.parent_id) if candidate.parent_id else None

            if parent is None:
                # No parent on record (legacy data, or parent store pruned):
                # the child chunk is still perfectly usable.
                blocks.append(
                    ContextBlock(
                        number=len(blocks) + 1,
                        text=candidate.text,
                        source=candidate.source,
                        citation=candidate.citation(),
                        score=candidate.final_score,
                        page=candidate.page,
                        heading=candidate.heading,
                        chunk_ids=[candidate.id],
                    )
                )
                continue

            existing = seen_parents.get(parent.id)
            if existing is not None:
                # Merge: keep the better score, note the extra chunk.
                existing.score = max(existing.score, candidate.final_score)
                existing.chunk_ids.append(candidate.id)
                continue

            block = ContextBlock(
                number=len(blocks) + 1,
                text=parent.text,
                source=parent.source,
                citation=parent.citation(),
                score=candidate.final_score,
                page=parent.page_start,
                heading=parent.heading,
                chunk_ids=[candidate.id],
            )
            blocks.append(block)
            seen_parents[parent.id] = block

        # Renumber after merging so the numbers the model sees are contiguous.
        for index, block in enumerate(blocks, start=1):
            block.number = index
        return blocks

    # -------------------------------------------------------------- grading

    async def _grade_context(
        self, query: str, context: list[ContextBlock], trace: Optional[Trace] = None
    ) -> tuple[str, str]:
        """Corrective RAG: decide whether the context can answer the question."""
        if not context:
            return "insufficient", query

        excerpts = "\n\n".join(
            f"[{b.number}] {b.text[:800]}" for b in context[:5]
        )
        prompt = f"Question: {query}\n\nExcerpts:\n{excerpts}\n\nJSON verdict:"

        try:
            result = await llm.utility_complete(
                prompt, system=_GRADE_SYSTEM, max_tokens=200
            )
        except llm.LLMError:
            # If the grader is unavailable, trust the retrieval scores.
            return "unknown", ""

        if trace is not None:
            trace.record_usage(result.model, result.input_tokens, result.output_tokens)

        parsed = llm.parse_json_loosely(result.text)
        if not isinstance(parsed, dict):
            return "unknown", ""

        sufficient = bool(parsed.get("sufficient"))
        better = str(parsed.get("better_query") or "").strip()
        return ("sufficient" if sufficient else "insufficient"), better

    # ----------------------------------------------------------- generation

    @staticmethod
    def build_messages(
        query: str,
        context: list[ContextBlock],
        history: Optional[list[dict]] = None,
    ) -> list[llm.Message]:
        """Assemble the generation prompt.

        History is included for tone and coreference only; retrieval already
        used the condensed query. The sources are numbered so citations are
        checkable.
        """
        if context:
            sources = "\n\n".join(
                f"[{block.number}] Source: {block.citation}\n{block.text}"
                for block in context
            )
        else:
            sources = "(no sources retrieved)"

        messages = [llm.Message(role="system", content=_ANSWER_SYSTEM)]

        for turn in (history or [])[-Config.HISTORY_TURNS_IN_PROMPT :]:
            user_text = (turn.get("query") or "").strip()
            assistant_text = (turn.get("answer") or "").strip()
            if user_text:
                messages.append(llm.Message(role="user", content=user_text))
            if assistant_text:
                messages.append(llm.Message(role="assistant", content=assistant_text))

        messages.append(
            llm.Message(
                role="user",
                content=(
                    f"Numbered sources:\n{sources}\n\n"
                    f"Question: {query}\n\n"
                    "Answer using only these sources, citing source numbers."
                ),
            )
        )
        return messages

    async def generate(
        self,
        query: str,
        context: list[ContextBlock],
        provider: str,
        history: Optional[list[dict]] = None,
        trace: Optional[Trace] = None,
    ) -> llm.LLMResult:
        messages = self.build_messages(query, context, history)
        result = await llm.complete(messages, provider=provider)
        if trace is not None:
            trace.record_usage(result.model, result.input_tokens, result.output_tokens)
        return result

    async def generate_stream(
        self,
        query: str,
        context: list[ContextBlock],
        provider: str,
        history: Optional[list[dict]] = None,
    ) -> AsyncIterator[str]:
        messages = self.build_messages(query, context, history)
        impl = llm.get_provider(provider)
        async for piece in impl.stream(
            messages,
            temperature=Config.GENERATION_TEMPERATURE,
            max_tokens=Config.GENERATION_MAX_TOKENS,
        ):
            yield piece


def extract_citations(answer: str, context: list[ContextBlock]) -> list[dict]:
    """Map the [n] markers the model emitted back to real sources.

    Only markers that correspond to a real numbered source are returned, so a
    hallucinated "[9]" cannot invent a citation.
    """
    import re

    cited_numbers = {
        int(match) for match in re.findall(r"\[(\d{1,2})\]", answer or "")
    }
    by_number = {block.number: block for block in context}

    citations = []
    for number in sorted(cited_numbers):
        block = by_number.get(number)
        if block is None:
            continue
        citations.append(
            {
                "number": number,
                "source": block.source,
                "citation": block.citation,
                "page": block.page,
                "heading": block.heading,
                "score": round(block.score, 4),
            }
        )
    return citations


class _NullSpan:
    def __init__(self):
        self.attrs: dict = {}

    def __enter__(self):
        return self.attrs

    def __exit__(self, *exc_info):
        return False


def _null_span(name: str, **attributes):  # noqa: ARG001 - signature parity
    return _NullSpan()
