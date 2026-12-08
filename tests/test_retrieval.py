"""Tests for hybrid retrieval, fusion, reranking, and abstention.

Pinecone and Cohere are stubbed, so these run offline and deterministically.
What is being tested is the pipeline's *logic* -- fusion, thresholds, parent
expansion, citation mapping -- not the providers.
"""

import asyncio

import pytest

from app.config import Config
from app.services.chunk_store import ChunkStore, ParentRecord
from app.services.retrieval import (
    RetrievalEngine,
    extract_citations,
)
from app.services.service_manager import Location, cosine_similarity
from app.services.sparse_index import BM25, SparseDocument, SparseIndexStore, tokenize


# --------------------------------------------------------------------- BM25


class TestTokenize:
    def test_lowercases_and_splits(self):
        assert "hello" in tokenize("Hello World")

    def test_drops_stopwords(self):
        tokens = tokenize("the quick brown fox and the dog")
        assert "the" not in tokens and "and" not in tokens
        assert "quick" in tokens

    def test_preserves_versioned_and_hyphenated_terms(self):
        """Exact-term matching is the whole reason the sparse channel exists."""
        assert "v3.0" in tokenize("Release v3.0 notes")
        assert "error-404" in tokenize("The error-404 page")
        assert "gpt-4o" in tokenize("Using gpt-4o today")

    def test_drops_single_characters(self):
        assert "x" not in tokenize("x marks the spot")


class TestBM25:
    def _index(self):
        return BM25(
            [
                SparseDocument(id="d1", text="The refund window is 30 days for annual plans"),
                SparseDocument(id="d2", text="Shipping takes 5 business days domestically"),
                SparseDocument(id="d3", text="Error code 429 means the rate limit was exceeded"),
                SparseDocument(id="d4", text="Our team is based in Berlin and Lisbon"),
            ]
        )

    def test_finds_exact_numeric_term(self):
        results = self._index().search("429", top_k=3)
        assert results and results[0][0] == "d3"

    def test_finds_exact_phrase_terms(self):
        results = self._index().search("refund window", top_k=3)
        assert results and results[0][0] == "d1"

    def test_returns_nothing_for_unknown_terms(self):
        assert self._index().search("quantum chromodynamics", top_k=3) == []

    def test_empty_query_returns_nothing(self):
        assert self._index().search("", top_k=3) == []
        assert self._index().search("the and of", top_k=3) == []

    def test_empty_corpus_returns_nothing(self):
        assert BM25([]).search("anything", top_k=3) == []

    def test_scores_are_descending(self):
        results = self._index().search("days", top_k=4)
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_respects_top_k(self):
        assert len(self._index().search("days", top_k=1)) == 1


class TestSparseIndexStore:
    def test_round_trip(self, tmp_path):
        store = SparseIndexStore(str(tmp_path))
        store.replace_source(
            "a.txt",
            [
                SparseDocument(id="a#c0", text="alpha beta gamma", parent_id="a#p0"),
                SparseDocument(id="a#c1", text="delta epsilon zeta", parent_id="a#p0"),
            ],
        )
        assert store.document_count() == 2
        results = store.search("gamma", top_k=5)
        assert results and results[0][0] == "a#c0"

    def test_replace_source_removes_previous_generation(self, tmp_path):
        """Re-upload must not leave the old text matching queries."""
        store = SparseIndexStore(str(tmp_path))
        store.replace_source("a.txt", [SparseDocument(id="a#c0", text="obsolete content")])
        store.replace_source("a.txt", [SparseDocument(id="a#c0", text="fresh content")])

        assert store.document_count() == 1
        assert store.search("obsolete", top_k=5) == []
        assert store.search("fresh", top_k=5)

    def test_sources_are_independent(self, tmp_path):
        store = SparseIndexStore(str(tmp_path))
        store.replace_source("a.txt", [SparseDocument(id="a#c0", text="apple")])
        store.replace_source("b.txt", [SparseDocument(id="b#c0", text="banana")])
        store.remove_source("a.txt")

        assert store.search("apple", top_k=5) == []
        assert store.search("banana", top_k=5)

    def test_get_documents_returns_provenance(self, tmp_path):
        store = SparseIndexStore(str(tmp_path))
        store.replace_source(
            "a.txt",
            [SparseDocument(id="a#c0", text="text", parent_id="a#p0", page=3)],
        )
        records = store.get_documents(["a#c0"])
        assert records["a#c0"]["parent_id"] == "a#p0"
        assert records["a#c0"]["page"] == 3
        assert records["a#c0"]["source"] == "a.txt"

    def test_cache_invalidates_on_write(self, tmp_path):
        store = SparseIndexStore(str(tmp_path))
        store.replace_source("a.txt", [SparseDocument(id="a#c0", text="first")])
        store.search("first", top_k=1)  # Populate the cached BM25 index.
        store.replace_source("a.txt", [SparseDocument(id="a#c0", text="second")])
        assert store.search("second", top_k=1)
        assert store.search("first", top_k=1) == []


# ---------------------------------------------------------------------- RRF


class TestReciprocalRankFusion:
    def test_agreement_outranks_single_list_top_hit(self):
        """A document both channels like should beat one only dense likes.

        This is the property that makes hybrid search work: rank agreement
        across independent retrievers is a stronger signal than depth in one.
        """
        dense = ["a", "b", "c"]
        sparse = ["b", "d", "e"]
        fused = RetrievalEngine._reciprocal_rank_fusion([dense, sparse], k=60)
        assert fused["b"] > fused["a"]

    def test_scores_decrease_with_rank(self):
        fused = RetrievalEngine._reciprocal_rank_fusion([["a", "b", "c"]], k=60)
        assert fused["a"] > fused["b"] > fused["c"]

    def test_empty_input(self):
        assert RetrievalEngine._reciprocal_rank_fusion([], k=60) == {}

    def test_k_dampens_rank_differences(self):
        small = RetrievalEngine._reciprocal_rank_fusion([["a", "b"]], k=1)
        large = RetrievalEngine._reciprocal_rank_fusion([["a", "b"]], k=1000)
        assert (small["a"] - small["b"]) > (large["a"] - large["b"])


# ------------------------------------------------------------------- stubs


class FakeServiceManager:
    """Stand-in for Pinecone + Cohere with scripted responses."""

    def __init__(self, matches=None, rerank_scores=None, fail_dense=False):
        self._matches = matches or []
        self._rerank_scores = rerank_scores
        self._fail_dense = fail_dense
        self.rerank_calls = 0

    async def embed_queries(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]

    async def embed_query(self, text):
        return [0.1, 0.2, 0.3]

    async def query(self, vector, location, top_k, metadata_filter=None):
        if self._fail_dense:
            raise RuntimeError("pinecone unavailable")
        return self._matches[:top_k]

    async def rerank(self, query, documents, top_n):
        self.rerank_calls += 1
        if self._rerank_scores is not None:
            return self._rerank_scores[:top_n]
        # Default: preserve input order with descending synthetic scores.
        return [(i, 0.9 - i * 0.1) for i in range(min(top_n, len(documents)))]


def make_match(chunk_id, text, source="doc.pdf", score=0.8, parent_id=None, page=None):
    metadata = {"text": text, "source": source}
    if parent_id:
        metadata["parent_id"] = parent_id
    if page is not None:
        metadata["page"] = page
    return {"id": chunk_id, "score": score, "metadata": metadata}


def build_engine(tmp_path, service_manager, sparse_docs=None, parents=None):
    chunk_store = ChunkStore(str(tmp_path))
    sparse_store = SparseIndexStore(str(tmp_path))

    if sparse_docs:
        sparse_store.replace_source("doc.pdf", sparse_docs)
    if parents:
        chunk_store.replace_source(
            "doc.pdf", "key", parents, [f"{p.id}-child" for p in parents]
        )

    return RetrievalEngine(
        location=Location(index_name="test-index", namespace="test-ns"),
        chunk_store=chunk_store,
        sparse_store=sparse_store,
        service_manager=service_manager,
    )


# ------------------------------------------------------------- the pipeline


class TestRetrievalPipeline:
    def test_dense_only_retrieval(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "HYBRID_SEARCH", False)
        monkeypatch.setattr(Config, "PARENT_EXPANSION", False)

        service = FakeServiceManager(
            matches=[
                make_match("c1", "The refund window is 30 days."),
                make_match("c2", "Shipping takes five days."),
            ]
        )
        engine = build_engine(tmp_path, service)
        outcome = asyncio.run(engine.retrieve("refund window", history=[]))

        assert not outcome.abstained
        assert outcome.context
        assert "refund" in outcome.context[0].text.lower()

    def test_sparse_only_hit_is_promoted_to_candidate(self, tmp_path, monkeypatch):
        """BM25 finding something dense search missed is the point of hybrid.

        If sparse-only hits were dropped, hybrid search would silently degrade
        to re-ranking the dense results.
        """
        monkeypatch.setattr(Config, "HYBRID_SEARCH", True)
        monkeypatch.setattr(Config, "PARENT_EXPANSION", False)

        service = FakeServiceManager(matches=[])  # Dense finds nothing.
        engine = build_engine(
            tmp_path,
            service,
            sparse_docs=[
                SparseDocument(id="s1", text="Error code 429 means rate limited")
            ],
        )
        outcome = asyncio.run(engine.retrieve("429", history=[]))

        assert outcome.context, "sparse-only hit should still produce context"
        assert "429" in outcome.context[0].text

    def test_survives_dense_backend_failure(self, tmp_path, monkeypatch):
        """With BM25 available, a Pinecone outage degrades instead of failing."""
        monkeypatch.setattr(Config, "HYBRID_SEARCH", True)
        monkeypatch.setattr(Config, "PARENT_EXPANSION", False)

        service = FakeServiceManager(fail_dense=True)
        engine = build_engine(
            tmp_path,
            service,
            sparse_docs=[SparseDocument(id="s1", text="Refunds take 30 days")],
        )
        outcome = asyncio.run(engine.retrieve("refunds", history=[]))
        assert outcome.context

    def test_abstains_when_nothing_retrieved(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "HYBRID_SEARCH", False)
        service = FakeServiceManager(matches=[])
        engine = build_engine(tmp_path, service)

        outcome = asyncio.run(engine.retrieve("anything at all", history=[]))
        assert outcome.abstained
        assert outcome.context == []

    def test_low_relevance_is_filtered(self, tmp_path, monkeypatch):
        """The original always returned top_k=3 regardless of relevance."""
        monkeypatch.setattr(Config, "HYBRID_SEARCH", False)
        monkeypatch.setattr(Config, "USE_RERANK", True)
        monkeypatch.setattr(Config, "PARENT_EXPANSION", False)
        monkeypatch.setattr(Config, "RELEVANCE_THRESHOLD", 0.5)

        service = FakeServiceManager(
            matches=[
                make_match("c1", "Highly relevant content."),
                make_match("c2", "Totally unrelated noise."),
                make_match("c3", "More unrelated noise."),
            ],
            rerank_scores=[(0, 0.95), (1, 0.05), (2, 0.01)],
        )
        engine = build_engine(tmp_path, service)
        outcome = asyncio.run(engine.retrieve("relevant", history=[]))

        assert len(outcome.context) == 1
        assert "Highly relevant" in outcome.context[0].text

    def test_abstains_below_abstain_threshold(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "HYBRID_SEARCH", False)
        monkeypatch.setattr(Config, "USE_RERANK", True)
        monkeypatch.setattr(Config, "ABSTAIN_THRESHOLD", 0.5)
        monkeypatch.setattr(Config, "PARENT_EXPANSION", False)

        service = FakeServiceManager(
            matches=[make_match("c1", "Barely related text.")],
            rerank_scores=[(0, 0.01)],
        )
        engine = build_engine(tmp_path, service)
        outcome = asyncio.run(engine.retrieve("unrelated question", history=[]))
        assert outcome.abstained is True

    def test_rerank_failure_falls_back_to_fusion_order(self, tmp_path, monkeypatch):
        """Reranking is an improvement, not a hard dependency."""
        monkeypatch.setattr(Config, "HYBRID_SEARCH", False)
        monkeypatch.setattr(Config, "USE_RERANK", True)
        monkeypatch.setattr(Config, "PARENT_EXPANSION", False)

        class BrokenRerank(FakeServiceManager):
            async def rerank(self, query, documents, top_n):
                raise RuntimeError("cohere rerank down")

        service = BrokenRerank(matches=[make_match("c1", "Some content here.")])
        engine = build_engine(tmp_path, service)
        outcome = asyncio.run(engine.retrieve("content", history=[]))
        assert outcome.context

    def test_parent_expansion_returns_parent_text(self, tmp_path, monkeypatch):
        """Small chunks match; the larger section is what the model reads."""
        monkeypatch.setattr(Config, "HYBRID_SEARCH", False)
        monkeypatch.setattr(Config, "PARENT_EXPANSION", True)

        parent = ParentRecord(
            id="p1",
            text="FULL SECTION TEXT with much more surrounding context.",
            source="doc.pdf",
            heading="Policies",
            page_start=2,
        )
        service = FakeServiceManager(
            matches=[make_match("c1", "small chunk", parent_id="p1")]
        )
        engine = build_engine(tmp_path, service, parents=[parent])

        outcome = asyncio.run(engine.retrieve("policies", history=[]))
        assert "FULL SECTION TEXT" in outcome.context[0].text
        assert "p.2" in outcome.context[0].citation

    def test_duplicate_parents_are_merged(self, tmp_path, monkeypatch):
        """Two chunks from one section must not become two identical sources."""
        monkeypatch.setattr(Config, "HYBRID_SEARCH", False)
        monkeypatch.setattr(Config, "PARENT_EXPANSION", True)

        parent = ParentRecord(id="p1", text="Shared section body.", source="doc.pdf")
        service = FakeServiceManager(
            matches=[
                make_match("c1", "chunk one", parent_id="p1"),
                make_match("c2", "chunk two", parent_id="p1"),
            ]
        )
        engine = build_engine(tmp_path, service, parents=[parent])
        outcome = asyncio.run(engine.retrieve("shared", history=[]))

        assert len(outcome.context) == 1
        assert len(outcome.context[0].chunk_ids) == 2

    def test_missing_parent_falls_back_to_child(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "HYBRID_SEARCH", False)
        monkeypatch.setattr(Config, "PARENT_EXPANSION", True)

        service = FakeServiceManager(
            matches=[make_match("c1", "orphan chunk text", parent_id="missing")]
        )
        engine = build_engine(tmp_path, service)
        outcome = asyncio.run(engine.retrieve("orphan", history=[]))
        assert "orphan chunk text" in outcome.context[0].text

    def test_context_blocks_are_numbered_contiguously(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "HYBRID_SEARCH", False)
        monkeypatch.setattr(Config, "PARENT_EXPANSION", False)

        service = FakeServiceManager(
            matches=[make_match(f"c{i}", f"content {i}") for i in range(4)]
        )
        engine = build_engine(tmp_path, service)
        outcome = asyncio.run(engine.retrieve("content", history=[]))
        numbers = [b.number for b in outcome.context]
        assert numbers == list(range(1, len(numbers) + 1))


class TestPromptConstruction:
    def test_sources_are_numbered_in_prompt(self):
        from app.services.retrieval import ContextBlock

        blocks = [
            ContextBlock(1, "First source text.", "a.pdf", "a.pdf, p.1", 0.9),
            ContextBlock(2, "Second source text.", "b.pdf", "b.pdf, p.3", 0.8),
        ]
        messages = RetrievalEngine.build_messages("What is it?", blocks)
        prompt = messages[-1].content
        assert "[1]" in prompt and "[2]" in prompt
        assert "a.pdf, p.1" in prompt

    def test_system_prompt_demands_citations_and_refusal(self):
        messages = RetrievalEngine.build_messages("q", [])
        system = messages[0].content
        assert "cite" in system.lower()
        assert "cannot find the answer" in system.lower()

    def test_history_becomes_alternating_turns(self):
        history = [{"query": "First question?", "answer": "First answer."}]
        messages = RetrievalEngine.build_messages("Follow-up?", [], history)
        roles = [m.role for m in messages]
        assert "assistant" in roles
        assert roles[0] == "system" and roles[-1] == "user"

    def test_empty_context_is_explicit(self):
        messages = RetrievalEngine.build_messages("q", [])
        assert "no sources retrieved" in messages[-1].content


class TestCitationExtraction:
    def _blocks(self, n):
        from app.services.retrieval import ContextBlock

        return [
            ContextBlock(i, f"text {i}", f"doc{i}.pdf", f"doc{i}.pdf, p.{i}", 0.9)
            for i in range(1, n + 1)
        ]

    def test_extracts_cited_numbers(self):
        citations = extract_citations("Revenue grew [1] and margin fell [2].", self._blocks(3))
        assert [c["number"] for c in citations] == [1, 2]

    def test_ignores_invented_citations(self):
        """A hallucinated [9] must not become a real-looking source."""
        citations = extract_citations("As shown [9].", self._blocks(3))
        assert citations == []

    def test_deduplicates_repeated_markers(self):
        citations = extract_citations("[1] and again [1].", self._blocks(2))
        assert len(citations) == 1

    def test_handles_no_citations(self):
        assert extract_citations("No markers here.", self._blocks(2)) == []

    def test_handles_empty_answer(self):
        assert extract_citations("", self._blocks(2)) == []

    def test_carries_citation_text(self):
        citations = extract_citations("Fact [2].", self._blocks(3))
        assert citations[0]["citation"] == "doc2.pdf, p.2"


class TestCosineSimilarity:
    def test_identical_vectors(self):
        assert cosine_similarity([1, 0, 0], [1, 0, 0]) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)

    def test_mismatched_lengths_are_safe(self):
        assert cosine_similarity([1, 0], [1, 0, 0]) == 0.0

    def test_zero_vector_is_safe(self):
        assert cosine_similarity([0, 0], [1, 1]) == 0.0

    def test_empty_is_safe(self):
        assert cosine_similarity([], []) == 0.0


class TestChunkStore:
    def test_replace_source_reports_stale_ids(self, tmp_path):
        """Stale IDs are what the caller deletes from Pinecone.

        Without this, re-uploading a shorter document left orphan vectors that
        kept matching queries forever.
        """
        store = ChunkStore(str(tmp_path))
        parents = [ParentRecord(id="p0", text="body", source="a.pdf")]

        store.replace_source("a.pdf", "key", parents, ["c0", "c1", "c2"])
        stale = store.replace_source("a.pdf", "key", parents, ["c0", "c1"])

        # c0 and c1 were overwritten by the new upsert; only c2 is orphaned.
        assert stale == ["c2"]

    def test_remove_source_returns_all_ids(self, tmp_path):
        store = ChunkStore(str(tmp_path))
        store.replace_source(
            "a.pdf", "key", [ParentRecord(id="p0", text="b", source="a.pdf")], ["c0", "c1"]
        )
        assert sorted(store.remove_source("a.pdf")) == ["c0", "c1"]
        assert store.source_info("a.pdf") is None

    def test_parents_round_trip(self, tmp_path):
        store = ChunkStore(str(tmp_path))
        parent = ParentRecord(
            id="p0", text="section body", source="a.pdf", heading="Intro", page_start=1
        )
        store.replace_source("a.pdf", "key", [parent], ["c0"])

        loaded = store.get_parent("p0")
        assert loaded.text == "section body"
        assert loaded.heading == "Intro"

    def test_batch_parent_lookup(self, tmp_path):
        store = ChunkStore(str(tmp_path))
        parents = [ParentRecord(id=f"p{i}", text=f"body {i}", source="a.pdf") for i in range(3)]
        store.replace_source("a.pdf", "key", parents, ["c0"])

        loaded = store.get_parents(["p0", "p2", "nonexistent"])
        assert set(loaded) == {"p0", "p2"}

    def test_citation_formats(self):
        assert ParentRecord("p", "t", "a.pdf").citation() == "a.pdf"
        assert "p.4" in ParentRecord("p", "t", "a.pdf", page_start=4).citation()
        assert "pp.4-6" in ParentRecord(
            "p", "t", "a.pdf", page_start=4, page_end=6
        ).citation()

    def test_stats(self, tmp_path):
        store = ChunkStore(str(tmp_path))
        store.replace_source(
            "a.pdf", "key", [ParentRecord(id="p0", text="b", source="a.pdf")], ["c0", "c1"]
        )
        stats = store.stats()
        assert stats["sources"] == 1 and stats["chunks"] == 2
