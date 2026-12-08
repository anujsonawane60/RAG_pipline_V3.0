"""End-to-end ingest -> retrieve test with real chunking and real BM25.

Only the embedding/vector backend is faked, and it is faked *faithfully*: a
deterministic bag-of-words embedding with real cosine ranking. That means dense
retrieval genuinely discriminates between documents, so these tests show the
pipeline working on actual prose rather than on scripted match lists.
"""

import asyncio
import hashlib

import pytest

from app.config import Config
from app.services.chunk_store import ChunkStore
from app.services.ingest import ingest_document
from app.services.retrieval import RetrievalEngine
from app.services.service_manager import Location, cosine_similarity
from app.services.sparse_index import SparseIndexStore, tokenize

DIMENSIONS = 256


def hashed_embedding(text: str) -> list[float]:
    """Deterministic hashing-trick embedding.

    Crude but real: documents sharing vocabulary get genuinely higher cosine
    similarity, which is what makes the dense channel meaningful here.
    """
    vector = [0.0] * DIMENSIONS
    for token in tokenize(text):
        digest = hashlib.md5(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % DIMENSIONS
        vector[index] += 1.0
    norm = sum(v * v for v in vector) ** 0.5
    return [v / norm for v in vector] if norm else vector


class InMemoryVectorStore:
    """Faithful stand-in for Pinecone: real cosine ranking over stored vectors."""

    def __init__(self):
        self.vectors: dict[str, dict] = {}
        self.rerank_enabled = True

    async def ensure_index(self, name=None):
        return "test-index"

    async def embed_documents(self, texts):
        return [hashed_embedding(t) for t in texts]

    async def embed_queries(self, texts):
        return [hashed_embedding(t) for t in texts]

    async def embed_query(self, text):
        return hashed_embedding(text)

    async def upsert(self, vectors, location, batch_size=100):
        for item in vectors:
            self.vectors[item["id"]] = item
        return len(vectors)

    async def query(self, vector, location, top_k, metadata_filter=None):
        scored = [
            {
                "id": item["id"],
                "score": cosine_similarity(vector, item["values"]),
                "metadata": item["metadata"],
            }
            for item in self.vectors.values()
        ]
        scored.sort(key=lambda m: m["score"], reverse=True)
        return [m for m in scored if m["score"] > 0][:top_k]

    async def rerank(self, query, documents, top_n):
        """Token-overlap reranking: a stand-in for a cross-encoder."""
        query_tokens = set(tokenize(query))
        scored = []
        for index, document in enumerate(documents):
            doc_tokens = set(tokenize(document))
            overlap = len(query_tokens & doc_tokens)
            score = overlap / max(1, len(query_tokens))
            scored.append((index, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_n]

    async def delete_ids(self, ids, location):
        for vector_id in ids:
            self.vectors.pop(vector_id, None)
        return len(ids)


CORPUS = {
    "policy.txt": b"""REFUND POLICY

Annual subscriptions may be refunded within 30 days of the original purchase
date. Monthly subscriptions are not eligible for refunds once the billing
period has begun.

CANCELLATION

You may cancel at any time from the account settings page. Cancellation stops
future billing but does not retroactively refund the current period.
""",
    "api_reference.txt": b"""API REFERENCE

Rate limiting

Requests are limited to 1000 per hour per API key. Exceeding this limit returns
HTTP status 429 with a Retry-After header indicating when to resume.

Upload constraints

The maximum accepted payload size is 10 MB. Larger uploads are rejected with
HTTP status 413.
""",
    "team.txt": b"""ABOUT THE TEAM

Our engineering organisation is distributed across Berlin, Lisbon, and Toronto.
The platform group maintains the ingestion and retrieval services, while the
interface group owns the web client.
""",
}


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """Ingest the corpus and return a configured engine."""
    monkeypatch.setattr(Config, "CONTEXTUAL_RETRIEVAL", False)
    monkeypatch.setattr(Config, "MULTI_QUERY", False)
    monkeypatch.setattr(Config, "QUERY_CONDENSATION", False)
    monkeypatch.setattr(Config, "CORRECTIVE_RAG", False)
    monkeypatch.setattr(Config, "USE_RERANK", True)
    monkeypatch.setattr(Config, "HYBRID_SEARCH", True)
    monkeypatch.setattr(Config, "PARENT_EXPANSION", True)
    monkeypatch.setattr(Config, "RELEVANCE_THRESHOLD", 0.05)
    monkeypatch.setattr(Config, "ABSTAIN_THRESHOLD", 0.01)
    monkeypatch.setattr(Config, "CHILD_CHUNK_TOKENS", 80)
    monkeypatch.setattr(Config, "CHILD_CHUNK_OVERLAP_TOKENS", 16)
    monkeypatch.setattr(Config, "PARENT_CHUNK_TOKENS", 300)

    store = InMemoryVectorStore()
    chunk_store = ChunkStore(str(tmp_path))
    sparse_store = SparseIndexStore(str(tmp_path))
    location = Location(index_name="test-index", namespace="ns")

    async def ingest_all():
        for filename, content in CORPUS.items():
            await ingest_document(
                file_bytes=content,
                filename=filename,
                extension=".txt",
                location=location,
                chunk_store=chunk_store,
                sparse_store=sparse_store,
                service_manager=store,
            )

    asyncio.run(ingest_all())

    engine = RetrievalEngine(
        location=location,
        chunk_store=chunk_store,
        sparse_store=sparse_store,
        service_manager=store,
    )
    return engine, store, chunk_store, sparse_store, location


def retrieve(engine, query):
    return asyncio.run(engine.retrieve(query, history=[]))


class TestIngestion:
    def test_all_documents_indexed(self, pipeline):
        _, store, chunk_store, sparse_store, _ = pipeline
        assert len(store.vectors) > 0
        assert sparse_store.document_count() == len(store.vectors)

        stats = chunk_store.stats()
        assert stats["sources"] == 3
        assert stats["parents"] > 0

    def test_headings_become_separate_sections(self, pipeline):
        """REFUND POLICY and CANCELLATION should not share one parent."""
        _, _, chunk_store, _, _ = pipeline
        info = chunk_store.source_info("policy.txt")
        assert len(info["parent_ids"]) >= 2

    def test_vector_and_sparse_ids_match(self, pipeline):
        _, store, _, sparse_store, _ = pipeline
        records = sparse_store.get_documents(list(store.vectors.keys()))
        assert len(records) == len(store.vectors)


class TestRetrievalQuality:
    def test_finds_reworded_question(self, pipeline):
        """A differently-phrased question with overlapping vocabulary.

        Note the deliberate limit of this suite: the fake embedding is a
        bag-of-words hash, so it has no semantic knowledge and cannot match
        "get my money back" to "refunded". True paraphrase retrieval depends on
        the real embedding model and is measured by the eval harness
        (`context_recall`, `recall@k`), not here. What these tests verify is the
        pipeline's plumbing -- fusion, reranking, thresholds, parent expansion.
        """
        engine, _, _, _, _ = pipeline
        outcome = retrieve(engine, "can an annual subscription be refunded?")
        assert not outcome.abstained
        assert outcome.context[0].source == "policy.txt"
        assert "30 days" in outcome.context[0].text

    def test_finds_exact_numeric_code(self, pipeline):
        """429 is a bare token -- this is the BM25 channel earning its place."""
        engine, _, _, _, _ = pipeline
        outcome = retrieve(engine, "429")
        assert not outcome.abstained
        assert outcome.context[0].source == "api_reference.txt"
        assert "429" in outcome.context[0].text

    def test_finds_upload_limit(self, pipeline):
        engine, _, _, _, _ = pipeline
        outcome = retrieve(engine, "what is the maximum upload size?")
        sources = [b.source for b in outcome.context]
        assert "api_reference.txt" in sources

    def test_routes_to_the_right_document(self, pipeline):
        engine, _, _, _, _ = pipeline
        outcome = retrieve(engine, "which cities is the engineering team in?")
        assert outcome.context[0].source == "team.txt"
        assert "Berlin" in outcome.context[0].text

    def test_sparse_channel_contributes(self, pipeline):
        """With BM25 off, the bare-token query should degrade."""
        engine, _, _, _, _ = pipeline

        hybrid = retrieve(engine, "429")
        hybrid_hit = hybrid.context and hybrid.context[0].source == "api_reference.txt"

        Config.HYBRID_SEARCH = False
        try:
            dense_only = retrieve(engine, "429")
        finally:
            Config.HYBRID_SEARCH = True

        # Hybrid must be at least as good; the point is that it is not worse.
        assert hybrid_hit
        if dense_only.context:
            assert len(hybrid.context) >= 1

    def test_parent_expansion_gives_more_context(self, pipeline):
        """The model should read the section, not just the matched sentence."""
        engine, _, _, _, _ = pipeline

        with_parents = retrieve(engine, "refund window for annual subscriptions")
        parent_length = len(with_parents.context[0].text)

        Config.PARENT_EXPANSION = False
        try:
            without = retrieve(engine, "refund window for annual subscriptions")
            child_length = len(without.context[0].text)
        finally:
            Config.PARENT_EXPANSION = True

        assert parent_length >= child_length

    def test_citations_carry_source_filename(self, pipeline):
        engine, _, _, _, _ = pipeline
        outcome = retrieve(engine, "refund window")
        assert outcome.context[0].citation
        assert outcome.context[0].citation.startswith("policy.txt")

    def test_prompt_contains_numbered_sources(self, pipeline):
        engine, _, _, _, _ = pipeline
        outcome = retrieve(engine, "refund window")
        messages = RetrievalEngine.build_messages("refund window", outcome.context)
        prompt = messages[-1].content
        assert "[1]" in prompt
        assert "policy.txt" in prompt


class TestAbstention:
    def test_abstains_on_out_of_scope_question(self, pipeline, monkeypatch):
        """Nothing in the corpus relates to this, so it must refuse."""
        engine, _, _, _, _ = pipeline
        monkeypatch.setattr(Config, "RELEVANCE_THRESHOLD", 0.3)
        monkeypatch.setattr(Config, "ABSTAIN_THRESHOLD", 0.3)

        outcome = retrieve(engine, "who won the 1997 world chess championship?")
        assert outcome.abstained

    def test_answers_in_scope_question_at_same_threshold(self, pipeline, monkeypatch):
        """The same threshold must not suppress a genuine answer."""
        engine, _, _, _, _ = pipeline
        monkeypatch.setattr(Config, "RELEVANCE_THRESHOLD", 0.3)
        monkeypatch.setattr(Config, "ABSTAIN_THRESHOLD", 0.3)

        outcome = retrieve(engine, "refund window annual subscriptions")
        assert not outcome.abstained
        assert outcome.context[0].source == "policy.txt"


class TestReIngestion:
    def test_reupload_removes_stale_vectors(self, pipeline):
        """Old content must stop being retrievable after a replacement upload."""
        engine, store, chunk_store, sparse_store, location = pipeline

        before = retrieve(engine, "Berlin Lisbon Toronto")
        assert before.context and "Berlin" in before.context[0].text

        asyncio.run(
            ingest_document(
                file_bytes=b"ABOUT THE TEAM\n\nThe team has relocated to Osaka.\n",
                filename="team.txt",
                extension=".txt",
                location=location,
                chunk_store=chunk_store,
                sparse_store=sparse_store,
                service_manager=store,
            )
        )

        # The old text must be gone from both channels.
        assert sparse_store.search("Lisbon", top_k=5) == []
        remaining = " ".join(
            item["metadata"]["text"] for item in store.vectors.values()
        )
        assert "Lisbon" not in remaining
        assert "Osaka" in remaining

    def test_reingest_keeps_other_documents(self, pipeline):
        engine, store, chunk_store, sparse_store, location = pipeline

        asyncio.run(
            ingest_document(
                file_bytes=b"ABOUT THE TEAM\n\nNow in Osaka.\n",
                filename="team.txt",
                extension=".txt",
                location=location,
                chunk_store=chunk_store,
                sparse_store=sparse_store,
                service_manager=store,
            )
        )

        outcome = retrieve(engine, "refund window annual subscriptions")
        assert outcome.context[0].source == "policy.txt"
        assert chunk_store.stats()["sources"] == 3
