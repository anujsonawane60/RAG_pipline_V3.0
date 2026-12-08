"""Local BM25 index, the sparse half of hybrid retrieval.

Dense embeddings are strong on paraphrase and weak on exact tokens -- error
codes, SKUs, surnames, acronyms, version numbers. BM25 is the opposite. Fusing
both fixes the single most common class of retrieval miss, and the original
pipeline had no sparse channel at all.

Implemented in-process rather than via Pinecone sparse vectors so it needs no
index migration and no change of distance metric. The corpus is persisted as
plain JSON (never pickle -- unpickling attacker-influenced files is a remote
code execution risk) and the BM25 statistics are rebuilt on load, then cached.
"""

import math
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from app.utils.jsonstore import JsonStore

# Lowercase alphanumeric tokens, keeping internal dots/hyphens so that
# "v3.0", "error-404" and "gpt-4o" survive tokenization intact.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-_][a-z0-9]+)*")

# Very common words carry no discriminative signal in BM25 scoring.
_STOPWORDS = frozenset(
    """
    a an the and or but if then than that this these those of in on at to for
    from by with without about as is are was were be been being do does did
    doing have has had having it its i you he she they we them his her their
    our your my me him us what which who whom when where why how all any both
    each few more most other some such no nor not only own same so too very
    can will just should now
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split, and drop stopwords and single characters."""
    if not text:
        return []
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) > 1 and token not in _STOPWORDS
    ]


@dataclass
class SparseDocument:
    id: str
    text: str
    # Carried so a chunk found only by BM25 can still be parent-expanded and
    # cited without a second lookup against the dense store.
    parent_id: Optional[str] = None
    page: Optional[int] = None
    heading: Optional[str] = None


class BM25:
    """Okapi BM25 over an in-memory corpus.

    Hand-rolled rather than pulled from a dependency: it is thirty lines, it
    avoids a package that ships no wheels, and it lets the eval harness poke at
    the intermediate statistics.
    """

    def __init__(self, documents: list[SparseDocument], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.doc_tokens: list[list[str]] = [tokenize(d.text) for d in documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.doc_count = len(documents)
        self.avg_doc_length = (
            sum(self.doc_lengths) / self.doc_count if self.doc_count else 0.0
        )

        # term -> number of documents containing it
        document_frequency: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            document_frequency.update(set(tokens))
        self.document_frequency = document_frequency

        # Precompute per-document term frequencies for scoring.
        self.term_frequencies: list[Counter[str]] = [
            Counter(tokens) for tokens in self.doc_tokens
        ]

    def _idf(self, term: str) -> float:
        """Inverse document frequency, floored at zero.

        Uses the standard BM25 formulation; the ``+ 1`` inside the log keeps it
        non-negative for terms that appear in more than half the corpus.
        """
        df = self.document_frequency.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1 + (self.doc_count - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """Return (document_id, score) pairs, best first."""
        if not self.doc_count:
            return []

        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores: list[float] = [0.0] * self.doc_count
        for term in set(query_terms):
            idf = self._idf(term)
            if idf == 0.0:
                continue
            for i, term_freq in enumerate(self.term_frequencies):
                freq = term_freq.get(term, 0)
                if not freq:
                    continue
                length_norm = (
                    1 - self.b + self.b * (self.doc_lengths[i] / self.avg_doc_length)
                    if self.avg_doc_length
                    else 1.0
                )
                scores[i] += idf * (
                    freq * (self.k1 + 1) / (freq + self.k1 * length_norm)
                )

        ranked = sorted(
            ((self.documents[i].id, score) for i, score in enumerate(scores) if score > 0),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return ranked[:top_k]


class SparseIndexStore:
    """Per-chatbot persisted corpus with a cached BM25 instance.

    The cache is invalidated by mtime, so an ingest in one request is visible to
    the next query without an explicit cache-busting call.
    """

    def __init__(self, directory: str):
        self.path = os.path.join(directory, "sparse_corpus.json")
        self._store = JsonStore(self.path, default={"documents": []})
        self._lock = threading.RLock()
        self._bm25: Optional[BM25] = None
        self._loaded_mtime: Optional[float] = None

    # ------------------------------------------------------------- writes

    def replace_source(self, source: str, documents: list[SparseDocument]) -> None:
        """Replace every document belonging to ``source``.

        Called on re-upload so the old generation's text cannot keep matching,
        mirroring the vector-side delete-by-ID.
        """
        with self._lock:
            def mutate(data):
                kept = [
                    d
                    for d in data.get("documents", [])
                    if d.get("source") != source
                ]
                kept.extend(
                    {
                        "id": d.id,
                        "text": d.text,
                        "source": source,
                        "parent_id": d.parent_id,
                        "page": d.page,
                        "heading": d.heading,
                    }
                    for d in documents
                )
                data["documents"] = kept
                return data

            self._store.update(mutate)
            self._invalidate()

    def remove_source(self, source: str) -> None:
        with self._lock:
            def mutate(data):
                data["documents"] = [
                    d for d in data.get("documents", []) if d.get("source") != source
                ]
                return data

            self._store.update(mutate)
            self._invalidate()

    def clear(self) -> None:
        with self._lock:
            self._store.write({"documents": []})
            self._invalidate()

    def _invalidate(self) -> None:
        self._bm25 = None
        self._loaded_mtime = None

    # -------------------------------------------------------------- reads

    def _current_mtime(self) -> Optional[float]:
        try:
            return os.path.getmtime(self.path)
        except OSError:
            return None

    def _bm25_index(self) -> Optional[BM25]:
        with self._lock:
            mtime = self._current_mtime()
            if self._bm25 is not None and mtime == self._loaded_mtime:
                return self._bm25

            data = self._store.read()
            documents = [
                SparseDocument(id=d["id"], text=d.get("text", ""))
                for d in data.get("documents", [])
                if d.get("id")
            ]
            if not documents:
                self._bm25 = None
                self._loaded_mtime = mtime
                return None

            self._bm25 = BM25(documents)
            self._loaded_mtime = mtime
            return self._bm25

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        index = self._bm25_index()
        if index is None:
            return []
        return index.search(query, top_k)

    def get_documents(self, ids: list[str]) -> dict[str, dict]:
        """Look up stored chunk records by ID.

        Needed because BM25 can surface a chunk that dense search missed; the
        retrieval layer still needs that chunk's text and provenance to rerank
        and cite it.
        """
        if not ids:
            return {}
        wanted = set(ids)
        data = self._store.read()
        return {
            d["id"]: d
            for d in data.get("documents", [])
            if d.get("id") in wanted
        }

    def document_count(self) -> int:
        index = self._bm25_index()
        return index.doc_count if index else 0
