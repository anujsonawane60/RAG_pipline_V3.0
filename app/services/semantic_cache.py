"""Semantic answer cache.

An exact-string cache is nearly useless for natural language -- "what is the
refund window?" and "how long do I have to request a refund?" are the same
question. This cache compares query *embeddings*, so near-duplicates hit.

Scoped per chatbot namespace, so one chatbot can never serve another's answer,
and invalidated whenever a document is ingested (stale answers after an upload
would be worse than a cache miss).
"""

import threading
import time
from dataclasses import dataclass
from typing import Optional

from app.config import Config
from app.services.service_manager import cosine_similarity


@dataclass
class CacheEntry:
    query: str
    embedding: list[float]
    answer: str
    citations: list[dict]
    context: list[dict]
    model: str
    provider: str
    created_at: float
    hits: int = 0


@dataclass
class CacheStats:
    lookups: int = 0
    hits: int = 0
    evictions: int = 0
    invalidations: int = 0

    @property
    def hit_rate(self) -> float:
        return (self.hits / self.lookups) if self.lookups else 0.0

    def to_dict(self) -> dict:
        return {
            "lookups": self.lookups,
            "hits": self.hits,
            "hit_rate": round(self.hit_rate, 4),
            "evictions": self.evictions,
            "invalidations": self.invalidations,
        }


class SemanticCache:
    """In-memory, per-namespace, TTL + capacity bounded.

    Deliberately not persisted: a cold start should not serve answers written
    against documents that may since have changed. Swap the dict for Redis if
    you need it shared across workers.
    """

    def __init__(self):
        self._entries: dict[str, list[CacheEntry]] = {}
        self._lock = threading.RLock()
        self.stats = CacheStats()

    def _prune(self, namespace: str) -> None:
        """Drop expired entries and enforce the capacity bound. Caller holds lock."""
        entries = self._entries.get(namespace)
        if not entries:
            return

        now = time.time()
        ttl = Config.SEMANTIC_CACHE_TTL_SECONDS
        live = [e for e in entries if now - e.created_at < ttl]
        self.stats.evictions += len(entries) - len(live)

        limit = max(1, Config.SEMANTIC_CACHE_MAX_ENTRIES)
        if len(live) > limit:
            # Evict least recently created first; hits are a tiebreaker so a
            # popular question survives longer.
            live.sort(key=lambda e: (e.hits, e.created_at), reverse=True)
            self.stats.evictions += len(live) - limit
            live = live[:limit]

        self._entries[namespace] = live

    def lookup(
        self, namespace: str, embedding: list[float]
    ) -> Optional[CacheEntry]:
        """Return the closest entry above the similarity threshold, if any."""
        if not Config.SEMANTIC_CACHE or not embedding:
            return None

        with self._lock:
            self.stats.lookups += 1
            self._prune(namespace)
            entries = self._entries.get(namespace) or []
            if not entries:
                return None

            best: Optional[CacheEntry] = None
            best_similarity = 0.0
            for entry in entries:
                similarity = cosine_similarity(embedding, entry.embedding)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best = entry

            if best is not None and best_similarity >= Config.SEMANTIC_CACHE_THRESHOLD:
                best.hits += 1
                self.stats.hits += 1
                return best
            return None

    def store(
        self,
        namespace: str,
        query: str,
        embedding: list[float],
        answer: str,
        citations: list[dict],
        context: list[dict],
        model: str,
        provider: str,
    ) -> None:
        if not Config.SEMANTIC_CACHE or not embedding or not answer:
            return
        with self._lock:
            entries = self._entries.setdefault(namespace, [])
            entries.append(
                CacheEntry(
                    query=query,
                    embedding=list(embedding),
                    answer=answer,
                    citations=list(citations),
                    context=list(context),
                    model=model,
                    provider=provider,
                    created_at=time.time(),
                )
            )
            self._prune(namespace)

    def invalidate(self, namespace: str) -> None:
        """Called after ingest or delete -- the corpus changed."""
        with self._lock:
            if self._entries.pop(namespace, None) is not None:
                self.stats.invalidations += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def size(self, namespace: Optional[str] = None) -> int:
        with self._lock:
            if namespace is not None:
                return len(self._entries.get(namespace) or [])
            return sum(len(v) for v in self._entries.values())


# Process-wide instance.
semantic_cache = SemanticCache()
