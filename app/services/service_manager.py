"""Pinecone + Cohere access layer.

Two structural changes from the original:

**One index, many namespaces.** The old code created a Pinecone index per
chatbot. Serverless indexes are quota-limited, cost money while idle, and take
seconds to provision, so the app broke at roughly five chatbots. Now there is a
single index and each chatbot gets a namespace. Chatbots created under the old
scheme keep working -- see :func:`resolve_location`.

**Batched embeddings with retry.** Cohere accepts at most 96 texts per embed
call. The old code sent every chunk of a document in one request, so ingesting
anything larger than a few pages failed outright.
"""

import asyncio
import math
from dataclasses import dataclass
from typing import Optional, Sequence

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import Config


class VectorStoreError(Exception):
    pass


class EmbeddingError(Exception):
    pass


@dataclass(frozen=True)
class Location:
    """Where a chatbot's vectors live."""

    index_name: str
    namespace: str

    @property
    def is_legacy(self) -> bool:
        """True for chatbots still on their own dedicated index."""
        return self.index_name != Config.PINECONE_INDEX


def resolve_location(chatbot_record: dict, chatbot_id: str) -> Location:
    """Map a chatbot record to its index + namespace.

    Records written by the new code carry an explicit ``namespace``. Records
    from the old per-index scheme have only ``index_name``, and are served from
    that index's default namespace so existing data stays queryable without a
    migration step.
    """
    namespace = chatbot_record.get("namespace")
    index_name = chatbot_record.get("index_name") or Config.PINECONE_INDEX

    if namespace is None:
        # Legacy record: dedicated index, default (empty) namespace.
        return Location(index_name=index_name, namespace="")
    return Location(index_name=index_name, namespace=namespace or chatbot_id)


_RETRYABLE = (VectorStoreError, EmbeddingError, ConnectionError, TimeoutError)


class ServiceManager:
    """Shared Pinecone index handle plus Cohere embed/rerank access."""

    def __init__(self):
        self._pc = None
        self._indexes: dict[str, object] = {}
        self._cohere = None
        self._cohere_sync = None
        self._ensure_lock = asyncio.Lock()
        self._ensured: set[str] = set()

    # ----------------------------------------------------------- clients

    @property
    def pc(self):
        if self._pc is None:
            if not Config.PINECONE_API_KEY:
                raise VectorStoreError("PINECONE_API_KEY is not configured")
            from pinecone import Pinecone

            self._pc = Pinecone(api_key=Config.PINECONE_API_KEY)
        return self._pc

    @property
    def cohere(self):
        """Async Cohere client, used for embeddings and reranking."""
        if self._cohere is None:
            if not Config.COHERE_API_KEY:
                raise EmbeddingError("COHERE_API_KEY is not configured")
            import cohere

            self._cohere = cohere.AsyncClientV2(api_key=Config.COHERE_API_KEY)
        return self._cohere

    def index(self, index_name: Optional[str] = None):
        name = index_name or Config.PINECONE_INDEX
        if name not in self._indexes:
            self._indexes[name] = self.pc.Index(name)
        return self._indexes[name]

    # ------------------------------------------------------- index setup

    def index_exists(self, name: str) -> bool:
        try:
            existing = self.pc.list_indexes()
        except Exception as exc:
            raise VectorStoreError(f"Could not list Pinecone indexes: {exc}") from exc

        for item in existing:
            # The SDK returns objects, but dict-style access is also supported.
            item_name = getattr(item, "name", None)
            if item_name is None and isinstance(item, dict):
                item_name = item.get("name")
            if item_name == name:
                return True
        return False

    async def ensure_index(self, name: Optional[str] = None) -> str:
        """Create the shared index if it does not exist yet, then wait for it.

        Safe to call concurrently: the lock plus the ``_ensured`` set means the
        create-and-wait happens once per process.
        """
        name = name or Config.PINECONE_INDEX
        if name in self._ensured:
            return name

        async with self._ensure_lock:
            if name in self._ensured:
                return name

            loop = asyncio.get_running_loop()
            exists = await loop.run_in_executor(None, self.index_exists, name)

            if not exists:
                from pinecone import ServerlessSpec

                def _create():
                    self.pc.create_index(
                        name=name,
                        dimension=Config.DIMENSION,
                        metric="cosine",
                        spec=ServerlessSpec(
                            cloud=Config.PINECONE_CLOUD,
                            region=Config.PINECONE_REGION,
                        ),
                    )

                try:
                    await loop.run_in_executor(None, _create)
                except Exception as exc:
                    # A concurrent process may have created it between our
                    # check and our create; that is not an error.
                    if "already exists" not in str(exc).lower():
                        raise VectorStoreError(
                            f"Could not create index {name!r}: {exc}"
                        ) from exc

                await self._wait_until_ready(name)

            self._ensured.add(name)
            return name

    async def _wait_until_ready(self, name: str, timeout_seconds: float = 90.0) -> None:
        """Poll until the index reports ready, instead of sleeping blindly.

        The old code did ``time.sleep(5)`` and hoped.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        delay = 1.0

        while loop.time() < deadline:
            try:
                description = await loop.run_in_executor(
                    None, self.pc.describe_index, name
                )
                status = getattr(description, "status", None) or {}
                ready = (
                    status.get("ready")
                    if isinstance(status, dict)
                    else getattr(status, "ready", False)
                )
                if ready:
                    return
            except Exception:
                pass  # Index may not be visible yet.
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 5.0)

        raise VectorStoreError(
            f"Index {name!r} was not ready within {timeout_seconds:.0f}s"
        )

    # -------------------------------------------------------- embeddings

    @retry(
        retry=retry_if_exception_type(_RETRYABLE),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    async def _embed_batch(self, texts: list[str], input_type: str) -> list[list[float]]:
        try:
            response = await self.cohere.embed(
                texts=texts,
                model=Config.EMBED_MODEL,
                input_type=input_type,
                embedding_types=["float"],
            )
        except Exception as exc:
            raise EmbeddingError(f"Cohere embed failed: {exc}") from exc

        vectors = self._extract_embeddings(response)
        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Cohere returned {len(vectors)} embeddings for {len(texts)} texts"
            )
        return vectors

    @staticmethod
    def _extract_embeddings(response) -> list[list[float]]:
        """Read embeddings out of the response.

        The v2 SDK nests them under ``embeddings.float``; tolerate a plain list
        as well so a client upgrade does not break ingestion silently.
        """
        embeddings = getattr(response, "embeddings", None)
        if embeddings is None and isinstance(response, dict):
            embeddings = response.get("embeddings")

        if embeddings is None:
            raise EmbeddingError("Cohere response contained no embeddings")

        if isinstance(embeddings, list):
            return [list(v) for v in embeddings]

        floats = getattr(embeddings, "float", None)
        if floats is None and isinstance(embeddings, dict):
            floats = embeddings.get("float") or embeddings.get("float_")
        if floats is None:
            floats = getattr(embeddings, "float_", None)

        if floats is None:
            raise EmbeddingError("Cohere response contained no float embeddings")
        return [list(v) for v in floats]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks, batching to respect the provider's limit."""
        return await self._embed_all(list(texts), "search_document")

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed queries. Cohere uses a different input_type than documents,
        which materially affects retrieval quality."""
        return await self._embed_all(list(texts), "search_query")

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_queries([text])
        return vectors[0]

    async def _embed_all(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []

        batch_size = max(1, Config.EMBED_BATCH_SIZE)
        batches = [
            texts[i : i + batch_size] for i in range(0, len(texts), batch_size)
        ]

        # Modest concurrency: enough to keep ingestion fast, low enough to stay
        # inside the provider's rate limit. asyncio.gather preserves order, so
        # the returned vectors line up with the input texts.
        semaphore = asyncio.Semaphore(3)

        async def run(batch: list[str]) -> list[list[float]]:
            async with semaphore:
                return await self._embed_batch(batch, input_type)

        results = await asyncio.gather(*(run(batch) for batch in batches))

        vectors: list[list[float]] = []
        for chunk in results:
            vectors.extend(chunk)

        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Embedded {len(vectors)} vectors for {len(texts)} texts"
            )
        return vectors

    # ------------------------------------------------------------ rerank

    async def rerank(
        self, query: str, documents: list[str], top_n: int
    ) -> list[tuple[int, float]]:
        """Rerank ``documents`` against ``query``.

        Returns (original_index, relevance_score) pairs, best first. This is
        the single highest-leverage retrieval improvement in the pipeline:
        a cross-encoder sees the query and document together, which a single
        embedding dot product cannot.
        """
        if not documents:
            return []

        try:
            response = await self.cohere.rerank(
                model=Config.RERANK_MODEL,
                query=query,
                documents=documents,
                top_n=min(top_n, len(documents)),
            )
        except Exception as exc:
            raise EmbeddingError(f"Cohere rerank failed: {exc}") from exc

        results = getattr(response, "results", None)
        if results is None and isinstance(response, dict):
            results = response.get("results", [])

        ranked: list[tuple[int, float]] = []
        for item in results or []:
            idx = getattr(item, "index", None)
            score = getattr(item, "relevance_score", None)
            if idx is None and isinstance(item, dict):
                idx = item.get("index")
                score = item.get("relevance_score")
            if idx is None:
                continue
            ranked.append((int(idx), float(score if score is not None else 0.0)))
        return ranked

    # ------------------------------------------------------- vector CRUD

    async def upsert(
        self,
        vectors: list[dict],
        location: Location,
        batch_size: int = 100,
    ) -> int:
        """Upsert vectors in batches. Returns the number written."""
        if not vectors:
            return 0

        loop = asyncio.get_running_loop()
        index = self.index(location.index_name)
        namespace = location.namespace
        written = 0

        for start in range(0, len(vectors), batch_size):
            batch = vectors[start : start + batch_size]

            def _upsert(batch=batch):
                kwargs = {"vectors": batch}
                if namespace:
                    kwargs["namespace"] = namespace
                return index.upsert(**kwargs)

            try:
                await loop.run_in_executor(None, _upsert)
            except Exception as exc:
                raise VectorStoreError(f"Pinecone upsert failed: {exc}") from exc
            written += len(batch)

        return written

    async def query(
        self,
        vector: list[float],
        location: Location,
        top_k: int,
        metadata_filter: Optional[dict] = None,
    ) -> list[dict]:
        """Dense similarity search. Returns [{id, score, metadata}, ...]."""
        loop = asyncio.get_running_loop()
        index = self.index(location.index_name)
        namespace = location.namespace

        def _query():
            kwargs = {
                "vector": vector,
                "top_k": top_k,
                "include_metadata": True,
            }
            if namespace:
                kwargs["namespace"] = namespace
            if metadata_filter:
                kwargs["filter"] = metadata_filter
            return index.query(**kwargs)

        try:
            response = await loop.run_in_executor(None, _query)
        except Exception as exc:
            raise VectorStoreError(f"Pinecone query failed: {exc}") from exc

        matches = getattr(response, "matches", None)
        if matches is None and isinstance(response, dict):
            matches = response.get("matches", [])

        out = []
        for match in matches or []:
            metadata = getattr(match, "metadata", None)
            if metadata is None and isinstance(match, dict):
                metadata = match.get("metadata")
            out.append(
                {
                    "id": getattr(match, "id", None)
                    or (match.get("id") if isinstance(match, dict) else None),
                    "score": float(
                        getattr(match, "score", None)
                        or (match.get("score") if isinstance(match, dict) else 0.0)
                        or 0.0
                    ),
                    "metadata": dict(metadata or {}),
                }
            )
        return out

    async def delete_ids(self, ids: list[str], location: Location) -> int:
        """Delete vectors by explicit ID.

        Serverless Pinecone does not support delete-by-metadata-filter, which
        is why ingestion derives deterministic IDs from the source filename --
        it is the only way to remove a previous version of a document.
        """
        if not ids:
            return 0

        loop = asyncio.get_running_loop()
        index = self.index(location.index_name)
        namespace = location.namespace
        deleted = 0

        # Pinecone caps IDs per delete request; 1000 is comfortably under it.
        for start in range(0, len(ids), 1000):
            batch = ids[start : start + 1000]

            def _delete(batch=batch):
                kwargs = {"ids": batch}
                if namespace:
                    kwargs["namespace"] = namespace
                return index.delete(**kwargs)

            try:
                await loop.run_in_executor(None, _delete)
            except Exception as exc:
                raise VectorStoreError(f"Pinecone delete failed: {exc}") from exc
            deleted += len(batch)

        return deleted

    async def delete_namespace(self, location: Location) -> None:
        """Remove every vector for a chatbot.

        For a namespaced chatbot this deletes the namespace. For a legacy
        chatbot that owns its index outright, the index itself is deleted.
        """
        loop = asyncio.get_running_loop()

        if location.is_legacy:
            def _delete_index():
                self.pc.delete_index(location.index_name)

            try:
                await loop.run_in_executor(None, _delete_index)
            except Exception as exc:
                raise VectorStoreError(
                    f"Could not delete legacy index {location.index_name!r}: {exc}"
                ) from exc
            self._indexes.pop(location.index_name, None)
            self._ensured.discard(location.index_name)
            return

        index = self.index(location.index_name)

        def _delete_namespace():
            index.delete(delete_all=True, namespace=location.namespace)

        try:
            await loop.run_in_executor(None, _delete_namespace)
        except Exception as exc:
            message = str(exc).lower()
            # An empty namespace was never created, so there is nothing to do.
            if "not found" in message or "404" in message:
                return
            raise VectorStoreError(f"Could not clear namespace: {exc}") from exc

    async def describe(self, location: Location) -> dict:
        loop = asyncio.get_running_loop()
        index = self.index(location.index_name)
        try:
            stats = await loop.run_in_executor(None, index.describe_index_stats)
        except Exception as exc:
            raise VectorStoreError(f"Could not read index stats: {exc}") from exc
        return stats if isinstance(stats, dict) else getattr(stats, "__dict__", {})


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity for the semantic cache and eval metrics."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# A single shared instance. Pinecone and Cohere clients are connection pools;
# building one per request (as the old per-index cache effectively did) wastes
# sockets and TLS handshakes.
_service_manager: Optional[ServiceManager] = None


def get_service_manager(index_name: Optional[str] = None) -> ServiceManager:
    """Return the process-wide ServiceManager.

    ``index_name`` is accepted and ignored for signature compatibility with the
    previous per-index factory.
    """
    global _service_manager
    if _service_manager is None:
        _service_manager = ServiceManager()
    return _service_manager


def invalidate_service_cache(index_name: Optional[str] = None) -> None:
    """Drop cached index handles. Kept for call-site compatibility."""
    if _service_manager is None:
        return
    if index_name:
        _service_manager._indexes.pop(index_name, None)
        _service_manager._ensured.discard(index_name)
    else:
        _service_manager._indexes.clear()
        _service_manager._ensured.clear()
