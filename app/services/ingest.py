"""Document ingestion: extract -> chunk -> contextualize -> embed -> index.

Fixes four defects in the original upload path:

* Every chunk was embedded in a single Cohere call, which caps at 96 texts, so
  real documents failed to ingest.
* Vector IDs were ``f"{filename}-{i}"``, so re-uploading a shorter version of a
  file left the old tail behind permanently.
* Nothing populated a sparse index, so exact-term queries had no channel.
* A partial failure left the file on disk and some vectors in Pinecone.
"""

import asyncio
from dataclasses import dataclass
from typing import Optional

from app.config import Config
from app.observability import Trace
from app.services import llm
from app.services.chunk_store import ChunkStore, ParentRecord
from app.services.service_manager import Location, ServiceManager
from app.services.sparse_index import SparseDocument, SparseIndexStore
from app.services.text_processor import (
    ChunkedDocument,
    ExtractionError,
    TextProcessor,
    count_tokens,
)
from app.utils.paths import source_key

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")


class IngestError(Exception):
    pass


@dataclass
class IngestResult:
    source: str
    chunks: int
    parents: int
    tokens: int
    vectors_written: int
    vectors_deleted: int
    contextualized: bool
    replaced_existing: bool


_CONTEXT_SYSTEM = (
    "You write one-sentence retrieval hints. For each numbered excerpt, state "
    "what it is about and where it sits in the document, using only information "
    "visible in the excerpt and the document title. Never add facts. Reply with "
    "a JSON object mapping each number to its sentence, and nothing else."
)


async def _contextualize(
    document: ChunkedDocument, trace: Optional[Trace] = None
) -> bool:
    """Prefix each child chunk with a one-line description of its context.

    This is Anthropic's "contextual retrieval" technique. A chunk reading "the
    margin rose 3%" is unretrievable for "Acme Q3 margin"; prefixed with
    "Acme Corp Q3 2025 report, Financial Results section", it is findable.

    Best-effort: if the utility model fails or returns junk, ingestion proceeds
    with un-prefixed chunks rather than failing the upload.
    """
    children = document.children
    if not children:
        return False

    batch_size = max(1, Config.CONTEXTUAL_BATCH_SIZE)
    batches = [
        children[i : i + batch_size] for i in range(0, len(children), batch_size)
    ]
    semaphore = asyncio.Semaphore(3)
    annotated = 0

    async def run(batch) -> int:
        async with semaphore:
            excerpts = []
            for number, child in enumerate(batch, start=1):
                heading = f" (section: {child.heading})" if child.heading else ""
                # Truncate: the hint only needs the opening of the chunk.
                body = child.text[:600]
                excerpts.append(f"{number}.{heading} {body}")

            prompt = (
                f"Document title: {document.source}\n\n"
                + "\n\n".join(excerpts)
                + f"\n\nReply with JSON: {{\"1\": \"...\", ... \"{len(batch)}\": \"...\"}}"
            )
            try:
                result = await llm.utility_complete(
                    prompt, system=_CONTEXT_SYSTEM, max_tokens=80 * len(batch)
                )
            except llm.LLMError:
                return 0

            parsed = llm.parse_json_loosely(result.text)
            if not isinstance(parsed, dict):
                return 0

            if trace is not None:
                trace.record_usage(
                    result.model, result.input_tokens, result.output_tokens
                )

            count = 0
            for number, child in enumerate(batch, start=1):
                hint = parsed.get(str(number)) or parsed.get(number)
                if isinstance(hint, str) and hint.strip():
                    child.context_prefix = hint.strip()[:300]
                    count += 1
            return count

    results = await asyncio.gather(
        *(run(batch) for batch in batches), return_exceptions=True
    )
    for value in results:
        if isinstance(value, int):
            annotated += value

    return annotated > 0


async def ingest_document(
    *,
    file_bytes: bytes,
    filename: str,
    extension: str,
    location: Location,
    chunk_store: ChunkStore,
    sparse_store: SparseIndexStore,
    service_manager: ServiceManager,
    trace: Optional[Trace] = None,
) -> IngestResult:
    """Ingest one document into a chatbot's namespace.

    ``filename`` must already be sanitized by the caller -- it becomes both a
    path component and a vector ID seed.
    """
    if extension.lower() not in SUPPORTED_EXTENSIONS:
        raise IngestError(f"Unsupported file type: {extension}")

    span = trace.span if trace else _null_span

    # --- extract -------------------------------------------------------
    with span("extract", source=filename) as attrs:
        try:
            blocks = await asyncio.to_thread(
                TextProcessor.extract, file_bytes, extension
            )
        except ExtractionError as exc:
            raise IngestError(str(exc)) from exc
        attrs["blocks"] = len(blocks)

    # --- chunk ---------------------------------------------------------
    key = source_key(filename)
    with span("chunk", source=filename) as attrs:
        document = await asyncio.to_thread(
            TextProcessor.chunk_blocks, blocks, filename, key
        )
        attrs["children"] = len(document.children)
        attrs["parents"] = len(document.parents)

    if not document.children:
        raise IngestError(
            "Document produced no text chunks. It may be empty or image-only."
        )

    total_tokens = sum(count_tokens(c.text) for c in document.children)

    # --- contextualize (optional) --------------------------------------
    contextualized = False
    if Config.CONTEXTUAL_RETRIEVAL:
        with span("contextualize", chunks=len(document.children)) as attrs:
            contextualized = await _contextualize(document, trace)
            attrs["applied"] = contextualized

    # --- embed ---------------------------------------------------------
    with span("embed", chunks=len(document.children)) as attrs:
        texts = [child.embedding_text for child in document.children]
        vectors = await service_manager.embed_documents(texts)
        attrs["batches"] = (len(texts) + Config.EMBED_BATCH_SIZE - 1) // max(
            1, Config.EMBED_BATCH_SIZE
        )
        if trace is not None:
            # Embedding billing is per input token.
            trace.record_usage(
                Config.EMBED_MODEL, sum(count_tokens(t) for t in texts), 0
            )

    payload = []
    for child, vector in zip(document.children, vectors):
        metadata = {
            "text": child.text,
            "source": child.source,
            "parent_id": child.parent_id,
            "ordinal": child.ordinal,
        }
        if child.heading:
            metadata["heading"] = child.heading
        if child.page is not None:
            metadata["page"] = child.page
        if child.context_prefix:
            metadata["context_prefix"] = child.context_prefix
        payload.append({"id": child.id, "values": vector, "metadata": metadata})

    # --- record bookkeeping, then write --------------------------------
    parent_records = [
        ParentRecord(
            id=p.id,
            text=p.text,
            source=p.source,
            heading=p.heading,
            page_start=p.page_start,
            page_end=p.page_end,
        )
        for p in document.parents
    ]
    existing = chunk_store.source_info(filename)
    stale_ids = await asyncio.to_thread(
        chunk_store.replace_source,
        filename,
        key,
        parent_records,
        [child.id for child in document.children],
    )

    with span("upsert", vectors=len(payload)) as attrs:
        written = await service_manager.upsert(payload, location)
        attrs["written"] = written

    # Remove the previous generation's leftovers. IDs reused by this ingest
    # were already overwritten by the upsert above and are not in stale_ids.
    deleted = 0
    if stale_ids:
        with span("delete_stale", count=len(stale_ids)):
            deleted = await service_manager.delete_ids(stale_ids, location)

    # --- sparse index --------------------------------------------------
    with span("sparse_index", chunks=len(document.children)):
        await asyncio.to_thread(
            sparse_store.replace_source,
            filename,
            [
                SparseDocument(
                    id=child.id,
                    text=child.embedding_text,
                    parent_id=child.parent_id,
                    page=child.page,
                    heading=child.heading,
                )
                for child in document.children
            ],
        )

    return IngestResult(
        source=filename,
        chunks=len(document.children),
        parents=len(document.parents),
        tokens=total_tokens,
        vectors_written=written,
        vectors_deleted=deleted,
        contextualized=contextualized,
        replaced_existing=existing is not None,
    )


async def remove_document(
    *,
    filename: str,
    location: Location,
    chunk_store: ChunkStore,
    sparse_store: SparseIndexStore,
    service_manager: ServiceManager,
) -> int:
    """Remove a document from both the dense and sparse indexes."""
    ids = await asyncio.to_thread(chunk_store.remove_source, filename)
    await asyncio.to_thread(sparse_store.remove_source, filename)
    if not ids:
        return 0
    return await service_manager.delete_ids(ids, location)


class _NullSpan:
    """No-op span so ingestion works without a trace attached."""

    def __init__(self):
        self.attrs: dict = {}

    def __enter__(self):
        return self.attrs

    def __exit__(self, *exc_info):
        return False


def _null_span(name: str, **attributes):  # noqa: ARG001 - signature parity
    return _NullSpan()
