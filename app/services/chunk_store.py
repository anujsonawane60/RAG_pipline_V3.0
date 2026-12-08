"""Per-chatbot store for parent chunks and per-source vector bookkeeping.

Two jobs:

**Parent text for small-to-big retrieval.** Child chunks are embedded for
precision; the larger parent section is what the model actually reads. Parent
text lives here rather than in Pinecone metadata, because duplicating a ~1400
token section onto every child would multiply storage and brush against the
40KB per-vector metadata limit.

**Which vector IDs belong to which source.** Serverless Pinecone cannot delete
by metadata filter, so removing a document requires knowing its exact IDs.
Without this, re-uploading a file left the previous version's vectors behind
forever -- they kept matching queries and quietly poisoned retrieval.
"""

import copy
import os
from dataclasses import dataclass
from typing import Optional

from app.utils.jsonstore import JsonStore


@dataclass
class ParentRecord:
    id: str
    text: str
    source: str
    heading: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None

    def citation(self) -> str:
        if self.page_start is None:
            return self.source
        if self.page_end is not None and self.page_end != self.page_start:
            return f"{self.source}, pp.{self.page_start}-{self.page_end}"
        return f"{self.source}, p.{self.page_start}"


_DEFAULT = {"parents": {}, "sources": {}}


class ChunkStore:
    def __init__(self, directory: str):
        self.path = os.path.join(directory, "chunks.json")
        self._store = JsonStore(self.path, default=copy.deepcopy(_DEFAULT))

    # ------------------------------------------------------------- writes

    def replace_source(
        self,
        source: str,
        key: str,
        parents: list[ParentRecord],
        child_ids: list[str],
    ) -> list[str]:
        """Record a freshly ingested source, returning the stale IDs it replaced.

        The caller deletes the returned vector IDs from Pinecone. Doing it in
        this order -- record first, then delete -- means a crash leaves orphan
        vectors (harmless, overwritten on next ingest) rather than live
        references to vectors that no longer exist.
        """
        stale: list[str] = []

        def mutate(data):
            nonlocal stale
            sources = data.setdefault("sources", {})
            previous = sources.get(source) or {}
            stale = list(previous.get("child_ids") or [])

            # Drop parents belonging to the previous generation of this source.
            all_parents = data.setdefault("parents", {})
            for parent_id in previous.get("parent_ids") or []:
                all_parents.pop(parent_id, None)

            for parent in parents:
                all_parents[parent.id] = {
                    "text": parent.text,
                    "source": parent.source,
                    "heading": parent.heading,
                    "page_start": parent.page_start,
                    "page_end": parent.page_end,
                }

            sources[source] = {
                "key": key,
                "child_ids": list(child_ids),
                "parent_ids": [p.id for p in parents],
                "chunks": len(child_ids),
            }
            return data

        self._store.update(mutate)
        # IDs reused by the new generation are overwritten, not stale.
        fresh = set(child_ids)
        return [vector_id for vector_id in stale if vector_id not in fresh]

    def remove_source(self, source: str) -> list[str]:
        """Forget a source, returning the vector IDs its caller should delete."""
        removed: list[str] = []

        def mutate(data):
            nonlocal removed
            sources = data.setdefault("sources", {})
            record = sources.pop(source, None)
            if not record:
                return data
            removed = list(record.get("child_ids") or [])
            all_parents = data.setdefault("parents", {})
            for parent_id in record.get("parent_ids") or []:
                all_parents.pop(parent_id, None)
            return data

        self._store.update(mutate)
        return removed

    def clear(self) -> None:
        self._store.write(copy.deepcopy(_DEFAULT))

    # -------------------------------------------------------------- reads

    def get_parent(self, parent_id: str) -> Optional[ParentRecord]:
        data = self._store.read()
        record = (data.get("parents") or {}).get(parent_id)
        if not record:
            return None
        return ParentRecord(
            id=parent_id,
            text=record.get("text", ""),
            source=record.get("source", ""),
            heading=record.get("heading"),
            page_start=record.get("page_start"),
            page_end=record.get("page_end"),
        )

    def get_parents(self, parent_ids: list[str]) -> dict[str, ParentRecord]:
        """Batch lookup -- one file read instead of one per ID."""
        data = self._store.read()
        all_parents = data.get("parents") or {}
        out: dict[str, ParentRecord] = {}
        for parent_id in parent_ids:
            record = all_parents.get(parent_id)
            if not record:
                continue
            out[parent_id] = ParentRecord(
                id=parent_id,
                text=record.get("text", ""),
                source=record.get("source", ""),
                heading=record.get("heading"),
                page_start=record.get("page_start"),
                page_end=record.get("page_end"),
            )
        return out

    def source_info(self, source: str) -> Optional[dict]:
        data = self._store.read()
        return (data.get("sources") or {}).get(source)

    def stats(self) -> dict:
        data = self._store.read()
        sources = data.get("sources") or {}
        return {
            "sources": len(sources),
            "parents": len(data.get("parents") or {}),
            "chunks": sum(int(s.get("chunks") or 0) for s in sources.values()),
        }
