"""Chatbot lifecycle, storage layout, and chat history.

Three fixes from the original:

**Chat history was leaking between users.** History was keyed by ``chatbot_id``
alone, then injected into the prompt. On a *public* chatbot, every anonymous
visitor's questions and answers became context for the next visitor's query.
History is now keyed by (chatbot, user), with anonymous callers getting an
opaque per-session key.

**Path traversal.** ``chatbot_id`` was built from an unvalidated username and
interpolated straight into ``os.makedirs``.

**Non-atomic JSON writes.** Concurrent requests could truncate the registry.
"""

import os
import re
import shutil
from datetime import datetime, timezone
from typing import Dict, List, Optional

from app.config import Config
from app.services.chunk_store import ChunkStore
from app.services.semantic_cache import semantic_cache
from app.services.service_manager import Location, resolve_location
from app.services.sparse_index import SparseIndexStore
from app.utils.jsonstore import JsonStore
from app.utils.paths import (
    UnsafePathError,
    safe_join,
    validate_chatbot_name,
    validate_username,
)

# Anonymous session keys are opaque; accept only what we generate.
_SESSION_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

ANONYMOUS_PREFIX = "anon"


class ChatbotManager:
    def __init__(self, file_path: Optional[str] = None, base_dir: Optional[str] = None):
        self.base_dir = os.path.abspath(base_dir or Config.DATA_DIR)
        self.file_path = file_path or os.path.join(self.base_dir, "chatbots.json")
        self._store = JsonStore(self.file_path, default={})
        os.makedirs(self.base_dir, exist_ok=True)

        # Cached per-chatbot store objects (cheap wrappers around JSON files).
        self._chunk_stores: dict[str, ChunkStore] = {}
        self._sparse_stores: dict[str, SparseIndexStore] = {}

    # ----------------------------------------------------------- registry

    @property
    def chatbots(self) -> dict:
        """The registry, read fresh. Kept as a property for call-site parity."""
        return self._store.read()

    def load_chatbots(self) -> dict:
        return self._store.read()

    def save_chatbots(self, data: Optional[dict] = None) -> bool:
        try:
            self._store.write(self.chatbots if data is None else data)
            return True
        except OSError:
            return False

    def exists(self, chatbot_id: str) -> bool:
        return chatbot_id in self.chatbots

    def get_record(self, chatbot_id: str) -> dict:
        record = self.chatbots.get(chatbot_id)
        if record is None:
            raise ValueError(f"Chatbot {chatbot_id} not found")
        return record

    def location(self, chatbot_id: str) -> Location:
        return resolve_location(self.get_record(chatbot_id), chatbot_id)

    # -------------------------------------------------------------- paths

    def chatbot_dir(self, chatbot_id: str) -> str:
        """Resolve a chatbot's directory, refusing anything outside base_dir."""
        return safe_join(self.base_dir, chatbot_id)

    def documents_dir(self, chatbot_id: str) -> str:
        return safe_join(self.base_dir, chatbot_id, "documents")

    def chunk_store(self, chatbot_id: str) -> ChunkStore:
        if chatbot_id not in self._chunk_stores:
            directory = safe_join(self.base_dir, chatbot_id, "index")
            os.makedirs(directory, exist_ok=True)
            self._chunk_stores[chatbot_id] = ChunkStore(directory)
        return self._chunk_stores[chatbot_id]

    def sparse_store(self, chatbot_id: str) -> SparseIndexStore:
        if chatbot_id not in self._sparse_stores:
            directory = safe_join(self.base_dir, chatbot_id, "index")
            os.makedirs(directory, exist_ok=True)
            self._sparse_stores[chatbot_id] = SparseIndexStore(directory)
        return self._sparse_stores[chatbot_id]

    # ------------------------------------------------------------- create

    def create_chatbot(
        self,
        chatbot_name: str,
        user_id: Optional[str] = None,
        is_public: bool = False,
    ) -> dict:
        try:
            validate_chatbot_name(chatbot_name)
            if user_id is not None:
                validate_username(user_id)
        except UnsafePathError as exc:
            raise ValueError(str(exc)) from exc

        chatbot_id = f"{user_id}-{chatbot_name}" if user_id else chatbot_name

        # Belt and braces: the components are validated, but the composed ID is
        # what reaches the filesystem and the Pinecone namespace.
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$", chatbot_id):
            raise ValueError("Resulting chatbot identifier is not valid")

        if chatbot_id in self.chatbots:
            raise ValueError(f"A chatbot named '{chatbot_name}' already exists")

        directory = self.chatbot_dir(chatbot_id)
        os.makedirs(os.path.join(directory, "documents"), exist_ok=True)
        os.makedirs(os.path.join(directory, "history"), exist_ok=True)
        os.makedirs(os.path.join(directory, "index"), exist_ok=True)

        record = {
            "name": chatbot_name,
            "creation_date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "files": [],
            # New chatbots share one index and get their own namespace. The
            # old scheme created an index per chatbot and hit Pinecone's quota.
            "index_name": Config.PINECONE_INDEX,
            "namespace": chatbot_id,
            "user_id": user_id,
            "is_public": bool(is_public),
        }

        def mutate(data):
            if chatbot_id in data:
                raise ValueError(f"A chatbot named '{chatbot_name}' already exists")
            data[chatbot_id] = record
            return data

        self._store.update(mutate)

        return {
            "status": "success",
            "message": f"Chatbot '{chatbot_name}' created successfully",
            "chatbot_id": chatbot_id,
            "index_name": Config.PINECONE_INDEX,
            "namespace": chatbot_id,
        }

    # ------------------------------------------------------------- delete

    def forget_chatbot(self, chatbot_id: str) -> dict:
        """Remove local state for a chatbot. Vector cleanup is the caller's job.

        Split from vector deletion so the route can await the async Pinecone
        call and still remove local files if that fails -- the old code
        swallowed index-deletion errors and orphaned paid resources silently.
        """
        record = self.chatbots.get(chatbot_id)
        if record is None:
            raise ValueError(f"Chatbot {chatbot_id} not found")

        try:
            directory = self.chatbot_dir(chatbot_id)
            if os.path.isdir(directory):
                shutil.rmtree(directory)
        except (OSError, UnsafePathError):
            pass  # Registry removal below is what makes it invisible.

        self._chunk_stores.pop(chatbot_id, None)
        self._sparse_stores.pop(chatbot_id, None)
        semantic_cache.invalidate(resolve_location(record, chatbot_id).namespace or chatbot_id)

        def mutate(data):
            data.pop(chatbot_id, None)
            return data

        self._store.update(mutate)
        return {"status": "success", "message": f"Chatbot {chatbot_id} deleted"}

    # ------------------------------------------------------------- files

    def add_file_to_chatbot(
        self, chatbot_id: str, filename: str, chunks: int = 0
    ) -> bool:
        def mutate(data):
            record = data.get(chatbot_id)
            if record is None:
                raise ValueError(f"Chatbot {chatbot_id} not found")
            files = record.setdefault("files", [])
            if filename not in files:
                files.append(filename)
            # Per-file detail, kept separate so `files` stays a plain list of
            # names for the existing frontend.
            meta = record.setdefault("files_meta", {})
            meta[filename] = {
                "chunks": chunks,
                "ingested_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            }
            return data

        self._store.update(mutate)
        return True

    def remove_file_from_chatbot(self, chatbot_id: str, filename: str) -> bool:
        def mutate(data):
            record = data.get(chatbot_id)
            if record is None:
                raise ValueError(f"Chatbot {chatbot_id} not found")
            record["files"] = [f for f in record.get("files", []) if f != filename]
            record.get("files_meta", {}).pop(filename, None)
            return data

        self._store.update(mutate)

        try:
            path = safe_join(self.base_dir, chatbot_id, "documents", filename)
            if os.path.isfile(path):
                os.remove(path)
        except (OSError, UnsafePathError):
            pass
        return True

    def set_visibility(self, chatbot_id: str, is_public: bool) -> None:
        def mutate(data):
            record = data.get(chatbot_id)
            if record is None:
                raise ValueError(f"Chatbot {chatbot_id} not found")
            record["is_public"] = bool(is_public)
            return data

        self._store.update(mutate)

    # ----------------------------------------------------------- listings

    @staticmethod
    def _summarize(chatbot_id: str, info: dict, include_owner: bool = False) -> Dict:
        creation_date = info.get(
            "creation_date", info.get("created_date", "Unknown")
        )
        summary = {
            "id": chatbot_id,
            "name": info.get("name", chatbot_id.split("-")[-1]),
            "files": info.get("files", []),
            "date": creation_date,
            "is_public": info.get("is_public", False),
        }
        if include_owner:
            summary["user_id"] = info.get("user_id", "Unknown")
        return summary

    def get_user_chatbots(self, user_id: str) -> List[Dict]:
        return [
            self._summarize(cid, info)
            for cid, info in self.chatbots.items()
            if info.get("user_id") == user_id
        ]

    def get_all_chatbots(self) -> List[Dict]:
        return [
            self._summarize(cid, info, include_owner=True)
            for cid, info in self.chatbots.items()
        ]

    def get_public_chatbots(self) -> List[Dict]:
        return [
            self._summarize(cid, info)
            for cid, info in self.chatbots.items()
            if info.get("is_public", False)
        ]

    def get_chatbot_info(self, chatbot_id: str) -> Dict:
        info = self.get_record(chatbot_id)
        location = resolve_location(info, chatbot_id)
        summary = self._summarize(chatbot_id, info, include_owner=True)
        summary.update(
            {
                "index_name": location.index_name,
                "namespace": location.namespace,
                "legacy_index": location.is_legacy,
                "files_meta": info.get("files_meta", {}),
            }
        )
        try:
            summary["index_stats"] = self.chunk_store(chatbot_id).stats()
        except (OSError, UnsafePathError):
            summary["index_stats"] = {}
        return summary

    # ------------------------------------------------------------ history

    @staticmethod
    def history_key(username: Optional[str], session_id: Optional[str] = None) -> str:
        """Build the per-user history partition key.

        An authenticated user gets their username; an anonymous caller gets an
        opaque session key. Either way, one caller's history can never become
        another caller's prompt context.
        """
        if username:
            return f"user-{username}"
        if session_id and _SESSION_KEY_RE.match(session_id):
            return f"{ANONYMOUS_PREFIX}-{session_id}"
        return f"{ANONYMOUS_PREFIX}-ephemeral"

    def _history_store(self, chatbot_id: str, key: str) -> JsonStore:
        # The key is either a validated username or a regex-checked session ID,
        # and safe_join re-verifies the resolved path regardless.
        safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", key)[:96]
        directory = safe_join(self.base_dir, chatbot_id, "history")
        os.makedirs(directory, exist_ok=True)
        return JsonStore(os.path.join(directory, f"{safe_key}.json"), default=[])

    def save_chat_history(
        self,
        chatbot_id: str,
        query: str,
        answer: str,
        username: Optional[str] = None,
        session_id: Optional[str] = None,
        citations: Optional[list] = None,
        max_turns: int = 200,
    ) -> bool:
        if not self.exists(chatbot_id):
            raise ValueError(f"Chatbot {chatbot_id} not found")

        key = self.history_key(username, session_id)
        if key == f"{ANONYMOUS_PREFIX}-ephemeral":
            # No stable identity: nothing to persist, and persisting it is what
            # caused the cross-user leak in the first place.
            return False

        store = self._history_store(chatbot_id, key)

        def mutate(history):
            if not isinstance(history, list):
                history = []
            history.append(
                {
                    "timestamp": datetime.now(timezone.utc).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "query": query,
                    "answer": answer,
                    "citations": citations or [],
                }
            )
            # Bound the file so a long-lived chat cannot grow without limit.
            return history[-max_turns:]

        try:
            store.update(mutate)
            return True
        except OSError:
            return False

    def get_chat_history(
        self,
        chatbot_id: str,
        username: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict]:
        if not self.exists(chatbot_id):
            raise ValueError(f"Chatbot {chatbot_id} not found")

        key = self.history_key(username, session_id)
        if key == f"{ANONYMOUS_PREFIX}-ephemeral":
            return []

        history = self._history_store(chatbot_id, key).read()
        return history if isinstance(history, list) else []

    def clear_chat_history(
        self,
        chatbot_id: str,
        username: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> bool:
        if not self.exists(chatbot_id):
            raise ValueError(f"Chatbot {chatbot_id} not found")
        key = self.history_key(username, session_id)
        if key == f"{ANONYMOUS_PREFIX}-ephemeral":
            return False
        self._history_store(chatbot_id, key).write([])
        return True
