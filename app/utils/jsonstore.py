"""Crash-safe, lock-guarded JSON persistence.

The previous code did ``json.dump(self.chatbots, open(path, "w"))``. Two
concurrent requests could interleave and truncate the file, and a crash
mid-write left invalid JSON that silently reset state to ``{}`` on next boot.

This is still a JSON file, not a database -- the lock is process-local, so it
protects a single Uvicorn worker, not a multi-process deployment. See the
"Known limitations" section of the README.
"""

import copy
import json
import os
import shutil
import tempfile
import threading
import time
from typing import Any, Optional

# One lock per absolute path, shared across every JsonStore pointing at it.
_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def _lock_for(path: str) -> threading.RLock:
    with _locks_guard:
        if path not in _locks:
            _locks[path] = threading.RLock()
        return _locks[path]


class JsonStore:
    """Atomic read/modify/write access to a single JSON document."""

    def __init__(self, path: str, default: Any = None):
        self.path = os.path.abspath(path)
        # Deep-copied on store and on every read, so a nested default such as
        # {"parents": {}, "sources": {}} can never be shared -- and mutated --
        # across stores.
        self._default = copy.deepcopy({} if default is None else default)
        self._lock = _lock_for(self.path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)

    def read(self) -> Any:
        """Return the stored document, or a copy of the default if unreadable.

        A corrupt file is moved aside as ``<name>.corrupt`` instead of being
        overwritten, so the data can still be recovered by hand.
        """
        with self._lock:
            if not os.path.exists(self.path):
                return self._copy_default()

            try:
                return self._read_once()
            except PermissionError:
                # On Windows, opening the file can fail transiently while
                # another writer is swapping it into place. Retry briefly
                # before concluding anything is wrong -- this is a locking
                # artifact, not corruption.
                for attempt in range(5):
                    time.sleep(0.02 * (attempt + 1))
                    try:
                        return self._read_once()
                    except PermissionError:
                        continue
                    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                        break
                else:
                    # Still locked: return the default rather than quarantining
                    # a file that is probably perfectly valid.
                    return self._copy_default()
            except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                pass

            # Genuinely unreadable content: quarantine instead of overwriting,
            # so the data can still be recovered by hand.
            try:
                shutil.move(self.path, f"{self.path}.corrupt")
            except OSError:
                pass
            return self._copy_default()

    def _read_once(self) -> Any:
        with open(self.path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def write(self, data: Any) -> None:
        """Write ``data`` atomically: temp file in the same dir, then replace.

        ``os.replace`` is atomic on both POSIX and Windows, so a reader either
        sees the whole old document or the whole new one.
        """
        with self._lock:
            directory = os.path.dirname(self.path) or "."
            os.makedirs(directory, exist_ok=True)

            fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, indent=2, ensure_ascii=False)
                    fh.flush()
                    os.fsync(fh.fileno())
                self._replace_with_retry(tmp_path)
            except BaseException:
                if os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                raise

    def _replace_with_retry(
        self, tmp_path: str, attempts: int = 10, delay: float = 0.02
    ) -> None:
        """Atomically move ``tmp_path`` over the target, retrying on Windows.

        ``os.replace`` is atomic on both platforms, but on Windows it raises
        ``PermissionError`` if any other handle has the destination file open --
        including a concurrent *reader*. Our own readers hold the lock, but
        antivirus, file indexers, and editors do not. Retrying briefly turns a
        hard failure into a short wait.
        """
        last_error: Optional[OSError] = None
        for attempt in range(attempts):
            try:
                os.replace(tmp_path, self.path)
                return
            except PermissionError as exc:
                last_error = exc
                if attempt < attempts - 1:
                    time.sleep(delay * (attempt + 1))
        raise last_error if last_error else OSError("replace failed")

    def update(self, mutator) -> Any:
        """Run ``mutator(document)`` under the lock and persist the result.

        The mutator may return the new document or mutate in place and return
        ``None``. Holding the lock across the whole read/modify/write cycle is
        what makes concurrent updates safe.
        """
        with self._lock:
            data = self.read()
            result = mutator(data)
            new_data = data if result is None else result
            self.write(new_data)
            return new_data

    def _copy_default(self) -> Any:
        return copy.deepcopy(self._default)
