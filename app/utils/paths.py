"""Input sanitization for anything that reaches the filesystem or a vector ID.

Every value that is interpolated into a path must pass through here. The old
code dropped `UploadFile.filename` straight into `os.path.join`, which let a
crafted name such as ``../../../evil.pdf`` escape the data directory.
"""

import hashlib
import os
import re
import unicodedata

# Usernames and chatbot names become directory components and Pinecone
# namespaces, so they are restricted to an unambiguous ASCII subset.
_USERNAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{2,31}$")
_CHATBOT_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9-]{0,47}$")

# Characters allowed to survive in a stored filename.
_FILENAME_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")

MAX_FILENAME_LENGTH = 120

# Windows reserves these device names regardless of extension.
_RESERVED_STEMS = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


class UnsafePathError(ValueError):
    """Raised when a caller-supplied value cannot be made safe."""


def sanitize_filename(filename: str) -> str:
    """Reduce an untrusted upload name to a bare, safe basename.

    Strips directory components (POSIX and Windows separators), unicode
    look-alikes, and leading dots, then restricts the result to
    ``[A-Za-z0-9._-]``. Raises :class:`UnsafePathError` if nothing usable is
    left, rather than silently inventing a name.
    """
    if not filename or not filename.strip():
        raise UnsafePathError("Filename is empty")

    # Normalize first: NFKC collapses unicode forms that could otherwise smuggle
    # a separator past the checks below.
    name = unicodedata.normalize("NFKC", filename)

    # Drop anything that looks like a path. Windows clients send backslashes and
    # may include a drive letter; os.path.basename alone misses those on POSIX.
    name = name.replace("\\", "/").split("/")[-1]
    name = name.split(":")[-1]
    name = os.path.basename(name)

    # Remove null bytes and control characters before the whitelist pass.
    name = "".join(ch for ch in name if ch.isprintable())

    stem, ext = os.path.splitext(name)
    stem = _FILENAME_UNSAFE_RE.sub("_", stem).strip("._-")
    ext = _FILENAME_UNSAFE_RE.sub("", ext).lower()

    if not stem:
        raise UnsafePathError(f"Filename {filename!r} contains no usable characters")
    if stem.lower() in _RESERVED_STEMS:
        stem = f"file_{stem}"

    # Reserve room for the extension when truncating.
    budget = MAX_FILENAME_LENGTH - len(ext)
    if budget < 1:
        raise UnsafePathError(f"File extension {ext!r} is too long")
    stem = stem[:budget]

    safe = f"{stem}{ext}"
    if safe in (".", ".."):
        raise UnsafePathError(f"Filename {filename!r} is not a valid file name")
    return safe


def safe_join(base: str, *parts: str) -> str:
    """Join ``parts`` onto ``base`` and verify the result stays inside ``base``.

    This is the belt to ``sanitize_filename``'s braces: even if a component
    slips through validation, the resolved path is checked against the base
    before it is handed to the filesystem.
    """
    base_real = os.path.realpath(base)
    candidate = os.path.realpath(os.path.join(base_real, *parts))

    if candidate != base_real and not candidate.startswith(base_real + os.sep):
        raise UnsafePathError(
            f"Resolved path escapes its base directory: {candidate!r} not under {base_real!r}"
        )
    return candidate


def validate_username(username: str) -> str:
    """Validate a username destined for a path component and chatbot ID."""
    if not username or not _USERNAME_RE.match(username):
        raise UnsafePathError(
            "Username must be 3-32 characters, start with a letter or digit, and "
            "contain only letters, digits, dot, underscore, or hyphen"
        )
    return username


def validate_chatbot_name(name: str) -> str:
    """Validate a chatbot name destined for a path component and namespace."""
    if not name or not _CHATBOT_NAME_RE.match(name):
        raise UnsafePathError(
            "Chatbot name must be 1-48 characters, start with a letter or digit, "
            "and contain only letters, digits, or hyphens"
        )
    return name


def source_key(filename: str) -> str:
    """Stable short key for a source document.

    Vector IDs are derived from this so that re-uploading a file can delete the
    previous generation's vectors exactly. A hash keeps the ID charset safe no
    matter what the (already sanitized) filename looks like.
    """
    digest = hashlib.sha256(filename.encode("utf-8")).hexdigest()
    return digest[:16]
