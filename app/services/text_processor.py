"""Document extraction and structure-aware chunking.

Replaces the original 500-character, zero-overlap sentence splitter. Three
things changed and each one matters for retrieval quality:

1. Chunks are measured in *tokens*, with overlap, so a fact that straddles a
   boundary still lands whole inside at least one chunk.
2. Splitting respects document structure (headings, paragraphs) instead of
   cutting blindly at a character count.
3. Chunks come in two sizes -- small "child" chunks are embedded for precise
   matching, while the larger "parent" section they belong to is what gets fed
   to the model ("small-to-big" retrieval).

Extraction also tracks page numbers and headings so answers can cite
``report.pdf, p.12`` instead of an anonymous blob.
"""

import io
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

from app.config import Config

try:  # pragma: no cover - exercised implicitly
    import tiktoken

    _ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - fallback when tiktoken is unavailable
    _ENCODER = None


def count_tokens(text: str) -> int:
    """Token count, with a conservative character heuristic as fallback."""
    if _ENCODER is not None:
        return len(_ENCODER.encode(text, disallowed_special=()))
    # ~4 characters per token for English prose.
    return max(1, len(text) // 4)


def _tokenize(text: str) -> list[str]:
    """Split into token-ish units we can recombine losslessly."""
    if _ENCODER is not None:
        ids = _ENCODER.encode(text, disallowed_special=())
        return [_ENCODER.decode([i]) for i in ids]
    return re.findall(r"\S+\s*", text)


class ExtractionError(Exception):
    """Raised when a document cannot be read at all."""


@dataclass
class Block:
    """A contiguous run of text with the structural context it came from."""

    text: str
    page: Optional[int] = None
    heading: Optional[str] = None
    is_heading: bool = False


@dataclass
class ParentChunk:
    id: str
    text: str
    source: str
    heading: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None


@dataclass
class ChildChunk:
    id: str
    text: str
    parent_id: str
    source: str
    ordinal: int
    heading: Optional[str] = None
    page: Optional[int] = None
    # Filled in later by the contextual-retrieval step; this is what actually
    # gets embedded when present.
    context_prefix: str = ""

    @property
    def embedding_text(self) -> str:
        if self.context_prefix:
            return f"{self.context_prefix}\n\n{self.text}"
        return self.text

    def citation(self) -> str:
        if self.page is not None:
            return f"{self.source}, p.{self.page}"
        return self.source


@dataclass
class ChunkedDocument:
    source: str
    parents: list[ParentChunk] = field(default_factory=list)
    children: list[ChildChunk] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        pages = {p.page_start for p in self.parents if p.page_start is not None}
        return len(pages)


# A heading is a short line that is not prose: markdown hashes, numbered
# sections, ALL CAPS, or Title Case without terminal punctuation.
_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(\S.*)$")
_NUMBERED_HEADING_RE = re.compile(r"^\s{0,3}(\d+(\.\d+)*\.?)\s+(\S.{0,80})$")


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return False
    if _MD_HEADING_RE.match(stripped):
        return True
    if stripped.endswith((".", "!", "?", ",", ";", ":")) and not stripped.endswith("::"):
        # Trailing sentence punctuation means prose, except for "Section:".
        if not stripped.endswith(":"):
            return False
    if _NUMBERED_HEADING_RE.match(stripped) and len(stripped.split()) <= 12:
        return True
    letters = [c for c in stripped if c.isalpha()]
    if len(letters) >= 3 and all(c.isupper() for c in letters):
        return True
    if stripped.endswith(":") and len(stripped.split()) <= 10:
        return True
    return False


def _heading_text(line: str) -> str:
    stripped = line.strip()
    md = _MD_HEADING_RE.match(stripped)
    if md:
        return md.group(2).strip()
    return stripped.rstrip(":").strip()


class TextProcessor:
    """Extraction + chunking. Stateless; all methods are static."""

    # ---------------------------------------------------------------- extract

    @staticmethod
    def extract_pdf(file_bytes: bytes) -> list[Block]:
        """Extract text per page so citations can carry a page number."""
        try:
            from pypdf import PdfReader
        except ImportError:  # pragma: no cover - dependency is pinned
            raise ExtractionError("pypdf is not installed")

        try:
            reader = PdfReader(io.BytesIO(file_bytes))
        except Exception as exc:
            raise ExtractionError(f"Could not open PDF: {exc}") from exc

        if getattr(reader, "is_encrypted", False):
            # Many PDFs are "encrypted" with an empty owner password.
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ExtractionError(
                    "PDF is password protected and cannot be read"
                ) from exc

        blocks: list[Block] = []
        failed_pages = 0
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ""
            except Exception:
                # A single malformed page should not lose the whole document.
                failed_pages += 1
                continue
            for block in TextProcessor._split_into_blocks(raw, page=page_number):
                blocks.append(block)

        if not blocks:
            raise ExtractionError(
                "No extractable text found. The PDF is likely a scan -- it needs "
                "OCR before it can be ingested."
            )
        return blocks

    @staticmethod
    def extract_docx(file_bytes: bytes) -> list[Block]:
        """Extract paragraphs and tables, using Word styles to find headings."""
        try:
            import docx
        except ImportError:  # pragma: no cover - dependency is pinned
            raise ExtractionError("python-docx is not installed")

        try:
            document = docx.Document(io.BytesIO(file_bytes))
        except Exception as exc:
            raise ExtractionError(f"Could not open DOCX: {exc}") from exc

        blocks: list[Block] = []
        current_heading: Optional[str] = None

        for paragraph in document.paragraphs:
            text = (paragraph.text or "").strip()
            if not text:
                continue
            style = (getattr(paragraph.style, "name", "") or "").lower()
            if style.startswith("heading") or style == "title":
                current_heading = text
                blocks.append(Block(text=text, heading=text, is_heading=True))
            else:
                blocks.append(Block(text=text, heading=current_heading))

        # Tables carry a lot of the meaning in real documents; flatten each row
        # into a pipe-delimited line rather than dropping it.
        for table in getattr(document, "tables", []):
            rows: list[str] = []
            for row in table.rows:
                cells = [(cell.text or "").strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append(
                    Block(text="\n".join(rows), heading=current_heading)
                )

        if not blocks:
            raise ExtractionError("No extractable text found in DOCX")
        return blocks

    @staticmethod
    def extract_txt(file_bytes: bytes) -> list[Block]:
        """Decode a text file, tolerating non-UTF8 encodings.

        The old code called ``contents.decode("utf-8")`` with no fallback, so a
        Windows-1252 file crashed the upload.
        """
        text = None
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1252", "latin-1"):
            try:
                text = file_bytes.decode(encoding)
                break
            except (UnicodeDecodeError, LookupError):
                continue
        if text is None:
            # latin-1 maps every byte, so this is effectively unreachable.
            text = file_bytes.decode("utf-8", errors="replace")

        blocks = TextProcessor._split_into_blocks(text)
        if not blocks:
            raise ExtractionError("Text file is empty")
        return blocks

    @staticmethod
    def extract(file_bytes: bytes, extension: str) -> list[Block]:
        extension = extension.lower()
        if extension == ".pdf":
            return TextProcessor.extract_pdf(file_bytes)
        if extension == ".docx":
            return TextProcessor.extract_docx(file_bytes)
        if extension in (".txt", ".md"):
            return TextProcessor.extract_txt(file_bytes)
        raise ExtractionError(f"Unsupported file type: {extension}")

    # ---------------------------------------------------------------- blocks

    @staticmethod
    def _split_into_blocks(raw: str, page: Optional[int] = None) -> list[Block]:
        """Break raw page text into heading-tagged paragraph blocks."""
        if not raw or not raw.strip():
            return []

        # Collapse the hard-wrapped lines PDF extraction produces, but keep
        # genuine paragraph breaks.
        text = raw.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)

        blocks: list[Block] = []
        current_heading: Optional[str] = None
        buffer: list[str] = []

        def flush() -> None:
            if buffer:
                joined = " ".join(part.strip() for part in buffer if part.strip())
                if joined.strip():
                    blocks.append(
                        Block(text=joined.strip(), page=page, heading=current_heading)
                    )
                buffer.clear()

        for line in text.split("\n"):
            stripped = line.strip()
            if not stripped:
                flush()
                continue
            if _looks_like_heading(stripped):
                flush()
                current_heading = _heading_text(stripped)
                blocks.append(
                    Block(
                        text=current_heading,
                        page=page,
                        heading=current_heading,
                        is_heading=True,
                    )
                )
                continue
            buffer.append(stripped)

        flush()
        return blocks

    # ---------------------------------------------------------------- chunks

    @staticmethod
    def chunk_blocks(
        blocks: Iterable[Block],
        source: str,
        key: str,
        child_tokens: int = None,
        overlap_tokens: int = None,
        parent_tokens: int = None,
    ) -> ChunkedDocument:
        """Group blocks into parent sections, then split each into child chunks.

        ``key`` is the stable per-source key used to build deterministic vector
        IDs, so re-ingesting the same filename overwrites the same IDs.
        """
        child_tokens = child_tokens or Config.CHILD_CHUNK_TOKENS
        overlap_tokens = overlap_tokens if overlap_tokens is not None else Config.CHILD_CHUNK_OVERLAP_TOKENS
        parent_tokens = parent_tokens or Config.PARENT_CHUNK_TOKENS

        if overlap_tokens >= child_tokens:
            raise ValueError("overlap_tokens must be smaller than child_tokens")

        doc = ChunkedDocument(source=source)
        blocks = [b for b in blocks if b.text.strip()]
        if not blocks:
            return doc

        # --- Pass 1: accumulate blocks into parent sections. A new section
        # starts at a heading, or when the current one is full.
        sections: list[list[Block]] = []
        current: list[Block] = []
        current_tokens = 0

        for block in blocks:
            block_tokens = count_tokens(block.text)
            starts_new_section = block.is_heading and current
            too_big = current and current_tokens + block_tokens > parent_tokens

            if starts_new_section or too_big:
                sections.append(current)
                current = []
                current_tokens = 0

            current.append(block)
            current_tokens += block_tokens

        if current:
            sections.append(current)

        # --- Pass 2: materialize parents and split them into children.
        child_ordinal = 0
        for section_index, section in enumerate(sections):
            pages = [b.page for b in section if b.page is not None]
            heading = next((b.heading for b in section if b.heading), None)
            parent_text = "\n\n".join(b.text for b in section).strip()
            if not parent_text:
                continue

            parent = ParentChunk(
                id=f"{key}#p{section_index}",
                text=parent_text,
                source=source,
                heading=heading,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
            )
            doc.parents.append(parent)

            for piece, piece_page in TextProcessor._split_section(
                section, child_tokens, overlap_tokens
            ):
                doc.children.append(
                    ChildChunk(
                        id=f"{key}#c{child_ordinal}",
                        text=piece,
                        parent_id=parent.id,
                        source=source,
                        ordinal=child_ordinal,
                        heading=heading,
                        page=piece_page,
                    )
                )
                child_ordinal += 1

        return doc

    @staticmethod
    def _split_section(
        section: list[Block], child_tokens: int, overlap_tokens: int
    ) -> list[tuple[str, Optional[int]]]:
        """Split one section into overlapping child chunks.

        Prefers paragraph boundaries. A paragraph larger than the chunk budget
        is split at sentence boundaries, and a single sentence larger still is
        split on token windows -- so there is always forward progress.
        """
        results: list[tuple[str, Optional[int]]] = []
        buffer: list[str] = []
        buffer_tokens = 0
        buffer_page: Optional[int] = None

        def flush() -> None:
            nonlocal buffer, buffer_tokens, buffer_page
            if buffer:
                text = "\n\n".join(buffer).strip()
                if text:
                    results.append((text, buffer_page))
            buffer = []
            buffer_tokens = 0
            buffer_page = None

        def carry_overlap() -> None:
            """Seed the next chunk with the tail of the one just emitted."""
            nonlocal buffer, buffer_tokens, buffer_page
            if not overlap_tokens or not results:
                return
            last_text, last_page = results[-1]
            tokens = _tokenize(last_text)
            if len(tokens) <= overlap_tokens:
                tail = last_text
            else:
                tail = "".join(tokens[-overlap_tokens:]).lstrip()
            if tail.strip():
                buffer = [tail.strip()]
                buffer_tokens = count_tokens(tail)
                buffer_page = last_page

        for block in section:
            for paragraph, page in TextProcessor._paragraph_units(
                block, child_tokens
            ):
                para_tokens = count_tokens(paragraph)
                if buffer and buffer_tokens + para_tokens > child_tokens:
                    flush()
                    carry_overlap()
                if buffer_page is None:
                    buffer_page = page
                buffer.append(paragraph)
                buffer_tokens += para_tokens

                if buffer_tokens >= child_tokens:
                    flush()
                    carry_overlap()

        flush()
        return [(t, p) for t, p in results if t.strip()]

    @staticmethod
    def _paragraph_units(
        block: Block, max_tokens: int
    ) -> list[tuple[str, Optional[int]]]:
        """Yield pieces of a block that each fit within ``max_tokens``."""
        text = block.text.strip()
        if not text:
            return []
        if count_tokens(text) <= max_tokens:
            return [(text, block.page)]

        units: list[tuple[str, Optional[int]]] = []
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if count_tokens(sentence) <= max_tokens:
                units.append((sentence, block.page))
                continue
            # A single oversized sentence (common in tables and OCR output):
            # fall back to fixed token windows.
            tokens = _tokenize(sentence)
            for start in range(0, len(tokens), max_tokens):
                window = "".join(tokens[start : start + max_tokens]).strip()
                if window:
                    units.append((window, block.page))
        return units

    # ------------------------------------------------- backwards compatibility

    @staticmethod
    def extract_text_from_pdf(file_bytes: bytes) -> str:
        """Deprecated: returns flat text. Kept so older callers keep working."""
        try:
            return "\n\n".join(b.text for b in TextProcessor.extract_pdf(file_bytes))
        except ExtractionError:
            return ""

    @staticmethod
    def extract_text_from_docx(file_bytes: bytes) -> str:
        """Deprecated: returns flat text. Kept so older callers keep working."""
        try:
            return "\n\n".join(b.text for b in TextProcessor.extract_docx(file_bytes))
        except ExtractionError:
            return ""

    @staticmethod
    def chunk_text(text: str, chunk_size: int = None) -> list[str]:
        """Deprecated flat-string chunker, now token-aware with overlap."""
        blocks = TextProcessor._split_into_blocks(text)
        doc = TextProcessor.chunk_blocks(
            blocks,
            source="inline",
            key="inline",
            child_tokens=chunk_size or Config.CHILD_CHUNK_TOKENS,
        )
        return [c.text for c in doc.children]
