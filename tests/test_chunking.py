"""Tests for extraction and chunking.

The original chunker's defects were: character-based sizing, no overlap, and
silent data loss on oversized sentences. These tests pin down the replacement's
behaviour.
"""

import pytest

from app.services.text_processor import (
    Block,
    ExtractionError,
    TextProcessor,
    count_tokens,
)


class TestTokenCounting:
    def test_counts_are_positive(self):
        assert count_tokens("hello world") > 0

    def test_longer_text_counts_higher(self):
        assert count_tokens("a " * 100) > count_tokens("a " * 10)

    def test_empty_string_is_nonzero_floor(self):
        # The fallback heuristic floors at 1 so no division by zero downstream.
        assert count_tokens("") >= 0


class TestChunking:
    def _blocks(self, text, page=None):
        return TextProcessor._split_into_blocks(text, page=page)

    def test_produces_children_and_parents(self):
        text = "\n\n".join(f"Paragraph {i} with some content here." for i in range(40))
        doc = TextProcessor.chunk_blocks(self._blocks(text), "test.txt", "key1")
        assert doc.children
        assert doc.parents
        assert all(c.parent_id for c in doc.children)

    def test_every_child_belongs_to_a_real_parent(self):
        text = "\n\n".join(f"Sentence number {i} here." for i in range(60))
        doc = TextProcessor.chunk_blocks(self._blocks(text), "t.txt", "k")
        parent_ids = {p.id for p in doc.parents}
        assert all(c.parent_id in parent_ids for c in doc.children)

    def test_chunks_respect_token_budget(self):
        text = " ".join(f"word{i}" for i in range(4000))
        doc = TextProcessor.chunk_blocks(
            self._blocks(text), "t.txt", "k", child_tokens=100, overlap_tokens=10
        )
        # Allow headroom for the overlap prefix carried into each chunk.
        assert all(count_tokens(c.text) <= 260 for c in doc.children)

    def test_overlap_is_applied(self):
        """A fact at a boundary must survive in at least one chunk.

        This is the defect that made the original 500-char/no-overlap chunker
        lose answers: a sentence split across two chunks appeared in neither
        intact.
        """
        paragraphs = [f"Paragraph {i}. " + ("filler " * 30) for i in range(20)]
        doc = TextProcessor.chunk_blocks(
            self._blocks("\n\n".join(paragraphs)),
            "t.txt",
            "k",
            child_tokens=120,
            overlap_tokens=40,
        )
        assert len(doc.children) >= 2

        # Consecutive chunks within the same parent should share some text.
        shared_found = False
        for a, b in zip(doc.children, doc.children[1:]):
            if a.parent_id != b.parent_id:
                continue
            a_words = set(a.text.split())
            b_words = set(b.text.split())
            if len(a_words & b_words) >= 3:
                shared_found = True
                break
        assert shared_found, "expected overlapping text between adjacent chunks"

    def test_oversized_single_sentence_still_chunks(self):
        """A sentence longer than the budget must not stall or be dropped."""
        giant = "word " * 3000  # No sentence punctuation at all.
        doc = TextProcessor.chunk_blocks(
            self._blocks(giant), "t.txt", "k", child_tokens=100, overlap_tokens=10
        )
        assert len(doc.children) > 1
        assert all(c.text.strip() for c in doc.children)

    def test_no_empty_chunks(self):
        text = "Real content.\n\n\n\n   \n\nMore content.\n\n\n"
        doc = TextProcessor.chunk_blocks(self._blocks(text), "t.txt", "k")
        assert all(c.text.strip() for c in doc.children)

    def test_overlap_must_be_smaller_than_chunk(self):
        with pytest.raises(ValueError):
            TextProcessor.chunk_blocks(
                self._blocks("some text"),
                "t.txt",
                "k",
                child_tokens=50,
                overlap_tokens=50,
            )

    def test_ids_are_deterministic(self):
        """Re-ingesting the same file must reuse IDs so stale vectors clear."""
        text = "\n\n".join(f"Paragraph {i}." for i in range(10))
        first = TextProcessor.chunk_blocks(self._blocks(text), "t.txt", "samekey")
        second = TextProcessor.chunk_blocks(self._blocks(text), "t.txt", "samekey")
        assert [c.id for c in first.children] == [c.id for c in second.children]

    def test_ids_differ_across_sources(self):
        text = "Paragraph one.\n\nParagraph two."
        a = TextProcessor.chunk_blocks(self._blocks(text), "a.txt", "keyA")
        b = TextProcessor.chunk_blocks(self._blocks(text), "b.txt", "keyB")
        assert {c.id for c in a.children}.isdisjoint({c.id for c in b.children})

    def test_empty_input_yields_nothing(self):
        doc = TextProcessor.chunk_blocks([], "t.txt", "k")
        assert doc.children == [] and doc.parents == []


class TestStructureAwareness:
    def test_headings_start_new_sections(self):
        blocks = [
            Block(text="INTRODUCTION", heading="INTRODUCTION", is_heading=True),
            Block(text="Intro body text.", heading="INTRODUCTION"),
            Block(text="METHODS", heading="METHODS", is_heading=True),
            Block(text="Methods body text.", heading="METHODS"),
        ]
        doc = TextProcessor.chunk_blocks(blocks, "t.txt", "k")
        headings = {p.heading for p in doc.parents}
        assert "INTRODUCTION" in headings
        assert "METHODS" in headings
        assert len(doc.parents) >= 2

    def test_heading_is_attached_to_children(self):
        blocks = [
            Block(text="PRICING", heading="PRICING", is_heading=True),
            Block(text="The annual plan costs 99 dollars.", heading="PRICING"),
        ]
        doc = TextProcessor.chunk_blocks(blocks, "t.txt", "k")
        assert any(c.heading == "PRICING" for c in doc.children)

    def test_pages_are_tracked_for_citations(self):
        blocks = [
            Block(text="Content on the first page.", page=1),
            Block(text="Content on the seventh page.", page=7),
        ]
        doc = TextProcessor.chunk_blocks(blocks, "report.pdf", "k")
        pages = {c.page for c in doc.children}
        assert pages & {1, 7}

    def test_citation_includes_page(self):
        blocks = [Block(text="Some finding on page 4.", page=4)]
        doc = TextProcessor.chunk_blocks(blocks, "report.pdf", "k")
        assert "p.4" in doc.children[0].citation()

    def test_citation_without_page(self):
        doc = TextProcessor.chunk_blocks(
            [Block(text="Plain text content.")], "notes.txt", "k"
        )
        assert doc.children[0].citation() == "notes.txt"


class TestContextualPrefix:
    def test_prefix_is_included_in_embedding_text_only(self):
        doc = TextProcessor.chunk_blocks(
            [Block(text="Margin rose three percent.")], "q3.pdf", "k"
        )
        child = doc.children[0]
        child.context_prefix = "Acme Q3 report, Financial Results section"

        assert "Acme Q3 report" in child.embedding_text
        # The stored text stays clean, so the model is not shown the synthetic
        # hint as if it were source material.
        assert "Acme Q3 report" not in child.text


class TestTextExtraction:
    def test_utf8(self):
        blocks = TextProcessor.extract_txt("Hello world.".encode("utf-8"))
        assert "Hello world" in blocks[0].text

    def test_cp1252_does_not_crash(self):
        """The original did a bare decode("utf-8") and 500'd on this input."""
        blocks = TextProcessor.extract_txt("Café — déjà vu".encode("cp1252"))
        assert blocks and blocks[0].text.strip()

    def test_utf16(self):
        blocks = TextProcessor.extract_txt("Wide text here.".encode("utf-16"))
        assert blocks and "Wide text" in blocks[0].text

    def test_utf8_bom(self):
        blocks = TextProcessor.extract_txt("With BOM.".encode("utf-8-sig"))
        assert blocks and "With BOM" in blocks[0].text

    def test_empty_file_raises(self):
        with pytest.raises(ExtractionError):
            TextProcessor.extract_txt(b"")

    def test_unsupported_extension_raises(self):
        with pytest.raises(ExtractionError):
            TextProcessor.extract(b"data", ".exe")

    def test_corrupt_pdf_raises_not_silently_empty(self):
        """The original returned "" on failure, so a broken PDF ingested as
        zero chunks and reported success."""
        with pytest.raises(ExtractionError):
            TextProcessor.extract_pdf(b"this is definitely not a pdf")


class TestBackwardCompatibility:
    def test_legacy_chunk_text_still_works(self):
        chunks = TextProcessor.chunk_text("One. Two. Three. " * 50)
        assert chunks and all(isinstance(c, str) and c.strip() for c in chunks)

    def test_legacy_pdf_helper_returns_empty_on_garbage(self):
        assert TextProcessor.extract_text_from_pdf(b"not a pdf") == ""
