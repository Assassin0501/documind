"""
DocuMind — Ingestion Pipeline Tests
=====================================
Tests for document parsing and semantic chunking.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from app.core.ingestion import (
    ParsedPage,
    TextChunk,
    parse_txt,
    parse_markdown,
    semantic_chunk,
    parse_document,
    _create_synthetic_pages,
)
from app.utils.text_processing import clean_text, count_tokens, split_into_sentences


# ===========================================================================
# Text Processing Tests
# ===========================================================================
class TestCleanText:
    """Tests for text cleaning utility."""

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_whitespace_normalization(self):
        text = "Hello   world   test"
        result = clean_text(text)
        assert "   " not in result
        assert "Hello world test" == result

    def test_excessive_newlines(self):
        text = "Para 1\n\n\n\n\nPara 2"
        result = clean_text(text)
        assert "\n\n\n" not in result
        assert "Para 1\n\nPara 2" == result

    def test_control_characters(self):
        text = "Hello\x00\x01\x02 World"
        result = clean_text(text)
        assert "\x00" not in result
        assert "World" in result

    def test_unicode_normalization(self):
        # NFC normalization
        text = "café"  # might have combining characters
        result = clean_text(text)
        assert result == "café"


class TestCountTokens:
    """Tests for token counting."""

    def test_empty_string(self):
        assert count_tokens("") == 0

    def test_simple_sentence(self):
        tokens = count_tokens("Hello world")
        assert tokens == 2

    def test_with_punctuation(self):
        tokens = count_tokens("Hello, world! How are you?")
        assert tokens > 4  # words + punctuation


class TestSplitIntoSentences:
    """Tests for sentence splitting."""

    def test_empty_string(self):
        assert split_into_sentences("") == []

    def test_single_sentence(self):
        result = split_into_sentences("Hello world.")
        assert len(result) == 1

    def test_multiple_sentences(self):
        text = "First sentence. Second sentence. Third sentence."
        result = split_into_sentences(text)
        assert len(result) >= 2  # At least splits some

    def test_question_marks(self):
        text = "What is RAG? It stands for Retrieval-Augmented Generation."
        result = split_into_sentences(text)
        assert len(result) >= 1


# ===========================================================================
# Document Parsing Tests
# ===========================================================================
class TestParseTxt:
    """Tests for plain text parsing."""

    def test_parse_simple_text(self, tmp_path):
        # Create a temp text file
        text_file = tmp_path / "test.txt"
        text_file.write_text("Hello world.\n\nThis is a test document.\n\nThird paragraph.")

        pages = parse_txt(text_file)
        assert len(pages) >= 1
        assert all(isinstance(p, ParsedPage) for p in pages)
        assert pages[0].page_number == 1

    def test_parse_empty_file(self, tmp_path):
        text_file = tmp_path / "empty.txt"
        text_file.write_text("")

        pages = parse_txt(text_file)
        assert len(pages) == 0

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            parse_txt("/nonexistent/file.txt")

    def test_long_text_creates_multiple_pages(self, tmp_path):
        # Create a file with enough text for multiple synthetic pages
        text = ("This is a paragraph with enough text to test pagination. " * 50 + "\n\n") * 10
        text_file = tmp_path / "long.txt"
        text_file.write_text(text)

        pages = parse_txt(text_file)
        assert len(pages) >= 2  # Should create multiple synthetic pages


class TestParseMarkdown:
    """Tests for Markdown parsing."""

    def test_parse_with_headings(self, tmp_path):
        md_file = tmp_path / "test.md"
        md_file.write_text("# Introduction\nSome text.\n\n## Methods\nMore text.\n\n## Results\nFinal text.")

        pages = parse_markdown(md_file)
        assert len(pages) >= 2  # Should split on headings

    def test_parse_without_headings(self, tmp_path):
        md_file = tmp_path / "flat.md"
        md_file.write_text("Just plain text without any headings.\n\nAnother paragraph.")

        pages = parse_markdown(md_file)
        assert len(pages) >= 1


class TestParseDocument:
    """Tests for the document parser router."""

    def test_unsupported_extension(self, tmp_path):
        fake_file = tmp_path / "test.xyz"
        fake_file.write_text("test")

        with pytest.raises(ValueError, match="Unsupported file type"):
            parse_document(fake_file)

    def test_txt_routing(self, tmp_path):
        text_file = tmp_path / "test.txt"
        text_file.write_text("Hello world.")

        pages = parse_document(text_file)
        assert len(pages) >= 1


# ===========================================================================
# Semantic Chunking Tests
# ===========================================================================
class TestSemanticChunk:
    """Tests for the semantic chunking algorithm."""

    def test_empty_pages(self):
        chunks = semantic_chunk([])
        assert chunks == []

    def test_single_page_single_chunk(self):
        pages = [ParsedPage(text="Short text.", page_number=1)]
        chunks = semantic_chunk(pages, chunk_size=100, chunk_overlap=10)
        assert len(chunks) == 1
        assert chunks[0].page_number == 1
        assert chunks[0].chunk_index == 0

    def test_respects_chunk_size(self):
        # Create a page with many sentences
        sentences = ["This is sentence number {}.".format(i) for i in range(50)]
        text = " ".join(sentences)
        pages = [ParsedPage(text=text, page_number=1)]

        chunks = semantic_chunk(pages, chunk_size=50, chunk_overlap=10)
        assert len(chunks) > 1

        # Each chunk should be roughly within size limit
        for chunk in chunks:
            assert chunk.token_count <= 60  # Allow some flexibility

    def test_preserves_page_numbers(self):
        pages = [
            ParsedPage(text="Content of page one.", page_number=1),
            ParsedPage(text="Content of page two.", page_number=2),
        ]
        chunks = semantic_chunk(pages, chunk_size=100, chunk_overlap=10)
        assert chunks[0].page_number == 1
        assert chunks[-1].page_number == 2

    def test_chunk_indices_sequential(self):
        text = " ".join(["Sentence {}.".format(i) for i in range(30)])
        pages = [ParsedPage(text=text, page_number=1)]
        chunks = semantic_chunk(pages, chunk_size=30, chunk_overlap=5)

        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_chunk_has_text(self):
        pages = [ParsedPage(text="This is a test document with some content.", page_number=1)]
        chunks = semantic_chunk(pages, chunk_size=100, chunk_overlap=10)

        for chunk in chunks:
            assert len(chunk.text) > 0
            assert chunk.token_count > 0


class TestCreateSyntheticPages:
    """Tests for synthetic page creation."""

    def test_short_text_single_page(self):
        paragraphs = ["Short paragraph."]
        pages = _create_synthetic_pages(paragraphs, chars_per_page=3000)
        assert len(pages) == 1
        assert pages[0].page_number == 1

    def test_long_text_multiple_pages(self):
        paragraphs = ["A" * 2000 for _ in range(5)]
        pages = _create_synthetic_pages(paragraphs, chars_per_page=3000)
        assert len(pages) >= 2

    def test_page_numbers_sequential(self):
        paragraphs = ["Paragraph " * 500 for _ in range(5)]
        pages = _create_synthetic_pages(paragraphs, chars_per_page=3000)
        numbers = [p.page_number for p in pages]
        assert numbers == list(range(1, len(pages) + 1))
