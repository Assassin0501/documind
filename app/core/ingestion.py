"""
DocuMind — Document Ingestion Pipeline
========================================
Parses uploaded documents (PDF, DOCX, TXT, Markdown) into
clean text, then chunks them with semantic awareness for
downstream embedding and retrieval.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from app.config import get_settings
from app.utils.text_processing import clean_text, count_tokens, split_into_sentences

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
class ParsedPage:
    """A single page of extracted text with metadata."""

    def __init__(self, text: str, page_number: int):
        self.text = text
        self.page_number = page_number

    def __repr__(self) -> str:
        return f"<ParsedPage(page={self.page_number}, chars={len(self.text)})>"


class TextChunk:
    """A chunk of text ready for embedding, with full provenance metadata."""

    def __init__(
        self,
        text: str,
        chunk_index: int,
        page_number: Optional[int] = None,
        start_char: Optional[int] = None,
        end_char: Optional[int] = None,
        token_count: int = 0,
        document_id: Optional[str] = None,
    ):
        self.id = str(uuid.uuid4())
        self.text = text
        self.chunk_index = chunk_index
        self.page_number = page_number
        self.start_char = start_char
        self.end_char = end_char
        self.token_count = token_count
        self.document_id = document_id

    def __repr__(self) -> str:
        return (
            f"<TextChunk(idx={self.chunk_index}, page={self.page_number}, "
            f"tokens={self.token_count})>"
        )


# ---------------------------------------------------------------------------
# Document Parsers
# ---------------------------------------------------------------------------
def parse_pdf(file_path: str | Path) -> List[ParsedPage]:
    """
    Extract text from a PDF file using PyMuPDF (fitz).

    Returns a list of ParsedPage objects, one per PDF page.
    Handles scanned PDFs gracefully (returns empty text for image-only pages).
    """
    import fitz  # PyMuPDF

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    pages: List[ParsedPage] = []
    try:
        doc = fitz.open(str(file_path))
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            cleaned = clean_text(text)
            if cleaned:
                pages.append(ParsedPage(text=cleaned, page_number=page_num + 1))
        doc.close()
    except Exception as e:
        logger.error(f"Failed to parse PDF {file_path.name}: {e}")
        raise ValueError(f"Could not parse PDF file: {e}") from e

    logger.info(f"Parsed PDF '{file_path.name}': {len(pages)} pages with text")
    return pages


def parse_docx(file_path: str | Path) -> List[ParsedPage]:
    """
    Extract text from a DOCX file using python-docx.

    DOCX files don't have true page numbers, so we create
    synthetic page boundaries every ~3000 characters.
    """
    from docx import Document as DocxDocument

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"DOCX file not found: {file_path}")

    try:
        doc = DocxDocument(str(file_path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    except Exception as e:
        logger.error(f"Failed to parse DOCX {file_path.name}: {e}")
        raise ValueError(f"Could not parse DOCX file: {e}") from e

    # Create synthetic page breaks (~3000 chars per "page")
    pages = _create_synthetic_pages(paragraphs, chars_per_page=3000)
    logger.info(f"Parsed DOCX '{file_path.name}': {len(pages)} synthetic pages")
    return pages


def parse_txt(file_path: str | Path) -> List[ParsedPage]:
    """
    Parse a plain text file.

    Creates synthetic page boundaries every ~3000 characters.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Text file not found: {file_path}")

    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        logger.error(f"Failed to read text file {file_path.name}: {e}")
        raise ValueError(f"Could not read text file: {e}") from e

    cleaned = clean_text(text)
    if not cleaned:
        return []

    paragraphs = [p for p in cleaned.split("\n\n") if p.strip()]
    pages = _create_synthetic_pages(paragraphs, chars_per_page=3000)
    logger.info(f"Parsed TXT '{file_path.name}': {len(pages)} synthetic pages")
    return pages


def parse_markdown(file_path: str | Path) -> List[ParsedPage]:
    """
    Parse a Markdown file — strips formatting, extracts plain text.

    Uses heading-based page boundaries (each ## heading starts a new "page"),
    falling back to character-based boundaries.
    """
    import re

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Markdown file not found: {file_path}")

    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        logger.error(f"Failed to read Markdown file {file_path.name}: {e}")
        raise ValueError(f"Could not read Markdown file: {e}") from e

    cleaned = clean_text(text)
    if not cleaned:
        return []

    # Split by top-level headings (# or ##)
    sections = re.split(r"\n(?=#{1,2}\s)", cleaned)
    sections = [s.strip() for s in sections if s.strip()]

    if len(sections) <= 1:
        # No heading structure — use character-based pages
        paragraphs = [p for p in cleaned.split("\n\n") if p.strip()]
        pages = _create_synthetic_pages(paragraphs, chars_per_page=3000)
    else:
        pages = [
            ParsedPage(text=section, page_number=i + 1)
            for i, section in enumerate(sections)
        ]

    logger.info(f"Parsed Markdown '{file_path.name}': {len(pages)} sections/pages")
    return pages


def _create_synthetic_pages(
    paragraphs: List[str],
    chars_per_page: int = 3000,
) -> List[ParsedPage]:
    """Group paragraphs into synthetic pages based on character count."""
    pages: List[ParsedPage] = []
    current_text = ""
    page_num = 1

    for para in paragraphs:
        if current_text and len(current_text) + len(para) > chars_per_page:
            pages.append(ParsedPage(text=current_text.strip(), page_number=page_num))
            page_num += 1
            current_text = para + "\n\n"
        else:
            current_text += para + "\n\n"

    if current_text.strip():
        pages.append(ParsedPage(text=current_text.strip(), page_number=page_num))

    return pages


# ---------------------------------------------------------------------------
# Router: pick parser by file type
# ---------------------------------------------------------------------------
PARSERS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".txt": parse_txt,
    ".md": parse_markdown,
}


def parse_document(file_path: str | Path) -> List[ParsedPage]:
    """
    Parse a document file, auto-detecting the parser from the file extension.

    Args:
        file_path: Path to the document file.

    Returns:
        List of ParsedPage objects.

    Raises:
        ValueError: If the file type is not supported.
    """
    file_path = Path(file_path)
    ext = file_path.suffix.lower()

    parser = PARSERS.get(ext)
    if parser is None:
        raise ValueError(
            f"Unsupported file type: '{ext}'. "
            f"Supported types: {', '.join(PARSERS.keys())}"
        )

    return parser(file_path)


# ---------------------------------------------------------------------------
# Semantic Chunking
# ---------------------------------------------------------------------------
def semantic_chunk(
    pages: List[ParsedPage],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[TextChunk]:
    """
    Split parsed pages into overlapping, token-aware chunks.

    Uses sentence boundaries to avoid cutting mid-sentence.
    Each chunk tracks its source page number and character offsets.

    Args:
        pages: Parsed pages from a document.
        chunk_size: Target chunk size in tokens (default from config).
        chunk_overlap: Token overlap between consecutive chunks (default from config).

    Returns:
        List of TextChunk objects ready for embedding.
    """
    settings = get_settings()
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    chunks: List[TextChunk] = []
    chunk_index = 0

    for page in pages:
        sentences = split_into_sentences(page.text)
        if not sentences:
            continue

        current_sentences: List[str] = []
        current_tokens = 0
        page_char_offset = 0

        for sentence in sentences:
            sentence_tokens = count_tokens(sentence)

            # If a single sentence exceeds chunk_size, force-split it
            if sentence_tokens > chunk_size:
                # Flush current buffer first
                if current_sentences:
                    chunk_text = " ".join(current_sentences)
                    chunks.append(TextChunk(
                        text=chunk_text,
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        start_char=page_char_offset,
                        end_char=page_char_offset + len(chunk_text),
                        token_count=current_tokens,
                    ))
                    chunk_index += 1

                    # Overlap: keep last few sentences
                    overlap_sentences, overlap_tokens = _compute_overlap(
                        current_sentences, chunk_overlap
                    )
                    current_sentences = overlap_sentences
                    current_tokens = overlap_tokens
                    page_char_offset += len(chunk_text) - sum(len(s) + 1 for s in overlap_sentences)

                # Force-add the long sentence as its own chunk
                chunks.append(TextChunk(
                    text=sentence,
                    chunk_index=chunk_index,
                    page_number=page.page_number,
                    start_char=page_char_offset,
                    end_char=page_char_offset + len(sentence),
                    token_count=sentence_tokens,
                ))
                chunk_index += 1
                page_char_offset += len(sentence)
                current_sentences = []
                current_tokens = 0
                continue

            # Would exceed chunk size? → flush
            if current_tokens + sentence_tokens > chunk_size and current_sentences:
                chunk_text = " ".join(current_sentences)
                chunks.append(TextChunk(
                    text=chunk_text,
                    chunk_index=chunk_index,
                    page_number=page.page_number,
                    start_char=page_char_offset,
                    end_char=page_char_offset + len(chunk_text),
                    token_count=current_tokens,
                ))
                chunk_index += 1

                # Overlap: keep trailing sentences within overlap budget
                overlap_sentences, overlap_tokens = _compute_overlap(
                    current_sentences, chunk_overlap
                )
                current_sentences = overlap_sentences + [sentence]
                current_tokens = overlap_tokens + sentence_tokens
                page_char_offset += len(chunk_text) - sum(len(s) + 1 for s in overlap_sentences)
            else:
                current_sentences.append(sentence)
                current_tokens += sentence_tokens

        # Flush remaining sentences for this page
        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunks.append(TextChunk(
                text=chunk_text,
                chunk_index=chunk_index,
                page_number=page.page_number,
                start_char=page_char_offset,
                end_char=page_char_offset + len(chunk_text),
                token_count=current_tokens,
            ))
            chunk_index += 1

    logger.info(f"Created {len(chunks)} chunks from {len(pages)} pages")
    return chunks


def _compute_overlap(
    sentences: List[str],
    overlap_tokens: int,
) -> Tuple[List[str], int]:
    """
    Select trailing sentences whose combined token count fits
    within the overlap budget.

    Returns:
        Tuple of (overlap_sentences, total_tokens).
    """
    overlap_sents: List[str] = []
    total = 0
    for sent in reversed(sentences):
        sent_tokens = count_tokens(sent)
        if total + sent_tokens > overlap_tokens:
            break
        overlap_sents.insert(0, sent)
        total += sent_tokens
    return overlap_sents, total
