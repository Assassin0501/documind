"""
DocuMind — Citation Mapper
===========================
Maps inline citation markers [1], [2], etc. to their source chunks,
extracts actually cited indices from generated text, and provides
safe HTML term highlighting for the citation viewer panel.
"""

from __future__ import annotations

import html
import re
from typing import Dict, List, Optional

from app.models.schemas import ChunkMetadata, CitationSource

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "is", "it", "me", "my", "of", "on", "or",
    "that", "the", "this", "to", "what", "when", "where", "which", "who",
    "why", "with", "would", "you", "your",
}


def build_citation_map(
    chunks: List[ChunkMetadata],
    cited_indices: Optional[List[int]] = None,
) -> Dict[int, CitationSource]:
    """
    Build a mapping from 1-indexed citation number → CitationSource.

    If `cited_indices` is provided, sets `cited=True` only for indices
    referenced inline in the generated answer.
    """
    cited_set = set(cited_indices) if cited_indices is not None else None
    citation_map: Dict[int, CitationSource] = {}
    for i, chunk in enumerate(chunks, start=1):
        citation_map[i] = CitationSource(
            index=i,
            document_name=chunk.document_name,
            page_number=chunk.page_number,
            chunk_text=chunk.text,
            relevance_score=chunk.score,
            cited=True if cited_set is None else (i in cited_set),
        )
    return citation_map


def extract_citation_indices(text: str) -> List[int]:
    """
    Extract all unique inline citation indices [1], [2], etc. from text.

    Returns a sorted list of positive integers found.
    """
    if not text:
        return []
    matches = re.findall(r"\[(\d+)\]", text)
    return sorted({int(m) for m in matches if int(m) > 0})


def format_citation_context(chunks: List[ChunkMetadata]) -> str:
    """Format ranked chunks into a numbered context block for the LLM prompt."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[Source {i}] — {chunk.document_name}"
        if chunk.page_number:
            header += f", Page {chunk.page_number}"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)


def highlight_terms_html(text: str, query: str) -> str:
    """
    Safely HTML-escape `text` and wrap matching query terms in
    `<mark class="citation-highlight">...</mark>`.
    """
    escaped = html.escape(text or "")
    if not query or not escaped:
        return escaped

    raw_terms = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]{2,}", query)
    terms = sorted(
        {t for t in raw_terms if t.lower() not in _STOPWORDS},
        key=len,
        reverse=True,
    )[:10]
    if not terms:
        return escaped

    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)
    return pattern.sub(r'<mark class="citation-highlight">\1</mark>', escaped)
