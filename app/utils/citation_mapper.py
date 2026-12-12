"""
DocuMind — Citation Mapper
===========================
Maps inline citation markers [1], [2], etc. to their source chunks.
Stub for Phase 4 — full implementation coming later.
"""

from __future__ import annotations

import re
from typing import List, Dict, Optional

from app.models.schemas import ChunkMetadata, CitationSource


def build_citation_map(chunks: List[ChunkMetadata]) -> Dict[int, CitationSource]:
    """
    Build a mapping from citation index → source metadata.

    Args:
        chunks: Ranked list of source chunks (order = citation index).

    Returns:
        Dict mapping 1-indexed citation numbers to CitationSource objects.
    """
    citation_map: Dict[int, CitationSource] = {}
    for i, chunk in enumerate(chunks, start=1):
        citation_map[i] = CitationSource(
            index=i,
            document_name=chunk.document_name,
            page_number=chunk.page_number,
            chunk_text=chunk.text,
            relevance_score=chunk.score,
        )
    return citation_map


def extract_citation_indices(text: str) -> List[int]:
    """
    Extract all citation indices [1], [2], etc. from generated text.

    Args:
        text: LLM-generated answer text.

    Returns:
        Sorted list of unique citation indices found.
    """
    matches = re.findall(r"\[(\d+)\]", text)
    return sorted(set(int(m) for m in matches))


def format_citation_context(chunks: List[ChunkMetadata]) -> str:
    """
    Format chunks into a numbered context block for the LLM prompt.

    Args:
        chunks: Ranked list of source chunks.

    Returns:
        Formatted string with numbered sources for prompt injection.
    """
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[Source {i}] — {chunk.document_name}"
        if chunk.page_number:
            header += f", Page {chunk.page_number}"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)
