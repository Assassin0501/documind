"""
DocuMind — BM25 Sparse Index
==============================
Keyword-based sparse retrieval using BM25 (Okapi BM25).
Stub for Phase 1 — full implementation in Phase 3.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class BM25Index:
    """
    BM25 sparse index for keyword-based retrieval.

    Complements semantic (dense) search with exact keyword matching.
    Full implementation coming in Phase 3.
    """

    def __init__(self):
        self._index = None
        self._documents = []

    async def build_index(self, documents: list[str], doc_ids: list[str]) -> None:
        """Build the BM25 index from document chunks."""
        # Phase 3
        logger.info(f"BM25Index: would index {len(documents)} documents (stub)")

    async def query(self, query: str, top_k: int = 20) -> list[dict]:
        """Query the BM25 index."""
        # Phase 3
        logger.info("BM25Index: query stub called")
        return []

    async def add_documents(self, documents: list[str], doc_ids: list[str]) -> None:
        """Add documents to the existing index."""
        # Phase 3
        logger.info(f"BM25Index: would add {len(documents)} documents (stub)")

    async def remove_document(self, document_id: str) -> None:
        """Remove a document's chunks from the index."""
        # Phase 3
        logger.info(f"BM25Index: would remove doc {document_id} (stub)")
