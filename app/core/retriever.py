"""
DocuMind — Hybrid Retriever
=============================
Combines semantic (ChromaDB) and sparse (BM25) retrieval
with Reciprocal Rank Fusion (RRF).
Stub for Phase 1 — full implementation in Phase 3.
"""

from __future__ import annotations

import logging
from typing import List

from app.models.schemas import ChunkMetadata

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Merges dense (semantic) and sparse (BM25) retrieval results
    using Reciprocal Rank Fusion.

    Full implementation coming in Phase 3.
    """

    def __init__(self):
        pass

    async def retrieve(
        self,
        query: str,
        top_k: int = 20,
    ) -> List[ChunkMetadata]:
        """Retrieve relevant chunks using hybrid search + RRF fusion."""
        # Phase 3
        logger.info("HybridRetriever: retrieve stub called")
        return []
