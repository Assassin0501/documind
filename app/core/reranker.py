"""
DocuMind — Cross-Encoder Reranker (Local CPU)
===============================================
Re-scores top-20 hybrid retrieval candidates using
`cross-encoder/ms-marco-MiniLM-L-6-v2` locally on CPU and returns the
sharpest top-5 chunks with sigmoid-normalized relevance scores in [0, 1].
Falls back gracefully to RRF ordering if disabled or unavailable.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from typing import List, Optional

from app.config import get_settings
from app.models.schemas import ChunkMetadata

logger = logging.getLogger(__name__)


def _sigmoid(logit: float) -> float:
    """Numerically stable sigmoid mapping raw cross-encoder logits to (0, 1)."""
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


class Reranker:
    """Lazy-loading local CPU cross-encoder reranker."""

    def __init__(self):
        self._model = None
        self._settings = get_settings()
        self._load_lock = threading.Lock()
        self._load_failed = False

    def _load_model_sync(self):
        with self._load_lock:
            if self._model is not None or self._load_failed:
                return self._model
            try:
                from sentence_transformers import CrossEncoder
                model_name = self._settings.RERANKER_MODEL
                logger.info("Loading cross-encoder '%s' on CPU...", model_name)
                self._model = CrossEncoder(model_name, device="cpu")
                logger.info("Cross-encoder '%s' ready on CPU", model_name)
            except Exception as exc:
                self._load_failed = True
                logger.warning("Reranker unavailable (%s); falling back to RRF order", exc)
            return self._model

    async def initialize(self) -> None:
        """Warm/load the cross-encoder model on CPU without blocking asyncio."""
        if not self._settings.ENABLE_RERANKER:
            return
        await asyncio.to_thread(self._load_model_sync)

    def _rerank_sync(
        self,
        query: str,
        chunks: List[ChunkMetadata],
        top_k: int,
    ) -> List[ChunkMetadata]:
        model = self._load_model_sync()
        if model is None:
            return chunks[:top_k]

        pairs = [(query, chunk.text) for chunk in chunks]
        raw_scores = model.predict(pairs)
        scored = [
            chunk.model_copy(update={"score": round(_sigmoid(float(s)), 4)})
            for chunk, s in zip(chunks, raw_scores)
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    async def rerank(
        self,
        query: str,
        chunks: List[ChunkMetadata],
        top_k: int = 5,
        enabled: Optional[bool] = None,
    ) -> List[ChunkMetadata]:
        """Re-score and return top-k chunks; falls back cleanly to RRF ordering."""
        if not chunks:
            return []
        use_reranker = self._settings.ENABLE_RERANKER if enabled is None else enabled
        if not use_reranker:
            return chunks[:top_k]

        try:
            return await asyncio.to_thread(self._rerank_sync, query, chunks, top_k)
        except Exception as exc:
            logger.warning("Reranker inference failed (%s); returning RRF order", exc)
            return chunks[:top_k]


_reranker: Optional[Reranker] = None


def get_reranker() -> Reranker:
    """Return the global Reranker singleton."""
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker
