"""
DocuMind — Hybrid Retriever (Dense + BM25 + RRF)
==================================================
Combines dense semantic search (ChromaDB, optionally HyDE-enhanced) with
sparse keyword search (Okapi BM25 on the raw query) using Reciprocal Rank
Fusion (RRF) — requiring no manual score-weight tuning.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from app.config import get_settings
from app.core.bm25_index import BM25Index, get_bm25_index
from app.core.embeddings import GeminiEmbedder, get_embedder
from app.core.query_transform import QueryTransformer, get_query_transformer
from app.core.vectorstore import VectorStore, get_vectorstore
from app.models.schemas import ChunkMetadata

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: List[List[ChunkMetadata]],
    rrf_k: int = 60,
    top_k: int = 20,
) -> List[ChunkMetadata]:
    """
    Merge multiple ranked chunk lists with Reciprocal Rank Fusion:
        score(id) = sum(1 / (rrf_k + rank_1_indexed))

    Preserves the richest metadata for each deduplicated chunk_id and stores
    its fused RRF score on `ChunkMetadata.score`.
    """
    scores: Dict[str, float] = {}
    chunks_by_id: Dict[str, ChunkMetadata] = {}

    for results in ranked_lists:
        seen_in_list = set()
        for rank, chunk in enumerate(results, start=1):
            cid = chunk.chunk_id
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in chunks_by_id:
                chunks_by_id[cid] = chunk
            elif chunks_by_id[cid].document_name == "Unknown" and chunk.document_name != "Unknown":
                chunks_by_id[cid] = chunk

    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
    return [
        chunks_by_id[cid].model_copy(update={"score": round(scores[cid], 6)})
        for cid in ordered_ids
    ]


class HybridRetriever:
    """Runs HyDE (optional) + ChromaDB dense + BM25 sparse + RRF fusion."""

    def __init__(
        self,
        embedder: Optional[GeminiEmbedder] = None,
        vectorstore: Optional[VectorStore] = None,
        bm25_index: Optional[BM25Index] = None,
        query_transformer: Optional[QueryTransformer] = None,
    ):
        self._embedder = embedder or get_embedder()
        self._vectorstore = vectorstore or get_vectorstore()
        self._bm25 = bm25_index or get_bm25_index()
        self._transformer = query_transformer or get_query_transformer()
        self._settings = get_settings()
        self.last_stats: Dict[str, Any] = {}

    async def _dense_search(self, text: str, top_k: int) -> List[ChunkMetadata]:
        embedding = await self._embedder.embed_query(text)
        results = await self._vectorstore.query(query_embedding=embedding, top_k=top_k)
        if not results.get("ids"):
            return []

        chunks: List[ChunkMetadata] = []
        for i, (chunk_id, doc_text, metadata, distance) in enumerate(
            zip(
                results["ids"],
                results["documents"],
                results["metadatas"],
                results["distances"],
            )
        ):
            similarity = max(0.0, 1.0 - float(distance))
            meta = metadata or {}
            page_num = meta.get("page_number")
            chunks.append(
                ChunkMetadata(
                    chunk_id=chunk_id,
                    document_id=meta.get("document_id", ""),
                    document_name=meta.get("document_name", "Unknown"),
                    page_number=page_num if page_num else None,
                    chunk_index=meta.get("chunk_index", i),
                    text=doc_text,
                    score=round(similarity, 4),
                )
            )
        return chunks

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        use_hyde: Optional[bool] = None,
    ) -> List[ChunkMetadata]:
        """Retrieve and RRF-fuse top candidates from dense + sparse indexes."""
        settings = self._settings
        effective_top_k = top_k or settings.SEMANTIC_TOP_K
        run_hyde = settings.ENABLE_HYDE if use_hyde is None else use_hyde

        # Layer 2: HyDE (for dense retrieval only — BM25 always uses raw query)
        t0 = time.perf_counter()
        dense_query_text = query
        hyde_used = False
        if run_hyde:
            transformed = await self._transformer.transform(query)
            if transformed and transformed != query:
                dense_query_text = transformed
                hyde_used = True
        hyde_ms = round((time.perf_counter() - t0) * 1000, 1)

        # Layer 3: Dense (ChromaDB) + Sparse (BM25)
        t_dense = time.perf_counter()
        dense_hits = await self._dense_search(dense_query_text, top_k=settings.SEMANTIC_TOP_K)
        dense_ms = round((time.perf_counter() - t_dense) * 1000, 1)

        t_bm25 = time.perf_counter()
        bm25_hits = await self._bm25.query(query, top_k=settings.BM25_TOP_K)
        bm25_ms = round((time.perf_counter() - t_bm25) * 1000, 1)

        # Layer 4: Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            rrf_k=settings.RRF_K,
            top_k=effective_top_k,
        )

        self.last_stats = {
            "hyde_enabled": run_hyde,
            "hyde_used": hyde_used,
            "hyde_ms": hyde_ms,
            "dense_hits": len(dense_hits),
            "dense_ms": dense_ms,
            "bm25_hits": len(bm25_hits),
            "bm25_ms": bm25_ms,
            "rrf_count": len(fused),
        }
        logger.info(
            "Hybrid retrieval complete: hyde=%s (%.1fms), dense=%d (%.1fms), bm25=%d (%.1fms) -> rrf=%d",
            hyde_used,
            hyde_ms,
            len(dense_hits),
            dense_ms,
            len(bm25_hits),
            bm25_ms,
            len(fused),
        )
        return fused


_retriever: Optional[HybridRetriever] = None


def get_retriever() -> HybridRetriever:
    """Return the global HybridRetriever singleton."""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever
