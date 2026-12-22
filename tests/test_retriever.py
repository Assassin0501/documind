"""Unit tests for BM25Index and HybridRetriever RRF fusion (Phase 3)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.bm25_index import BM25Index, tokenize
from app.core.retriever import HybridRetriever, reciprocal_rank_fusion
from app.models.schemas import ChunkMetadata


def _chunk(cid: str, doc_id: str, text: str, doc_name: str = "doc.pdf", page: int = 1, score: float = 0.0) -> ChunkMetadata:
    return ChunkMetadata(
        chunk_id=cid,
        document_id=doc_id,
        document_name=doc_name,
        page_number=page,
        chunk_index=0,
        text=text,
        score=score,
    )


def test_tokenize_preserves_codes_and_splits_parts():
    tokens = tokenize("Support code AURORA-904 uses AES-256-GCM.")
    assert "aurora-904" in tokens
    assert "aurora" in tokens
    assert "904" in tokens
    assert "aes-256-gcm" in tokens


def test_bm25_exact_code_match_and_sync():
    idx = BM25Index()
    c1 = _chunk("c1", "d1", "Routine maintenance every 6 months. Support code AURORA-904.")
    c2 = _chunk("c2", "d1", "Solar panels charge the lithium battery bank.")
    c3 = _chunk("c3", "d2", "Warranty covers hull corrosion for 36 months.")

    idx.build_from_records([c1, c2])
    assert idx.count() == 2

    hits = idx.query_sync("AURORA-904", top_k=5)
    assert len(hits) >= 1
    assert hits[0].chunk_id == "c1"

    idx.add_chunks_sync([c3])
    assert idx.count() == 3
    assert idx.query_sync("hull corrosion", top_k=5)[0].chunk_id == "c3"

    removed = idx.remove_document_sync("d1")
    assert removed == 2
    assert idx.count() == 1
    assert idx.query_sync("AURORA-904", top_k=5) == []


def test_rrf_merges_and_deduplicates_correctly():
    a = _chunk("a", "d1", "alpha")
    b = _chunk("b", "d1", "beta")
    c = _chunk("c", "d2", "gamma")

    fused = reciprocal_rank_fusion([[a, b], [b, c, b]], rrf_k=60, top_k=5)
    ids = [x.chunk_id for x in fused]
    # 'b' appears at rank 2 and rank 1 so it must beat 'a' (rank 1 only) and 'c' (rank 2 only)
    assert ids[0] == "b"
    assert set(ids) == {"a", "b", "c"}
    assert len(fused) == 3


@pytest.mark.asyncio
async def test_hybrid_retriever_uses_hyde_for_dense_and_raw_for_bm25():
    fake_embedder = MagicMock()
    fake_embedder.embed_query = AsyncMock(return_value=[0.1, 0.2])

    fake_vs = MagicMock()
    fake_vs.query = AsyncMock(
        return_value={
            "ids": ["c1"],
            "documents": ["Aurora-X7 runs 18 months."],
            "metadatas": [{"document_id": "d1", "document_name": "aurora.pdf", "page_number": 1, "chunk_index": 0}],
            "distances": [0.1],
        }
    )

    bm25 = BM25Index()
    bm25.build_from_records([_chunk("c2", "d1", "Emergency code AURORA-904 on page 2.", "aurora.pdf", 2)])

    fake_hyde = MagicMock()
    fake_hyde.transform = AsyncMock(return_value="raw query\nhypothetical passage")

    retriever = HybridRetriever(
        embedder=fake_embedder,
        vectorstore=fake_vs,
        bm25_index=bm25,
        query_transformer=fake_hyde,
    )
    results = await retriever.retrieve("AURORA-904", top_k=5, use_hyde=True)
    fake_embedder.embed_query.assert_awaited_once_with("raw query\nhypothetical passage")
    assert {r.chunk_id for r in results} == {"c1", "c2"}
    assert retriever.last_stats["hyde_used"] is True
    assert retriever.last_stats["dense_hits"] == 1
    assert retriever.last_stats["bm25_hits"] == 1
