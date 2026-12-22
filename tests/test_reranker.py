"""Unit tests for local CPU Cross-Encoder Reranker (Phase 3)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.core.reranker import Reranker, _sigmoid
from app.models.schemas import ChunkMetadata


def _chunk(cid: str, text: str, score: float = 0.1) -> ChunkMetadata:
    return ChunkMetadata(
        chunk_id=cid,
        document_id="d1",
        document_name="doc.pdf",
        page_number=1,
        chunk_index=0,
        text=text,
        score=score,
    )


def test_sigmoid_stability_and_bounds():
    assert _sigmoid(0.0) == pytest.approx(0.5)
    assert 0.0 <= _sigmoid(-1000.0) < 0.001
    assert 0.999 < _sigmoid(1000.0) <= 1.0


@pytest.mark.asyncio
async def test_reranker_orders_by_model_score_and_slices_top_k():
    reranker = Reranker()
    fake_model = MagicMock()
    fake_model.predict.return_value = [-2.0, 5.0, 1.5]
    reranker._model = fake_model

    chunks = [
        _chunk("c1", "Unrelated text"),
        _chunk("c2", "Exact answer about AURORA-904"),
        _chunk("c3", "Somewhat relevant text"),
    ]
    out = await reranker.rerank("AURORA-904", chunks, top_k=2, enabled=True)
    assert [c.chunk_id for c in out] == ["c2", "c3"]
    assert 0.99 < out[0].score <= 1.0


@pytest.mark.asyncio
async def test_reranker_falls_back_when_disabled_or_unavailable():
    reranker = Reranker()
    reranker._load_failed = True
    chunks = [_chunk("c1", "first"), _chunk("c2", "second"), _chunk("c3", "third")]

    out_unavailable = await reranker.rerank("query", chunks, top_k=2, enabled=True)
    assert [c.chunk_id for c in out_unavailable] == ["c1", "c2"]

    out_disabled = await reranker.rerank("query", chunks, top_k=2, enabled=False)
    assert [c.chunk_id for c in out_disabled] == ["c1", "c2"]
