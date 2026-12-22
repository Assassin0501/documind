"""Unit tests for Phase 3–5 pipeline, citation highlighting, and evaluation helpers."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.pipeline import RAGPipeline
from app.core.query_transform import QueryTransformer
from app.models.schemas import ChunkMetadata
from app.utils.citation_mapper import (
    build_citation_map,
    extract_citation_indices,
    highlight_terms_html,
)
from evaluation.eval_runner import _cosine_similarity, _parse_judge_json


def test_citation_mapper_annotates_cited_and_highlights_safely():
    chunks = [
        ChunkMetadata(
            chunk_id="c1",
            document_id="d1",
            document_name="a.pdf",
            page_number=1,
            chunk_index=0,
            text="The <Aurora-X7> buoy operates for 18 months.",
            score=0.92,
        ),
        ChunkMetadata(
            chunk_id="c2",
            document_id="d1",
            document_name="a.pdf",
            page_number=2,
            chunk_index=1,
            text="Unreferenced footnote text.",
            score=0.45,
        ),
    ]
    cited = extract_citation_indices("Aurora-X7 runs 18 months [1]. Repeat [1] and ignore [0].")
    assert cited == [1]

    cmap = build_citation_map(chunks, cited_indices=cited)
    assert cmap[1].cited is True
    assert cmap[2].cited is False

    highlighted = highlight_terms_html(chunks[0].text, "How long does Aurora-X7 operate?")
    assert "&lt;" in highlighted  # raw HTML escaped
    assert '<mark class="citation-highlight">Aurora-X7</mark>' in highlighted


@pytest.mark.asyncio
async def test_hyde_falls_back_to_raw_query_on_error():
    qt = QueryTransformer()
    qt._settings = SimpleNamespace(
        ENABLE_HYDE=True,
        has_api_key=True,
        LLM_MODEL="gemini-3.5-flash-lite",
        LLM_FALLBACK_MODELS=[],
        HYDE_TIMEOUT_SECONDS=5,
    )
    qt._initialized = True

    async def fail_generate(**kwargs):
        raise TimeoutError("429 RESOURCE_EXHAUSTED")

    qt._client = MagicMock()
    qt._client.aio.models.generate_content = fail_generate

    result = await qt.transform("What is AURORA-904?")
    assert result == "What is AURORA-904?"


@pytest.mark.asyncio
async def test_pipeline_stream_emits_cited_indices_and_stats():
    pipe = RAGPipeline.__new__(RAGPipeline)
    pipe._initialized = True
    pipe._settings = SimpleNamespace(
        ENABLE_HYDE=True,
        ENABLE_RERANKER=True,
        SEMANTIC_TOP_K=20,
        LLM_MODEL="gemini-3.5-flash-lite",
    )
    sample_chunks = [
        ChunkMetadata(
            chunk_id="c1",
            document_id="d1",
            document_name="aurora.pdf",
            page_number=1,
            chunk_index=0,
            text="Aurora-X7 lasts 18 months.",
            score=0.95,
        ),
        ChunkMetadata(
            chunk_id="c2",
            document_id="d1",
            document_name="aurora.pdf",
            page_number=2,
            chunk_index=1,
            text="Unrelated text.",
            score=0.2,
        ),
    ]
    pipe._retriever = MagicMock()
    pipe._retriever.retrieve = AsyncMock(return_value=sample_chunks)
    pipe._retriever.last_stats = {"hyde_enabled": True, "hyde_used": True, "dense_hits": 2, "bm25_hits": 1, "rrf_count": 2}
    pipe._reranker = MagicMock()
    pipe._reranker.rerank = AsyncMock(return_value=sample_chunks)
    pipe._get_conversation_history = AsyncMock(return_value=[])
    pipe._save_to_history = AsyncMock()

    async def fake_stream(query, chunks, history):
        yield "Aurora-X7 lasts "
        yield "18 months [1]."

    pipe._generator = MagicMock()
    pipe._generator.generate_stream = fake_stream
    pipe._generator.last_model_used = "gemini-3.5-flash-lite"

    events = [json.loads(e) async for e in pipe.query_stream("Battery life?", conversation_id="conv-1", top_k=2)]
    assert events[0]["event"] == "sources"
    assert events[0]["retrieval_stats"]["dense_hits"] == 2
    assert events[-1]["event"] == "done"
    assert events[-1]["cited_indices"] == [1]
    assert events[-1]["sources"][0]["cited"] is True
    assert events[-1]["sources"][1]["cited"] is False


def test_eval_runner_helpers():
    parsed = _parse_judge_json('```json\n{"faithfulness": 0.9, "context_precision": 1.2, "context_recall": 0.75}\n```')
    assert parsed == {"faithfulness": 0.9, "context_precision": 1.0, "context_recall": 0.75}
    assert _cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert _cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
