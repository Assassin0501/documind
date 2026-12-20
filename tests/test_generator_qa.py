"""Unit tests for Generator async streaming timeout, fallback chain, and QA fixes."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.core.generator import Generator
from app.models.schemas import ChunkMetadata, HealthResponse


def _sample_chunks() -> list[ChunkMetadata]:
    return [
        ChunkMetadata(
            chunk_id="c1",
            document_id="d1",
            document_name="sample.pdf",
            page_number=1,
            chunk_index=0,
            text="Project Aurora buoy is Aurora-X7.",
            score=0.9,
        )
    ]


class _FakeAsyncStream:
    def __init__(self, items):
        self._items = iter(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._items)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def test_health_response_includes_model_fields():
    h = HealthResponse(llm_model="gemini-3.5-flash-lite", embedding_model="gemini-embedding-001")
    assert h.llm_model == "gemini-3.5-flash-lite"
    assert h.embedding_model == "gemini-embedding-001"


@pytest.mark.asyncio
async def test_generate_stream_falls_back_on_transient_timeout():
    gen = Generator()
    gen._settings = SimpleNamespace(
        LLM_MODEL="gemini-3.6-flash",
        LLM_FALLBACK_MODELS=["gemini-3.5-flash-lite"],
        LLM_TIMEOUT_SECONDS=10,
    )
    gen._initialized = True

    calls = []

    async def fake_stream(model, contents, config):
        calls.append(model)
        if model == "gemini-3.6-flash":
            raise TimeoutError("ReadTimeout: timed out")
        return _FakeAsyncStream([SimpleNamespace(text="Aurora-X7 "), SimpleNamespace(text="[1].")])

    gen._client = MagicMock()
    gen._client.aio.models.generate_content_stream = fake_stream

    tokens = [tok async for tok in gen.generate_stream("What is the buoy?", _sample_chunks())]
    assert "".join(tokens) == "Aurora-X7 [1]."
    assert calls == ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
    assert gen.last_model_used == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_generate_stream_raises_when_all_models_fail():
    gen = Generator()
    gen._settings = SimpleNamespace(
        LLM_MODEL="gemini-3.6-flash",
        LLM_FALLBACK_MODELS=["gemini-3.5-flash-lite"],
        LLM_TIMEOUT_SECONDS=10,
    )
    gen._initialized = True

    async def fake_stream(model, contents, config):
        raise RuntimeError("503 UNAVAILABLE")

    gen._client = MagicMock()
    gen._client.aio.models.generate_content_stream = fake_stream

    with pytest.raises(RuntimeError, match="503 UNAVAILABLE"):
        _ = [tok async for tok in gen.generate_stream("Hi?", _sample_chunks())]


@pytest.mark.asyncio
async def test_generate_non_streaming_falls_back_on_504():
    gen = Generator()
    gen._settings = SimpleNamespace(
        LLM_MODEL="gemini-3.6-flash",
        LLM_FALLBACK_MODELS=["gemini-3.5-flash-lite"],
        LLM_TIMEOUT_SECONDS=10,
    )
    gen._initialized = True

    calls = []

    async def fake_generate(model, contents, config):
        calls.append(model)
        if model == "gemini-3.6-flash":
            raise RuntimeError("504 DEADLINE_EXCEEDED")
        return SimpleNamespace(text="Fallback answer [1].")

    gen._client = MagicMock()
    gen._client.aio.models.generate_content = fake_generate

    answer = await gen.generate("Question?", _sample_chunks())
    assert answer == "Fallback answer [1]."
    assert calls == ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
    assert gen.last_model_used == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_generate_stream_rejects_empty_completion():
    gen = Generator()
    gen._settings = SimpleNamespace(
        LLM_MODEL="gemini-3.5-flash-lite",
        LLM_FALLBACK_MODELS=[],
        LLM_TIMEOUT_SECONDS=10,
    )
    gen._initialized = True

    async def fake_stream(model, contents, config):
        return _FakeAsyncStream([SimpleNamespace(text="")])

    gen._client = MagicMock()
    gen._client.aio.models.generate_content_stream = fake_stream

    with pytest.raises(RuntimeError, match="zero text tokens"):
        _ = [tok async for tok in gen.generate_stream("Hi?", _sample_chunks())]
