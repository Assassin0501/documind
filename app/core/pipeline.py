"""
DocuMind — End-to-End 6-Layer RAG Pipeline Orchestrator
=========================================================
Orchestrates the full advanced RAG pipeline:
  1. Ingestion (offline on upload): Parse → Chunk → Embed → ChromaDB + BM25
  2. Query Processing: HyDE query rewriting (graceful fallback to raw query)
  3. Hybrid Retrieval: ChromaDB dense (top-20) + BM25 sparse (top-20)
  4. Fusion: Reciprocal Rank Fusion (RRF_K=60) → top-20 candidates
  5. Reranking: Local CPU cross-encoder (ms-marco-MiniLM-L-6-v2) → top-5
  6. Generation: Async Gemini streaming with inline [1][2] citations
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from app.config import get_settings
from app.core.bm25_index import get_bm25_index, hydrate_bm25_from_db
from app.core.embeddings import get_embedder
from app.core.generator import get_generator
from app.core.query_transform import get_query_transformer
from app.core.reranker import get_reranker
from app.core.retriever import get_retriever
from app.core.vectorstore import get_vectorstore
from app.models.database import ChatHistory, get_session_factory
from app.models.schemas import ChatResponse, ChunkMetadata
from app.utils.citation_mapper import build_citation_map, extract_citation_indices

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end orchestrator for DocuMind's 6-layer RAG pipeline."""

    def __init__(self):
        self._embedder = get_embedder()
        self._vectorstore = get_vectorstore()
        self._bm25 = get_bm25_index()
        self._transformer = get_query_transformer()
        self._retriever = get_retriever()
        self._reranker = get_reranker()
        self._generator = get_generator()
        self._settings = get_settings()
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize pipeline components and hydrate BM25 if empty."""
        if self._initialized:
            return

        await self._vectorstore.initialize()
        await self._generator.initialize()
        if self._bm25.count() == 0:
            try:
                await hydrate_bm25_from_db()
            except Exception as exc:
                logger.warning("Could not hydrate BM25 index during pipeline init: %s", exc)
        self._initialized = True
        logger.info(
            "RAG Pipeline initialized (6-layer: hyde=%s, reranker=%s, bm25_chunks=%d)",
            self._settings.ENABLE_HYDE,
            self._settings.ENABLE_RERANKER,
            self._bm25.count(),
        )

    async def _retrieve_chunks(
        self,
        query: str,
        top_k: int = 5,
        use_hyde: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
    ) -> Tuple[List[ChunkMetadata], Dict[str, Any]]:
        """Run Layers 2–5 (HyDE → Dense+BM25 → RRF → CPU Reranker)."""
        candidate_k = max(self._settings.SEMANTIC_TOP_K, top_k)
        candidates = await self._retriever.retrieve(
            query=query,
            top_k=candidate_k,
            use_hyde=use_hyde,
        )
        stats: Dict[str, Any] = dict(self._retriever.last_stats)

        if not candidates:
            stats.update({"reranker_enabled": False, "reranker_ms": 0.0, "final_chunks": 0})
            return [], stats

        run_reranker = self._settings.ENABLE_RERANKER if use_reranker is None else use_reranker
        t_rerank = time.perf_counter()
        final_chunks = await self._reranker.rerank(
            query=query,
            chunks=candidates,
            top_k=top_k,
            enabled=run_reranker,
        )
        rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 1)

        stats.update({
            "reranker_enabled": run_reranker,
            "reranker_ms": rerank_ms,
            "final_chunks": len(final_chunks),
        })
        logger.info(
            "Pipeline retrieved %d final chunks (dense=%d, bm25=%d, rrf=%d, rerank=%s %.1fms)",
            len(final_chunks),
            stats.get("dense_hits", 0),
            stats.get("bm25_hits", 0),
            stats.get("rrf_count", 0),
            run_reranker,
            rerank_ms,
        )
        return final_chunks, stats

    async def _get_conversation_history(self, conversation_id: str) -> List[dict]:
        """Load last 3 exchanges (6 messages) for a conversation from SQLite."""
        factory = get_session_factory()
        async with factory() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(ChatHistory)
                .where(ChatHistory.conversation_id == conversation_id)
                .order_by(ChatHistory.created_at)
            )
            messages = result.scalars().all()
            return [
                {"role": msg.role, "parts": [{"text": msg.content}]}
                for msg in messages[-6:]
            ]

    async def _save_to_history(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources_json: Optional[str] = None,
    ) -> None:
        """Persist a single chat message to SQLite."""
        factory = get_session_factory()
        async with factory() as session:
            entry = ChatHistory(
                conversation_id=conversation_id,
                role=role,
                content=content,
                sources_json=sources_json,
            )
            session.add(entry)
            await session.commit()

    async def query(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        top_k: int = 5,
        use_hyde: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
    ) -> ChatResponse:
        """Run the full 6-layer pipeline and return a complete ChatResponse."""
        if not self._initialized:
            await self.initialize()

        conversation_id = conversation_id or str(uuid.uuid4())
        chunks, stats = await self._retrieve_chunks(
            query,
            top_k=top_k,
            use_hyde=use_hyde,
            use_reranker=use_reranker,
        )
        history = await self._get_conversation_history(conversation_id)
        answer = await self._generator.generate(query, chunks, history)

        cited_indices = extract_citation_indices(answer)
        citation_map = build_citation_map(chunks, cited_indices=cited_indices)
        sources = list(citation_map.values())

        await self._save_to_history(conversation_id, "user", query)
        await self._save_to_history(
            conversation_id,
            "assistant",
            answer,
            sources_json=json.dumps([s.model_dump() for s in sources]),
        )

        return ChatResponse(
            answer=answer,
            conversation_id=conversation_id,
            sources=sources,
            query=query,
            retrieval_stats=stats,
            cited_indices=cited_indices,
            model_used=self._generator.last_model_used or self._settings.LLM_MODEL,
        )

    async def query_stream(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        top_k: int = 5,
        use_hyde: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Run the 6-layer pipeline with SSE streaming generation.

        Emits JSON events: `sources` → `token`* → `done` (with `cited_indices`,
        `model`, and `retrieval_stats`) | `error`.
        """
        if not self._initialized:
            await self.initialize()

        conversation_id = conversation_id or str(uuid.uuid4())

        try:
            chunks, stats = await self._retrieve_chunks(
                query,
                top_k=top_k,
                use_hyde=use_hyde,
                use_reranker=use_reranker,
            )

            citation_map = build_citation_map(chunks)
            sources = [s.model_dump() for s in citation_map.values()]

            yield json.dumps({
                "event": "sources",
                "data": sources,
                "conversation_id": conversation_id,
                "retrieval_stats": stats,
            })

            if not chunks:
                yield json.dumps({
                    "event": "token",
                    "data": "I couldn't find any relevant documents to answer your question. Please upload some documents first.",
                })
                yield json.dumps({
                    "event": "done",
                    "data": "",
                    "cited_indices": [],
                    "retrieval_stats": stats,
                })
                return

            history = await self._get_conversation_history(conversation_id)

            full_answer = ""
            async for token in self._generator.generate_stream(query, chunks, history):
                full_answer += token
                yield json.dumps({"event": "token", "data": token})

            if not full_answer.strip():
                yield json.dumps({
                    "event": "error",
                    "data": "The model returned an empty response. Please try again.",
                })
                return

            # Phase 4: mark which sources were actually cited inline [1], [2], ...
            cited_indices = extract_citation_indices(full_answer)
            cited_set = set(cited_indices)
            annotated_sources = [
                {**src, "cited": src["index"] in cited_set}
                for src in sources
            ]

            await self._save_to_history(conversation_id, "user", query)
            await self._save_to_history(
                conversation_id,
                "assistant",
                full_answer,
                sources_json=json.dumps(annotated_sources),
            )

            yield json.dumps({
                "event": "done",
                "data": "",
                "model": self._generator.last_model_used or self._settings.LLM_MODEL,
                "cited_indices": cited_indices,
                "sources": annotated_sources,
                "retrieval_stats": stats,
            })

        except Exception as e:
            logger.error("Pipeline streaming error: %s", e)
            yield json.dumps({"event": "error", "data": str(e)})


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_pipeline: Optional[RAGPipeline] = None


def get_pipeline() -> RAGPipeline:
    """Get or create the global RAGPipeline instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline
