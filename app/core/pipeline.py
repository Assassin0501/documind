"""
DocuMind — End-to-End RAG Pipeline Orchestrator
=================================================
Orchestrates the RAG pipeline:
  Query → Embed → Vector Search → Generate (with streaming)

Phase 2: Naive RAG (vector search only).
Phase 3 will add BM25, RRF fusion, reranking, and HyDE.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import AsyncGenerator, List, Optional

from app.config import get_settings
from app.core.embeddings import get_embedder
from app.core.generator import get_generator
from app.core.vectorstore import get_vectorstore
from app.models.database import ChatHistory, Chunk, Document, get_session_factory
from app.models.schemas import (
    ChatResponse,
    ChunkMetadata,
    CitationSource,
)
from app.utils.citation_mapper import build_citation_map

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    End-to-end orchestrator for the RAG pipeline.

    Phase 2 (current): Naive RAG
      1. Embed query via Gemini
      2. Vector search in ChromaDB (top-k)
      3. Generate answer with Gemini Flash (streaming or non-streaming)
      4. Return answer with citation sources

    Phase 3 will add: HyDE, BM25, RRF fusion, cross-encoder reranking.
    """

    def __init__(self):
        self._embedder = get_embedder()
        self._vectorstore = get_vectorstore()
        self._generator = get_generator()
        self._settings = get_settings()
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize all pipeline components."""
        if self._initialized:
            return

        await self._vectorstore.initialize()
        await self._generator.initialize()
        self._initialized = True
        logger.info("RAG Pipeline initialized (Phase 2: naive RAG)")

    async def _retrieve_chunks(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[ChunkMetadata]:
        """
        Retrieve relevant chunks for a query.

        Phase 2: Vector search only.
        Phase 3: Will add BM25 + RRF + reranking.

        Args:
            query: User's question.
            top_k: Number of chunks to retrieve.

        Returns:
            List of ChunkMetadata objects with source info.
        """
        # Step 1: Embed the query
        query_embedding = await self._embedder.embed_query(query)

        # Step 2: Vector search
        results = await self._vectorstore.query(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        if not results["ids"]:
            logger.info("No results found for query: '%s'", query[:80])
            return []

        # Step 3: Build ChunkMetadata objects with document names
        chunks = []
        for i, (chunk_id, text, metadata, distance) in enumerate(
            zip(
                results["ids"],
                results["documents"],
                results["metadatas"],
                results["distances"],
            )
        ):
            # Convert distance to similarity score (cosine: lower = more similar)
            # ChromaDB cosine distance is in [0, 2], convert to [0, 1] similarity
            similarity = max(0.0, 1.0 - distance)

            chunks.append(
                ChunkMetadata(
                    chunk_id=chunk_id,
                    document_id=metadata.get("document_id", ""),
                    document_name=metadata.get("document_name", "Unknown"),
                    page_number=metadata.get("page_number"),
                    chunk_index=metadata.get("chunk_index", i),
                    text=text,
                    score=round(similarity, 4),
                )
            )

        logger.info(
            "Retrieved %d chunks for query: '%s' (top score: %.3f)",
            len(chunks),
            query[:50],
            chunks[0].score if chunks else 0,
        )
        return chunks

    async def _get_conversation_history(
        self,
        conversation_id: str,
    ) -> List[dict]:
        """Load conversation history from the database."""
        factory = get_session_factory()
        async with factory() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(ChatHistory)
                .where(ChatHistory.conversation_id == conversation_id)
                .order_by(ChatHistory.created_at)
            )
            messages = result.scalars().all()

            history = []
            for msg in messages[-6:]:  # Last 3 exchanges
                history.append({
                    "role": msg.role,
                    "parts": [{"text": msg.content}],
                })
            return history

    async def _save_to_history(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources_json: Optional[str] = None,
    ) -> None:
        """Save a message to chat history in the database."""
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
    ) -> ChatResponse:
        """
        Run the full pipeline and return a complete response.

        Args:
            query: User's question.
            conversation_id: ID for conversation continuity.
            top_k: Number of source chunks to use.

        Returns:
            ChatResponse with answer, sources, and conversation ID.
        """
        if not self._initialized:
            await self.initialize()

        conversation_id = conversation_id or str(uuid.uuid4())

        # Retrieve relevant chunks
        chunks = await self._retrieve_chunks(query, top_k=top_k)

        # Load conversation history
        history = await self._get_conversation_history(conversation_id)

        # Generate answer
        answer = await self._generator.generate(query, chunks, history)

        # Build citation sources
        citation_map = build_citation_map(chunks)
        sources = list(citation_map.values())

        # Save to history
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
        )

    async def query_stream(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        top_k: int = 5,
    ) -> AsyncGenerator[str, None]:
        """
        Run the pipeline with streaming generation.

        Yields SSE-formatted events:
        - {"event": "sources", "data": [<sources>]}
        - {"event": "token", "data": "<text>"}
        - {"event": "done", "data": ""}
        - {"event": "error", "data": "<message>"}

        Args:
            query: User's question.
            conversation_id: ID for conversation continuity.
            top_k: Number of source chunks to use.

        Yields:
            JSON-encoded SSE event strings.
        """
        if not self._initialized:
            await self.initialize()

        conversation_id = conversation_id or str(uuid.uuid4())

        try:
            # Retrieve relevant chunks
            chunks = await self._retrieve_chunks(query, top_k=top_k)

            # Build and emit sources first
            citation_map = build_citation_map(chunks)
            sources = [s.model_dump() for s in citation_map.values()]

            yield json.dumps({
                "event": "sources",
                "data": sources,
                "conversation_id": conversation_id,
            })

            if not chunks:
                yield json.dumps({
                    "event": "token",
                    "data": "I couldn't find any relevant documents to answer your question. Please upload some documents first.",
                })
                yield json.dumps({"event": "done", "data": ""})
                return

            # Load conversation history
            history = await self._get_conversation_history(conversation_id)

            # Stream generation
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

            # Save to history after complete
            await self._save_to_history(conversation_id, "user", query)
            await self._save_to_history(
                conversation_id,
                "assistant",
                full_answer,
                sources_json=json.dumps(sources),
            )

            yield json.dumps({
                "event": "done",
                "data": "",
                "model": self._generator.last_model_used or self._settings.LLM_MODEL,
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
