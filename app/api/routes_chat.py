"""
DocuMind — Chat / Query API Routes
=====================================
Handles user queries against the RAG pipeline.
Supports streaming (SSE) and non-streaming responses,
plus chat history management.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import AsyncGenerator

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select, delete
from sse_starlette.sse import EventSourceResponse

from app.core.pipeline import get_pipeline
from app.models.database import ChatHistory, get_session_factory
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationListResponse,
    ConversationSummary,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["chat"])


# ---------------------------------------------------------------------------
# POST /api/chat
# ---------------------------------------------------------------------------
@router.post(
    "",
    response_model=ChatResponse,
    summary="Query the RAG pipeline",
)
async def chat(request: ChatRequest):
    """
    Send a query to the RAG pipeline and get an answer with citations.

    Returns a complete (non-streaming) response with the answer text,
    citation sources, and conversation ID.
    """
    logger.info("Chat query received: '%s'", request.query[:80])

    pipeline = get_pipeline()
    await pipeline.initialize()

    response = await pipeline.query(
        query=request.query,
        conversation_id=request.conversation_id,
        top_k=request.top_k,
        use_hyde=request.use_hyde,
        use_reranker=request.use_reranker,
    )

    return response


# ---------------------------------------------------------------------------
# POST /api/chat/stream (SSE)
# ---------------------------------------------------------------------------
@router.post(
    "/stream",
    summary="Query the RAG pipeline (streaming SSE)",
)
async def chat_stream(request: ChatRequest):
    """
    Send a query and receive a streaming SSE response.

    Events:
    - `sources`: Citation sources metadata (sent first)
    - `token`: Individual text tokens as they're generated
    - `done`: Stream complete
    - `error`: Error occurred
    """
    logger.info("Streaming chat query: '%s'", request.query[:80])

    pipeline = get_pipeline()
    await pipeline.initialize()

    async def event_generator() -> AsyncGenerator[dict, None]:
        """Generate SSE events from the pipeline stream."""
        async for event_json in pipeline.query_stream(
            query=request.query,
            conversation_id=request.conversation_id,
            top_k=request.top_k,
            use_hyde=request.use_hyde,
            use_reranker=request.use_reranker,
        ):
            event_data = json.loads(event_json)
            yield {
                "event": event_data.get("event", "token"),
                "data": json.dumps(event_data),
            }

    return EventSourceResponse(event_generator())


# ---------------------------------------------------------------------------
# GET /api/chat/conversations
# ---------------------------------------------------------------------------
@router.get(
    "/conversations",
    response_model=ConversationListResponse,
    summary="List saved conversations",
)
async def list_conversations(limit: int = 20):
    """Return recent saved conversations ordered by most recent message."""
    factory = get_session_factory()
    async with factory() as session:
        result = await session.execute(
            select(ChatHistory).order_by(ChatHistory.created_at.desc())
        )
        rows = result.scalars().all()

    grouped: dict[str, dict] = {}
    for msg in rows:
        entry = grouped.get(msg.conversation_id)
        if entry is None:
            grouped[msg.conversation_id] = {
                "conversation_id": msg.conversation_id,
                "first_user": msg.content if msg.role == "user" else "",
                "fallback": msg.content,
                "message_count": 1,
                "updated_at": msg.created_at.isoformat(),
            }
        else:
            entry["message_count"] += 1
            if msg.role == "user":
                entry["first_user"] = msg.content

    summaries = []
    for entry in list(grouped.values())[: max(1, min(limit, 100))]:
        raw_title = (entry["first_user"] or entry["fallback"] or "New conversation").strip().replace("\n", " ")
        title = raw_title[:48] + "..." if len(raw_title) > 48 else raw_title
        summaries.append(
            ConversationSummary(
                conversation_id=entry["conversation_id"],
                title=title,
                message_count=entry["message_count"],
                updated_at=entry["updated_at"],
            )
        )

    return ConversationListResponse(conversations=summaries, total=len(summaries))


# ---------------------------------------------------------------------------
# GET /api/chat/history/{conversation_id}
# ---------------------------------------------------------------------------
@router.get(
    "/history/{conversation_id}",
    summary="Get chat history for a conversation",
)
async def get_chat_history(conversation_id: str):
    """Retrieve all messages in a conversation."""
    factory = get_session_factory()
    async with factory() as session:
        result = await session.execute(
            select(ChatHistory)
            .where(ChatHistory.conversation_id == conversation_id)
            .order_by(ChatHistory.created_at)
        )
        messages = result.scalars().all()

        return {
            "conversation_id": conversation_id,
            "messages": [
                {
                    "id": msg.id,
                    "role": msg.role,
                    "content": msg.content,
                    "sources": json.loads(msg.sources_json) if msg.sources_json else [],
                    "created_at": msg.created_at.isoformat(),
                }
                for msg in messages
            ],
            "total": len(messages),
        }


# ---------------------------------------------------------------------------
# DELETE /api/chat/history/{conversation_id}
# ---------------------------------------------------------------------------
@router.delete(
    "/history/{conversation_id}",
    summary="Clear chat history for a conversation",
)
async def delete_chat_history(conversation_id: str):
    """Delete all messages in a conversation."""
    factory = get_session_factory()
    async with factory() as session:
        result = await session.execute(
            delete(ChatHistory)
            .where(ChatHistory.conversation_id == conversation_id)
        )
        await session.commit()

        deleted_count = result.rowcount
        logger.info(
            "Deleted %d messages from conversation %s",
            deleted_count,
            conversation_id,
        )

        return {
            "conversation_id": conversation_id,
            "deleted": deleted_count,
            "message": f"Cleared {deleted_count} messages.",
        }
