"""
DocuMind — Pydantic Schemas
============================
Request/response models for the FastAPI API layer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Document Schemas
# ---------------------------------------------------------------------------
class DocumentUploadResponse(BaseModel):
    """Response returned after a successful document upload."""
    id: str
    filename: str
    file_type: str
    file_size: int
    status: str
    chunk_count: int = 0
    page_count: int = 0
    message: str = "Document uploaded successfully"


class DocumentInfo(BaseModel):
    """Summary information about an uploaded document."""
    id: str
    filename: str
    file_type: str
    file_size: int
    chunk_count: int
    page_count: int
    status: str
    error_message: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentListResponse(BaseModel):
    """Response containing a list of documents."""
    documents: list[DocumentInfo]
    total: int


class DocumentDeleteResponse(BaseModel):
    """Response after deleting a document."""
    id: str
    message: str = "Document deleted successfully"


# ---------------------------------------------------------------------------
# Chunk Schemas
# ---------------------------------------------------------------------------
class ChunkMetadata(BaseModel):
    """Metadata for a single text chunk (used in citations)."""
    chunk_id: str
    document_id: str
    document_name: str
    page_number: Optional[int] = None
    chunk_index: int
    text: str
    score: float = 0.0


# ---------------------------------------------------------------------------
# Chat Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    """Incoming chat/query request."""
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    conversation_id: Optional[str] = Field(None, description="ID to continue a conversation")
    top_k: int = Field(5, ge=1, le=20, description="Number of source chunks to use")
    use_hyde: Optional[bool] = Field(None, description="Override HyDE query transformation")
    use_reranker: Optional[bool] = Field(None, description="Override local CPU cross-encoder reranking")


class CitationSource(BaseModel):
    """A single citation source referenced in an answer."""
    index: int                          # [1], [2], etc.
    document_name: str
    page_number: Optional[int] = None
    chunk_text: str
    relevance_score: float = 0.0
    cited: bool = True                  # Whether [index] was referenced in the generated answer


class ChatResponse(BaseModel):
    """Full chat response (non-streaming)."""
    answer: str
    conversation_id: str
    sources: list[CitationSource] = []
    query: str
    retrieval_stats: Optional[dict] = None
    cited_indices: list[int] = []
    model_used: Optional[str] = None


class ConversationSummary(BaseModel):
    """Compact summary of a persisted chat conversation."""
    conversation_id: str
    title: str
    message_count: int
    updated_at: str


class ConversationListResponse(BaseModel):
    """List of saved conversations."""
    conversations: list[ConversationSummary] = []
    total: int = 0


class ChatStreamEvent(BaseModel):
    """A single SSE event in a streaming chat response."""
    event: str                          # "token", "sources", "done", "error"
    data: str                           # token text, JSON sources, or error message


# ---------------------------------------------------------------------------
# Evaluation Schemas
# ---------------------------------------------------------------------------
class EvalQuery(BaseModel):
    """A single evaluation test case."""
    query: str
    expected_answer: Optional[str] = None
    expected_contexts: Optional[list[str]] = None


class EvalResult(BaseModel):
    """Evaluation results for a single query."""
    query: str
    answer: str
    faithfulness: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    answer_relevance: Optional[float] = None


class EvalSummary(BaseModel):
    """Aggregated evaluation results."""
    total_queries: int
    avg_faithfulness: Optional[float] = None
    avg_context_precision: Optional[float] = None
    avg_context_recall: Optional[float] = None
    avg_answer_relevance: Optional[float] = None
    results: list[EvalResult] = []
    run_id: Optional[str] = None
    timestamp: Optional[str] = None
    pipeline_mode: Optional[str] = None
    engine: Optional[str] = None


class EvalRunRequest(BaseModel):
    """Optional parameters for triggering an evaluation run."""
    queries: Optional[list[EvalQuery]] = None
    use_hyde: Optional[bool] = None
    use_reranker: Optional[bool] = None
    top_k: int = Field(5, ge=1, le=20)


# ---------------------------------------------------------------------------
# Health / Status
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "0.5.0"
    gemini_api: str = "unchecked"       # "connected", "error", "missing_key"
    database: str = "unchecked"         # "connected", "error"
    documents_count: int = 0
    chunks_count: int = 0
    bm25_chunks_count: int = 0
    llm_model: str = ""
    embedding_model: str = ""
    hyde_enabled: bool = True
    reranker_enabled: bool = True
