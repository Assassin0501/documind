"""
DocuMind — FastAPI Application Entry Point
=============================================
Initializes the FastAPI app with CORS, lifespan events,
health checks, and API router mounting.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select

from app.config import ensure_directories, get_settings
from app.core.bm25_index import get_bm25_index, hydrate_bm25_from_db
from app.core.embeddings import get_embedder
from app.models.database import Document, Chunk, init_db, close_db, get_db_session, get_session_factory
from app.models.schemas import HealthResponse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — runs startup and shutdown logic."""
    # ── Startup ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  DocuMind — Starting up...")
    logger.info("=" * 60)

    # Create data directories
    ensure_directories()
    logger.info("✓ Data directories ready")

    # Initialize database
    await init_db()
    logger.info("✓ Database initialized")

    # Hydrate BM25 sparse index from SQLite chunks (Phase 3)
    try:
        bm25_count = await hydrate_bm25_from_db()
        logger.info(f"✓ BM25 index hydrated ({bm25_count} chunks)")
    except Exception as e:
        logger.warning(f"✗ BM25 hydration failed: {e}")

    # Check Gemini API connectivity
    settings = get_settings()
    if settings.has_api_key:
        try:
            embedder = get_embedder()
            connected = await embedder.verify_connection()
            if connected:
                logger.info("✓ Gemini API connected")
            else:
                logger.warning("✗ Gemini API connection failed — check your API key")
        except Exception as e:
            logger.warning(f"✗ Gemini API error: {e}")
    else:
        logger.warning("✗ No Gemini API key configured — set GEMINI_API_KEY in .env")

    logger.info("=" * 60)
    logger.info("  DocuMind — Ready! 🚀")
    logger.info("=" * 60)

    yield

    # ── Shutdown ────────────────────────────────────────────────────────
    logger.info("DocuMind — Shutting down...")
    await close_db()
    logger.info("DocuMind — Goodbye!")


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="DocuMind",
    description=(
        "Enterprise-grade RAG Copilot — upload documents and ask questions "
        "with accurate, citation-backed answers powered by Gemini AI."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# CORS — allow Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["system"],
    summary="Health check with component status",
)
async def health_check():
    """
    Returns the health status of the application and its components:
    - Gemini API connectivity
    - Database connectivity
    - Document and chunk counts
    """
    settings = get_settings()
    health = HealthResponse(
        llm_model=settings.LLM_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
        bm25_chunks_count=get_bm25_index().count(),
        hyde_enabled=settings.ENABLE_HYDE,
        reranker_enabled=settings.ENABLE_RERANKER,
    )

    # ── Check Gemini API ────────────────────────────────────────────────
    if not settings.has_api_key:
        health.gemini_api = "missing_key"
    else:
        try:
            embedder = get_embedder()
            connected = await embedder.verify_connection()
            health.gemini_api = "connected" if connected else "error"
        except Exception:
            health.gemini_api = "error"

    # ── Check Database ──────────────────────────────────────────────────
    try:
        factory = get_session_factory()
        async with factory() as session:
            # Count documents
            result = await session.execute(select(func.count(Document.id)))
            health.documents_count = result.scalar() or 0

            # Count chunks
            result = await session.execute(select(func.count(Chunk.id)))
            health.chunks_count = result.scalar() or 0

            health.database = "connected"
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        health.database = "error"
        health.status = "degraded"

    # ── Overall status ──────────────────────────────────────────────────
    if health.gemini_api == "error" or health.database == "error":
        health.status = "degraded"
    elif health.gemini_api == "missing_key":
        health.status = "missing_api_key"

    return health


# ---------------------------------------------------------------------------
# Mount API Routers
# ---------------------------------------------------------------------------
from app.api.routes_documents import router as documents_router
from app.api.routes_chat import router as chat_router
from app.api.routes_eval import router as eval_router

app.include_router(documents_router)
app.include_router(chat_router)
app.include_router(eval_router)


# ---------------------------------------------------------------------------
# Root redirect
# ---------------------------------------------------------------------------
@app.get("/", tags=["system"])
async def root():
    """Root endpoint — redirects to API docs."""
    return {
        "name": "DocuMind",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
    }
