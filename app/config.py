"""
DocuMind — Centralized Configuration
=====================================
Loads settings from environment variables / .env file.
Uses pydantic-settings for type-safe, validated configuration.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"
DB_PATH = DATA_DIR / "documind.db"


class Settings(BaseSettings):
    """Application settings loaded from .env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Gemini API ──────────────────────────────────────────────────────
    GEMINI_API_KEY: str = ""

    # ── Model Configuration ─────────────────────────────────────────────
    LLM_MODEL: str = "gemini-3.5-flash-lite"
    LLM_FALLBACK_MODELS: list[str] = ["gemini-3.1-flash-lite", "gemini-3-flash-preview"]
    LLM_TIMEOUT_SECONDS: int = 30
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIMENSIONS: int = 3072

    # ── Reranker (local CPU) ────────────────────────────────────────────
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Chunking ────────────────────────────────────────────────────────
    CHUNK_SIZE: int = 512          # tokens per chunk
    CHUNK_OVERLAP: int = 50        # token overlap between chunks

    # ── Retrieval & Query Processing (Phase 3) ──────────────────────────
    SEMANTIC_TOP_K: int = 20       # ChromaDB results
    BM25_TOP_K: int = 20           # BM25 results
    RERANK_TOP_K: int = 5          # final reranked results
    RRF_K: int = 60                # RRF smoothing constant
    ENABLE_HYDE: bool = True       # HyDE query rewriting before dense search
    HYDE_TIMEOUT_SECONDS: int = 12 # Graceful fallback to raw query if exceeded
    ENABLE_RERANKER: bool = True   # Local CPU cross-encoder reranking

    # ── Paths ───────────────────────────────────────────────────────────
    UPLOAD_DIR: str = str(UPLOAD_DIR)
    CHROMA_DIR: str = str(CHROMA_DIR)
    DATABASE_URL: str = f"sqlite+aiosqlite:///{DB_PATH}"

    # ── Server ──────────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    LOG_LEVEL: str = "info"
    BACKEND_URL: str = "http://localhost:8000"

    # ── Upload Limits ───────────────────────────────────────────────────
    MAX_FILE_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: list[str] = [".pdf", ".docx", ".txt", ".md"]

    @property
    def max_file_size_bytes(self) -> int:
        """Maximum file size in bytes."""
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    @property
    def has_api_key(self) -> bool:
        """Check if a Gemini API key is configured."""
        return bool(self.GEMINI_API_KEY and self.GEMINI_API_KEY != "your-key-here")


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    return Settings()


def ensure_directories() -> None:
    """Create required data directories if they don't exist."""
    for dir_path in [UPLOAD_DIR, CHROMA_DIR, DATA_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
