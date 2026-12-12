"""
DocuMind — Gemini Embedding Generation
========================================
Wraps the google-genai SDK to generate embeddings via
the Gemini API (free tier). Handles batching, rate limiting,
and graceful error handling.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import List, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_BATCH_SIZE = 100        # Gemini batch limit
RATE_LIMIT_DELAY = 1.0      # seconds between batches (free tier safe)
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0      # exponential backoff base


class GeminiEmbedder:
    """
    Generates embeddings using Google's Gemini API.

    Uses `gemini-embedding-001` (3072-dimensional) by default.
    Thread-safe and handles rate limiting for the free tier.
    """

    def __init__(self):
        self._settings = get_settings()
        self._client = None
        self._initialized = False

    def _get_client(self):
        """Lazily initialize the Gemini client."""
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self._settings.GEMINI_API_KEY)
            self._initialized = True
        return self._client

    async def verify_connection(self) -> bool:
        """
        Verify that the Gemini API key is valid and embeddings work.

        Returns:
            True if the connection and embedding generation succeed.
        """
        try:
            client = self._get_client()
            result = await asyncio.to_thread(
                client.models.embed_content,
                model=self._settings.EMBEDDING_MODEL,
                contents="connection test",
            )
            return result is not None and hasattr(result, "embeddings")
        except Exception as e:
            logger.error(f"Gemini API connection failed: {e}")
            return False

    async def embed_texts(
        self,
        texts: List[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.

        Handles batching and rate limiting automatically.

        Args:
            texts: List of text strings to embed.
            task_type: Embedding task type. Use "RETRIEVAL_DOCUMENT" for
                       indexing and "RETRIEVAL_QUERY" for queries.

        Returns:
            List of embedding vectors (each a list of floats).

        Raises:
            ValueError: If the API key is missing or invalid.
            RuntimeError: If embedding generation fails after retries.
        """
        if not self._settings.has_api_key:
            raise ValueError(
                "Gemini API key is not configured. "
                "Set GEMINI_API_KEY in your .env file."
            )

        if not texts:
            return []

        client = self._get_client()
        all_embeddings: List[List[float]] = []

        # Process in batches
        for batch_start in range(0, len(texts), MAX_BATCH_SIZE):
            batch = texts[batch_start : batch_start + MAX_BATCH_SIZE]
            batch_embeddings = await self._embed_batch_with_retry(
                client, batch, task_type
            )
            all_embeddings.extend(batch_embeddings)

            # Rate limit delay between batches (free tier)
            if batch_start + MAX_BATCH_SIZE < len(texts):
                await asyncio.sleep(RATE_LIMIT_DELAY)

        logger.info(f"Generated {len(all_embeddings)} embeddings ({len(texts)} texts)")
        return all_embeddings

    async def embed_query(self, query: str) -> List[float]:
        """
        Generate an embedding for a single query string.

        Uses RETRIEVAL_QUERY task type for optimal search performance.

        Args:
            query: The search query to embed.

        Returns:
            Embedding vector as a list of floats.
        """
        embeddings = await self.embed_texts([query], task_type="RETRIEVAL_QUERY")
        return embeddings[0]

    async def _embed_batch_with_retry(
        self,
        client,
        texts: List[str],
        task_type: str,
    ) -> List[List[float]]:
        """Embed a batch with exponential backoff retry."""
        last_error = None

        for attempt in range(MAX_RETRIES):
            try:
                result = await asyncio.to_thread(
                    client.models.embed_content,
                    model=self._settings.EMBEDDING_MODEL,
                    contents=texts,
                    config={
                        "task_type": task_type,
                        "output_dimensionality": self._settings.EMBEDDING_DIMENSIONS,
                    },
                )

                # Extract embedding vectors
                embeddings = [e.values for e in result.embeddings]
                return embeddings

            except Exception as e:
                last_error = e
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(
                    f"Embedding batch failed (attempt {attempt + 1}/{MAX_RETRIES}): {e}. "
                    f"Retrying in {delay:.1f}s..."
                )
                await asyncio.sleep(delay)

        raise RuntimeError(
            f"Failed to generate embeddings after {MAX_RETRIES} attempts: {last_error}"
        )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_embedder: Optional[GeminiEmbedder] = None


def get_embedder() -> GeminiEmbedder:
    """Get or create the global GeminiEmbedder instance."""
    global _embedder
    if _embedder is None:
        _embedder = GeminiEmbedder()
    return _embedder
