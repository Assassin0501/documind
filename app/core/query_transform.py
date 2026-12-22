"""
DocuMind — HyDE Query Transformation
=======================================
Implements Hypothetical Document Embeddings (HyDE): generates a short,
factual hypothetical passage answering the user's question via Gemini,
so dense embedding search matches document-style prose instead of short
interrogative phrasing.

Falls back cleanly to the raw user query on timeout, 429, 503, or missing
API key so HyDE never degrades chat availability.
"""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

HYDE_SYSTEM_PROMPT = (
    "You write concise, realistic document excerpts that directly answer a user's question. "
    "Output 2-4 factual-sounding sentences using domain terminology that would likely appear "
    "in a technical report or manual. Do NOT include disclaimers, greetings, or citations."
)


class QueryTransformer:
    """Transforms queries with HyDE using Google Gemini free-tier models."""

    def __init__(self):
        self._settings = get_settings()
        self._client = None
        self._initialized = False

    def _model_candidates(self) -> List[str]:
        candidates: List[str] = []
        for model in [self._settings.LLM_MODEL, *self._settings.LLM_FALLBACK_MODELS]:
            if model and model not in candidates:
                candidates.append(model)
        return candidates

    async def initialize(self) -> None:
        if self._initialized:
            return
        if not self._settings.has_api_key:
            return
        from google import genai
        from google.genai import types

        timeout_ms = max(5, int(self._settings.HYDE_TIMEOUT_SECONDS)) * 1000
        self._client = genai.Client(
            api_key=self._settings.GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        self._initialized = True

    async def transform(self, query: str) -> str:
        """
        Generate a hypothetical answer passage for dense retrieval.

        Returns the original `query` if HyDE is disabled, unconfigured,
        times out, or hits a transient API error.
        """
        cleaned = (query or "").strip()
        if not cleaned or not self._settings.ENABLE_HYDE or not self._settings.has_api_key:
            return cleaned

        if not self._initialized:
            await self.initialize()
        if self._client is None:
            return cleaned

        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=HYDE_SYSTEM_PROMPT,
            temperature=0.2,
            max_output_tokens=160,
        )
        prompt = f"Question: {cleaned}\n\nWrite a brief hypothetical passage that answers this question."

        for model in self._model_candidates():
            try:
                response = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=config,
                    ),
                    timeout=self._settings.HYDE_TIMEOUT_SECONDS,
                )
                passage = (response.text or "").strip()
                if passage:
                    logger.info("HyDE transformed query using '%s' (%d chars)", model, len(passage))
                    return f"{cleaned}\n{passage}"
            except Exception as exc:
                logger.warning("HyDE failed on '%s' (%s); trying next fallback or raw query", model, exc)
                continue

        logger.warning("HyDE fell back to original query")
        return cleaned


_query_transformer: Optional[QueryTransformer] = None


def get_query_transformer() -> QueryTransformer:
    """Return the global QueryTransformer singleton."""
    global _query_transformer
    if _query_transformer is None:
        _query_transformer = QueryTransformer()
    return _query_transformer
