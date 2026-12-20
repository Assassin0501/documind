"""
DocuMind — Gemini LLM Generator
==================================
Generates answers from retrieved context using Google Gemini (default:
`gemini-3.5-flash-lite` with configurable free-tier fallback models).
Supports both native async streaming (SSE) and non-streaming generation
with HTTP timeouts and inline citation markers [1], [2], etc.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncGenerator, List, Optional

from app.config import get_settings
from app.models.schemas import ChunkMetadata
from app.utils.citation_mapper import format_citation_context

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are DocuMind, an expert research assistant. Your role is to answer questions accurately using ONLY the provided source documents.

## Rules
1. **Use ONLY the provided sources** to answer. Do NOT use prior knowledge.
2. **Cite your sources** using inline markers like [1], [2], etc. that correspond to the source numbers provided.
3. **Be precise and factual.** If the sources don't contain enough information to answer, say so clearly.
4. **Combine information** from multiple sources when relevant, citing each one.
5. **Use clear, professional language.** Structure your answer with paragraphs for readability.
6. **Do NOT fabricate information** or hallucinate facts not present in the sources.
7. **Every factual claim must have a citation.** Place the citation immediately after the relevant sentence or clause.

## Citation Format
- Use [1], [2], [3] etc. to cite sources
- Place citations immediately after the claim they support
- You may cite multiple sources for one claim: [1][3]
- Example: "Machine learning models require training data [1]. The most common approach is supervised learning [2]."

## If sources are insufficient
If the provided sources don't contain the answer, respond with:
"I couldn't find sufficient information in the uploaded documents to answer this question. Try uploading more relevant documents or rephrasing your question."
"""


class Generator:
    """
    Generates answers using Google Gemini with native async streaming support.

    Takes retrieved and reranked chunks, formats them as context,
    and prompts Gemini to produce an answer with inline citations.
    Includes an HTTP timeout and automatic fallback across configured
    free-tier Gemini models when transient capacity/timeout errors occur
    before any output tokens are emitted.
    """

    def __init__(self):
        self._client = None
        self._settings = get_settings()
        self._initialized = False
        self.last_model_used: Optional[str] = None

    def _model_candidates(self) -> List[str]:
        """Return ordered, deduplicated list of primary + fallback LLM models."""
        candidates: List[str] = []
        for model in [self._settings.LLM_MODEL, *self._settings.LLM_FALLBACK_MODELS]:
            if model and model not in candidates:
                candidates.append(model)
        return candidates

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        """Return True for transient timeout / overload / rate-limit errors."""
        msg = str(exc).lower()
        retry_markers = (
            "timeout",
            "timed out",
            "deadline_exceeded",
            "503",
            "504",
            "unavailable",
            "resource_exhausted",
            "429",
            "high demand",
        )
        return any(marker in msg for marker in retry_markers)

    async def initialize(self) -> None:
        """Initialize the Gemini client with an explicit HTTP timeout."""
        if self._initialized:
            return

        from google import genai
        from google.genai import types

        timeout_ms = max(5, int(self._settings.LLM_TIMEOUT_SECONDS)) * 1000
        self._client = genai.Client(
            api_key=self._settings.GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        self._initialized = True
        logger.info(
            "Generator initialized (primary=%s, fallbacks=%s, timeout=%ss)",
            self._settings.LLM_MODEL,
            self._settings.LLM_FALLBACK_MODELS,
            self._settings.LLM_TIMEOUT_SECONDS,
        )

    def _build_prompt(
        self,
        query: str,
        chunks: List[ChunkMetadata],
        conversation_history: Optional[list] = None,
    ) -> list:
        """
        Build the message list for the Gemini API.

        Returns a list of content dicts for the Gemini chat format.
        """
        # Format source context
        context = format_citation_context(chunks)

        # Build user message with context
        user_message = f"""## Sources

{context}

---

## Question
{query}

Please answer the question using the sources above. Remember to cite your sources with [1], [2], etc."""

        # Build message history
        messages = []

        # Add conversation history if present
        if conversation_history:
            for msg in conversation_history[-6:]:  # Last 3 exchanges (6 messages)
                messages.append(msg)

        # Add current user message
        messages.append({"role": "user", "parts": [{"text": user_message}]})

        return messages

    async def generate(
        self,
        query: str,
        chunks: List[ChunkMetadata],
        conversation_history: Optional[list] = None,
    ) -> str:
        """
        Generate a full answer (non-streaming).

        Args:
            query: User's question.
            chunks: Retrieved and ranked source chunks.
            conversation_history: Previous conversation messages.

        Returns:
            Complete answer text with inline citations.
        """
        if not self._initialized:
            await self.initialize()

        if not chunks:
            return (
                "I couldn't find any relevant documents to answer your question. "
                "Please upload some documents first, then try again."
            )

        messages = self._build_prompt(query, chunks, conversation_history)

        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
            max_output_tokens=2048,
        )

        last_error: Optional[Exception] = None
        candidates = self._model_candidates()
        for idx, model in enumerate(candidates):
            try:
                response = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=model,
                        contents=messages,
                        config=config,
                    ),
                    timeout=self._settings.LLM_TIMEOUT_SECONDS,
                )
                answer = response.text or ""
                if not answer.strip():
                    raise RuntimeError(f"Model '{model}' returned an empty response.")
                self.last_model_used = model
                logger.info("Generated answer with %s: %d chars", model, len(answer))
                return answer
            except Exception as e:
                last_error = e
                has_fallback = idx < len(candidates) - 1
                if has_fallback and self._is_retryable_error(e):
                    logger.warning(
                        "Model '%s' failed transiently (%s); trying fallback '%s'",
                        model,
                        e,
                        candidates[idx + 1],
                    )
                    continue
                logger.error("Generation failed on model '%s': %s", model, e)
                raise RuntimeError(f"Failed to generate answer ({model}): {e}") from e

        raise RuntimeError(f"Failed to generate answer across all models: {last_error}")

    async def generate_stream(
        self,
        query: str,
        chunks: List[ChunkMetadata],
        conversation_history: Optional[list] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Generate a streaming answer (yields tokens) using native async streaming.

        Never blocks FastAPI's event loop. Applies explicit timeouts and falls
        back to secondary configured free-tier models if a transient failure
        occurs before any tokens have been emitted.

        Raises:
            RuntimeError: If generation fails on all candidate models.
        """
        if not self._initialized:
            await self.initialize()

        if not chunks:
            yield (
                "I couldn't find any relevant documents to answer your question. "
                "Please upload some documents first, then try again."
            )
            return

        messages = self._build_prompt(query, chunks, conversation_history)

        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
            max_output_tokens=2048,
        )

        candidates = self._model_candidates()
        last_error: Optional[Exception] = None
        for idx, model in enumerate(candidates):
            emitted_any = False
            try:
                stream = await asyncio.wait_for(
                    self._client.aio.models.generate_content_stream(
                        model=model,
                        contents=messages,
                        config=config,
                    ),
                    timeout=self._settings.LLM_TIMEOUT_SECONDS,
                )
                stream_iter = stream.__aiter__()
                while True:
                    try:
                        chunk = await asyncio.wait_for(
                            stream_iter.__anext__(),
                            timeout=self._settings.LLM_TIMEOUT_SECONDS,
                        )
                    except StopAsyncIteration:
                        break
                    if chunk.text:
                        if not emitted_any:
                            emitted_any = True
                            self.last_model_used = model
                            logger.info("Streaming started with model '%s'", model)
                        yield chunk.text

                if not emitted_any:
                    raise RuntimeError(f"Model '{model}' completed stream with zero text tokens.")
                return

            except Exception as e:
                last_error = e
                has_fallback = idx < len(candidates) - 1
                if not emitted_any and has_fallback and self._is_retryable_error(e):
                    logger.warning(
                        "Streaming model '%s' failed transiently before first token (%s); trying fallback '%s'",
                        model,
                        e,
                        candidates[idx + 1],
                    )
                    continue
                logger.error("Streaming generation failed on model '%s': %s", model, e)
                raise RuntimeError(f"Generation failed ({model}): {e}") from e

        raise RuntimeError(f"Streaming generation failed across all models: {last_error}")


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_generator: Optional[Generator] = None


def get_generator() -> Generator:
    """Get or create the global Generator instance."""
    global _generator
    if _generator is None:
        _generator = Generator()
    return _generator
