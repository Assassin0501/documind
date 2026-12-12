"""
DocuMind — Gemini LLM Generator
==================================
Generates answers from retrieved context using Gemini 2.0 Flash.
Supports both streaming (SSE) and non-streaming generation with
inline citation markers [1], [2], etc.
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
    Generates answers using Gemini 2.0 Flash with streaming support.

    Takes retrieved and reranked chunks, formats them as context,
    and prompts Gemini to produce an answer with inline citations.
    """

    def __init__(self):
        self._client = None
        self._settings = get_settings()
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize the Gemini client for generation."""
        if self._initialized:
            return

        from google import genai

        self._client = genai.Client(api_key=self._settings.GEMINI_API_KEY)
        self._initialized = True
        logger.info("Generator initialized with model: %s", self._settings.LLM_MODEL)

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

        try:
            from google.genai import types

            response = await asyncio.to_thread(
                self._client.models.generate_content,
                model=self._settings.LLM_MODEL,
                contents=messages,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.3,
                    max_output_tokens=2048,
                ),
            )

            answer = response.text
            logger.info("Generated answer: %d chars", len(answer))
            return answer

        except Exception as e:
            logger.error("Generation failed: %s", e)
            raise RuntimeError(f"Failed to generate answer: {e}") from e

    async def generate_stream(
        self,
        query: str,
        chunks: List[ChunkMetadata],
        conversation_history: Optional[list] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Generate a streaming answer (yields tokens).

        Yields individual text tokens as they're generated.

        Args:
            query: User's question.
            chunks: Retrieved and ranked source chunks.
            conversation_history: Previous conversation messages.

        Yields:
            Text tokens as they arrive from Gemini.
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

        try:
            from google.genai import types

            # Use generate_content_stream for streaming generation
            response = await asyncio.to_thread(
                self._client.models.generate_content_stream,
                model=self._settings.LLM_MODEL,
                contents=messages,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.3,
                    max_output_tokens=2048,
                ),
            )

            # Yield tokens from the streaming response
            for chunk in response:
                if chunk.text:
                    yield chunk.text

        except Exception as e:
            logger.error("Streaming generation failed: %s", e)
            yield f"\n\n❌ Generation error: {e}"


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
