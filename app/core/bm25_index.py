"""
DocuMind — BM25 Sparse Index
==============================
Okapi BM25 keyword-based sparse retrieval using `rank_bm25`.
Complements dense semantic vector search by catching exact identifiers,
acronyms, error codes, and technical terms (e.g., AURORA-904, AES-256-GCM).
Rebuilt safely from SQLite `chunks` on startup (no unsafe pickle loading).
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import threading
from typing import Dict, List, Optional

from app.models.schemas import ChunkMetadata

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_SPLIT_PATTERN = re.compile(r"[-_.]")


def tokenize(text: str) -> List[str]:
    """
    Tokenize text for BM25 while preserving exact hyphenated/dotted codes.

    For a token like `AURORA-904`, emits both `aurora-904` (exact match) and
    sub-tokens `aurora`, `904` (partial match).
    """
    if not text:
        return []
    lowered = text.lower()
    tokens: List[str] = []
    for match in _TOKEN_PATTERN.findall(lowered):
        tokens.append(match)
        if any(sep in match for sep in ("-", "_", ".")):
            tokens.extend(part for part in _SPLIT_PATTERN.split(match) if part)
    return tokens


class BM25Index:
    """Thread-safe in-memory Okapi BM25 index synced with SQLite & ChromaDB."""

    def __init__(self):
        self._lock = threading.RLock()
        self._chunks: List[ChunkMetadata] = []
        self._id_to_pos: Dict[str, int] = {}
        self._tokenized: List[List[str]] = []
        self._index = None

    def _rebuild_locked(self) -> None:
        """Rebuild BM25Okapi with positive Lucene IDF smoothing (handles small 1-2 chunk KBs)."""
        self._id_to_pos = {c.chunk_id: idx for idx, c in enumerate(self._chunks)}
        if not self._chunks:
            self._index = None
            return
        from rank_bm25 import BM25Okapi
        bm25 = BM25Okapi(self._tokenized)
        n_docs = len(self._tokenized)
        doc_freq: Dict[str, int] = {}
        for doc_tokens in self._tokenized:
            for term in set(doc_tokens):
                doc_freq[term] = doc_freq.get(term, 0) + 1
        bm25.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }
        self._index = bm25

    def build_from_records(self, chunks: List[ChunkMetadata]) -> None:
        """Atomically replace the index from a list of ChunkMetadata records."""
        with self._lock:
            self._chunks = [c.model_copy() for c in chunks]
            self._tokenized = [tokenize(c.text) for c in chunks]
            self._rebuild_locked()
            logger.info("BM25Index built with %d chunks", len(self._chunks))

    async def build_index(self, documents: List[str], doc_ids: List[str]) -> None:
        """Convenience async builder accepting raw texts + IDs."""
        chunks = [
            ChunkMetadata(
                chunk_id=cid,
                document_id="",
                document_name="Unknown",
                page_number=None,
                chunk_index=i,
                text=text,
                score=0.0,
            )
            for i, (cid, text) in enumerate(zip(doc_ids, documents))
        ]
        await asyncio.to_thread(self.build_from_records, chunks)

    def add_chunks_sync(self, chunks: List[ChunkMetadata]) -> None:
        """Upsert chunks into the BM25 index synchronously."""
        if not chunks:
            return
        with self._lock:
            for chunk in chunks:
                toks = tokenize(chunk.text)
                existing_idx = self._id_to_pos.get(chunk.chunk_id)
                if existing_idx is not None:
                    self._chunks[existing_idx] = chunk.model_copy()
                    self._tokenized[existing_idx] = toks
                else:
                    self._id_to_pos[chunk.chunk_id] = len(self._chunks)
                    self._chunks.append(chunk.model_copy())
                    self._tokenized.append(toks)
            self._rebuild_locked()
            logger.info("BM25Index upserted %d chunks (total=%d)", len(chunks), len(self._chunks))

    async def add_chunks(self, chunks: List[ChunkMetadata]) -> None:
        """Upsert chunks into the BM25 index asynchronously."""
        await asyncio.to_thread(self.add_chunks_sync, chunks)

    def remove_document_sync(self, document_id: str) -> int:
        """Remove all chunks belonging to `document_id`."""
        with self._lock:
            kept_chunks: List[ChunkMetadata] = []
            kept_tokens: List[List[str]] = []
            removed = 0
            for chunk, toks in zip(self._chunks, self._tokenized):
                if chunk.document_id == document_id:
                    removed += 1
                else:
                    kept_chunks.append(chunk)
                    kept_tokens.append(toks)
            if removed:
                self._chunks = kept_chunks
                self._tokenized = kept_tokens
                self._rebuild_locked()
                logger.info("BM25Index removed %d chunks for doc %s (total=%d)", removed, document_id, len(self._chunks))
            return removed

    async def remove_document(self, document_id: str) -> int:
        """Remove a document's chunks asynchronously."""
        return await asyncio.to_thread(self.remove_document_sync, document_id)

    def query_sync(self, query: str, top_k: int = 20) -> List[ChunkMetadata]:
        """Return top-k matching chunks ranked by Okapi BM25 score."""
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        with self._lock:
            if not self._index or not self._chunks:
                return []
            scores = self._index.get_scores(q_tokens)
            ranked = sorted(
                ((i, float(scores[i])) for i in range(len(self._chunks)) if scores[i] > 0.0),
                key=lambda item: item[1],
                reverse=True,
            )[:top_k]
            return [
                self._chunks[i].model_copy(update={"score": round(score, 4)})
                for i, score in ranked
            ]

    async def query(self, query: str, top_k: int = 20) -> List[ChunkMetadata]:
        """Query the BM25 index without blocking FastAPI's event loop."""
        return await asyncio.to_thread(self.query_sync, query, top_k)

    def count(self) -> int:
        """Return the number of indexed chunks."""
        with self._lock:
            return len(self._chunks)

    def clear(self) -> None:
        """Clear all indexed documents."""
        with self._lock:
            self._chunks = []
            self._tokenized = []
            self._id_to_pos = {}
            self._index = None


_bm25_index: Optional[BM25Index] = None


def get_bm25_index() -> BM25Index:
    """Return the global BM25Index singleton."""
    global _bm25_index
    if _bm25_index is None:
        _bm25_index = BM25Index()
    return _bm25_index


async def hydrate_bm25_from_db() -> int:
    """Rebuild the in-memory BM25 index from SQLite `chunks` joined with `documents`."""
    from sqlalchemy import select
    from app.models.database import Chunk, Document, get_session_factory

    factory = get_session_factory()
    async with factory() as session:
        result = await session.execute(
            select(Chunk, Document.original_filename)
            .join(Document, Chunk.document_id == Document.id)
            .order_by(Chunk.document_id, Chunk.chunk_index)
        )
        rows = result.all()

    records = [
        ChunkMetadata(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            document_name=filename or "Unknown",
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            score=0.0,
        )
        for chunk, filename in rows
    ]
    bm25 = get_bm25_index()
    await asyncio.to_thread(bm25.build_from_records, records)
    return len(records)
