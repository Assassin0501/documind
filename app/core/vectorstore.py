"""
DocuMind — ChromaDB Vector Store
==================================
Manages the persistent ChromaDB collection for document embeddings.
Provides methods to add, query, and delete document embeddings
with full metadata support for citation tracking.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

# ChromaDB collection name
COLLECTION_NAME = "documind_chunks"


class VectorStore:
    """
    ChromaDB wrapper for persistent vector storage.

    Uses cosine similarity for embedding search. Stores chunk text,
    document ID, page number, and chunk index as metadata for
    citation mapping.
    """

    def __init__(self):
        self._client = None
        self._collection = None
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize the ChromaDB persistent client and collection."""
        if self._initialized:
            return

        settings = get_settings()
        chroma_path = Path(settings.CHROMA_DIR)
        chroma_path.mkdir(parents=True, exist_ok=True)

        import chromadb

        # Create persistent client (runs in thread to avoid blocking)
        self._client = await asyncio.to_thread(
            chromadb.PersistentClient,
            path=str(chroma_path),
        )

        # Get or create the collection with cosine distance
        self._collection = await asyncio.to_thread(
            self._client.get_or_create_collection,
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        count = await asyncio.to_thread(self._collection.count)
        self._initialized = True
        logger.info(
            "VectorStore initialized: collection '%s' with %d embeddings",
            COLLECTION_NAME,
            count,
        )

    async def add_embeddings(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """
        Add embeddings to the vector store.

        Args:
            ids: Unique IDs for each embedding (chunk IDs).
            embeddings: Embedding vectors.
            documents: Original text for each embedding.
            metadatas: Metadata dicts (doc_id, page_number, chunk_index, etc.).
        """
        if not self._initialized:
            await self.initialize()

        if not ids:
            return

        # ChromaDB has a batch limit, process in chunks of 500
        batch_size = 500
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i : i + batch_size]
            batch_embeddings = embeddings[i : i + batch_size]
            batch_documents = documents[i : i + batch_size]
            batch_metadatas = metadatas[i : i + batch_size] if metadatas else None

            await asyncio.to_thread(
                self._collection.upsert,
                ids=batch_ids,
                embeddings=batch_embeddings,
                documents=batch_documents,
                metadatas=batch_metadatas,
            )

        logger.info("Added %d embeddings to vector store", len(ids))

    async def query(
        self,
        query_embedding: List[float],
        top_k: int = 20,
        where_filter: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Query the vector store for similar embeddings.

        Args:
            query_embedding: The query embedding vector.
            top_k: Number of results to return.
            where_filter: Optional metadata filter (e.g., {"document_id": "abc"}).

        Returns:
            Dict with keys: ids, documents, metadatas, distances
            Each is a list (ChromaDB returns nested lists, we flatten).
        """
        if not self._initialized:
            await self.initialize()

        # Check if collection has any items
        count = await asyncio.to_thread(self._collection.count)
        if count == 0:
            return {"ids": [], "documents": [], "metadatas": [], "distances": []}

        # Adjust top_k if larger than collection size
        effective_top_k = min(top_k, count)

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": effective_top_k,
        }
        if where_filter:
            kwargs["where"] = where_filter

        result = await asyncio.to_thread(
            self._collection.query,
            **kwargs,
        )

        # Flatten results (ChromaDB returns nested lists for batch queries)
        return {
            "ids": result["ids"][0] if result["ids"] else [],
            "documents": result["documents"][0] if result["documents"] else [],
            "metadatas": result["metadatas"][0] if result["metadatas"] else [],
            "distances": result["distances"][0] if result["distances"] else [],
        }

    async def delete_document(self, document_id: str) -> int:
        """
        Delete all embeddings for a given document.

        Args:
            document_id: The document ID whose chunks should be removed.

        Returns:
            Number of embeddings deleted.
        """
        if not self._initialized:
            await self.initialize()

        try:
            # Get IDs for this document first
            result = await asyncio.to_thread(
                self._collection.get,
                where={"document_id": document_id},
            )

            if not result["ids"]:
                logger.info("No embeddings found for document %s", document_id)
                return 0

            count = len(result["ids"])

            # Delete by IDs
            await asyncio.to_thread(
                self._collection.delete,
                ids=result["ids"],
            )

            logger.info(
                "Deleted %d embeddings for document %s", count, document_id
            )
            return count

        except Exception as e:
            logger.error("Failed to delete embeddings for doc %s: %s", document_id, e)
            return 0

    async def count(self) -> int:
        """Return the total number of embeddings in the store."""
        if not self._initialized:
            await self.initialize()

        return await asyncio.to_thread(self._collection.count)

    async def reset(self) -> None:
        """Drop and recreate the collection (use with caution)."""
        if not self._initialized:
            await self.initialize()

        await asyncio.to_thread(
            self._client.delete_collection,
            name=COLLECTION_NAME,
        )

        self._collection = await asyncio.to_thread(
            self._client.get_or_create_collection,
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        logger.warning("VectorStore reset: collection '%s' cleared", COLLECTION_NAME)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_vectorstore: Optional[VectorStore] = None


def get_vectorstore() -> VectorStore:
    """Get or create the global VectorStore instance."""
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = VectorStore()
    return _vectorstore
