"""
DocuMind — Document Management API Routes
===========================================
Upload, list, and delete documents. Triggers the full ingestion
pipeline on upload (parse → chunk → embed → store in ChromaDB).
"""

from __future__ import annotations

import logging
import os
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.bm25_index import get_bm25_index
from app.core.embeddings import get_embedder
from app.core.ingestion import parse_document, semantic_chunk
from app.core.vectorstore import get_vectorstore
from app.models.database import Chunk, Document, get_db_session
from app.models.schemas import (
    ChunkMetadata,
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])


# ---------------------------------------------------------------------------
# POST /api/documents/upload
# ---------------------------------------------------------------------------
@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document for RAG ingestion",
)
async def upload_document(
    file: UploadFile = File(..., description="PDF, DOCX, TXT, or MD file"),
    db: AsyncSession = Depends(get_db_session),
):
    """
    Upload a document file, parse it, chunk it, embed, and store.

    The document goes through:
    1. File type & size validation
    2. Save to disk
    3. Parse text (PDF/DOCX/TXT/MD)
    4. Semantic chunking (512 tokens, 50 overlap)
    5. Store document + chunk metadata in SQLite
    6. Generate embeddings via Gemini API
    7. Store embeddings in ChromaDB
    """
    settings = get_settings()

    # ── Validate file type ──────────────────────────────────────────────
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    ext = Path(file.filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file type: '{ext}'. "
                f"Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}"
            ),
        )

    # ── Read and validate file size ─────────────────────────────────────
    content = await file.read()
    file_size = len(content)

    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if file_size > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File exceeds {settings.MAX_FILE_SIZE_MB}MB limit.",
        )

    # ── Save file to disk ──────────────────────────────────────────────
    doc_id = str(uuid.uuid4())
    safe_filename = f"{doc_id}{ext}"
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / safe_filename

    try:
        with open(file_path, "wb") as f:
            f.write(content)
    except OSError as e:
        logger.error(f"Failed to save file: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded file.",
        )

    # ── Create document record ─────────────────────────────────────────
    document = Document(
        id=doc_id,
        filename=safe_filename,
        original_filename=file.filename,
        file_path=str(file_path),
        file_type=ext,
        file_size=file_size,
        status="processing",
    )
    db.add(document)
    await db.flush()

    # ── Parse & Chunk ──────────────────────────────────────────────────
    try:
        pages = parse_document(file_path)
        document.page_count = len(pages)

        chunks = semantic_chunk(pages)
        document.chunk_count = len(chunks)

        # Store chunk metadata in DB
        bm25_records = []
        for chunk in chunks:
            db_chunk = Chunk(
                id=chunk.id,
                document_id=doc_id,
                text=chunk.text,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                token_count=chunk.token_count,
            )
            db.add(db_chunk)
            bm25_records.append(
                ChunkMetadata(
                    chunk_id=chunk.id,
                    document_id=doc_id,
                    document_name=file.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=0.0,
                )
            )

        # ── Sync BM25 Sparse Index (Phase 3) ─────────────────────────
        if bm25_records:
            try:
                await get_bm25_index().add_chunks(bm25_records)
            except Exception as bm25_err:
                logger.warning("BM25 indexing failed for '%s': %s", file.filename, bm25_err)

        # ── Generate Embeddings & Store in ChromaDB ──────────────────
        if chunks and settings.has_api_key:
            try:
                embedder = get_embedder()
                vectorstore = get_vectorstore()
                await vectorstore.initialize()

                # Generate embeddings for all chunks
                chunk_texts = [c.text for c in chunks]
                embeddings = await embedder.embed_texts(chunk_texts)

                # Prepare metadata for ChromaDB
                chunk_ids = [c.id for c in chunks]
                metadatas = [
                    {
                        "document_id": doc_id,
                        "document_name": file.filename,
                        "page_number": c.page_number or 0,
                        "chunk_index": c.chunk_index,
                    }
                    for c in chunks
                ]

                # Store in ChromaDB
                await vectorstore.add_embeddings(
                    ids=chunk_ids,
                    embeddings=embeddings,
                    documents=chunk_texts,
                    metadatas=metadatas,
                )

                # Update chunk records with embedding IDs
                # (chunk ID = embedding ID in our design)
                logger.info(
                    f"Embedded and indexed {len(chunks)} chunks for '{file.filename}'"
                )

            except Exception as embed_err:
                logger.error(
                    f"Embedding failed for '{file.filename}': {embed_err}"
                )
                # Don't fail the upload — document is still usable
                # once embeddings are generated later

        elif not settings.has_api_key:
            logger.warning(
                "Skipping embeddings — no Gemini API key configured"
            )

        document.status = "ready"
        logger.info(
            f"Ingested '{file.filename}': {len(pages)} pages, "
            f"{len(chunks)} chunks"
        )

    except Exception as e:
        document.status = "error"
        document.error_message = str(e)
        logger.error(f"Ingestion failed for '{file.filename}': {e}")
        # Don't raise — save the error state and return it
        await db.flush()

        return DocumentUploadResponse(
            id=doc_id,
            filename=file.filename,
            file_type=ext,
            file_size=file_size,
            status="error",
            chunk_count=0,
            page_count=0,
            message=f"Ingestion failed: {e}",
        )

    await db.flush()

    return DocumentUploadResponse(
        id=doc_id,
        filename=file.filename,
        file_type=ext,
        file_size=file_size,
        status=document.status,
        chunk_count=document.chunk_count,
        page_count=document.page_count,
        message=(
            f"Document uploaded and processed: {document.page_count} pages, "
            f"{document.chunk_count} chunks extracted."
        ),
    )


# ---------------------------------------------------------------------------
# GET /api/documents
# ---------------------------------------------------------------------------
@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List all uploaded documents",
)
async def list_documents(
    db: AsyncSession = Depends(get_db_session),
):
    """Return a list of all uploaded documents with metadata."""
    result = await db.execute(
        select(Document).order_by(Document.created_at.desc())
    )
    documents = result.scalars().all()

    doc_infos = [
        DocumentInfo(
            id=doc.id,
            filename=doc.original_filename,
            file_type=doc.file_type,
            file_size=doc.file_size,
            chunk_count=doc.chunk_count,
            page_count=doc.page_count,
            status=doc.status,
            error_message=doc.error_message,
            created_at=doc.created_at,
        )
        for doc in documents
    ]

    return DocumentListResponse(
        documents=doc_infos,
        total=len(doc_infos),
    )


# ---------------------------------------------------------------------------
# DELETE /api/documents/{doc_id}
# ---------------------------------------------------------------------------
@router.delete(
    "/{doc_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document and its chunks",
)
async def delete_document(
    doc_id: str,
    db: AsyncSession = Depends(get_db_session),
):
    """
    Delete a document, its chunks from the DB, the uploaded file,
    and its embeddings from ChromaDB.
    """
    # Find the document
    result = await db.execute(select(Document).where(Document.id == doc_id))
    document = result.scalar_one_or_none()

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )

    # Delete embeddings from ChromaDB
    try:
        vectorstore = get_vectorstore()
        await vectorstore.initialize()
        deleted_count = await vectorstore.delete_document(doc_id)
        logger.info(f"Removed {deleted_count} embeddings from ChromaDB")
    except Exception as e:
        logger.warning(f"Could not clean ChromaDB for doc {doc_id}: {e}")

    # Remove chunks from BM25 sparse index
    try:
        bm25_removed = await get_bm25_index().remove_document(doc_id)
        logger.info(f"Removed {bm25_removed} chunks from BM25 index")
    except Exception as e:
        logger.warning(f"Could not clean BM25 index for doc {doc_id}: {e}")

    # Delete the uploaded file
    file_path = Path(document.file_path)
    if file_path.exists():
        try:
            file_path.unlink()
        except OSError as e:
            logger.warning(f"Could not delete file {file_path}: {e}")

    # Delete from DB (cascades to chunks)
    await db.delete(document)
    await db.flush()

    logger.info(f"Deleted document '{document.original_filename}' ({doc_id})")

    return DocumentDeleteResponse(
        id=doc_id,
        message=f"Document '{document.original_filename}' deleted successfully.",
    )
