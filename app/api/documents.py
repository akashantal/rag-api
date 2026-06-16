import uuid
from datetime import datetime

import structlog
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, Document
from app.db.session import get_db
from app.services.ingestion import ingest_document

logger = structlog.get_logger()
router = APIRouter()

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}
MAX_FILE_SIZE_MB = 20


# ── Response models ───────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    processing_time_ms: int


class DocumentItem(BaseModel):
    id: str
    filename: str
    content_type: str | None
    page_count: int | None
    chunk_count: int
    created_at: datetime


class DeleteResponse(BaseModel):
    deleted: bool
    document_id: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload a PDF, DOCX, or TXT file.
    The file is chunked, embedded via Ollama, and stored in pgvector.
    """
    # Validate file type
    ext = (file.filename or "").lower().rsplit(".", 1)[-1]
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{ext}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    # Read and validate size
    file_bytes = await file.read()
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f}MB). Max allowed: {MAX_FILE_SIZE_MB}MB",
        )

    logger.info("upload.received", filename=file.filename, size_mb=round(size_mb, 2))

    try:
        result = await ingest_document(
            filename=file.filename or "unknown",
            file_bytes=file_bytes,
            content_type=file.content_type,
            db=db,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("upload.failed", filename=file.filename, error=str(e))
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return UploadResponse(**result)


@router.get("", response_model=list[DocumentItem])
async def list_documents(db: AsyncSession = Depends(get_db)):
    """List all ingested documents with their chunk counts."""
    rows = await db.execute(
        select(
            Document,
            func.count(Chunk.id).label("chunk_count"),
        )
        .outerjoin(Chunk, Chunk.document_id == Document.id)
        .group_by(Document.id)
        .order_by(Document.created_at.desc())
    )
    return [
        DocumentItem(
            id=str(doc.id),
            filename=doc.filename,
            content_type=doc.content_type,
            page_count=doc.page_count,
            chunk_count=chunk_count,
            created_at=doc.created_at,
        )
        for doc, chunk_count in rows.all()
    ]


@router.delete("/{document_id}", response_model=DeleteResponse)
async def delete_document(document_id: str, db: AsyncSession = Depends(get_db)):
    """Delete a document and all its chunks (CASCADE)."""
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid document ID format")

    result = await db.execute(
        delete(Document).where(Document.id == doc_uuid)
    )
    await db.commit()

    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="Document not found")

    return DeleteResponse(deleted=True, document_id=document_id)
