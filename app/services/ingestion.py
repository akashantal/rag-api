import io
import time

import structlog
import tiktoken
from sqlalchemy import insert, select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import Chunk, Document
from app.services.embeddings import embed_texts

logger = structlog.get_logger()

# Token encoder — cl100k_base is used by GPT-4 and Gemini-compatible tokenizers
_enc = tiktoken.get_encoding("cl100k_base")


# ── Text extraction ───────────────────────────────────────────────────────────

def extract_text_from_pdf(file_bytes: bytes) -> tuple[str, int]:
    """Extract text from PDF bytes. Returns (text, page_count)."""
    import pdfplumber
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
        return "\n\n".join(pages), len(pdf.pages)


def extract_text_from_docx(file_bytes: bytes) -> tuple[str, int]:
    """Extract text from DOCX bytes. Returns (text, paragraph_count)."""
    from docx import Document as DocxDocument
    doc = DocxDocument(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs), len(paragraphs)


def extract_text_from_txt(file_bytes: bytes) -> tuple[str, int]:
    text = file_bytes.decode("utf-8", errors="ignore")
    return text, text.count("\n")


def extract_text(filename: str, file_bytes: bytes) -> tuple[str, int]:
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext == "docx":
        return extract_text_from_docx(file_bytes)
    else:
        return extract_text_from_txt(file_bytes)


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(text: str) -> list[dict]:
    """
    Sliding window chunking with token overlap.
    Returns list of {"content": str, "token_count": int}
    """
    tokens = _enc.encode(text)
    chunk_size = settings.chunk_size_tokens
    overlap = settings.chunk_overlap_tokens

    chunks = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text_str = _enc.decode(chunk_tokens)

        # Skip chunks that are mostly whitespace
        if chunk_text_str.strip():
            chunks.append({
                "content": chunk_text_str.strip(),
                "token_count": len(chunk_tokens),
            })

        if end == len(tokens):
            break
        start += chunk_size - overlap

    return chunks


# ── Main ingestion function ───────────────────────────────────────────────────

BATCH_SIZE = 32  # embed this many chunks per Ollama API call

async def ingest_document(
    filename: str,
    file_bytes: bytes,
    content_type: str | None,
    db: AsyncSession,
) -> dict:
    """
    Full ingestion pipeline:
      1. Extract text from file
      2. Chunk with sliding window + overlap
      3. Batch-embed via Ollama (nomic-embed-text)
      4. Bulk insert into Supabase (documents + chunks tables)

    Returns: {document_id, filename, chunk_count, processing_time_ms}
    """
    start_time = time.perf_counter()

    # 1. Extract text
    logger.info("ingestion.extract_start", filename=filename)
    raw_text, page_count = extract_text(filename, file_bytes)
    if not raw_text.strip():
        raise ValueError(f"No text could be extracted from {filename}")

    # 2. Chunk
    chunks = chunk_text(raw_text)
    logger.info("ingestion.chunked", filename=filename, chunk_count=len(chunks))

    # 3. Embed in batches
    all_embeddings: list[list[float]] = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch_texts = [c["content"] for c in chunks[i : i + BATCH_SIZE]]
        logger.info("ingestion.embedding_batch", batch=i // BATCH_SIZE + 1)
        batch_embeddings = await embed_texts(batch_texts)
        all_embeddings.extend(batch_embeddings)

    # 4. Insert — all in one transaction; rolls back if anything fails
    async with db.begin():
        # Insert document record
        doc = Document(
            filename=filename,
            content_type=content_type,
            page_count=page_count,
        )
        db.add(doc)
        await db.flush()  # assigns doc.id without committing

        # Bulk insert chunks
        chunk_rows = [
            {
                "document_id": doc.id,
                "content": chunks[i]["content"],
                "chunk_index": i,
                "embedding": all_embeddings[i],
                "token_count": chunks[i]["token_count"],
            }
            for i in range(len(chunks))
        ]
        await db.execute(insert(Chunk), chunk_rows)

    elapsed_ms = round((time.perf_counter() - start_time) * 1000)
    logger.info(
        "ingestion.complete",
        filename=filename,
        chunk_count=len(chunks),
        elapsed_ms=elapsed_ms,
    )

    return {
        "document_id": str(doc.id),
        "filename": filename,
        "chunk_count": len(chunks),
        "processing_time_ms": elapsed_ms,
    }
