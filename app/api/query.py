import json
import time

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import QueryLog
from app.db.session import get_db
from app.services.cache import get_cached_chunks, set_cached_chunks
from app.services.generation import generate_stream
from app.services.retrieval import retrieve_and_rerank

logger = structlog.get_logger()
router = APIRouter()


class QueryRequest(BaseModel):
    question: str
    document_id: str | None = None  # optional: restrict search to one document


class QueryResponse(BaseModel):
    """Used only for the non-streaming /query/chunks debug endpoint."""
    question: str
    chunks: list[dict]
    chunk_count: int
    cache_hit: bool


# ── Streaming query endpoint ──────────────────────────────────────────────────

@router.post("")
async def query(request: QueryRequest, db: AsyncSession = Depends(get_db)):
    """
    Ask a question. Response streams token-by-token via Server-Sent Events (SSE).

    Frontend usage:
        const es = new EventSource('/query');
        es.onmessage = (e) => { if (e.data !== '[DONE]') appendToken(e.data); }
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    start = time.perf_counter()

    async def event_stream():
        cache_hit = False

        # 1. Check Redis cache first
        cached = await get_cached_chunks(request.question, request.document_id)
        if cached:
            chunks = cached
            cache_hit = True
        else:
            # 2. Vector search → rerank
            chunks = await retrieve_and_rerank(request.question, db, request.document_id)
            if chunks:
                await set_cached_chunks(request.question, chunks, request.document_id)

        if not chunks:
            yield "data: I don't have enough information in the provided documents to answer this question.\n\n"
            yield "data: [DONE]\n\n"
            return

        # 3. Stream LLM response token by token
        context_texts = [c["content"] for c in chunks]
        response_tokens = []

        async for token in generate_stream(request.question, context_texts):
            response_tokens.append(token)
            # SSE format: each message must start with "data: " and end with "\n\n"
            yield f"data: {token}\n\n"

        yield "data: [DONE]\n\n"

        # 4. Log query after streaming completes
        elapsed_ms = round((time.perf_counter() - start) * 1000)
        full_response = "".join(response_tokens)

        try:
            log = QueryLog(
                question=request.question,
                response_preview=full_response[:500],
                latency_ms=elapsed_ms,
            )
            db.add(log)
            await db.commit()
        except Exception as e:
            logger.warning("query.log_error", error=str(e))

        logger.info(
            "query.complete",
            question=request.question[:60],
            chunks_used=len(chunks),
            cache_hit=cache_hit,
            latency_ms=elapsed_ms,
        )

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── Debug endpoint: see retrieved chunks without LLM ─────────────────────────

@router.post("/chunks", response_model=QueryResponse)
async def query_chunks(request: QueryRequest, db: AsyncSession = Depends(get_db)):
    """
    Returns the raw retrieved+reranked chunks without calling the LLM.
    Useful for debugging retrieval quality.
    """
    cached = await get_cached_chunks(request.question, request.document_id)
    if cached:
        return QueryResponse(
            question=request.question,
            chunks=cached,
            chunk_count=len(cached),
            cache_hit=True,
        )

    chunks = await retrieve_and_rerank(request.question, db, request.document_id)
    return QueryResponse(
        question=request.question,
        chunks=chunks,
        chunk_count=len(chunks),
        cache_hit=False,
    )
