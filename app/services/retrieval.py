import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.services.embeddings import embed_single

logger = structlog.get_logger()

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        logger.info("reranker.loading", model="cross-encoder/ms-marco-MiniLM-L-6-v2")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        logger.info("reranker.ready")
    return _reranker


async def vector_search(
    question: str,
    db: AsyncSession,
    top_k: int | None = None,
    document_id: str | None = None,
) -> list[dict]:
    top_k = top_k or settings.retrieval_top_k
    q_embedding = await embed_single(question)

    # Inline the vector as a literal — asyncpg cannot bind Python lists as ::vector params
    embedding_str = "[" + ",".join(map(str, q_embedding)) + "]"
    doc_filter = "AND document_id = :document_id" if document_id else ""

    sql = f"""
        SELECT
            id,
            content,
            document_id::text,
            chunk_index,
            1 - (embedding <=> '{embedding_str}'::vector) AS similarity
        FROM chunks
        WHERE 1=1 {doc_filter}
        ORDER BY embedding <=> '{embedding_str}'::vector
        LIMIT :limit
    """

    params = {"limit": top_k}
    if document_id:
        params["document_id"] = document_id

    rows = await db.execute(text(sql), params)

    results = [
        {
            "id": str(r.id),
            "content": r.content,
            "document_id": r.document_id,
            "chunk_index": r.chunk_index,
            "similarity": float(r.similarity),
        }
        for r in rows.all()
    ]

    logger.info("retrieval.vector_search", question=question[:60], results=len(results))
    return results


def rerank(question: str, chunks: list[dict], top_n: int | None = None) -> list[dict]:
    top_n = top_n or settings.rerank_top_n
    if not chunks:
        return []

    reranker = _get_reranker()
    pairs = [(question, c["content"]) for c in chunks]
    scores = reranker.predict(pairs)

    scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    top_chunks = [chunk for _, chunk in scored[:top_n]]

    logger.info(
        "retrieval.reranked",
        candidates=len(chunks),
        selected=len(top_chunks),
        top_score=float(scored[0][0]) if scored else 0,
    )
    return top_chunks


async def retrieve_and_rerank(
    question: str,
    db: AsyncSession,
    document_id: str | None = None,
) -> list[dict]:
    candidates = await vector_search(question, db, document_id=document_id)
    if not candidates:
        return []
    return rerank(question, candidates)
