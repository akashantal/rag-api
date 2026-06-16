import asyncio

import httpx
import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.services.embeddings import embed_single

logger = structlog.get_logger()

# ── Cross-encoder reranker (lazy loaded on first use) ─────────────────────────
_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        logger.info("reranker.loading", model="cross-encoder/ms-marco-MiniLM-L-6-v2")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        logger.info("reranker.ready")
    return _reranker


# ── Phase 3: Query rewriting ──────────────────────────────────────────────────

async def rewrite_query(question: str) -> str:
    """
    Ask Ollama to rephrase the question into keyword-rich search terms.
    E.g. "What's Akash's background?" → "professional experience skills education background"

    Improves both vector recall (semantics) and BM25 precision (exact terms).
    Falls back to original question on any failure — never blocks the pipeline.
    """
    prompt = (
        "Rewrite the following question to optimize it for document keyword search. "
        "Return ONLY the rewritten short phrase — no explanation, no punctuation, no quotes.\n\n"
        f"Question: {question}\n\nRewritten query:"
    )
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                f"{settings.ollama_base_url}/api/generate",
                json={"model": settings.llm_model, "prompt": prompt, "stream": False},
            )
            resp.raise_for_status()
            rewritten = resp.json()["response"].strip()
            logger.info("retrieval.query_rewrite", original=question[:60], rewritten=rewritten[:60])
            return rewritten
    except Exception as e:
        logger.warning("retrieval.query_rewrite_failed", error=str(e))
        return question  # silent fallback


# ── Phase 2: Vector search ────────────────────────────────────────────────────

async def vector_search(
    question: str,
    db: AsyncSession,
    top_k: int | None = None,
    document_id: str | None = None,
) -> list[dict]:
    """
    Cosine similarity search using pgvector HNSW index.
    Fast + approximate — good at semantic meaning, weak on exact terms.
    """
    top_k = top_k or settings.retrieval_top_k
    q_embedding = await embed_single(question)

    # Inline vector as literal — asyncpg cannot bind Python lists as ::vector params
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

    params: dict = {"limit": top_k}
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
            "source": "vector",
        }
        for r in rows.all()
    ]
    logger.info("retrieval.vector_search", question=question[:60], hits=len(results))
    return results


# ── Phase 3: BM25 keyword search ──────────────────────────────────────────────

async def bm25_search(
    question: str,
    db: AsyncSession,
    top_k: int | None = None,
    document_id: str | None = None,
) -> list[dict]:
    """
    Full-text search using PostgreSQL tsvector + ts_rank_cd (BM25-like scoring).

    Complements vector search — great for exact terms, proper names, codes, numbers.
    Uses the fts_vector column (precomputed tsvector) via GIN index for fast lookup.

    Trade-off: no semantic understanding — "car" won't match "automobile".
    That's exactly why we fuse it with vector search via RRF.
    """
    top_k = top_k or settings.retrieval_top_k
    doc_filter = "AND document_id = :document_id" if document_id else ""

    sql = f"""
        SELECT
            id,
            content,
            document_id::text,
            chunk_index,
            ts_rank_cd(fts_vector, plainto_tsquery('english', :query)) AS bm25_score
        FROM chunks
        WHERE fts_vector @@ plainto_tsquery('english', :query) {doc_filter}
        ORDER BY bm25_score DESC
        LIMIT :limit
    """

    params: dict = {"query": question, "limit": top_k}
    if document_id:
        params["document_id"] = document_id

    try:
        rows = await db.execute(text(sql), params)
        results = [
            {
                "id": str(r.id),
                "content": r.content,
                "document_id": r.document_id,
                "chunk_index": r.chunk_index,
                "similarity": float(r.bm25_score),
                "source": "bm25",
            }
            for r in rows.all()
        ]
        logger.info("retrieval.bm25_search", question=question[:60], hits=len(results))
        return results
    except Exception as e:
        # BM25 failure is non-fatal — vector search alone is still useful
        logger.warning("retrieval.bm25_failed", error=str(e))
        return []


# ── Phase 3: Reciprocal Rank Fusion ──────────────────────────────────────────

def reciprocal_rank_fusion(
    *result_lists: list[dict],
    k: int = 60,
) -> list[dict]:
    """
    Merge multiple ranked result lists into one unified ranking using RRF.

    RRF score = sum over all lists of: 1 / (k + rank_in_list + 1)

    k=60 is the standard constant — dampens the advantage of rank-1 items
    so results appearing in multiple lists climb to the top naturally.

    Why RRF over score normalization?
    - BM25 and vector scores live on completely different scales
    - Normalizing requires knowing min/max which varies per query
    - RRF only uses rank order — robust, parameter-free, widely used in IR
    """
    scores: dict[str, dict] = {}

    for result_list in result_lists:
        for rank, result in enumerate(result_list):
            chunk_id = result["id"]
            if chunk_id not in scores:
                scores[chunk_id] = {"result": result, "rrf_score": 0.0}
            scores[chunk_id]["rrf_score"] += 1.0 / (k + rank + 1)

    merged = sorted(scores.values(), key=lambda x: x["rrf_score"], reverse=True)
    logger.info("retrieval.rrf_merged", total=len(merged))
    return [item["result"] for item in merged]


# ── Reranking ─────────────────────────────────────────────────────────────────

def rerank(question: str, chunks: list[dict], top_n: int | None = None) -> list[dict]:
    """
    Cross-encoder reranking: reads (question, chunk) together for precise scoring.
    Much more accurate than cosine similarity — but ~O(n) cross-attention per pair.
    Running on fused top-K (not all chunks) keeps this fast.
    """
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


# ── Full pipeline: rewrite → hybrid search → fuse → rerank ───────────────────

async def retrieve_and_rerank(
    question: str,
    db: AsyncSession,
    document_id: str | None = None,
) -> list[dict]:
    """
    Phase 3 Advanced RAG pipeline:

      1. Query rewriting — Ollama rephrases for better keyword/semantic coverage
      2. Vector search  ─┐  (run concurrently)
      3. BM25 search    ─┼─► Reciprocal Rank Fusion → merged top-K candidates
      4. Cross-encoder rerank → top-N fed to LLM

    Interview talking point:
    "Naive RAG does vector-only retrieval. I added BM25 for lexical precision,
    query rewriting to handle vague questions, and RRF to merge without score
    normalization headaches. The cross-encoder then re-scores the merged list
    by reading question+chunk together — it's much more precise than cosine
    similarity because it models the interaction between them."
    """
    # Step 1: rewrite the query
    rewritten = await rewrite_query(question)

    # Step 2 + 3: run both searches concurrently using the rewritten query
    vector_results, bm25_results = await asyncio.gather(
        vector_search(rewritten, db, document_id=document_id),
        bm25_search(rewritten, db, document_id=document_id),
    )

    if not vector_results and not bm25_results:
        return []

    # Step 4: fuse both ranked lists via RRF
    fused = reciprocal_rank_fusion(vector_results, bm25_results)

    # Step 5: cross-encoder rerank the fused candidates
    return rerank(question, fused)
