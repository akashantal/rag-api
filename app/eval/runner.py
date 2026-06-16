"""
Phase 4 — Evaluation Pipeline

Measures RAG quality across three dimensions:

  1. Retrieval coverage  — do retrieved chunks contain expected keywords?
  2. Answer faithfulness — does the LLM answer only from retrieved context?
  3. Answer relevance   — does the answer actually address the question?

This is a lightweight alternative to ragas (which requires an LLM judge).
All scoring here is deterministic and runs locally — no extra API calls needed.

Why evaluate?
"I can tell you the latency of my pipeline, but without eval I can't tell you
 if it's actually finding the right chunks or hallucinating answers. This eval
 suite gives me a signal I can iterate on." — great interview talking point.
"""

import asyncio
import json
import time
from pathlib import Path

import httpx
import structlog

from app.config import settings
from app.db.session import get_db
from app.services.retrieval import retrieve_and_rerank

logger = structlog.get_logger()

TEST_SET_PATH = Path(__file__).parent / "test_set.json"


# ── Metric 1: Retrieval Coverage ──────────────────────────────────────────────

def score_retrieval_coverage(chunks: list[dict], expected_keywords: list[str]) -> dict:
    """
    Check if retrieved chunks contain the expected keywords.

    Simple but effective: if your retrieval can't surface chunks with the right
    terms, the LLM has no chance of answering correctly.

    Returns per-keyword hit + aggregate precision score.
    """
    if not chunks:
        return {"score": 0.0, "hits": {}, "notes": "no chunks retrieved"}

    combined_text = " ".join(c["content"] for c in chunks).lower()
    hits = {kw: kw.lower() in combined_text for kw in expected_keywords}
    precision = sum(hits.values()) / len(hits) if hits else 0.0

    return {
        "score": round(precision, 3),
        "hits": hits,
        "chunks_retrieved": len(chunks),
    }


# ── Metric 2: Answer Faithfulness ─────────────────────────────────────────────

def score_faithfulness(answer: str, chunks: list[dict]) -> dict:
    """
    Heuristic faithfulness check: does the answer introduce words not in context?

    Real faithfulness would require an LLM judge (ragas-style). This lightweight
    version checks the overlap between answer vocabulary and context vocabulary.
    Score > 0.7 is generally good.

    Limitation: stops words inflate the score — acceptable for a portfolio eval.
    """
    if not answer or not chunks:
        return {"score": 0.0, "notes": "missing answer or context"}

    context_text = " ".join(c["content"] for c in chunks).lower()
    context_words = set(context_text.split())

    # Filter stop words for a cleaner signal
    stop_words = {
        "the", "a", "an", "is", "in", "on", "at", "to", "for", "of", "and",
        "or", "but", "with", "by", "from", "as", "this", "that", "it", "be",
        "are", "was", "were", "has", "have", "had", "not", "do", "does", "did",
    }

    answer_words = {w for w in answer.lower().split() if w not in stop_words and len(w) > 2}
    grounded_count = sum(1 for w in answer_words if w in context_words)
    score = grounded_count / len(answer_words) if answer_words else 0.0

    return {
        "score": round(score, 3),
        "answer_words": len(answer_words),
        "grounded_words": grounded_count,
    }


# ── Metric 3: Answer Relevance ────────────────────────────────────────────────

def score_answer_relevance(question: str, answer: str) -> dict:
    """
    Heuristic relevance check: do key question terms appear in the answer?

    A proper relevance score embeds both question and answer and measures cosine
    similarity. This version uses keyword overlap — good enough for a portfolio.
    """
    if not answer:
        return {"score": 0.0, "notes": "empty answer"}

    stop_words = {"what", "when", "where", "who", "how", "the", "is", "are", "does", "do"}
    q_words = {w for w in question.lower().split() if w not in stop_words and len(w) > 2}
    answer_lower = answer.lower()

    hits = {w: w in answer_lower for w in q_words}
    score = sum(hits.values()) / len(hits) if hits else 0.0

    return {"score": round(score, 3), "question_term_hits": hits}


# ── Full answer generation (non-streaming) ────────────────────────────────────

async def generate_answer(question: str, chunks: list[dict]) -> str:
    """Generate a complete (non-streaming) answer for eval purposes."""
    if not chunks:
        return ""

    context = "\n\n".join(
        f"[Chunk {i+1}]\n{c['content']}" for i, c in enumerate(chunks)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise assistant. Answer the question using ONLY the "
                "provided context. If the context doesn't contain the answer, say "
                "'I don't have enough information.' Do NOT use prior knowledge."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        },
    ]

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{settings.ollama_base_url}/api/chat",
                json={"model": settings.llm_model, "messages": messages, "stream": False},
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()
    except Exception as e:
        logger.warning("eval.generation_failed", error=str(e))
        return ""


# ── Single question evaluator ─────────────────────────────────────────────────

async def evaluate_question(test_case: dict, document_id: str | None = None) -> dict:
    """Run the full eval pipeline for one test case."""
    question = test_case["question"]
    expected_keywords = test_case.get("expected_keywords", [])

    start = time.perf_counter()

    # Retrieval
    async for db in get_db():
        chunks = await retrieve_and_rerank(question, db, document_id=document_id)
        break  # get_db is an async generator — we only need one session

    retrieval_ms = round((time.perf_counter() - start) * 1000)

    # Generation
    gen_start = time.perf_counter()
    answer = await generate_answer(question, chunks)
    gen_ms = round((time.perf_counter() - gen_start) * 1000)

    # Metrics
    coverage = score_retrieval_coverage(chunks, expected_keywords)
    faithfulness = score_faithfulness(answer, chunks)
    relevance = score_answer_relevance(question, answer)

    # Composite score = average of the three (equal weight)
    composite = round(
        (coverage["score"] + faithfulness["score"] + relevance["score"]) / 3, 3
    )

    result = {
        "id": test_case["id"],
        "question": question,
        "answer_preview": answer[:200] if answer else "",
        "chunks_retrieved": len(chunks),
        "metrics": {
            "retrieval_coverage": coverage,
            "faithfulness": faithfulness,
            "answer_relevance": relevance,
            "composite_score": composite,
        },
        "latency_ms": {
            "retrieval": retrieval_ms,
            "generation": gen_ms,
            "total": retrieval_ms + gen_ms,
        },
    }

    logger.info(
        "eval.question_done",
        id=test_case["id"],
        composite=composite,
        total_ms=retrieval_ms + gen_ms,
    )
    return result


# ── Full eval run ─────────────────────────────────────────────────────────────

async def run_evaluation(
    document_id: str | None = None,
    test_set_path: Path = TEST_SET_PATH,
) -> dict:
    """
    Run eval on all test cases, compute aggregate metrics.
    Returns a structured report suitable for the /eval/run API response.
    """
    with open(test_set_path) as f:
        test_cases = json.load(f)

    logger.info("eval.start", n=len(test_cases), document_id=document_id)
    start = time.perf_counter()

    results = []
    for tc in test_cases:
        result = await evaluate_question(tc, document_id=document_id)
        results.append(result)

    total_ms = round((time.perf_counter() - start) * 1000)

    # Aggregate
    composites = [r["metrics"]["composite_score"] for r in results]
    coverage_scores = [r["metrics"]["retrieval_coverage"]["score"] for r in results]
    faithfulness_scores = [r["metrics"]["faithfulness"]["score"] for r in results]
    relevance_scores = [r["metrics"]["answer_relevance"]["score"] for r in results]

    avg = lambda lst: round(sum(lst) / len(lst), 3) if lst else 0.0

    summary = {
        "total_questions": len(results),
        "avg_composite_score": avg(composites),
        "avg_retrieval_coverage": avg(coverage_scores),
        "avg_faithfulness": avg(faithfulness_scores),
        "avg_answer_relevance": avg(relevance_scores),
        "total_eval_time_ms": total_ms,
        "document_id_filter": document_id,
    }

    logger.info("eval.complete", **summary)
    return {"summary": summary, "results": results}
