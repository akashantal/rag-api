"""
Phase 4 — Evaluation API

POST /eval/run
  Runs the full evaluation suite against all test cases in test_set.json.
  Optional: filter to a specific document with ?document_id=...

GET /eval/test-set
  Returns the current test set so you can review/edit questions via the API.

These endpoints let you run eval from curl or the Swagger UI (/docs) without
touching the code — useful for quick iteration during development.
"""

import structlog
from fastapi import APIRouter, HTTPException, Query

from app.eval.runner import TEST_SET_PATH, run_evaluation
import json

logger = structlog.get_logger()
router = APIRouter()


@router.post("/run")
async def run_eval(
    document_id: str | None = Query(
        default=None,
        description="Restrict retrieval to a specific document. Leave blank to search all documents.",
    ),
):
    """
    Run the full RAG evaluation suite.

    Evaluates each test case in `app/eval/test_set.json` and returns:
    - Per-question: retrieved chunks, generated answer, and three metric scores
    - Summary: aggregate scores across all questions

    Metrics:
    - **retrieval_coverage** — do retrieved chunks contain expected keywords?
    - **faithfulness** — does the answer stay grounded in retrieved context?
    - **answer_relevance** — does the answer address the question?
    - **composite_score** — equal-weighted average of the three

    ⚠️ This calls Ollama for each question — expect ~30–120s per question on CPU.
    """
    try:
        report = await run_evaluation(document_id=document_id)
        return report
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail=f"Test set not found at {TEST_SET_PATH}. Ensure app/eval/test_set.json exists.",
        )
    except Exception as e:
        logger.error("eval.run_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {e}")


@router.get("/test-set")
async def get_test_set():
    """Return the current test set JSON for inspection."""
    try:
        with open(TEST_SET_PATH) as f:
            return {"test_cases": json.load(f), "count": 0}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Test set file not found")
