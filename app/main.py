import time

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db.session import engine

logger = structlog.get_logger()

app = FastAPI(
    title="RAG API",
    description="Production-grade document Q&A with pgvector, Gemini, and Ollama",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request latency logging ───────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000)
    logger.info(
        "request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        latency_ms=latency_ms,
    )
    return response


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health", tags=["ops"])
async def health():
    try:
        async with engine.connect() as conn:
            await conn.execute(__import__("sqlalchemy").text("SELECT 1"))
        db_status = "ok"
    except Exception as e:
        db_status = f"error: {e}"

    return {
        "status": "ok" if db_status == "ok" else "degraded",
        "db": db_status,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "embedding_dim": settings.embedding_dim,
    }


# ── Routers ───────────────────────────────────────────────────────────────────
from app.api.documents import router as documents_router  # noqa: E402
app.include_router(documents_router, prefix="/documents", tags=["documents"])

from app.api.query import router as query_router  # noqa: E402
app.include_router(query_router, prefix="/query", tags=["query"])

from app.api.eval import router as eval_router  # noqa: E402
app.include_router(eval_router, prefix="/eval", tags=["eval"])
