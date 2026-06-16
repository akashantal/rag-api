import hashlib
import json

import structlog
from upstash_redis.asyncio import Redis

from app.config import settings

logger = structlog.get_logger()

_redis = Redis(
    url=settings.upstash_redis_rest_url,
    token=settings.upstash_redis_rest_token,
)


def _cache_key(question: str, document_id: str | None = None) -> str:
    """Deterministic cache key from question + optional document filter."""
    raw = f"{question.strip().lower()}|{document_id or ''}"
    return "rag:chunks:" + hashlib.sha256(raw.encode()).hexdigest()


async def get_cached_chunks(
    question: str, document_id: str | None = None
) -> list[dict] | None:
    """Return cached top chunks if available, else None."""
    key = _cache_key(question, document_id)
    try:
        value = await _redis.get(key)
        if value:
            logger.info("cache.hit", question=question[:60])
            return json.loads(value)
    except Exception as e:
        logger.warning("cache.get_error", error=str(e))
    return None


async def set_cached_chunks(
    question: str,
    chunks: list[dict],
    document_id: str | None = None,
) -> None:
    """Cache the retrieved chunks with a TTL."""
    key = _cache_key(question, document_id)
    try:
        await _redis.setex(key, settings.cache_ttl_seconds, json.dumps(chunks))
        logger.info("cache.set", question=question[:60], ttl=settings.cache_ttl_seconds)
    except Exception as e:
        # Cache failure should never break the main flow
        logger.warning("cache.set_error", error=str(e))
