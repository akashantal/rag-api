import json
from collections.abc import AsyncGenerator

import httpx
import structlog

from app.config import settings

logger = structlog.get_logger()

SYSTEM_PROMPT = (
    "You are a precise document assistant. Answer questions using ONLY the context provided. "
    "If the answer is not in the context, say: 'I don't have enough information in the provided documents to answer this.' "
    "Never make up facts. Be concise and quote the source when helpful."
)


async def generate_stream(
    question: str,
    context_chunks: list[str],
) -> AsyncGenerator[str, None]:
    context = "\n\n---\n\n".join(context_chunks)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n\n{context}\n\nQuestion: {question}"},
    ]

    logger.info(
        "generation.start",
        model=settings.llm_model,
        context_chunks=len(context_chunks),
        question=question[:60],
    )

    async with httpx.AsyncClient(timeout=300.0) as client:
        async with client.stream(
            "POST",
            f"{settings.ollama_base_url}/api/chat",
            json={"model": settings.llm_model, "messages": messages, "stream": True},
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if data.get("done"):
                        break
