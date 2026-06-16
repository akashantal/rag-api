from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Database
    supabase_database_url: str

    # LLM — Gemini via OpenAI-compatible endpoint
    gemini_api_key: str
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "llama3"

    # Embeddings — Ollama local
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = 768  # nomic-embed-text output dimension

    # Cache — Upstash Redis
    upstash_redis_rest_url: str
    upstash_redis_rest_token: str
    cache_ttl_seconds: int = 3600  # 1 hour

    # RAG tuning knobs (change these to experiment)
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 50
    retrieval_top_k: int = 20   # candidates from vector search
    rerank_top_n: int = 5       # fed into LLM after reranking


settings = Settings()
