-- ============================================================
-- Run this once in Supabase SQL Editor before starting the app
-- Dashboard → SQL Editor → paste → Run
-- ============================================================

-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Documents table
CREATE TABLE IF NOT EXISTS documents (
    id           UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    filename     TEXT        NOT NULL,
    content_type TEXT,
    page_count   INTEGER,
    created_at   TIMESTAMPTZ DEFAULT now()
);

-- 3. Chunks table — stores text + 768-dim embedding
CREATE TABLE IF NOT EXISTS chunks (
    id           UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id  UUID        REFERENCES documents(id) ON DELETE CASCADE,
    content      TEXT        NOT NULL,
    chunk_index  INTEGER     NOT NULL,
    embedding    vector(768),             -- matches nomic-embed-text output
    token_count  INTEGER,
    created_at   TIMESTAMPTZ DEFAULT now()
);

-- 4. HNSW index — fast approximate nearest-neighbor search
--    ef_construction=128 and m=16 are good defaults for <5M vectors
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

-- 5. Full-text search column — used in Phase 3 hybrid search
ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS fts_vector tsvector
        GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;

CREATE INDEX IF NOT EXISTS chunks_fts_idx
    ON chunks USING gin(fts_vector);

-- 6. Query logs table
CREATE TABLE IF NOT EXISTS query_logs (
    id               UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    question         TEXT        NOT NULL,
    response_preview TEXT,
    latency_ms       INTEGER,
    created_at       TIMESTAMPTZ DEFAULT now()
);

-- Verify everything was created
SELECT table_name FROM information_schema.tables
WHERE table_schema = 'public'
ORDER BY table_name;
