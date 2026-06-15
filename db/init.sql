-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Long-term memory: stores summarized facts/conclusions from past sessions
CREATE TABLE IF NOT EXISTS long_term_memory (
    id SERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(1536),   -- OpenAI text-embedding-3-small dimension
    created_at TIMESTAMP DEFAULT NOW()
);

-- Index for fast similarity search
CREATE INDEX IF NOT EXISTS long_term_memory_embedding_idx
    ON long_term_memory USING hnsw (embedding vector_cosine_ops);

-- Local knowledge base: documents the agent can RAG over
CREATE TABLE IF NOT EXISTS knowledge_base (
    id SERIAL PRIMARY KEY,
    source TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(1536),
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS knowledge_base_embedding_idx
    ON knowledge_base USING hnsw (embedding vector_cosine_ops);

-- Short-term memory: conversation history per session
CREATE TABLE IF NOT EXISTS conversation_history (
    id SERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,         -- 'user' | 'assistant'
    content TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS conversation_history_session_idx
    ON conversation_history (session_id, created_at);
