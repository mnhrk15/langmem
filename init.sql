-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Test table for demonstration
CREATE TABLE IF NOT EXISTS test_vectors (
    id SERIAL PRIMARY KEY,
    content TEXT,
    embedding vector(1536)  -- OpenAI embedding dimension
);