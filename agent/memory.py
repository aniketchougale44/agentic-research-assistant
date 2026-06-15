"""
Memory layer for the agent.

Short-term memory: recent conversation turns for the current session
  -> stored in conversation_history table, fetched as plain list

Long-term memory: summarized facts/conclusions from past sessions
  -> stored as embeddings in long_term_memory table
  -> retrieved via cosine similarity (pgvector)

Knowledge base: documents the agent can RAG over
  -> same pattern, separate table
"""

import os
import psycopg2
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
EMBED_MODEL = "text-embedding-3-small"  # 1536 dimensions

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def get_connection():
    return psycopg2.connect(DATABASE_URL)


def embed_text(text: str) -> list[float]:
    """Get OpenAI embedding for a piece of text."""
    resp = client.embeddings.create(model=EMBED_MODEL, input=text)
    return resp.data[0].embedding


# ── Short-term memory (conversation history) ─────────────────────────────────

def add_message(session_id: str, role: str, content: str) -> None:
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO conversation_history (session_id, role, content) VALUES (%s, %s, %s)",
            (session_id, role, content),
        )
    conn.commit()
    conn.close()


def get_recent_messages(session_id: str, limit: int = 10) -> list[dict]:
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(
            """SELECT role, content FROM conversation_history
               WHERE session_id = %s
               ORDER BY created_at DESC LIMIT %s""",
            (session_id, limit),
        )
        rows = cur.fetchall()
    conn.close()
    # Return in chronological order
    return [{"role": r, "content": c} for r, c in reversed(rows)]


# ── Long-term memory (summaries, retrieved by similarity) ────────────────────

def store_long_term_memory(session_id: str, content: str) -> None:
    """Embed and store a fact/summary for future retrieval across sessions."""
    embedding = embed_text(content)
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO long_term_memory (session_id, content, embedding) VALUES (%s, %s, %s)",
            (session_id, content, embedding),
        )
    conn.commit()
    conn.close()


def retrieve_long_term_memory(query: str, top_k: int = 3) -> list[str]:
    """Find the most relevant past facts/summaries for the current query."""
    embedding = embed_text(query)
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(
            """SELECT content FROM long_term_memory
               ORDER BY embedding <=> %s::vector
               LIMIT %s""",
            (embedding, top_k),
        )
        rows = cur.fetchall()
    conn.close()
    return [r[0] for r in rows]


# ── Knowledge base (local RAG corpus) ─────────────────────────────────────────

def add_knowledge(source: str, content: str) -> None:
    embedding = embed_text(content)
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO knowledge_base (source, content, embedding) VALUES (%s, %s, %s)",
            (source, content, embedding),
        )
    conn.commit()
    conn.close()


def search_knowledge_base(query: str, top_k: int = 3) -> list[dict]:
    """Retrieve top-k relevant chunks from the local knowledge base."""
    embedding = embed_text(query)
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(
            """SELECT source, content, 1 - (embedding <=> %s::vector) AS similarity
               FROM knowledge_base
               ORDER BY embedding <=> %s::vector
               LIMIT %s""",
            (embedding, embedding, top_k),
        )
        rows = cur.fetchall()
    conn.close()
    return [{"source": r[0], "content": r[1], "similarity": float(r[2])} for r in rows]
