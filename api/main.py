"""
FastAPI app for the Agentic Research Assistant.

Endpoints:
  POST /research       — ask the agent a research question
  POST /knowledge/add  — add a document/text to the local knowledge base
  GET  /health         — health check
"""

import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent.graph import run_agent
from agent.memory import add_message, get_recent_messages, store_long_term_memory, add_knowledge

app = FastAPI(title="Agentic Research Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


# ── Structured request/response models ───────────────────────────────────────

class ResearchRequest(BaseModel):
    question: str = Field(..., description="The research question to answer")
    session_id: str | None = Field(None, description="Session ID for conversation continuity")


class ResearchResponse(BaseModel):
    answer: str
    session_id: str
    critic_retries: int
    message_count: int


@app.post("/research", response_model=ResearchResponse)
def research(req: ResearchRequest):
    """
    Run the multi-tool ReAct agent on a question.
    The agent will search the web, look up Wikipedia, search the local
    knowledge base, and self-verify its answer via a Critic loop.
    """
    session_id = req.session_id or str(uuid.uuid4())

    try:
        # Save user message to short-term memory
        add_message(session_id, "user", req.question)

        result = run_agent(req.question, session_id)

        # Save assistant answer to short-term memory
        add_message(session_id, "assistant", result["answer"])

        # Save a summary to long-term memory for future sessions
        store_long_term_memory(session_id, f"Q: {req.question}\nA: {result['answer'][:500]}")

        return ResearchResponse(
            answer=result["answer"],
            session_id=session_id,
            critic_retries=result["critic_retries"],
            message_count=result["message_count"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Knowledge base management ─────────────────────────────────────────────────

class KnowledgeAddRequest(BaseModel):
    source: str = Field(..., description="Name/identifier for this document")
    content: str = Field(..., description="Text content to add to the knowledge base")


@app.post("/knowledge/add")
def add_to_knowledge_base(req: KnowledgeAddRequest):
    """Add a piece of text to the local knowledge base for the agent to RAG over."""
    try:
        add_knowledge(req.source, req.content)
        return {"status": "ok", "source": req.source}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Session history ────────────────────────────────────────────────────────────

@app.get("/session/{session_id}/history")
def get_history(session_id: str):
    """Get the conversation history for a session (short-term memory)."""
    try:
        messages = get_recent_messages(session_id, limit=20)
        return {"session_id": session_id, "messages": messages}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
