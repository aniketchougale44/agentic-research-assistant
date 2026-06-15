# Agentic Research Assistant

A multi-tool ReAct agent built with LangGraph that researches questions using web search,
Wikipedia, and a local knowledge base — with a Critic agent loop that self-verifies answers
to reduce hallucinations. Exposed as a REST API with structured JSON responses and a Streamlit chat UI.

## Architecture

```
                POST /research
                      |
                      v
              Agent node (Researcher, GPT-4o-mini)
                      |
        tool calls? ──┴── no tool calls
              |                |
              v                v
        Tools node          Critic node
        (web_search,        (reviews draft
         wikipedia_lookup,   vs question)
         knowledge_base_search)   |
              |             approved? --no, revise--+
              +--> back to        | yes              |
                   agent node     v                  |
                              Finalize  <------------+
                                  |
                                  v
                       Response (answer + metadata)

  Memory:
    - Short-term: conversation_history table (per session_id)
    - Long-term:  long_term_memory table (pgvector similarity search)
    - Knowledge base: knowledge_base table (pgvector RAG corpus)
```

## Tech stack

| Component | Tool |
|-----------|------|
| Agent orchestration | LangGraph (StateGraph) |
| LLM | OpenAI GPT-4o-mini |
| Embeddings | OpenAI text-embedding-3-small |
| Web search | Tavily API |
| Background knowledge | Wikipedia API |
| Memory store | PostgreSQL + pgvector |
| API | FastAPI |
| UI | Streamlit |
| Containerization | Docker + docker-compose |

## Setup

### 1. Get API keys
- OpenAI: https://platform.openai.com/api-keys
- Tavily (free tier): https://tavily.com

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env with your OPENAI_API_KEY and TAVILY_API_KEY
```

### 3. Run with Docker (recommended)
```bash
docker-compose up --build
```
This starts 3 services:
- `db`  — PostgreSQL 16 with pgvector extension, auto-creates tables from `db/init.sql`
- `app` — FastAPI REST API on http://localhost:8000
- `ui`  — Streamlit chat interface on http://localhost:8501

### 4. Run locally without Docker
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

docker run -d --name pgvector-db \
  -e POSTGRES_USER=raguser \
  -e POSTGRES_PASSWORD=ragpass \
  -e POSTGRES_DB=research_assistant \
  -p 5432:5432 \
  -v $(pwd)/db/init.sql:/docker-entrypoint-initdb.d/init.sql \
  pgvector/pgvector:pg16

uvicorn api.main:app --reload --port 8000
streamlit run ui/app.py --server.port 8501
```

## Usage

### Ask a research question
```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the latest developments in quantum computing in 2026?"}'
```

Response:
```json
{
  "answer": "...",
  "session_id": "a1b2c3d4-...",
  "critic_retries": 1,
  "message_count": 7
}
```

### Continue a conversation (uses short-term memory)
```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"question": "How does that compare to last year?", "session_id": "a1b2c3d4-..."}'
```

### Add documents to the knowledge base (RAG)
```bash
curl -X POST http://localhost:8000/knowledge/add \
  -H "Content-Type: application/json" \
  -d '{"source": "company_handbook.txt", "content": "Our return policy allows..."}'
```

### View conversation history
```bash
curl http://localhost:8000/session/a1b2c3d4-.../history
```

### API docs
Interactive Swagger UI available at http://localhost:8000/docs

## Project structure

```
agentic-research-assistant/
├── agent/
│   ├── graph.py       # LangGraph StateGraph: agent + tools + critic loop
│   ├── tools.py       # web_search, wikipedia_lookup, knowledge_base_search
│   └── memory.py      # short-term, long-term memory, knowledge base (pgvector)
├── api/
│   └── main.py        # FastAPI endpoints: /research, /knowledge/add, /session, /health
├── db/
│   └── init.sql       # pgvector extension + table schemas (HNSW indexes)
├── ui/
│   └── app.py         # Streamlit chat interface
├── scripts/
│   └── benchmark.py   # Benchmark script (response time, critic rate, tool usage)
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env.example
```

## Benchmark results

Run `python scripts/benchmark.py` after setup to populate this table with your own numbers.

| Metric | Value |
|--------|-------|
| Avg response time | TBD |
| Critic revision rate | TBD |
| Tool calls per question (avg) | TBD |