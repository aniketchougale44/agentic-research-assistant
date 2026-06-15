FROM python:3.11-slim

WORKDIR /app

# Only needed for psycopg2 (non-binary). Since we use psycopg2-binary, skip gcc/libpq-dev.
# Keep curl for healthchecks if needed.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install in smaller batches to avoid EOF/memory issues during build
RUN pip install --no-cache-dir --timeout=120 \
    fastapi==0.111.0 \
    uvicorn[standard]==0.29.0 \
    pydantic==2.7.1 \
    python-dotenv==1.0.1 \
    httpx==0.27.2 \
    click==8.1.7

RUN pip install --no-cache-dir --timeout=120 \
    openai==1.35.3 \
    langchain==0.2.5 \
    langchain-openai==0.1.8 \
    langchain-community==0.2.5 \
    langgraph==0.1.5

RUN pip install --no-cache-dir --timeout=120 \
    tavily-python==0.3.3 \
    wikipedia==1.4.0 \
    psycopg2-binary==2.9.9 \
    pgvector==0.2.5 \
    sqlalchemy==2.0.30 \
    tenacity==8.3.0

RUN pip install --no-cache-dir --timeout=120 \
    streamlit==1.35.0

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]