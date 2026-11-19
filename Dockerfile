# syntax=docker/dockerfile:1.7

# ---- 1. Build the React UI ---------------------------------------------------------
FROM node:24-slim AS web
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. Python runtime -------------------------------------------------------------
FROM python:3.12-slim AS app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ANONYMIZED_TELEMETRY=False \
    TRUST_PROXY_HEADERS=true \
    STATE_DB=/app/data/state.sqlite3 \
    LOG_FORMAT=json \
    PORT=8080
WORKDIR /app

# LibreOffice (headless Writer + Calc) converts legacy .doc / .xls uploads.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libreoffice-writer-nogui libreoffice-calc-nogui \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY rag_chatbot/ rag_chatbot/
COPY server/ server/
COPY --from=web /app/frontend/dist frontend/dist

# Uploaded documents, the vector index and the state database (rate limits, spend, upload
# jobs) live in volumes (see docker-compose.yml), so they survive rebuilds. The image
# itself ships with no documents.
RUN useradd --create-home --uid 10001 app \
 && mkdir -p documents chroma_db data \
 && chown -R app:app /app
USER app

EXPOSE 8080
# Liveness only (/api/health). /api/ready also checks the state database and vector store.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=4)"

CMD ["sh", "-c", "exec uvicorn server.app:app --host 0.0.0.0 --port ${PORT} --workers 1 --no-server-header --no-access-log"]
