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
    PORT=8080
WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY rag_chatbot/ rag_chatbot/
COPY server/ server/
# The source PDF is not in git; it is copied from your local build context.
COPY powerbi_docs/*.pdf powerbi_docs/
COPY --from=web /app/frontend/dist frontend/dist

# Optional: pre-build the vector index at image build time so cold starts are instant.
#   docker build --secret id=openai_api_key,env=OPENAI_API_KEY .
#   fly deploy --build-secret openai_api_key=$OPENAI_API_KEY
# Without the secret, the index is built on first boot (~15 s, < $0.001).
RUN --mount=type=secret,id=openai_api_key \
    if [ -s /run/secrets/openai_api_key ]; then \
      OPENAI_API_KEY="$(cat /run/secrets/openai_api_key)" python -m rag_chatbot ingest; \
    else echo "No build secret: index will be built at startup."; fi

RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=4)"

CMD ["sh", "-c", "exec uvicorn server.app:app --host 0.0.0.0 --port ${PORT} --workers 1 --no-server-header"]
