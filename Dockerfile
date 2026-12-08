# Multi-stage build: compilers stay in the builder, not the runtime image.
FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


FROM python:3.12-slim

# Run as a non-root user. The original ran as root, so a path-traversal or
# code-execution bug had the whole container to play with.
RUN useradd --create-home --uid 10001 appuser

WORKDIR /app

COPY --from=builder /install /usr/local

COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser eval/ ./eval/
COPY --chown=appuser:appuser static/ ./static/
COPY --chown=appuser:appuser main.py ./

# Single data directory: chatbot registry, users, documents, local indexes.
RUN mkdir -p /app/data && chown -R appuser:appuser /app/data

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000

USER appuser

EXPOSE 8000

# /health reports vector-store reachability and configured providers, so an
# orchestrator restarts the container when its dependencies are genuinely gone.
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5).status < 500 else 1)"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
