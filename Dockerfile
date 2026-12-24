# Production Dockerfile for STRAT-X FastAPI Backend (Render compatible)
# Does NOT copy .env, restricted GRID datasets, or local secrets.

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY backend ./backend

RUN pip install --upgrade pip && \
    pip wheel --wheel-dir /wheels .

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STRATX_ENVIRONMENT=production \
    STRATX_API_HOST=0.0.0.0 \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 stratx

WORKDIR /app

COPY --from=builder /wheels /wheels
COPY pyproject.toml README.md alembic.ini ./
COPY backend ./backend

RUN pip install --no-index --find-links=/wheels /wheels/*.whl && \
    rm -rf /wheels && \
    mkdir -p /app/data /app/models /app/logs && \
    chown -R stratx:stratx /app

USER stratx

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health/live', timeout=3)"

CMD ["sh", "-c", "uvicorn stratx.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
