# ── Build stage ──────────────────────────────────────────────────
# PaddlePaddle currently publishes CPython wheels through 3.13.
FROM python:3.13.11-slim-bookworm AS builder

WORKDIR /app

# System dependencies required for building:
#   - build-essential: C compiler for native extensions
#   - libglib2.0-0: required by PyMuPDF
#   - pkg-config: dependency resolution
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes --prefix=/install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.lock

# ── Runtime stage ────────────────────────────────────────────────
FROM python:3.13.11-slim-bookworm

WORKDIR /app

# Runtime system libraries needed by PyMuPDF and PyThaiNLP
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    libmupdf-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY . .

EXPOSE 8000

# CPU threading optimization for PyTorch & Tokenizers
ENV OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    TOKENIZERS_PARALLELISM=true \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=1

# Health check — verify the API is responding
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health/ready').raise_for_status()" || exit 1

# Only trust forwarded headers from the container itself by default. The
# production Compose override adds its fixed Caddy address explicitly.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1"]
