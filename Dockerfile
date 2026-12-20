FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/huggingface \
    AEGIS_CHROMA_PATH=/data/chroma \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so the image does not pull CUDA runtimes.
RUN python -m pip install --upgrade pip && \
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements-phase1.txt requirements-full.txt ./
RUN python -m pip install -r requirements-full.txt

COPY . .

RUN useradd --create-home --uid 10001 aegis && \
    mkdir -p /data/chroma /opt/huggingface && \
    chown -R aegis:aegis /app /data /opt/huggingface

USER aegis
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=8s --start-period=240s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health/ready', timeout=6).read()"

# One worker is deliberate while Chroma and BM25 cache are local to this instance.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
