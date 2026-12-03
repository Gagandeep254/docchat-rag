FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/models \
    FASTEMBED_CACHE_PATH=/app/models \
    DOCCHAT_TRACES_DIR=/app/traces

WORKDIR /app

# Dependencies first so this layer is cached across code changes.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[ui]"

COPY app ./app
COPY data ./data
COPY evals ./evals

RUN useradd --create-home appuser && mkdir -p models traces storage evals/results \
    && chown -R appuser /app
USER appuser

# Bake the embedding, BM25 and reranker models into the image (no download at runtime).
RUN python -c "from docchat.config import Settings; \
from docchat.embeddings import make_embedder, make_sparse, make_reranker; \
s = Settings(); make_embedder(s); make_sparse(s); make_reranker(s)"

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "docchat.api:app", "--host", "0.0.0.0", "--port", "8000"]
