"""Application settings, loaded from environment variables or a .env file."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Export KEY=VALUE lines from .env into os.environ (without overriding).

    Provider SDKs read their API keys straight from the environment.
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


load_dotenv()

RetrievalMode = Literal["dense", "sparse", "hybrid", "hybrid_rerank"]


class Settings(BaseSettings):
    """Every knob is overridable with a DOCCHAT_<NAME> env var."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_prefix="DOCCHAT_", extra="ignore"
    )

    # --- LLM -----------------------------------------------------------------
    provider: Literal["gemini", "groq", "openrouter", "ollama", "anthropic",
                      "openai_compatible"] = "gemini"
    model: str | None = None  # None = the provider's default model
    judge_model: str | None = None  # model for RAG evaluation; None = same as `model`
    base_url: str | None = None
    min_seconds_between_calls: float | None = None  # None = provider default
    max_tokens: int = 4096
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"  # Claude only

    # --- Vector DB (Qdrant) ----------------------------------------------------
    # qdrant_url set -> Qdrant server (docker compose); else embedded on-disk mode.
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: Path = PROJECT_ROOT / "storage" / "qdrant"
    collection: str = "docs"

    # --- Embeddings / reranking -----------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    # "hash" = tiny deterministic offline embedder (tests / CI); "fastembed" = real models
    embedder: Literal["fastembed", "hash"] = "fastembed"

    # --- Chunking --------------------------------------------------------------
    chunk_size: int = 900  # characters
    chunk_overlap: int = 150

    # --- Retrieval -------------------------------------------------------------
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    top_k: int = 5  # chunks given to the LLM
    candidate_k: int = 20  # candidates per retriever before fusion / reranking
    rrf_k: int = 60
    # Fused candidates re-scored by the cross-encoder (its cost grows linearly with this).
    rerank_candidates: int = 10
    # Below this top rerank score the question is treated as off-topic and answered
    # with an abstention without calling the LLM. Measured on the golden set: answerable
    # questions scored >= -6, clearly off-topic ones <= -9. None disables the gate.
    min_rerank_score: float | None = -8.0

    # --- Chat ------------------------------------------------------------------
    history_turns: int = 6  # previous messages used to rewrite follow-up questions

    # --- API -------------------------------------------------------------------
    api_key: str | None = None  # when set, the REST API requires an X-API-Key header
    # Public demo: indexes the sample documents on start and refuses uploads and deletes,
    # so visitors can ask questions but can't change what everyone else sees.
    demo_mode: bool = False
    demo_docs: Path = PROJECT_ROOT / "data" / "docs"

    # --- Observability ---------------------------------------------------------
    save_traces: bool = True
    traces_dir: Path = PROJECT_ROOT / "traces"


@lru_cache
def get_settings() -> Settings:
    return Settings()
