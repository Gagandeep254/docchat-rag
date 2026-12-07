"""REST API: upload documents, search, and chat (JSON or Server-Sent Events)."""

from __future__ import annotations

import json
import logging
import secrets
from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from docchat import __version__
from docchat.chunking import doc_id_for
from docchat.config import RetrievalMode, get_settings
from docchat.llm import LLMError, SetupError, missing_setup
from docchat.loaders import UnsupportedFileError
from docchat.models import ChatMessage
from docchat.system import RAGSystem

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="DocChat RAG API", version=__version__,
              description="Chat with your documents: hybrid retrieval, citations, evaluation.")


@lru_cache
def get_system() -> RAGSystem:
    settings = get_settings()
    system = RAGSystem(settings)
    if settings.demo_mode and system.store.count() == 0 and settings.demo_docs.is_dir():
        # A fresh demo host starts with an empty index: load the sample documents once.
        system.ingest_path(settings.demo_docs)
    return system


def writable() -> None:
    """Uploads and deletes are switched off in the public demo."""
    if get_settings().demo_mode:
        raise HTTPException(403, "This public demo is read-only. Run DocChat locally to "
                                 "add your own documents.")


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """If DOCCHAT_API_KEY is set, every request must send it as X-API-Key."""
    expected = get_settings().api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(401, "Invalid or missing X-API-Key header")


Auth = Depends(require_api_key)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=50)
    mode: RetrievalMode | None = None
    sources: list[str] | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list)
    top_k: int | None = Field(None, ge=1, le=20)
    mode: RetrievalMode | None = None
    sources: list[str] | None = None  # restrict retrieval to these files


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    system = get_system()
    return {"status": "ok", "version": __version__, "chunks": system.store.count(),
            "provider": settings.provider, "llm_ready": missing_setup(settings) is None,
            "retrieval_mode": settings.retrieval_mode, "demo_mode": settings.demo_mode,
            "vector_db": "qdrant-server" if settings.qdrant_url else "qdrant-embedded"}


@app.get("/documents", dependencies=[Auth])
def list_documents() -> list[dict]:
    return get_system().store.list_documents()


@app.post("/documents", dependencies=[Auth, Depends(writable)])
async def upload_documents(files: Annotated[list[UploadFile], File()],
                           force: bool = False) -> list[dict]:
    system = get_system()
    results = []
    for f in files:
        try:
            r = system.ingest_upload(f.filename or "upload.txt", await f.read(), force=force)
            results.append(r.__dict__)
        except UnsupportedFileError as e:
            results.append({"source": f.filename, "status": "rejected", "error": str(e)})
        except Exception as e:  # corrupt PDF etc.: report per file, keep the batch going
            logging.exception("ingest failed for %s", f.filename)
            results.append({"source": f.filename, "status": "failed", "error": str(e)})
    return results


@app.delete("/documents/{source}", dependencies=[Auth, Depends(writable)])
def delete_document(source: str) -> dict:
    system = get_system()
    doc_id = doc_id_for(source)
    if system.store.document_hash(doc_id) is None:
        raise HTTPException(404, f"No document named {source!r}")
    system.store.delete_document(doc_id)
    return {"deleted": source}


@app.post("/search", dependencies=[Auth])
def search(req: SearchRequest) -> list[dict]:
    hits = get_system().retriever.retrieve(req.query, top_k=req.top_k, mode=req.mode,
                                           sources=req.sources)
    return [h.to_dict() for h in hits]


def _chat_engine():
    try:
        return get_system().chat
    except SetupError as e:
        raise HTTPException(503, f"LLM is not configured: {e}") from e


@app.post("/chat", dependencies=[Auth])
def chat(req: ChatRequest) -> dict:
    engine = _chat_engine()
    try:
        answer = engine.ask(req.question, [m.model_dump() for m in req.history],
                            mode=req.mode, top_k=req.top_k, sources=req.sources)
    except LLMError as e:
        raise HTTPException(502, str(e)) from e
    return answer.to_dict()


@app.post("/chat/stream", dependencies=[Auth])
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Server-Sent Events: `sources`, then `token`s, then `done` (or `error`)."""
    engine = _chat_engine()

    def events() -> Iterator[str]:
        try:
            for event in engine.ask_stream(req.question, [m.model_dump() for m in req.history],
                                           mode=req.mode, top_k=req.top_k,
                                           sources=req.sources):
                if event["type"] == "done":
                    event = {"type": "done", "answer": event["answer"].to_dict()}
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            logging.exception("chat stream failed")
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
