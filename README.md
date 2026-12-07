# 📚 DocChat: production-style RAG over your documents

> Upload PDFs, Word files, Markdown or HTML and chat with them. Answers are grounded in your documents with numbered citations, the system says "I couldn't find that" instead of guessing, and a built-in evaluation harness measures retrieval and answer quality on every change.

[![CI](https://github.com/Gagandeep254/docchat-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Gagandeep254/docchat-rag/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![Vector DB](https://img.shields.io/badge/vector%20DB-Qdrant-DC244C) ![LLM](https://img.shields.io/badge/LLM-Gemini%20(free)%20%7C%20Groq%20%7C%20Ollama%20%7C%20Claude-orange) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Live demo:** https://gagandeep-docchat.streamlit.app (read-only, with six sample documents about a fictional company; the first load after a quiet spell takes about a minute)

```text
you> Can I get my money back if I cancel my yearly plan after two weeks?
bot> Yes. New annual subscriptions come with a 30-day money-back guarantee on the
     first payment; the workspace owner must email billing within 30 days of the
     purchase [1]. Refunds go back to the original payment method within 5-10
     business days [1].
     [1] pricing_and_plans.md

you> and for monthly plans?
bot> Monthly subscriptions are not refundable, but you can cancel at any time and
     the plan stays active until the end of the paid month [1].
     (searched for: Are monthly Kestrelbase subscriptions refundable?)
```

---

## Why this project

A "chat with your PDF" demo is ~30 lines: embed chunks, top-k cosine search, stuff the prompt. It works on the demo question and fails quietly on real ones: exact codes like `KB-4291` that embeddings blur, follow-up questions like "and for monthly plans?", questions the documents can't answer (where the model invents something), and no way to tell whether a change made things better or worse.

DocChat handles those cases, and **measures** them:

| Problem | What DocChat does |
|---|---|
| Embeddings miss exact terms (error codes, names, numbers) | **Hybrid search**: dense vectors + BM25 sparse vectors in Qdrant, fused with Reciprocal Rank Fusion |
| Top-k by vector similarity is noisy | **Cross-encoder reranking** of the fused candidates |
| Follow-up questions retrieve nothing | **Query rewriting** turns "and for monthly plans?" into a standalone query using chat history |
| Hallucinations | Grounded prompt, **mandatory [n] citations**, explicit abstention, prompt-injection guard on document text |
| Off-topic questions still get an answer | **Relevance gate**: if the best rerank score is below a threshold measured on the golden set, DocChat abstains without calling the LLM |
| Irrelevant passages distract the LLM | **Context pruning**: passages the cross-encoder scores as irrelevant are not sent (precision@5 0.23 → 0.62) |
| Small models emit junk like a bare `[1]` | **Output guard**: answers with no content become an explicit abstention |
| "Did my change help?" | **Evaluation harness**: retrieval metrics for every retrieval mode + LLM-as-judge faithfulness, correctness and abstention, with a CI quality gate |
| Re-uploading a file duplicates it | **Idempotent ingestion** keyed by file name + a fingerprint of content and chunking config; changed files replace their old chunks |
| Debugging a bad answer | Every request writes a **JSON trace**: rewritten query, retrieved chunks with dense/BM25/rerank ranks, timings, tokens |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
      F[PDF / DOCX / MD / HTML] --> L[Loader<br/><sub>text + page numbers</sub>]
      L --> C[Chunker<br/><sub>split at headings,<br/>overlap, breadcrumbs</sub>]
      C --> E1[Dense embedding<br/><sub>bge-small, ONNX/CPU</sub>]
      C --> E2[BM25 sparse vector]
      E1 & E2 --> Q[(Qdrant<br/><sub>dense + sparse per chunk</sub>)]
    end
    subgraph Query
      U([Question + history]) --> R[Query rewrite<br/><sub>LLM, only for follow-ups</sub>]
      R --> D[Dense search] & S[BM25 search]
      D & S --> F2[RRF fusion]
      F2 --> X[Cross-encoder rerank<br/><sub>+ prune irrelevant</sub>]
      X --> K{Relevant<br/>enough?}
      K -- no --> N([Abstain, no LLM call])
      K -- yes --> G[Grounded generation<br/><sub>citations · abstain</sub>]
      G --> A([Streamed answer + sources + trace])
    end
    Q -.-> D & S
```

| Layer | Choice | Why |
|---|---|---|
| Vector DB | **Qdrant** | Native dense + sparse vectors and payload filters. Same code runs **embedded** (no server, data in `./storage`) or against a **Qdrant server** (docker compose) |
| Embeddings | `BAAI/bge-small-en-v1.5` via FastEmbed | Strong retrieval quality at 384 dims; ONNX on CPU, free, no API key |
| Keyword search | `Qdrant/bm25` sparse vectors, IDF applied by Qdrant | Exact-term recall that dense vectors lack |
| Reranker | `ms-marco-MiniLM-L-6-v2` cross-encoder | Reads query and passage together; re-scores the top 10 fused candidates |
| LLM | Gemini (free) · Groq (free) · Ollama (local) · Claude | One small `LLM` protocol, two backends: the Anthropic SDK and any OpenAI-compatible endpoint |
| Serving | FastAPI (JSON + Server-Sent Events streaming) · Streamlit UI | |

## Evaluation

The evaluation harness is the core of the project: every retrieval or prompt change is a measurable experiment.

**Golden set**: [evals/golden.json](evals/golden.json): 35 hand-written cases over the sample corpus covering paraphrases, exact keyword/code lookups, table lookups, multi-fact answers, follow-up questions with chat history, false-premise questions and unanswerable questions.

Relevance is labelled by **evidence phrases**, not chunk ids. A retrieved chunk counts as relevant if it comes from the right file and contains the evidence text. Labels therefore survive any change to chunk size or overlap, and a unit test checks every evidence phrase still exists in the corpus.

| Stage | Metric | How |
|---|---|---|
| Retrieval | hit@k, MRR, context precision, context recall, nDCG | Deterministic, free; run for **all four retrieval modes** side by side |
| Generation | **Faithfulness** | LLM judge splits the answer into atomic claims and checks each against the retrieved context (hallucination rate = 1 − faithfulness) |
| | Answer relevance, correctness | LLM judge, 1-5 scale vs. the question / the reference answer |
| | Abstention accuracy | Deterministic: did it decline exactly the unanswerable questions? |
| | Citation precision | Deterministic: share of cited chunks that are labelled relevant |
| | Citation rate, latency, tokens | Deterministic |

```bash
docchat eval --no-generate        # retrieval only: free, ~seconds, used as the CI gate
docchat eval                      # + full answers judged by the LLM
docchat eval --modes hybrid hybrid_rerank --gen-mode hybrid --fail
docchat synth --n 20              # draft extra cases from YOUR documents (review them!)
```

Each run writes `evals/results/<timestamp>/report.md` + `report.json`; the Streamlit **Evaluation** tab shows the latest run. Thresholds (`retrieval.hit ≥ 0.85`, `faithfulness ≥ 0.85`, `abstention_accuracy ≥ 0.8`) make `--fail` exit non-zero, so CI blocks regressions.

### Results on the sample corpus

Retrieval eval on the 31 answerable golden cases (51 chunks indexed, laptop CPU):

| mode | hit@1 | hit@5 | MRR@5 | nDCG@5 | precision@5 | recall@5 | latency |
|---|---|---|---|---|---|---|---|
| dense | **1.000** | 1.000 | **1.000** | **0.996** | 0.226 | 1.000 | 16 ms |
| sparse (BM25) | 0.903 | 1.000 | 0.937 | 0.952 | 0.285 | 0.984 | 3 ms |
| hybrid (RRF) | 0.968 | 1.000 | 0.984 | 0.984 | 0.226 | 1.000 | 12 ms |
| hybrid + rerank + pruning | 0.968 | 1.000 | 0.984 | 0.988 | **0.623** | 0.968 | ~0.7 s |

How to read this:

- Every mode finds the right chunk within the top 5, so the modes differ only in **ranking**.
- On this small, clean corpus dense retrieval alone ranks best. Each hybrid mode misses one question at rank 1 (BM25 pulls "meal allowance" toward the pricing page; the reranker confuses webhook retries with card-payment retries).
- At 31 questions, one question is ~3 points, so these differences are **not** statistically meaningful. Telling the modes apart needs a larger, harder corpus; the harness is built for that, and the setting is one environment variable away.

What the eval changed in the system:

| change | measured effect |
|---|---|
| Section-aware chunking (split at headings first) | dense hit@1 0.968 → 1.000; one topic per chunk, cleaner citations |
| Rerank only the top 10 fused candidates instead of 20 | latency 1.9 s → 0.8 s with identical scores (checked at both settings) |
| Relevance gate at rerank score −8 | answerable questions all scored ≥ −6 and clearly off-topic ones ≤ −9, so off-topic questions are declined in ~1 s with no LLM call and no answerable question is blocked |
| Context pruning at the same floor | precision@5 0.226 → 0.623; recall@5 1.000 → 0.968 (the two phrases dropped repeat facts that the kept top passage already contains) |

Generation metrics (faithfulness, correctness, abstention, citation precision) need an LLM: run `docchat eval` with any provider below (Ollama works without a key; a larger model such as Gemini gives far more reliable answers than a 1.5B local model).

## Quick start

Requires Python 3.11+. The first run downloads ~200 MB of embedding and reranker models.

```bash
git clone https://github.com/Gagandeep254/docchat-rag.git && cd docchat-rag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env              # then pick an LLM below
docchat ingest data/docs          # index the sample documents
docchat ask "How often are backups taken?"
docchat chat                      # multi-turn chat in the terminal
```

Choose an LLM in `.env`:

| Option | Cost | Setup |
|---|---|---|
| **Gemini** (default) | free tier | `GEMINI_API_KEY=...` from https://aistudio.google.com/apikey |
| **Ollama** | free, offline, private | install [Ollama](https://ollama.com), `ollama pull qwen2.5:1.5b`, then `DOCCHAT_PROVIDER=ollama` and `DOCCHAT_MODEL=qwen2.5:1.5b` |
| Groq | free tier | `DOCCHAT_PROVIDER=groq`, `GROQ_API_KEY=...` |
| Claude | paid | `DOCCHAT_PROVIDER=anthropic`, `ANTHROPIC_API_KEY=...` |

Search, ingestion and the retrieval eval work without any LLM.

Web UI + API:

```bash
make api                          # http://localhost:8000/docs
make ui                           # http://localhost:8501  (talks to the API)
```

On Windows: run `setup.bat` once, then `start.bat`.

With Docker (Qdrant server + API + UI):

```bash
docker compose up --build -d
docker compose exec api docchat ingest data/docs   # index the sample documents into Qdrant
```

UI on http://localhost:8501, API on http://localhost:8000/docs, Qdrant dashboard on http://localhost:6333/dashboard.

> Embedded Qdrant allows one process at a time. Stop the API before running CLI commands against the same `./storage`, or point both at a Qdrant server with `DOCCHAT_QDRANT_URL`.

### Hosting it for free

The live demo runs on Streamlit Community Cloud with a single process. When no API answers at `localhost:8000`, the Streamlit app starts the API inside its own process, so `streamlit run app/streamlit_app.py` is all a host needs (it installs `app/requirements.txt`). I set these secrets on the host:

```toml
DOCCHAT_DEMO_MODE = "true"          # index data/docs on start; uploads and deletes return 403
DOCCHAT_PROVIDER = "gemini"
DOCCHAT_MODEL = "gemini-flash-lite-latest"
GEMINI_API_KEY = "..."
```

Demo mode keeps a public instance read-only, so one visitor can't delete or replace the documents everyone else is asking about.

## REST API

| Method | Path | |
|---|---|---|
| `GET` | `/health` | status, chunk count, provider, vector DB mode |
| `POST` | `/documents` | multipart upload of one or more files (`?force=true` to re-index) |
| `GET` | `/documents` | indexed documents with chunk counts |
| `DELETE` | `/documents/{file name}` | remove a document and its chunks |
| `POST` | `/search` | retrieval only: `{query, top_k, mode, sources}` |
| `POST` | `/chat` | `{question, history, mode, top_k, sources}` → answer, citations, contexts, timings |
| `POST` | `/chat/stream` | same, as Server-Sent Events: `sources` → `token`… → (`replace`) → `done` |

Set `DOCCHAT_API_KEY` to require an `X-API-Key` header on every request.

## Configuration

All settings are environment variables (or `.env`) with the `DOCCHAT_` prefix. See [config.py](src/docchat/config.py) and [.env.example](.env.example). The most useful:

| Variable | Default | |
|---|---|---|
| `DOCCHAT_PROVIDER` | `gemini` | `gemini`, `groq`, `ollama`, `anthropic`, `openrouter`, `openai_compatible` |
| `DOCCHAT_RETRIEVAL_MODE` | `hybrid_rerank` | `dense`, `sparse`, `hybrid`, `hybrid_rerank` |
| `DOCCHAT_TOP_K` / `DOCCHAT_CANDIDATE_K` | `5` / `20` | chunks given to the LLM / candidates per retriever |
| `DOCCHAT_CHUNK_SIZE` / `DOCCHAT_CHUNK_OVERLAP` | `900` / `150` | characters |
| `DOCCHAT_RERANK_CANDIDATES` | `10` | fused candidates re-scored by the cross-encoder |
| `DOCCHAT_MIN_RERANK_SCORE` | `-8.0` | relevance gate and pruning floor; empty disables both |
| `DOCCHAT_QDRANT_URL` | unset | unset = embedded Qdrant in `./storage` |
| `DOCCHAT_JUDGE_MODEL` | same as `MODEL` | use a stronger model as the evaluation judge |

## Project layout

```
src/docchat/
  loaders.py        PDF / DOCX / Markdown / HTML -> text with page numbers
  chunking.py       section-aware recursive chunker with overlap + heading breadcrumbs
  embeddings.py     FastEmbed dense, BM25 sparse, cross-encoder (+ offline test doubles)
  store.py          Qdrant collection with dense + sparse vectors
  ingest.py         idempotent ingestion (content hashing, stale-chunk removal)
  retriever.py      dense / sparse / hybrid (RRF) / hybrid + rerank
  chat.py           query rewrite -> retrieve -> stream answer -> citations -> trace
  prompts.py        versioned prompt templates
  llm.py            provider-agnostic LLM layer (Anthropic SDK + OpenAI-compatible)
  api.py, cli.py    FastAPI service and `docchat` CLI
  evaluation/       golden dataset, retrieval metrics, LLM judge, runner, synthetic cases
app/streamlit_app.py  chat UI, document manager, evaluation dashboard
evals/golden.json     35-case golden set
data/docs/            sample corpus (a fictional SaaS company, "Kestrelbase")
```

## Testing

```bash
pytest -q
```

The suite runs fully offline in seconds: an in-memory Qdrant, deterministic hashing embedders in place of the ONNX models, and a scripted fake LLM. It covers chunking invariants, loaders, idempotent re-ingestion, every retrieval mode, RRF, citation parsing, follow-up rewriting, abstention, the REST API including SSE streaming and API-key auth, the metrics and judge, and the validity of the golden set against the corpus.

## Engineering notes

Running the system against the real stack (not just the offline tests) found and fixed these, each now covered by a regression test:

- **Reset did not reset on Windows.** Dropping an embedded Qdrant collection failed silently while its storage file was open, so old points came back. Reset now deletes the points themselves.
- **Config changes did not re-index.** Files were skipped when their content hash was unchanged, even after changing chunk size or the chunker. The stored fingerprint now covers content + chunker version + chunk settings + embedding models.
- **A 1.5B local model answered "Who is the CEO?" with a bare `[1]`.** Added the output guard, the relevance gate and context pruning above; the same question now gets an explicit "couldn't find it".
- **Chunks straddled sections**, so a refund question cited a chunk labelled "Changing plans". Chunks are now cut at headings first.

## Ideas for next steps

- Semantic caching of frequent questions
- Parent-document retrieval (retrieve small chunks, send their surrounding section)
- OCR for scanned PDFs; table-aware PDF parsing
- Per-user document collections and access control
- OpenTelemetry traces instead of JSON files

## License

MIT. The sample documents describe a fictional company and are included for demonstration only.
