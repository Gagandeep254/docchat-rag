"""Streamlit front end. Talks to the DocChat REST API (start it first: `make api`)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import streamlit as st

API_URL = os.environ.get("DOCCHAT_API_URL", "http://localhost:8000").rstrip("/")
HEADERS = {"X-API-Key": os.environ["DOCCHAT_API_KEY"]} if os.environ.get("DOCCHAT_API_KEY") \
    else {}
RESULTS = Path(__file__).resolve().parents[1] / "evals" / "results" / "latest.json"
MODES = ["hybrid_rerank", "hybrid", "dense", "sparse"]

st.set_page_config(page_title="DocChat", page_icon="📚", layout="wide")


def api(method: str, path: str, **kwargs):
    r = httpx.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=300, **kwargs)
    r.raise_for_status()
    return r.json()


try:
    health = api("GET", "/health")
except httpx.HTTPError:
    st.error(f"Cannot reach the DocChat API at {API_URL}. Start it with `make api` "
             "(or `uvicorn docchat.api:app`).")
    st.stop()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📚 DocChat")
    st.caption(f"{health['chunks']} chunks · {health['vector_db']} · LLM: {health['provider']}")
    if not health["llm_ready"]:
        st.warning("LLM key not configured — search works, chat does not. See `.env.example`.")
    mode = st.selectbox("Retrieval mode", MODES,
                        index=MODES.index(health.get("retrieval_mode", "hybrid_rerank")))
    top_k = st.slider("Chunks given to the LLM (top-k)", 1, 10, 5)
    docs = api("GET", "/documents")
    scope = st.multiselect("Limit to documents", [d["source"] for d in docs],
                           help="Empty = search everything")
    if st.button("Clear conversation"):
        st.session_state.messages = []

chat_tab, docs_tab, eval_tab = st.tabs(["💬 Chat", "📄 Documents", "📊 Evaluation"])


def render_sources(answer: dict) -> None:
    cited = {c["number"] for c in answer.get("citations", [])}
    with st.expander(f"Sources ({len(cited)} cited, {len(answer['contexts'])} retrieved)"):
        if answer["standalone_question"] != answer["question"]:
            st.caption(f"Searched for: *{answer['standalone_question']}*")
        for i, c in enumerate(answer["contexts"], start=1):
            mark = "✅" if i in cited else "▫️"
            where = c["source"] + (f" · p.{c['page']}" if c["page"] else "")
            where += f" · {c['section']}" if c["section"] else ""
            st.markdown(f"{mark} **[{i}] {where}** — score `{c['score']}` "
                        f"(dense #{c['dense_rank']}, bm25 #{c['sparse_rank']})")
            st.text(c["text"][:700])
        t = answer["timings_ms"]
        st.caption(f"⏱ {t.get('total_ms', 0):.0f} ms total · retrieval "
                   f"{t.get('retrieve_ms', 0):.0f} ms · trace `{answer['trace_id']}`")


def stream_answer(payload: dict, holder: dict):
    with httpx.stream("POST", f"{API_URL}/chat/stream", json=payload, headers=HEADERS,
                      timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if event["type"] == "token":
                yield event["text"]
            elif event["type"] == "replace":
                holder["replace"] = event["text"]
            elif event["type"] == "done":
                holder["answer"] = event["answer"]
            elif event["type"] == "error":
                holder["error"] = event["error"]


# ---------------------------------------------------------------- chat
with chat_tab:
    st.session_state.setdefault("messages", [])
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("answer"):
                render_sources(m["answer"])

    if not docs:
        st.info("No documents yet — upload some in the **Documents** tab.")
    if question := st.chat_input("Ask a question about your documents"):
        history = [{"role": m["role"], "content": m["content"]}
                   for m in st.session_state.messages]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            holder: dict = {}
            payload = {"question": question, "history": history, "mode": mode,
                       "top_k": top_k, "sources": scope or None}
            placeholder = st.empty()
            try:
                with placeholder.container():
                    text = st.write_stream(stream_answer(payload, holder))
            except httpx.HTTPStatusError as e:
                text, holder["error"] = "", e.response.text
            if holder.get("replace"):  # streamed text was unusable; show the final answer
                text = holder["replace"]
                placeholder.markdown(text)
            if holder.get("error"):
                st.error(holder["error"])
            if holder.get("answer"):
                render_sources(holder["answer"])
        st.session_state.messages.append({"role": "assistant", "content": text or "",
                                          "answer": holder.get("answer")})

# ---------------------------------------------------------------- documents
with docs_tab:
    uploads = st.file_uploader("Upload PDF, DOCX, Markdown, TXT or HTML",
                               type=["pdf", "docx", "md", "txt", "html", "htm"],
                               accept_multiple_files=True)
    if uploads and st.button(f"Index {len(uploads)} file(s)", type="primary"):
        with st.spinner("Parsing, chunking and embedding…"):
            files = [("files", (u.name, u.getvalue())) for u in uploads]
            for r in api("POST", "/documents", files=files):
                (st.success if r["status"] in {"indexed", "updated", "unchanged"}
                 else st.error)(f"{r['source']}: {r['status']} "
                                f"{r.get('chunks', '')} {r.get('error', '')}")
        st.rerun()
    if docs:
        st.dataframe([{k: d[k] for k in ("source", "title", "chunks", "pages")} for d in docs],
                     use_container_width=True, hide_index=True)
        target = st.selectbox("Delete a document", [""] + [d["source"] for d in docs])
        if target and st.button(f"Delete {target}"):
            api("DELETE", f"/documents/{target}")
            st.rerun()

# ---------------------------------------------------------------- evaluation
with eval_tab:
    if not RESULTS.exists():
        st.info("No evaluation results yet. Run `docchat eval` (or `make eval`).")
    else:
        report = json.loads(RESULTS.read_text(encoding="utf-8"))
        st.caption(f"Run {report['timestamp']} · {report['n_cases']} cases · "
                   f"top_k={report['top_k']}")
        st.subheader("Retrieval — mode comparison")
        st.dataframe([{"mode": m, **{k: v for k, v in r["metrics"].items()}}
                      for m, r in report["retrieval"].items()],
                     use_container_width=True, hide_index=True)
        if gen := report.get("generation"):
            st.subheader(f"Answer quality (`{gen['mode']}`)")
            cols = st.columns(5)
            for col, key in zip(cols, ["faithfulness", "relevance", "correctness",
                                       "abstention_accuracy", "citation_rate"], strict=True):
                v = gen["metrics"].get(key)
                col.metric(key.replace("_", " "), "–" if v is None else f"{v:.0%}")
            st.dataframe([{k: c.get(k) for k in ("id", "answerable", "abstained",
                                                 "faithfulness", "correctness",
                                                 "judge_reasoning")}
                          for c in gen["cases"]], use_container_width=True, hide_index=True)
        if report["failures"]:
            st.error("Quality gate failed: " + "; ".join(report["failures"]))
        else:
            st.success("Quality gate passed")
