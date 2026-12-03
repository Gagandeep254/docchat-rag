"""Command line interface: ingest, ask, chat, search, eval."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from docchat.config import PROJECT_ROOT, get_settings
from docchat.llm import LLMError, SetupError, make_llm
from docchat.system import RAGSystem

MODES = ["dense", "sparse", "hybrid", "hybrid_rerank"]


def _system() -> RAGSystem:
    return RAGSystem(get_settings())


def _print_answer(answer) -> None:
    print(answer.answer)
    if answer.citations:
        print("\nSources:")
        for c in answer.citations:
            where = c.source + (f" p.{c.page}" if c.page else "")
            where += f" — {c.section}" if c.section else ""
            print(f"  [{c.number}] {where}")
    t = answer.timings_ms
    print(f"\n({t.get('total_ms', 0):.0f} ms · retrieve {t.get('retrieve_ms', 0):.0f} ms · "
          f"tokens in/out {answer.usage.get('input_tokens', 0)}/"
          f"{answer.usage.get('output_tokens', 0)} · trace {answer.trace_id})")


def cmd_ingest(args) -> int:
    system = _system()
    path = Path(args.path)
    if not path.exists():
        print(f"Not found: {path}", file=sys.stderr)
        return 1
    results = system.ingest_path(path, force=args.force)
    for r in results:
        print(f"{r.status:>9}  {r.source}  ({r.chunks} chunks, {r.seconds}s)")
    print(f"Index now holds {system.store.count()} chunks.")
    return 0


def cmd_docs(args) -> int:
    docs = _system().store.list_documents()
    if not docs:
        print("No documents indexed yet. Run: docchat ingest data/docs")
    for d in docs:
        print(f"{d['source']:<40} {d['chunks']:>4} chunks  {d['title']}")
    return 0


def cmd_delete(args) -> int:
    from docchat.chunking import doc_id_for

    system = _system()
    system.store.delete_document(doc_id_for(args.source))
    print(f"Deleted {args.source}")
    return 0


def cmd_reset(args) -> int:
    _system().store.reset()
    print("Index cleared.")
    return 0


def cmd_search(args) -> int:
    hits = _system().retriever.retrieve(args.query, top_k=args.top_k, mode=args.mode)
    for i, h in enumerate(hits, start=1):
        d = h.to_dict()
        ranks = f"dense#{d['dense_rank']} sparse#{d['sparse_rank']}"
        print(f"{i}. {d['source']}#{d['chunk_index']}  score={d['score']}  ({ranks})")
        print("   " + d["text"][:200].replace("\n", " ") + "…")
    return 0


def cmd_ask(args) -> int:
    answer = _system().chat.ask(args.question, mode=args.mode, top_k=args.top_k)
    if args.json:
        print(json.dumps(answer.to_dict(), indent=2))
    else:
        _print_answer(answer)
    return 0


def cmd_chat(args) -> int:
    chat = _system().chat
    history: list[dict] = []
    print("DocChat — ask about your documents. Empty line or Ctrl+C to quit.\n")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        print("bot> ", end="", flush=True)
        answer = None
        for event in chat.ask_stream(question, history, mode=args.mode):
            if event["type"] == "token":
                print(event["text"], end="", flush=True)
            elif event["type"] == "replace":
                print("\r\033[K" + "bot> " + event["text"], end="", flush=True)
            elif event["type"] == "done":
                answer = event["answer"]
        print()
        if answer and answer.citations:
            print("     " + "  ".join(f"[{c.number}] {c.source}" for c in answer.citations))
        if answer and answer.standalone_question != question:
            print(f"     (searched for: {answer.standalone_question})")
        print()
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": answer.answer if answer else ""}]
    return 0


def cmd_eval(args) -> int:
    from docchat.evaluation import runner
    from docchat.evaluation.dataset import load_cases

    settings = get_settings()
    system = _system()
    if system.store.count() == 0:
        print("Index is empty. Run `docchat ingest data/docs` first.", file=sys.stderr)
        return 1
    cases = load_cases(Path(args.cases))
    if args.limit:
        cases = cases[:args.limit]
    judge = make_llm(settings, judge=True) if args.generate else None
    report = runner.run(system, cases, modes=args.modes, top_k=args.top_k,
                        generate=args.generate, judge=judge, gen_mode=args.gen_mode,
                        progress=lambda msg: print(msg, file=sys.stderr))
    folder = runner.save(report, Path(args.out))
    print(runner.to_markdown(report))
    print(f"Saved to {folder}")
    if report["failures"] and args.fail:
        return 2
    return 0


def cmd_synth(args) -> int:
    from docchat.evaluation.synth import synthesize

    system = _system()
    cases = synthesize(system.llm, system.store, n=args.n, seed=args.seed)
    Path(args.out).write_text(json.dumps(cases, indent=2), encoding="utf-8")
    print(f"Wrote {len(cases)} draft cases to {args.out} — review them before use.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="docchat", description="Chat with your documents (RAG).")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("ingest", help="index a file or folder")
    s.add_argument("path")
    s.add_argument("--force", action="store_true", help="re-index unchanged files")
    s.set_defaults(func=cmd_ingest)

    sub.add_parser("docs", help="list indexed documents").set_defaults(func=cmd_docs)

    s = sub.add_parser("delete", help="remove a document by file name")
    s.add_argument("source")
    s.set_defaults(func=cmd_delete)

    sub.add_parser("reset", help="delete the whole index").set_defaults(func=cmd_reset)

    s = sub.add_parser("search", help="retrieval only (no LLM)")
    s.add_argument("query")
    s.add_argument("--mode", choices=MODES)
    s.add_argument("--top-k", type=int, default=5)
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("ask", help="answer one question")
    s.add_argument("question")
    s.add_argument("--mode", choices=MODES)
    s.add_argument("--top-k", type=int)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("chat", help="interactive multi-turn chat")
    s.add_argument("--mode", choices=MODES)
    s.set_defaults(func=cmd_chat)

    s = sub.add_parser("eval", help="evaluate retrieval and answers on a golden set")
    s.add_argument("--cases", default=str(PROJECT_ROOT / "evals" / "golden.json"))
    s.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    s.add_argument("--gen-mode", choices=MODES, default=get_settings().retrieval_mode)
    s.add_argument("--top-k", type=int, default=get_settings().top_k)
    s.add_argument("--no-generate", dest="generate", action="store_false",
                   help="retrieval metrics only (free, no LLM calls)")
    s.add_argument("--limit", type=int, help="only the first N cases")
    s.add_argument("--out", default=str(PROJECT_ROOT / "evals" / "results"))
    s.add_argument("--fail", action="store_true", help="exit 2 if a quality gate fails")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("synth", help="draft eval cases from your indexed documents")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=str(PROJECT_ROOT / "evals" / "synthetic.json"))
    s.set_defaults(func=cmd_synth)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        return args.func(args)
    except SetupError as e:
        print(f"Setup needed: {e}", file=sys.stderr)
        return 1
    except LLMError as e:
        print(f"LLM error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
