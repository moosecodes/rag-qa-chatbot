"""Command line interface.

    python -m rag_chatbot add FILE [FILE...]   add PDF / Word / Excel files or ZIPs of them
    python -m rag_chatbot remove NAME [NAME...] remove documents from the library
    python -m rag_chatbot list                  list indexed documents
    python -m rag_chatbot ingest [--rebuild]    sync the index with DOCS_DIR
    python -m rag_chatbot chat                  interactive chat with memory
    python -m rag_chatbot ask "question"        one-shot question
    python -m rag_chatbot eval [--set powerbi|papers|adversarial] [--docs DIR] [--no-judge]
                               [--sweep] [--compare-retrieval] [--record-fixture]
                                                run a benchmark (each set has its own index)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import textwrap
from pathlib import Path

from .chat import ChatResult, build_chatbot
from .config import PROJECT_ROOT, get_settings

EVAL_COLLECTION = "eval-benchmark"


def _print_result(res: ChatResult, show_sources: bool = True, show_metrics: bool = False):
    print(f"\nAssistant:\n{textwrap.indent(res.answer, '  ')}\n")
    if res.error:
        print(f"  [error] {res.error}")
    if show_sources and res.sources:
        print("  Sources:")
        for s in res.sources:
            print(f"    [{s.n}] {s.citation}  (similarity {s.similarity:.2f})")
    if show_metrics and res.metrics:
        print("  Metrics: " + ", ".join(f"{k}={v}" for k, v in res.metrics.items()))
    print()


def _store():
    from .llm import LLMClient
    from .vectorstore import VectorStore

    s = get_settings()
    return VectorStore(s, LLMClient(s))


def _library(store):
    from .library import DocumentLibrary

    return DocumentLibrary(store)


def cmd_ingest(args):
    manifest = _store().build(rebuild=args.rebuild)
    print(json.dumps(manifest, indent=2))


def cmd_add(args):
    store = _store()
    store.build(progress=None)  # pick up any files copied into DOCS_DIR by hand
    lib = _library(store)
    failed = False
    for f in args.files:
        path = Path(f)
        if not path.is_file():
            print(f"  {f}: not found", file=sys.stderr)
            failed = True
            continue
        for r in lib.add_path(path, progress=print):
            where = f" (from {r.from_zip})" if r.from_zip else ""
            if r.status == "error":
                failed = True
                print(f"  {r.name}{where}: ERROR {r.message}", file=sys.stderr)
            else:
                print(f"  {r.name}{where}: {r.status}, {r.pages} pages -> {r.chunks} chunks")
    if failed:
        sys.exit(1)


def cmd_remove(args):
    lib = _library(_store())
    missing = [n for n in args.names if not lib.remove(n)]
    for n in args.names:
        print(f"  {n}: {'not in the library' if n in missing else 'removed'}")
    if missing:
        sys.exit(1)


def cmd_list(_args):
    docs = _library(_store()).list()
    if not docs:
        print("No documents. Add some with: python -m rag_chatbot add FILE")
    for d in docs:
        detail = (f"ERROR {d['error']}" if d["error"]
                  else f"{d['pages']} pages, {d['chunks']} chunks")
        print(f"  {d['name']}  ({detail})")


def cmd_ask(args):
    bot = build_chatbot()
    res = bot.ask(args.question)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    else:
        _print_result(res, show_metrics=True)


def cmd_chat(_args):
    bot = build_chatbot()
    history: list[dict] = []
    show_metrics = False
    print("Document assistant. Commands: /reset  /metrics  /quit\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/reset":
            history.clear()
            print("  (conversation cleared)\n")
            continue
        if q == "/metrics":
            show_metrics = not show_metrics
            print(f"  (metrics {'on' if show_metrics else 'off'})\n")
            continue
        res = bot.ask(q, history)
        if res.standalone_question and res.standalone_question != q:
            print(f"  (searched for: {res.standalone_question})")
        _print_result(res, show_metrics=show_metrics)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": res.answer}]


EVAL_SETS = {
    # set -> (default documents folder, collection, what the folder must hold)
    "powerbi": (lambda: os.environ.get("EVAL_DOCS_DIR") or "powerbi_docs", EVAL_COLLECTION,
                "Introducing_Power_BI.pdf"),
    "papers": (lambda: str(get_settings().docs_dir / "demo"), "eval-papers",
               "the four open papers listed in eval/golden_papers.json"),
    # the papers plus the synthetic documents in eval/fixtures/adversarial
    "adversarial": (lambda: str(get_settings().docs_dir / "demo"), "eval-adversarial",
                    "the four open papers listed in eval/golden_papers.json"),
}
ADVERSARIAL_DOCS = PROJECT_ROOT / "eval" / "fixtures" / "adversarial"


def _adversarial_corpus(papers: Path) -> Path:
    """The papers plus the synthetic documents, gathered in one (git-ignored) folder.
    copy2 keeps modification times, so unchanged files aren't re-embedded next run."""
    corpus = PROJECT_ROOT / "eval" / ".corpus" / "adversarial"
    corpus.mkdir(parents=True, exist_ok=True)
    wanted = [*papers.glob("*.pdf"), *ADVERSARIAL_DOCS.glob("*.pdf")]
    for f in wanted:
        target = corpus / f.name
        if not target.exists() or target.stat().st_size != f.stat().st_size:
            shutil.copy2(f, target)
    for stale in set(corpus.glob("*.pdf")) - {corpus / f.name for f in wanted}:
        stale.unlink()
    return corpus


def cmd_eval(args):
    """Each golden set indexes its own documents into its own collection; the
    uploaded-documents index is never touched."""
    from .evaluate import record_retrieval_fixture, run, run_adversarial

    default_docs, collection, needs = EVAL_SETS[args.set]
    docs = Path(args.docs or default_docs())
    docs = docs if docs.is_absolute() else PROJECT_ROOT / docs
    if not any(docs.glob("*.pdf")):
        raise RuntimeError(f"No benchmark PDFs in {docs}. Pass --docs DIR (the folder holding "
                           f"{needs}).")
    if args.set == "adversarial":
        docs = _adversarial_corpus(docs)
    s = get_settings(docs_dir=docs, collection_name=collection)
    bot = build_chatbot(s)
    if args.record_fixture:
        if args.set == "adversarial":
            raise RuntimeError("--record-fixture records a retrieval set (powerbi or papers)")
        record_retrieval_fixture(bot.store, args.set)
        return
    if args.set == "adversarial":
        run_adversarial(bot, use_judge=not args.no_judge)
        return
    run(bot, use_judge=not args.no_judge, sweep=args.sweep,
        compare_retrieval=args.compare_retrieval, benchmark=args.set)


def main(argv=None):
    p = argparse.ArgumentParser(prog="rag_chatbot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("add", help="add documents (PDF, .docx/.doc, .xlsx/.xls, .zip)")
    sp.add_argument("files", nargs="+")
    sp.set_defaults(func=cmd_add)

    sp = sub.add_parser("remove", help="remove documents by name")
    sp.add_argument("names", nargs="+")
    sp.set_defaults(func=cmd_remove)

    sp = sub.add_parser("list", help="list indexed documents")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("ingest", help="sync the vector index with DOCS_DIR")
    sp.add_argument("--rebuild", action="store_true", help="drop and re-embed this collection")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("chat", help="interactive chat")
    sp.set_defaults(func=cmd_chat)

    sp = sub.add_parser("ask", help="ask one question")
    sp.add_argument("question")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_ask)

    sp = sub.add_parser("eval", help="run a benchmark evaluation (golden question set)")
    sp.add_argument("--set", choices=sorted(EVAL_SETS), default="powerbi",
                    help="powerbi: the original one-book benchmark (default); papers: four "
                         "open research papers, questions name their document; adversarial: "
                         "harder and hostile questions over the papers plus synthetic docs")
    sp.add_argument("--docs", default=None,
                    help="folder with the set's PDFs (default: powerbi_docs or $EVAL_DOCS_DIR "
                         "for powerbi, DOCS_DIR/demo for papers)")
    sp.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge scoring")
    sp.add_argument("--sweep", action="store_true", help="also compare chunk sizes")
    sp.add_argument("--compare-retrieval", action="store_true",
                    help="also compare dense / BM25 / hybrid / hybrid + rerank retrieval")
    sp.add_argument("--record-fixture", action="store_true",
                    help="save the index and question embeddings to eval/fixtures so the "
                         "offline retrieval regression test can replay them (no answers)")
    sp.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except RuntimeError as e:  # e.g. missing API key
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
