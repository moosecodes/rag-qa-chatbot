"""Command line interface.

    python -m rag_chatbot ingest [--rebuild]   build/refresh the vector index
    python -m rag_chatbot chat                 interactive chat with memory
    python -m rag_chatbot ask "question"       one-shot question
    python -m rag_chatbot eval [--no-judge] [--sweep]
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap

from .chat import ChatResult, build_chatbot
from .config import get_settings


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


def cmd_ingest(args):
    from .llm import LLMClient
    from .vectorstore import VectorStore

    s = get_settings()
    store = VectorStore(s, LLMClient(s))
    manifest = store.build(rebuild=args.rebuild)
    print(json.dumps(manifest, indent=2))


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
    print("Power BI documentation assistant. Commands: /reset  /metrics  /quit\n")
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


def cmd_eval(args):
    from .evaluate import run

    bot = build_chatbot()
    run(bot, use_judge=not args.no_judge, sweep=args.sweep)


def main(argv=None):
    p = argparse.ArgumentParser(prog="rag_chatbot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("ingest", help="build the vector index")
    sp.add_argument("--rebuild", action="store_true", help="drop and re-embed this collection")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("chat", help="interactive chat")
    sp.set_defaults(func=cmd_chat)

    sp = sub.add_parser("ask", help="ask one question")
    sp.add_argument("question")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_ask)

    sp = sub.add_parser("eval", help="run the evaluation suite")
    sp.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge scoring")
    sp.add_argument("--sweep", action="store_true", help="also compare chunk sizes")
    sp.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except RuntimeError as e:  # e.g. missing API key
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
