"""Command line: rag init-db | ingest | search | ask | eval | serve | mcp."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .config import get_settings
from .services import build_services


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="create the pgvector extension, tables and indexes")
    ingest = sub.add_parser("ingest", help="index new or changed files in RAG_DOCS_DIR")
    ingest.add_argument("--no-prune", action="store_true", help="keep documents whose files were deleted")

    for name in ("search", "ask"):
        p = sub.add_parser(name, help=f"{name} the knowledge base")
        p.add_argument("query")
        p.add_argument("-k", type=int, default=None)
        p.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")

    ev = sub.add_parser("eval", help="score retrieval (and optionally answers) against a golden set")
    ev.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    ev.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    ev.add_argument("-k", type=int, default=None)
    ev.add_argument("--answers", action="store_true", help="also generate answers with the chat model")
    ev.add_argument("--label", default=None, help="heading for the markdown report")
    ev.add_argument("--json", type=Path, default=None, help="write per-question results to this file")

    serve = sub.add_parser("serve", help="run the REST API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("mcp", help="run the MCP server over stdio")

    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return 0

    services = build_services(settings)
    services.store.init_schema()

    if args.command == "init-db":
        print(f"Schema ready ({settings.embed_dim}-dimension embeddings).")
    elif args.command == "ingest":
        print(json.dumps(services.ingest(prune=not args.no_prune).as_dict(), indent=2))
    elif args.command == "search":
        for hit in services.retriever.search(args.query, args.k or settings.top_k, args.mode):
            where = f"{hit.source} p.{hit.page}" if hit.page else hit.source
            print(f"{hit.score:.4f}  {where}  #{hit.chunk_index}  {'+'.join(hit.retrievers)}")
            print("   ", hit.content[:200].replace("\n", " "))
    elif args.command == "ask":
        result = services.answerer.ask(args.query, args.k or settings.top_k, args.mode)
        print(result.answer)
        for c in result.citations:
            print(f"  [{c.number}] {c.source}" + (f", page {c.page}" if c.page else ""))
    elif args.command == "eval":
        from .evaluation import evaluate, load_golden, to_markdown

        k = args.k or settings.top_k
        summary = evaluate(
            load_golden(args.golden),
            services.retriever,
            k,
            settings.min_similarity,
            args.mode,
            services.answerer if args.answers else None,
        )
        label = args.label or f"{settings.embedding_backend} embeddings, {args.mode} retrieval"
        print(to_markdown(summary, label))
        if args.json:
            args.json.write_text(json.dumps([asdict(r) for r in summary.results], indent=2), encoding="utf-8")
    elif args.command == "mcp":
        from .mcp_server import build_mcp_server

        build_mcp_server(services).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
