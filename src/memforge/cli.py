"""Command-line interface: ``python -m memforge --db PATH <command>``.

All commands print JSON (except ``demo``, which prints a labeled walkthrough),
so the CLI composes with ``jq`` and with agent tooling. ``--db`` defaults to
``memforge.db`` in the current directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from .store import MemoryStore


def _parse_tags(raw: Optional[str]) -> Optional[list[str]]:
    if not raw:
        return None
    return [tag.strip() for tag in raw.split(",") if tag.strip()]


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _demo() -> int:
    """Run a self-contained demo on an in-memory DB with synthetic memories."""
    print("memforge demo — synthetic data, in-memory database, nothing is saved.")
    print()
    store = MemoryStore(":memory:")
    synthetic = [
        ("User prefers dark themes in every UI they build.", ["preference", "ui"], 0.9),
        ("Deploy the API on Friday after the database migration finishes.", ["work", "deploy"], 0.8),
        ("The staging database password rotates every 90 days.", ["work", "security"], 0.7),
        ("User is learning Rust on weekends for systems programming.", ["learning"], 0.5),
        ("Coffee order: double espresso, no sugar.", ["preference"], 0.3),
        ("Team standup moved to 09:30 on Mondays.", ["work", "schedule"], 0.4),
        ("Old note: the legacy export job ran nightly at midnight.", ["work", "legacy"], 0.2),
        ("Older note: the legacy import job ran weekly on Sundays.", ["work", "legacy"], 0.2),
    ]
    for content, tags, importance in synthetic:
        memory = store.add(content, tags=tags, importance=importance, source="demo-synthetic")
        print(f"  added #{memory.id} [{', '.join(tags)}] importance={importance}: {content}")

    print()
    print('search: "database migration deploy"')
    for result in store.search("database migration deploy", k=3):
        print(
            f"  #{result.memory.id} score={result.score:.3f} "
            f"relevance={result.relevance:.3f} :: {result.memory.content}"
        )

    print()
    print('search with tag filter tags=["preference"], query="user prefers"')
    for result in store.search("user prefers", k=3, tags=["preference"]):
        print(f"  #{result.memory.id} score={result.score:.3f} :: {result.memory.content}")

    print()
    print("compact: max_memories=6 (merges lowest-importance memories into a summary)")
    outcome = store.compact(max_memories=6)
    if outcome.summary is not None:
        print(f"  merged ids {outcome.merged_ids} -> summary #{outcome.summary.id}")
        print(f"  summary: {outcome.summary.content}")

    print()
    print("stats:")
    _print_json(store.stats())
    store.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the memforge CLI."""
    parser = argparse.ArgumentParser(
        prog="memforge",
        description="Persistent local memory for AI agents (SQLite + TF-IDF).",
    )
    parser.add_argument(
        "--db", default="memforge.db", help="SQLite database path (default: memforge.db)"
    )
    parser.add_argument(
        "--wal", action="store_true", help="enable SQLite WAL journal mode"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="store a new memory")
    p_add.add_argument("content", help="memory text")
    p_add.add_argument("--tags", help="comma-separated tags, e.g. work,deploy")
    p_add.add_argument("--importance", type=float, default=0.5, help="0.0-1.0 (default 0.5)")
    p_add.add_argument("--source", help="where this memory came from")

    p_search = sub.add_parser("search", help="recall memories by TF-IDF relevance")
    p_search.add_argument("query", help="search query")
    p_search.add_argument("-k", type=int, default=5, help="max results (default 5)")
    p_search.add_argument("--tags", help="comma-separated tags a result must carry")

    p_list = sub.add_parser("list", help="list most recent memories")
    p_list.add_argument("--limit", type=int, default=20, help="max rows (default 20)")
    p_list.add_argument("--tags", help="comma-separated tags a memory must carry")

    p_show = sub.add_parser("show", help="show one memory by id")
    p_show.add_argument("id", type=int)

    p_delete = sub.add_parser("delete", help="delete one memory by id")
    p_delete.add_argument("id", type=int)

    p_compact = sub.add_parser("compact", help="merge low-importance old memories")
    group = p_compact.add_mutually_exclusive_group(required=True)
    group.add_argument("--max-memories", type=int, help="compact down to this many memories")
    group.add_argument("--older-than-days", type=float, help="compact memories older than N days")
    p_compact.add_argument("--importance-threshold", type=float, default=0.5)
    p_compact.add_argument(
        "--archive", action="store_true", help="archive originals instead of deleting them"
    )

    p_export = sub.add_parser("export", help="export all memories as JSON")
    p_export.add_argument("path", nargs="?", default="-", help="output file, or - for stdout")

    p_import = sub.add_parser("import", help="import memories from a JSON export")
    p_import.add_argument("path", help="JSON file produced by `export`")

    sub.add_parser("stats", help="show counts, tag histogram, and database size")
    p_mcp = sub.add_parser(
        "mcp", help="run the MCP server on stdio (shared memory for MCP clients)"
    )
    p_mcp.add_argument("--namespace", help="scope tools to ns:<namespace> memories")
    sub.add_parser("demo", help="run a synthetic in-memory demo (saves nothing)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _demo()
    if args.command == "mcp":
        from .mcp import McpServer

        store = MemoryStore(args.db, wal=True)
        try:
            return McpServer(store, namespace=args.namespace).serve(sys.stdin, sys.stdout)
        finally:
            store.close()

    store = MemoryStore(args.db, wal=args.wal)
    try:
        if args.command == "add":
            memory = store.add(
                args.content,
                tags=_parse_tags(args.tags),
                importance=args.importance,
                source=args.source,
            )
            _print_json(memory.to_dict())
        elif args.command == "search":
            results = store.search(args.query, k=args.k, tags=_parse_tags(args.tags))
            _print_json([r.to_dict() for r in results])
        elif args.command == "list":
            memories = store.list_recent(limit=args.limit, tags=_parse_tags(args.tags))
            _print_json([m.to_dict() for m in memories])
        elif args.command == "show":
            memory = store.get(args.id)
            if memory is None:
                print(f"no memory with id {args.id}", file=sys.stderr)
                return 1
            _print_json(memory.to_dict())
        elif args.command == "delete":
            deleted = store.delete(args.id)
            _print_json({"id": args.id, "deleted": deleted})
            return 0 if deleted else 1
        elif args.command == "compact":
            outcome = store.compact(
                max_memories=args.max_memories,
                older_than=args.older_than_days,
                importance_threshold=args.importance_threshold,
                archive=args.archive,
            )
            _print_json(outcome.to_dict())
        elif args.command == "export":
            if args.path == "-":
                _print_json(store.export_data())
            else:
                target = store.export_json(args.path)
                _print_json({"exported_to": str(target), "count": store.count(include_archived=True)})
        elif args.command == "import":
            _print_json({"imported": store.import_json(args.path)})
        elif args.command == "stats":
            _print_json(store.stats())
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
