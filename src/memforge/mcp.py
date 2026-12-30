"""memforge MCP server — shared persistent memory for any MCP client.

Speaks the Model Context Protocol over stdio (newline-delimited JSON-RPC
2.0), standard library only. Point Claude Code, Cursor, Codex, OpenCode, or
any other MCP client at the same database file and they all share one
memory: what one agent learns in a session, the next session — or a
different tool — can recall.

Run it::

    memforge-mcp                      # ~/.memforge/memories.db (WAL on)
    memforge-mcp --db ./memory.db     # project-local memory
    python -m memforge.mcp --db ./memory.db --namespace my-project

``--namespace NAME`` scopes every tool call to memories tagged
``ns:NAME`` (remember adds the tag, recall/list filter by it), so one file
can hold per-project memory without cross-talk. ``MEMFORGE_DB`` sets the
default database path. The server never makes a network call; stdio is the
only transport, and stdout carries protocol messages only (logs, if any,
go to stderr).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, TextIO

from . import __version__
from .store import MemoryStore

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "memforge"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "memory_remember",
        "description": (
            "Store a fact, preference, decision, or lesson in persistent "
            "long-term memory shared across sessions and tools. Re-remembering "
            "the same fact reinforces the existing memory instead of "
            "duplicating it. Use for things worth recalling in a future "
            "session: user preferences, project decisions and their reasons, "
            "gotchas, conventions. Do not store secrets or credentials."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The memory text, self-contained enough to make sense months later.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional labels, e.g. [\"preference\", \"deploy\"].",
                },
                "importance": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.5,
                    "description": "0 = trivia, 1 = critical. Influences recall ranking.",
                },
                "source": {
                    "type": "string",
                    "description": "Which agent/tool/session stored this, e.g. \"claude-code\".",
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "memory_recall",
        "description": (
            "Recall memories relevant to a query, ranked by hybrid "
            "TF-IDF + local embedding relevance, importance, and recency. "
            "Call this at the start of a task to load prior context: user "
            "preferences, past decisions, known gotchas."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to recall about."},
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "default": 5,
                    "description": "Maximum memories to return.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Only memories carrying all of these tags.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_list",
        "description": "List the most recent memories, optionally filtered by tags.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "memory_forget",
        "description": "Permanently delete one memory by id (e.g. it is wrong or outdated).",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "integer", "description": "Memory id."}},
            "required": ["id"],
        },
    },
    {
        "name": "memory_update",
        "description": (
            "Update a memory in place — correct its content, tags, or "
            "importance when a fact changes, instead of storing a "
            "contradicting duplicate."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "content": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "importance": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["id"],
        },
    },
    {
        "name": "memory_compact",
        "description": (
            "Merge low-importance old memories into one summary record to "
            "keep the store bounded. Pass max_memories (compact down to a "
            "cap) or older_than_days (compact low-importance memories older "
            "than that). Originals are archived unless archive=false."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_memories": {"type": "integer", "minimum": 1},
                "older_than_days": {"type": "number", "minimum": 0},
                "archive": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "memory_stats",
        "description": "Memory store statistics: counts, tag histogram, database size.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class McpServer:
    """JSON-RPC 2.0 MCP server bound to one :class:`MemoryStore`."""

    def __init__(self, store: MemoryStore, namespace: Optional[str] = None) -> None:
        self.store = store
        self.namespace = namespace.strip().lower() if namespace else None

    # -- namespace scoping -------------------------------------------------
    def _ns_tag(self) -> Optional[str]:
        return f"ns:{self.namespace}" if self.namespace else None

    def _scoped_tags(self, tags: Optional[Sequence[str]]) -> Optional[list[str]]:
        merged = list(tags or [])
        ns = self._ns_tag()
        if ns and ns not in merged:
            merged.append(ns)
        return merged or None

    # -- tool implementations ----------------------------------------------
    def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "memory_remember":
            tags = self._scoped_tags(args.get("tags"))
            memory = self.store.remember(
                str(args["content"]),
                tags=tags,
                importance=float(args.get("importance", 0.5)),
                source=args.get("source") or "mcp",
            )
            return memory.to_dict()
        if name == "memory_recall":
            results = self.store.recall(
                str(args["query"]),
                k=int(args.get("k", 5)),
                tags=self._scoped_tags(args.get("tags")),
            )
            return [r.to_dict() for r in results]
        if name == "memory_list":
            memories = self.store.list_recent(
                limit=int(args.get("limit", 20)),
                tags=self._scoped_tags(args.get("tags")),
            )
            return [m.to_dict() for m in memories]
        if name == "memory_forget":
            memory_id = int(args["id"])
            return {"id": memory_id, "deleted": self.store.forget(memory_id)}
        if name == "memory_update":
            memory = self.store.update(
                int(args["id"]),
                content=args.get("content"),
                tags=args.get("tags"),
                importance=(
                    float(args["importance"]) if "importance" in args else None
                ),
            )
            return memory.to_dict()
        if name == "memory_compact":
            outcome = self.store.compact(
                max_memories=args.get("max_memories"),
                older_than=args.get("older_than_days"),
                archive=bool(args.get("archive", True)),
            )
            return outcome.to_dict()
        if name == "memory_stats":
            stats = self.store.stats()
            stats["namespace"] = self.namespace
            return stats
        raise KeyError(f"unknown tool: {name}")

    # -- JSON-RPC dispatch ---------------------------------------------------
    def handle(self, message: Any) -> Optional[dict[str, Any]]:
        """Handle one parsed JSON-RPC message; ``None`` means no reply."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return self._error(None, -32600, "Invalid Request")
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return self._error(msg_id, -32602, "Invalid params: expected object")

        # Notifications (no id) never get a reply.
        if msg_id is None:
            return None

        if method == "initialize":
            requested = params.get("protocolVersion")
            return self._result(
                msg_id,
                {
                    "protocolVersion": requested or PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": __version__},
                    "instructions": (
                        "Persistent local memory shared across sessions and "
                        "tools. Recall relevant memories before starting a "
                        "task; remember durable facts, preferences, and "
                        "decisions as you learn them. Never store secrets."
                    ),
                },
            )
        if method == "ping":
            return self._result(msg_id, {})
        if method == "tools/list":
            return self._result(msg_id, {"tools": TOOLS})
        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            if not isinstance(name, str) or not isinstance(args, dict):
                return self._error(msg_id, -32602, "Invalid params: name/arguments")
            if name not in {t["name"] for t in TOOLS}:
                return self._error(msg_id, -32602, f"Unknown tool: {name}")
            try:
                payload = self.call_tool(name, args)
            except (ValueError, KeyError, TypeError) as exc:
                return self._result(
                    msg_id,
                    {
                        "content": [{"type": "text", "text": f"error: {exc}"}],
                        "isError": True,
                    },
                )
            return self._result(
                msg_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(payload, ensure_ascii=False, indent=2),
                        }
                    ],
                    "structuredContent": (
                        payload if isinstance(payload, dict) else {"results": payload}
                    ),
                    "isError": False,
                },
            )
        return self._error(msg_id, -32601, f"Method not found: {method}")

    @staticmethod
    def _result(msg_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": code, "message": message},
        }

    def serve(self, stdin: TextIO, stdout: TextIO) -> int:
        """Serve newline-delimited JSON-RPC until EOF on *stdin*."""
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                response: Optional[dict[str, Any]] = self._error(
                    None, -32700, "Parse error"
                )
            else:
                response = self.handle(message)
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()
        return 0


def default_db_path() -> str:
    """Default shared database: ``$MEMFORGE_DB`` or ``~/.memforge/memories.db``."""
    return os.environ.get("MEMFORGE_DB") or str(
        Path.home() / ".memforge" / "memories.db"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memforge-mcp",
        description="memforge MCP server (stdio): shared persistent memory for AI agents.",
    )
    parser.add_argument(
        "--db",
        default=default_db_path(),
        help="SQLite database path (default: $MEMFORGE_DB or ~/.memforge/memories.db)",
    )
    parser.add_argument(
        "--namespace",
        help="scope all tools to memories tagged ns:<namespace> (per-project memory)",
    )
    parser.add_argument(
        "--no-wal",
        action="store_true",
        help="disable SQLite WAL journal mode (on by default for shared files)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    store = MemoryStore(args.db, wal=not args.no_wal)
    try:
        return McpServer(store, namespace=args.namespace).serve(sys.stdin, sys.stdout)
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
