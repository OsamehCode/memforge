"""Multi-agent shared memory: different tools, one brain.

Claude Code, Cursor, and a CI bot each keep their own siloed context.
Point them all at one memforge file (via the MCP server, or this API) and
a fact learned by one is recallable by the others. Namespaces (tags like
``ns:project-a``) keep per-project memory from cross-talking; the MCP
server's ``--namespace`` flag does this scoping automatically.

Run:  python examples/multi_agent_shared.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from memforge import MemoryStore


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "shared-memory.db"

        # Agent A (Claude Code) discovers a gotcha while fixing a bug.
        with MemoryStore(db, wal=True) as memory:
            memory.remember(
                "The payments webhook retries for 72h; handlers must be idempotent.",
                tags=["ns:shop-api", "payments", "gotcha"],
                importance=0.9,
                source="claude-code",
            )
            memory.remember(
                "Staging database resets every Sunday night.",
                tags=["ns:shop-api", "staging"],
                importance=0.5,
                source="claude-code",
            )

        # Agent B (Cursor), a different tool on the same machine, recalls it.
        with MemoryStore(db, wal=True) as memory:
            print("Cursor asks: 'webhook handler requirements?'")
            for result in memory.recall(
                "webhook handler requirements", k=3, tags=["ns:shop-api"]
            ):
                print(f"  [{result.score:.2f}] ({result.memory.source}) "
                      f"{result.memory.content}")

            # Namespace isolation: another project's memories stay separate.
            memory.remember(
                "Blog deploys on push to main via GitHub Pages.",
                tags=["ns:blog", "deploy"],
                importance=0.6,
                source="ci-bot",
            )
            shop = memory.list_recent(tags=["ns:shop-api"])
            blog = memory.list_recent(tags=["ns:blog"])
            print(f"\nnamespace ns:shop-api -> {len(shop)} memories")
            print(f"namespace ns:blog     -> {len(blog)} memories")
            print("stats:", memory.stats()["tags"])


if __name__ == "__main__":
    main()
