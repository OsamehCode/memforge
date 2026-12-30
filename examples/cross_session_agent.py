"""Cross-session coding-agent memory.

The real pain: a coding agent forgets everything when the session ends —
preferences, decisions, gotchas — and re-asks or re-breaks things next time.

Session 1 stores what it learned. Session 2 is a brand-new process/object
that recalls it from the same SQLite file. In production the two sessions
are usually the same tool (Claude Code today, Claude Code tomorrow) via the
MCP server; here the library API shows the mechanics directly.

Run:  python examples/cross_session_agent.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from memforge import MemoryStore


def session_one(db: Path) -> None:
    print("— Session 1 (Monday): agent learns the project —")
    with MemoryStore(db, wal=True) as memory:
        memory.remember(
            "User prefers dark themes in every UI; never ship a light theme.",
            tags=["preference", "ui"],
            importance=0.9,
            source="claude-code",
        )
        memory.remember(
            "Deploy the API only after the database migration finishes; "
            "deploying first caused the March outage.",
            tags=["deploy", "gotcha"],
            importance=0.95,
            source="claude-code",
        )
        memory.remember(
            "Tests run with `pytest -q`; the integration suite needs Docker.",
            tags=["testing"],
            importance=0.6,
            source="claude-code",
        )
    print("  stored 3 memories, session ends, process exits.")


def session_two(db: Path) -> None:
    print("\n— Session 2 (Thursday): new session, zero context —")
    with MemoryStore(db, wal=True) as memory:
        # The agent recalls before acting, instead of re-asking the user.
        for query in ("UI theme preference", "how to deploy safely"):
            print(f'  recall("{query}"):')
            for result in memory.recall(query, k=2):
                print(f"    [{result.score:.2f}] {result.memory.content}")

        # Re-learning the same fact reinforces it instead of duplicating.
        again = memory.remember(
            "User prefers dark themes in every UI; never ship a light theme.",
            tags=["preference"],
            importance=0.9,
            source="cursor",
        )
        print(f"\n  re-remembered preference -> same memory #{again.id}, "
              f"access_count={again.access_count}, total={memory.count()}")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "agent-memory.db"
        session_one(db)
        session_two(db)


if __name__ == "__main__":
    main()
