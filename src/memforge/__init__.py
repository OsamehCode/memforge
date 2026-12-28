"""memforge — persistent memory layer for AI agents.

Local SQLite storage, pure-Python TF-IDF recall ranked by relevance,
importance, and recency decay, plus extractive compaction. Standard library
only; no network, no API keys, your data stays in one file you own.
"""

from .store import (
    CompactionResult,
    Memory,
    MemoryStore,
    SearchResult,
    extractive_summary,
    tokenize,
)

__version__ = "0.1.0"

__all__ = [
    "CompactionResult",
    "Memory",
    "MemoryStore",
    "SearchResult",
    "__version__",
    "extractive_summary",
    "tokenize",
]
