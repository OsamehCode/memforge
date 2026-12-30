"""memforge — shared persistent memory for AI agents.

One local SQLite file that any agent can plug into: Python library, CLI,
and an MCP server (``memforge-mcp``) for Claude Code, Cursor, Codex, and
other MCP clients. Hybrid recall blends pure-Python TF-IDF with a local
hashing embedder (or your own embedding provider), ranked by relevance,
importance, and recency decay, plus extractive compaction. Standard
library only; no network, no API keys, your data stays in one file you own.
"""

from .embeddings import CallableEmbedder, EmbeddingProvider, HashingEmbedder
from .store import (
    CompactionResult,
    Memory,
    MemoryStore,
    SearchResult,
    extractive_summary,
    normalize_text,
    tokenize,
)

__version__ = "0.2.0"

__all__ = [
    "CallableEmbedder",
    "CompactionResult",
    "EmbeddingProvider",
    "HashingEmbedder",
    "Memory",
    "MemoryStore",
    "SearchResult",
    "__version__",
    "extractive_summary",
    "normalize_text",
    "tokenize",
]
