"""SQLite-backed persistent memory store with hybrid local recall.

Recall blends pure-Python TF-IDF (word unigrams + bigrams, Persian/Arabic
orthographic normalization) with a pluggable embedding provider — by
default a local, dependency-free hashing embedder. Everything uses only
the Python standard library. A memory database is a single local SQLite
file (or ``:memory:``); no network call is ever made by memforge itself.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Union

from .embeddings import EmbeddingProvider, HashingEmbedder, cosine
from .text import STOPWORDS, features, normalize_text, tokenize

__all__ = [
    "CompactionResult",
    "Memory",
    "MemoryStore",
    "STOPWORDS",
    "SearchResult",
    "extractive_summary",
    "normalize_text",
    "tokenize",
]

_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")

Summarizer = Callable[[Sequence[str]], str]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _to_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_dt(value: Union[str, datetime]) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def extractive_summary(texts: Sequence[str], max_sentences: int = 5) -> str:
    """Summarize *texts* extractively: keep the highest TF-IDF sentences.

    Sentences are scored by the summed TF-IDF weight of their terms across
    the input corpus, then emitted in their original order. No model, no
    network — the summary is verbatim sentences from the source memories.
    """
    sentences: list[str] = []
    for text in texts:
        for match in _SENTENCE_RE.findall(text):
            sentence = match.strip()
            if sentence:
                sentences.append(sentence)
    if not sentences:
        return ""
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    tokenized = [tokenize(s) for s in sentences]
    doc_freq: Counter[str] = Counter()
    for tokens in tokenized:
        doc_freq.update(set(tokens))
    n_docs = len(sentences)

    def idf(term: str) -> float:
        return math.log((1 + n_docs) / (1 + doc_freq[term])) + 1.0

    scores = [
        sum(idf(tok) for tok in tokens) / math.sqrt(len(tokens)) if tokens else 0.0
        for tokens in tokenized
    ]
    top = sorted(range(n_docs), key=lambda i: scores[i], reverse=True)[:max_sentences]
    return " ".join(sentences[i] for i in sorted(top))


@dataclass
class Memory:
    """One stored memory record."""

    id: int
    content: str
    tags: list[str] = field(default_factory=list)
    importance: float = 0.5
    created_at: str = ""
    updated_at: str = ""
    access_count: int = 0
    last_accessed: Optional[str] = None
    source: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of this memory."""
        return asdict(self)


@dataclass
class SearchResult:
    """A memory plus the scores that ranked it (see README for the formula)."""

    memory: Memory
    score: float
    relevance: float
    recency: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict including the memory and scores."""
        data = self.memory.to_dict()
        data["score"] = round(self.score, 6)
        data["relevance"] = round(self.relevance, 6)
        data["recency"] = round(self.recency, 6)
        return data


@dataclass
class CompactionResult:
    """Outcome of :meth:`MemoryStore.compact`."""

    summary: Optional[Memory]
    merged_ids: list[int]
    archived: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of the compaction outcome."""
        return {
            "summary": self.summary.to_dict() if self.summary else None,
            "merged_ids": self.merged_ids,
            "archived": self.archived,
            "merged_count": len(self.merged_ids),
        }


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    content       TEXT    NOT NULL,
    tags          TEXT    NOT NULL DEFAULT '[]',
    importance    REAL    NOT NULL DEFAULT 0.5 CHECK (importance >= 0 AND importance <= 1),
    created_at    TEXT    NOT NULL,
    updated_at    TEXT    NOT NULL,
    access_count  INTEGER NOT NULL DEFAULT 0,
    last_accessed TEXT,
    source        TEXT,
    metadata      TEXT    NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories (importance DESC);
"""


class MemoryStore:
    """Persistent memory layer for an AI agent, backed by one SQLite file.

    Args:
        db_path: Path to the SQLite file, or ``":memory:"`` for an ephemeral
            store. Parent directories are created for file paths.
        wal: Enable SQLite WAL journal mode (file databases only). WAL lets
            readers proceed while a writer holds the database, which helps
            when an agent process and a CLI share one file.
        relevance_weight: Weight of TF-IDF relevance in the search score.
        importance_weight: Weight of the stored importance value.
        recency_weight: Weight of the recency-decay term.
        recency_half_life_days: Age at which the recency term halves.
        embedder: Embedding provider for the hybrid half of relevance.
            ``None`` (default) uses the local :class:`HashingEmbedder`;
            pass ``False`` for pure TF-IDF, or your own provider (see
            ``memforge.embeddings``) for true semantic recall.
        hybrid_weight: Share of relevance from embedding cosine vs TF-IDF
            (default 0.30, i.e. relevance = 0.70·tfidf + 0.30·embedding).

    Search score (weights are normalized to sum to 1)::

        recency = 0.5 ** (age_days / recency_half_life_days)
        score   = w_rel * relevance + w_imp * importance + w_rec * recency

    with defaults ``w_rel=0.70, w_imp=0.20, w_rec=0.10`` and a 30-day
    half-life. ``relevance`` is TF-IDF cosine similarity in ``[0, 1]``.
    """

    def __init__(
        self,
        db_path: Union[str, Path] = ":memory:",
        *,
        wal: bool = False,
        relevance_weight: float = 0.70,
        importance_weight: float = 0.20,
        recency_weight: float = 0.10,
        recency_half_life_days: float = 30.0,
        embedder: Union[EmbeddingProvider, bool, None] = None,
        hybrid_weight: float = 0.30,
    ) -> None:
        weights = (relevance_weight, importance_weight, recency_weight)
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("search weights must be non-negative and not all zero")
        if recency_half_life_days <= 0:
            raise ValueError("recency_half_life_days must be positive")
        if not 0.0 <= hybrid_weight <= 1.0:
            raise ValueError("hybrid_weight must be between 0 and 1")
        if embedder is None:
            self.embedder: Optional[EmbeddingProvider] = HashingEmbedder()
        elif embedder is False:
            self.embedder = None
        elif hasattr(embedder, "embed"):
            self.embedder = embedder  # type: ignore[assignment]
        else:
            raise TypeError("embedder must be None, False, or an EmbeddingProvider")
        self.hybrid_weight = float(hybrid_weight) if self.embedder else 0.0
        total = sum(weights)
        self._weights = tuple(w / total for w in weights)
        self.recency_half_life_days = float(recency_half_life_days)
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        # Several agent processes may share one file (that is the point);
        # wait for a writer instead of failing with "database is locked".
        self._conn.execute("PRAGMA busy_timeout = 10000")
        if wal and self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _validate(content: str, importance: float) -> None:
        if not content or not content.strip():
            raise ValueError("content must be a non-empty string")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be between 0 and 1")

    @staticmethod
    def _normalize_tags(tags: Optional[Iterable[str]]) -> list[str]:
        seen: list[str] = []
        for tag in tags or []:
            cleaned = str(tag).strip().lower()
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
        return seen

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        return Memory(
            id=row["id"],
            content=row["content"],
            tags=json.loads(row["tags"]),
            importance=row["importance"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            access_count=row["access_count"],
            last_accessed=row["last_accessed"],
            source=row["source"],
            metadata=json.loads(row["metadata"]),
        )

    def _fetch_all(self, include_archived: bool = False) -> list[Memory]:
        rows = self._conn.execute(
            "SELECT * FROM memories ORDER BY created_at DESC, id DESC"
        ).fetchall()
        memories = [self._row_to_memory(r) for r in rows]
        if not include_archived:
            memories = [m for m in memories if not m.metadata.get("archived")]
        return memories

    def _touch(self, memories: Sequence[Memory], now: datetime) -> None:
        """Record an access for each memory, in the DB and on the objects."""
        stamp = _to_iso(now)
        self._conn.executemany(
            "UPDATE memories SET access_count = access_count + 1, "
            "last_accessed = ? WHERE id = ?",
            [(stamp, m.id) for m in memories],
        )
        self._conn.commit()
        for memory in memories:
            memory.access_count += 1
            memory.last_accessed = stamp

    # -- CRUD --------------------------------------------------------------
    def add(
        self,
        content: str,
        tags: Optional[Iterable[str]] = None,
        importance: float = 0.5,
        source: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        created_at: Optional[Union[str, datetime]] = None,
        dedupe: bool = False,
    ) -> Memory:
        """Store a new memory and return it (with its assigned ``id``).

        ``created_at`` is mainly for imports/tests that need a known age;
        normally it is set to the current UTC time.

        With ``dedupe=True``, if a memory with the same normalized content
        already exists it is reinforced instead of duplicated: importance
        becomes the max of old/new, tags are unioned, the access is
        recorded, and the existing record is returned. Agents re-learn the
        same fact every session; dedupe keeps one copy that grows stronger.
        """
        self._validate(content, importance)
        if dedupe:
            existing = self._find_duplicate(content)
            if existing is not None:
                merged_tags = sorted(set(existing.tags) | set(self._normalize_tags(tags)))
                updated = self.update(
                    existing.id,
                    tags=merged_tags,
                    importance=max(existing.importance, float(importance)),
                )
                self._touch([updated], _utcnow())
                return updated
        now = _parse_dt(created_at) if created_at is not None else _utcnow()
        stamp = _to_iso(now)
        cursor = self._conn.execute(
            "INSERT INTO memories (content, tags, importance, created_at, "
            "updated_at, source, metadata) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                content.strip(),
                json.dumps(self._normalize_tags(tags)),
                float(importance),
                stamp,
                stamp,
                source,
                json.dumps(metadata or {}),
            ),
        )
        self._conn.commit()
        memory = self.get(int(cursor.lastrowid))
        assert memory is not None  # just inserted
        return memory

    def get(self, memory_id: int, *, touch: bool = False) -> Optional[Memory]:
        """Return the memory with *memory_id*, or ``None`` if absent.

        With ``touch=True`` the access is recorded (count + timestamp).
        """
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        memory = self._row_to_memory(row)
        if touch:
            self._touch([memory], _utcnow())
        return memory

    def update(
        self,
        memory_id: int,
        *,
        content: Optional[str] = None,
        tags: Optional[Iterable[str]] = None,
        importance: Optional[float] = None,
        source: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Memory:
        """Update selected fields of a memory; raises ``KeyError`` if absent.

        ``metadata``, when given, replaces the stored metadata dict.
        """
        existing = self.get(memory_id)
        if existing is None:
            raise KeyError(f"no memory with id {memory_id}")
        new_content = existing.content if content is None else content.strip()
        new_importance = existing.importance if importance is None else importance
        self._validate(new_content, new_importance)
        self._conn.execute(
            "UPDATE memories SET content = ?, tags = ?, importance = ?, "
            "source = ?, metadata = ?, updated_at = ? WHERE id = ?",
            (
                new_content,
                json.dumps(
                    existing.tags if tags is None else self._normalize_tags(tags)
                ),
                float(new_importance),
                existing.source if source is None else source,
                json.dumps(existing.metadata if metadata is None else metadata),
                _to_iso(_utcnow()),
                memory_id,
            ),
        )
        self._conn.commit()
        updated = self.get(memory_id)
        assert updated is not None
        return updated

    def delete(self, memory_id: int) -> bool:
        """Delete a memory. Returns ``True`` if a row was removed."""
        cursor = self._conn.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def _find_duplicate(self, content: str) -> Optional[Memory]:
        target = " ".join(normalize_text(content).split())
        for memory in self._fetch_all():
            if " ".join(normalize_text(memory.content).split()) == target:
                return memory
        return None

    # Agent-facing aliases: the verbs agents actually use.
    def remember(self, content: str, **kwargs: Any) -> Memory:
        """Alias for :meth:`add` with ``dedupe=True`` by default."""
        kwargs.setdefault("dedupe", True)
        return self.add(content, **kwargs)

    def forget(self, memory_id: int) -> bool:
        """Alias for :meth:`delete`."""
        return self.delete(memory_id)

    def list_recent(
        self,
        limit: int = 20,
        tags: Optional[Iterable[str]] = None,
        *,
        include_archived: bool = False,
    ) -> list[Memory]:
        """Return the most recent memories, optionally filtered by tags.

        Tag filtering is conjunctive: a memory must carry every given tag.
        Does not count as an access (no touch).
        """
        if limit <= 0:
            raise ValueError("limit must be positive")
        wanted = set(self._normalize_tags(tags))
        memories = self._fetch_all(include_archived=include_archived)
        if wanted:
            memories = [m for m in memories if wanted.issubset(m.tags)]
        return memories[:limit]

    def count(self, *, include_archived: bool = False) -> int:
        """Return how many memories are stored (archived excluded by default)."""
        return len(self._fetch_all(include_archived=include_archived))

    # -- search ------------------------------------------------------------
    def search(
        self,
        query: str,
        k: int = 5,
        tags: Optional[Iterable[str]] = None,
        *,
        touch: bool = True,
        now: Optional[Union[str, datetime]] = None,
        include_archived: bool = False,
    ) -> list[SearchResult]:
        """Recall the *k* best memories for *query*.

        Relevance is hybrid: TF-IDF cosine similarity (word unigrams +
        bigrams over content plus tags, tag tokens counting twice) blended
        with embedding cosine from the configured provider — by default the
        local hashing embedder, which adds typo/morphology robustness. The
        final score blends relevance, importance, and recency decay — see
        the class docstring.

        Memories with no lexical match and only weak embedding similarity
        are excluded when the query has usable tokens, so importance alone
        never surfaces an unrelated memory. An empty/stopword-only query
        ranks purely by importance + recency.

        Returned memories are touched (access count/timestamp) unless
        ``touch=False``. ``now`` pins the clock, mainly for tests.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        wanted = set(self._normalize_tags(tags))
        memories = self._fetch_all(include_archived=include_archived)
        if wanted:
            memories = [m for m in memories if wanted.issubset(m.tags)]
        if not memories:
            return []

        moment = _parse_dt(now) if now is not None else _utcnow()
        query_tokens = tokenize(query)
        tfidf_scores = self._tfidf_relevance(query_tokens, memories)
        embedding_scores = self._embedding_relevance(query, memories)
        w_rel, w_imp, w_rec = self._weights
        hw = self.hybrid_weight

        results: list[SearchResult] = []
        for memory, tfidf, embedding in zip(memories, tfidf_scores, embedding_scores):
            relevance = (1.0 - hw) * tfidf + hw * max(0.0, embedding)
            if query_tokens and tfidf <= 0.0 and embedding < 0.15:
                continue
            age_days = max(
                0.0, (moment - _parse_dt(memory.created_at)).total_seconds() / 86400
            )
            recency = 0.5 ** (age_days / self.recency_half_life_days)
            score = w_rel * relevance + w_imp * memory.importance + w_rec * recency
            results.append(
                SearchResult(memory=memory, score=score, relevance=relevance, recency=recency)
            )
        results.sort(key=lambda r: (r.score, r.memory.id), reverse=True)
        top = results[:k]
        if touch and top:
            self._touch([r.memory for r in top], moment)
        return top

    @staticmethod
    def _tfidf_relevance(
        query_tokens: list[str], memories: Sequence[Memory]
    ) -> list[float]:
        """TF-IDF cosine similarity of the query against each memory."""
        if not query_tokens:
            return [0.0] * len(memories)
        doc_tokens: list[list[str]] = []
        for memory in memories:
            tag_tokens: list[str] = []
            for tag in memory.tags:
                tag_tokens.extend(tokenize(tag))
            # Tag tokens count twice: tags are deliberate labels. Word
            # bigrams add a phrase-match signal on top of unigrams.
            doc_tokens.append(features(tokenize(memory.content)) + tag_tokens * 2)

        doc_freq: Counter[str] = Counter()
        for tokens in doc_tokens:
            doc_freq.update(set(tokens))
        n_docs = len(memories)

        def idf(term: str) -> float:
            return math.log((1 + n_docs) / (1 + doc_freq.get(term, 0))) + 1.0

        def vector(tokens: list[str]) -> dict[str, float]:
            counts = Counter(tokens)
            return {
                term: (1.0 + math.log(count)) * idf(term)
                for term, count in counts.items()
            }

        query_vec = vector(features(query_tokens))
        query_norm = math.sqrt(sum(v * v for v in query_vec.values()))
        relevances: list[float] = []
        for tokens in doc_tokens:
            doc_vec = vector(tokens)
            doc_norm = math.sqrt(sum(v * v for v in doc_vec.values()))
            if query_norm == 0.0 or doc_norm == 0.0:
                relevances.append(0.0)
                continue
            dot = sum(
                weight * doc_vec.get(term, 0.0) for term, weight in query_vec.items()
            )
            relevances.append(dot / (query_norm * doc_norm))
        return relevances

    def _embedding_relevance(
        self, query: str, memories: Sequence[Memory]
    ) -> list[float]:
        """Embedding cosine of the query against each memory (0s if disabled)."""
        if self.embedder is None or not query.strip():
            return [0.0] * len(memories)
        texts = [query] + [
            memory.content + (" " + " ".join(memory.tags) if memory.tags else "")
            for memory in memories
        ]
        vectors = self.embedder.embed(texts)
        query_vec, doc_vecs = vectors[0], vectors[1:]
        return [cosine(query_vec, vec) for vec in doc_vecs]

    def recall(self, query: str, **kwargs: Any) -> list[SearchResult]:
        """Alias for :meth:`search` — the verb agents actually use."""
        return self.search(query, **kwargs)

    # -- compaction --------------------------------------------------------
    def compact(
        self,
        max_memories: Optional[int] = None,
        older_than: Optional[Union[datetime, timedelta, float]] = None,
        *,
        importance_threshold: float = 0.5,
        archive: bool = False,
        summarizer: Optional[Summarizer] = None,
        max_sentences: int = 5,
    ) -> CompactionResult:
        """Merge low-importance old memories into one summary record.

        Exactly one trigger is required:

        - ``max_memories``: if the active count exceeds it, merge enough of
          the lowest-importance, oldest memories that the count (including
          the new summary) fits the cap.
        - ``older_than``: merge low-importance memories older than a cutoff —
          a ``datetime``, a ``timedelta`` ago, or a number of days ago.

        "Low-importance" means ``importance <= importance_threshold``; in
        ``max_memories`` mode the selection only reaches above the threshold
        if that is the only way to satisfy the cap. Summary records are
        never re-compacted. Fewer than two candidates is a no-op.

        Originals are deleted, or with ``archive=True`` kept but flagged
        ``metadata["archived"] = True`` and excluded from search/list/count.

        ``summarizer`` is a pluggable callable ``(texts) -> str`` — plug in
        an LLM call here if you want abstractive summaries. The default is
        the local extractive summarizer (top sentences by TF-IDF).
        """
        if (max_memories is None) == (older_than is None):
            raise ValueError("pass exactly one of max_memories or older_than")
        if not 0.0 <= importance_threshold <= 1.0:
            raise ValueError("importance_threshold must be between 0 and 1")

        memories = [
            m for m in self._fetch_all() if "summary" not in m.tags
        ]
        # Oldest + least important first: the natural compaction order.
        memories.sort(key=lambda m: (m.importance, m.created_at, m.id))

        if max_memories is not None:
            if max_memories < 1:
                raise ValueError("max_memories must be at least 1")
            active = self.count()
            if active <= max_memories:
                return CompactionResult(summary=None, merged_ids=[], archived=archive)
            # Merging n originals into 1 summary removes n-1 from the count.
            needed = active - max_memories + 1
            low = [m for m in memories if m.importance <= importance_threshold]
            candidates = low[:needed]
            if len(candidates) < needed:  # cap wins over the threshold
                rest = [m for m in memories if m not in candidates]
                candidates += rest[: needed - len(candidates)]
        else:
            assert older_than is not None
            if isinstance(older_than, timedelta):
                cutoff = _utcnow() - older_than
            elif isinstance(older_than, (int, float)):
                cutoff = _utcnow() - timedelta(days=float(older_than))
            else:
                cutoff = _parse_dt(older_than)
            candidates = [
                m
                for m in memories
                if m.importance <= importance_threshold
                and _parse_dt(m.created_at) < cutoff
            ]

        if len(candidates) < 2:
            return CompactionResult(summary=None, merged_ids=[], archived=archive)

        texts = [m.content for m in candidates]
        summary_text = (
            summarizer(texts)
            if summarizer is not None
            else extractive_summary(texts, max_sentences=max_sentences)
        )
        if not summary_text or not summary_text.strip():
            raise ValueError("summarizer returned empty text; nothing compacted")

        merged_ids = [m.id for m in candidates]
        tags = sorted({tag for m in candidates for tag in m.tags} | {"summary", "compacted"})
        summary = self.add(
            summary_text.strip(),
            tags=tags,
            importance=max(m.importance for m in candidates),
            source="compaction",
            metadata={"compacted_from": merged_ids, "original_count": len(merged_ids)},
        )
        if archive:
            for memory in candidates:
                meta = dict(memory.metadata)
                meta["archived"] = True
                meta["compacted_into"] = summary.id
                self._conn.execute(
                    "UPDATE memories SET metadata = ? WHERE id = ?",
                    (json.dumps(meta), memory.id),
                )
            self._conn.commit()
        else:
            self._conn.executemany(
                "DELETE FROM memories WHERE id = ?", [(mid,) for mid in merged_ids]
            )
            self._conn.commit()
        return CompactionResult(summary=summary, merged_ids=merged_ids, archived=archive)

    # -- export / import / stats -------------------------------------------
    def export_data(self) -> dict[str, Any]:
        """Return all memories (including archived) as a JSON-ready dict."""
        memories = self._fetch_all(include_archived=True)
        memories.sort(key=lambda m: m.id)
        return {
            "format": "memforge",
            "version": 1,
            "exported_at": _to_iso(_utcnow()),
            "memories": [m.to_dict() for m in memories],
        }

    def export_json(self, path: Union[str, Path]) -> Path:
        """Write :meth:`export_data` to *path* as JSON; returns the path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.export_data(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    def import_data(self, data: Union[dict[str, Any], list[Any]]) -> int:
        """Import memories from an export dict (or a bare list); returns count.

        Ids, timestamps, and access counters are preserved when the id is
        free in this database; on conflict the record gets a fresh id, so
        importing into a non-empty store never overwrites anything.
        """
        records = data.get("memories", []) if isinstance(data, dict) else data
        imported = 0
        for record in records:
            content = str(record["content"])
            importance = float(record.get("importance", 0.5))
            self._validate(content, importance)
            created = record.get("created_at") or _to_iso(_utcnow())
            updated = record.get("updated_at") or created
            values = (
                content.strip(),
                json.dumps(self._normalize_tags(record.get("tags"))),
                importance,
                _to_iso(_parse_dt(created)),
                _to_iso(_parse_dt(updated)),
                int(record.get("access_count", 0)),
                record.get("last_accessed"),
                record.get("source"),
                json.dumps(record.get("metadata") or {}),
            )
            record_id = record.get("id")
            if record_id is not None and self.get(int(record_id)) is None:
                self._conn.execute(
                    "INSERT INTO memories (id, content, tags, importance, "
                    "created_at, updated_at, access_count, last_accessed, "
                    "source, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (int(record_id), *values),
                )
            else:
                self._conn.execute(
                    "INSERT INTO memories (content, tags, importance, "
                    "created_at, updated_at, access_count, last_accessed, "
                    "source, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    values,
                )
            imported += 1
        self._conn.commit()
        return imported

    def import_json(self, path: Union[str, Path]) -> int:
        """Import memories from a JSON export file; returns the count."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return self.import_data(data)

    def stats(self) -> dict[str, Any]:
        """Return store statistics: counts, tag histogram, and DB size."""
        memories = self._fetch_all(include_archived=True)
        active = [m for m in memories if not m.metadata.get("archived")]
        histogram: Counter[str] = Counter()
        for memory in active:
            histogram.update(memory.tags)
        if self.db_path == ":memory:":
            page_count = self._conn.execute("PRAGMA page_count").fetchone()[0]
            page_size = self._conn.execute("PRAGMA page_size").fetchone()[0]
            db_size = int(page_count) * int(page_size)
        else:
            path = Path(self.db_path)
            db_size = path.stat().st_size if path.exists() else 0
        return {
            "count": len(active),
            "archived_count": len(memories) - len(active),
            "tags": dict(sorted(histogram.items())),
            "db_path": self.db_path,
            "db_size_bytes": db_size,
            "avg_importance": (
                round(sum(m.importance for m in active) / len(active), 4)
                if active
                else 0.0
            ),
            "total_accesses": sum(m.access_count for m in memories),
            "embedder": getattr(self.embedder, "name", None) if self.embedder else None,
            "hybrid_weight": self.hybrid_weight,
            "oldest_created_at": min((m.created_at for m in active), default=None),
            "newest_created_at": max((m.created_at for m in active), default=None),
        }
