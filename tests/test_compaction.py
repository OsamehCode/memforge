"""Compaction: count reduction, summary record, archive mode, custom hook."""

from datetime import datetime, timedelta, timezone

import pytest

from memforge import extractive_summary


def _seed(store, n_low=6, n_high=2):
    for i in range(n_low):
        store.add(
            f"Legacy job {i} ran on a schedule. It exported reports nightly.",
            tags=["legacy"],
            importance=0.2,
            created_at=datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i),
        )
    for i in range(n_high):
        store.add(f"Critical fact {i} must never be compacted away.", importance=0.95)


def test_compact_max_memories_reduces_count_and_creates_summary(store):
    _seed(store)
    assert store.count() == 8
    outcome = store.compact(max_memories=5)
    assert outcome.summary is not None
    assert store.count() == 5
    assert len(outcome.merged_ids) == 4  # 8 - 4 merged + 1 summary = 5
    summary = store.get(outcome.summary.id)
    assert summary is not None
    assert "summary" in summary.tags and "compacted" in summary.tags
    assert summary.source == "compaction"
    assert summary.metadata["compacted_from"] == outcome.merged_ids
    assert summary.content  # extractive text, not empty
    # Originals are gone; high-importance memories untouched.
    for merged_id in outcome.merged_ids:
        assert store.get(merged_id) is None
    assert len(store.search("critical fact", k=5)) == 2


def test_compact_older_than(store):
    _seed(store)
    cutoff = datetime(2025, 6, 1, tzinfo=timezone.utc)
    outcome = store.compact(older_than=cutoff)
    assert outcome.summary is not None
    assert len(outcome.merged_ids) == 6  # only the old, low-importance ones
    assert store.count() == 3  # 2 critical + 1 summary


def test_compact_older_than_days_number(store):
    _seed(store)
    outcome = store.compact(older_than=30)  # seeded in 2025: all "old"
    assert outcome.summary is not None
    assert len(outcome.merged_ids) == 6


def test_compact_archive_keeps_originals_hidden(store):
    _seed(store)
    outcome = store.compact(max_memories=5, archive=True)
    assert outcome.archived is True
    assert store.count() == 5
    assert store.count(include_archived=True) == 9  # 8 originals + summary
    archived = store.get(outcome.merged_ids[0])
    assert archived is not None
    assert archived.metadata["archived"] is True
    assert archived.metadata["compacted_into"] == outcome.summary.id
    # Archived originals do not show up in search.
    hits = store.search("legacy job exported reports", k=10)
    assert all(r.memory.id not in outcome.merged_ids for r in hits)
    assert store.stats()["archived_count"] == len(outcome.merged_ids)


def test_compact_noop_when_under_cap(store):
    store.add("only memory", importance=0.1)
    outcome = store.compact(max_memories=10)
    assert outcome.summary is None
    assert outcome.merged_ids == []
    assert store.count() == 1


def test_compact_requires_exactly_one_trigger(store):
    with pytest.raises(ValueError):
        store.compact()
    with pytest.raises(ValueError):
        store.compact(max_memories=5, older_than=30)


def test_compact_pluggable_summarizer(store):
    _seed(store)
    seen = {}

    def fake_llm(texts):
        seen["n"] = len(texts)
        return "CUSTOM SUMMARY of legacy jobs."

    outcome = store.compact(max_memories=5, summarizer=fake_llm)
    assert outcome.summary.content == "CUSTOM SUMMARY of legacy jobs."
    assert seen["n"] == len(outcome.merged_ids)


def test_extractive_summary_picks_top_sentences():
    texts = [
        "Databases store records. The database migration moved every record.",
        "Coffee tastes good in the morning. Espresso is strong coffee.",
        "Database backups protect records. Restore the database from backup.",
    ]
    summary = extractive_summary(texts, max_sentences=2)
    sentences = [s for s in summary.split(". ") if s.strip()]
    assert len(sentences) <= 2
    assert "database" in summary.lower()
