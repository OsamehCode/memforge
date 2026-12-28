"""CRUD, validation, persistence, and stats."""

import pytest

from memforge import MemoryStore


def test_add_and_get_round_trip(store):
    memory = store.add(
        "User prefers dark themes",
        tags=["Preference", "UI", "ui"],
        importance=0.9,
        source="chat",
        metadata={"session": "abc"},
    )
    fetched = store.get(memory.id)
    assert fetched is not None
    assert fetched.content == "User prefers dark themes"
    assert fetched.tags == ["preference", "ui"]  # normalized + deduplicated
    assert fetched.importance == 0.9
    assert fetched.source == "chat"
    assert fetched.metadata == {"session": "abc"}
    assert fetched.access_count == 0
    assert fetched.created_at.endswith("Z")


def test_get_missing_returns_none(store):
    assert store.get(9999) is None


def test_add_validation(store):
    with pytest.raises(ValueError):
        store.add("   ")
    with pytest.raises(ValueError):
        store.add("ok", importance=1.5)
    with pytest.raises(ValueError):
        store.add("ok", importance=-0.1)


def test_update_fields(store):
    memory = store.add("old content", tags=["a"], importance=0.2)
    updated = store.update(memory.id, content="new content", importance=0.8, tags=["b"])
    assert updated.content == "new content"
    assert updated.importance == 0.8
    assert updated.tags == ["b"]
    assert updated.updated_at >= memory.updated_at


def test_update_missing_raises(store):
    with pytest.raises(KeyError):
        store.update(4242, content="nope")


def test_delete(store):
    memory = store.add("to be deleted")
    assert store.delete(memory.id) is True
    assert store.get(memory.id) is None
    assert store.delete(memory.id) is False


def test_list_recent_order_and_limit(store):
    for i in range(5):
        store.add(f"memory number {i}", created_at=f"2026-01-0{i + 1}T00:00:00Z")
    recent = store.list_recent(limit=3)
    assert [m.content for m in recent] == [
        "memory number 4",
        "memory number 3",
        "memory number 2",
    ]


def test_list_recent_tag_filter_is_conjunctive(store):
    store.add("both tags", tags=["work", "deploy"])
    store.add("one tag", tags=["work"])
    assert [m.content for m in store.list_recent(tags=["work", "deploy"])] == ["both tags"]
    assert len(store.list_recent(tags=["work"])) == 2


def test_persistence_across_reopen(tmp_path):
    db = tmp_path / "persist.db"
    with MemoryStore(db) as store:
        memory = store.add("survives restart", tags=["durable"], importance=0.75)
        store.search("survives restart")  # touch once
    with MemoryStore(db) as reopened:
        fetched = reopened.get(memory.id)
        assert fetched is not None
        assert fetched.content == "survives restart"
        assert fetched.tags == ["durable"]
        assert fetched.access_count == 1
        assert fetched.last_accessed is not None


def test_wal_mode_file_database(tmp_path):
    db = tmp_path / "wal.db"
    with MemoryStore(db, wal=True) as store:
        store.add("wal memory")
        mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


def test_stats(store):
    store.add("alpha memory", tags=["x", "y"], importance=1.0)
    store.add("beta memory", tags=["x"], importance=0.0)
    stats = store.stats()
    assert stats["count"] == 2
    assert stats["archived_count"] == 0
    assert stats["tags"] == {"x": 2, "y": 1}
    assert stats["db_size_bytes"] > 0
    assert stats["avg_importance"] == 0.5
    assert stats["oldest_created_at"] is not None
