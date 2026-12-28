"""TF-IDF recall ranking: relevance, importance, recency, tags, touch."""

from datetime import datetime, timedelta, timezone

from memforge import MemoryStore, tokenize


def test_tokenize_drops_stopwords():
    assert tokenize("The database and the migration") == ["database", "migration"]


def test_relevant_beats_irrelevant(store):
    store.add("Deploy the API after the database migration", tags=["work"])
    store.add("Coffee order is a double espresso", tags=["preference"])
    store.add("The database migration rollback plan is documented", tags=["work"])
    results = store.search("database migration", k=5)
    contents = [r.memory.content for r in results]
    assert "Coffee order is a double espresso" not in contents  # zero relevance
    assert len(results) == 2
    assert all(r.relevance > 0 for r in results)
    assert results[0].score >= results[1].score


def test_exact_topic_ranks_first(store):
    store.add("Python decorators wrap functions with extra behavior")
    store.add("Python packaging uses pyproject and wheels")
    store.add("Rust ownership prevents data races at compile time")
    results = store.search("rust ownership data races", k=3)
    assert results[0].memory.content.startswith("Rust ownership")


def test_tag_tokens_boost_relevance(store):
    store.add("Weekly sync notes", tags=["kubernetes"])
    store.add("Kubernetes cluster upgrade checklist for the platform team")
    results = store.search("kubernetes", k=2)
    assert len(results) == 2  # tag alone is enough to be recalled


def test_importance_influences_ranking(tmp_path):
    # Identical content and age: only importance differs.
    with MemoryStore(tmp_path / "imp.db") as store:
        low = store.add("database backup schedule", importance=0.0)
        high = store.add("database backup schedule", importance=1.0)
        results = store.search("database backup", k=2)
    assert results[0].memory.id == high.id
    assert results[1].memory.id == low.id
    assert results[0].relevance == results[1].relevance


def test_recency_influences_ranking(tmp_path):
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    with MemoryStore(tmp_path / "rec.db") as store:
        old = store.add(
            "database backup schedule",
            importance=0.5,
            created_at=now - timedelta(days=120),
        )
        fresh = store.add(
            "database backup schedule",
            importance=0.5,
            created_at=now - timedelta(days=1),
        )
        results = store.search("database backup", k=2, now=now)
    assert results[0].memory.id == fresh.id
    assert results[1].memory.id == old.id
    assert results[0].recency > results[1].recency


def test_search_tag_filter(store):
    store.add("database migration plan", tags=["work"])
    store.add("database migration hobby notes", tags=["personal"])
    results = store.search("database migration", tags=["personal"])
    assert [r.memory.tags for r in results] == [["personal"]]


def test_search_touches_recalled_memories(store):
    memory = store.add("database migration plan")
    store.add("unrelated grocery list")
    results = store.search("database migration")
    assert results[0].memory.access_count == 1
    assert results[0].memory.last_accessed is not None
    assert store.get(memory.id).access_count == 1
    # touch=False leaves counters alone
    store.search("database migration", touch=False)
    assert store.get(memory.id).access_count == 1


def test_empty_query_ranks_by_importance(store):
    store.add("low importance note", importance=0.1)
    store.add("high importance note", importance=0.95)
    results = store.search("", k=2)
    assert results[0].memory.content == "high importance note"


def test_search_empty_store(store):
    assert store.search("anything") == []
