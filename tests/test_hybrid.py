"""Hybrid recall: hashing embedder, pluggable providers, Persian/Arabic text."""

import pytest

from memforge import CallableEmbedder, HashingEmbedder, MemoryStore, normalize_text, tokenize
from memforge.embeddings import cosine


def test_hashing_embedder_deterministic_and_normalized():
    embedder = HashingEmbedder(dim=128)
    a1, a2, b = embedder.embed(["database migration", "database migration", "coffee"])
    assert a1 == a2
    assert cosine(a1, a2) == pytest.approx(1.0)
    assert cosine(a1, b) < cosine(a1, a2)


def test_hashing_embedder_typo_robustness():
    embedder = HashingEmbedder()
    query, typo, unrelated = embedder.embed([
        "database migration deploy",
        "databse migraton deplpy",  # typos everywhere
        "double espresso no sugar",
    ])
    assert cosine(query, typo) > cosine(query, unrelated)


def test_hybrid_recall_finds_morphological_variant(store):
    store.add("Deploying the database migration on Friday", importance=0.8)
    store.add("Coffee order is a double espresso", importance=0.3)
    results = store.search("database deployment", k=2)
    assert results
    assert "Deploying" in results[0].memory.content
    assert all("Coffee" not in r.memory.content for r in results)


def test_pure_tfidf_mode(tmp_path):
    with MemoryStore(tmp_path / "pure.db", embedder=False) as store:
        assert store.embedder is None
        assert store.hybrid_weight == 0.0
        store.add("database migration plan")
        assert store.search("database migration")
        assert store.stats()["embedder"] is None


def test_callable_embedder_semantic_synonyms(tmp_path):
    # A toy "semantic" provider: maps synonyms to shared dimensions.
    vocab = {"car": 0, "automobile": 0, "vehicle": 0, "banana": 1, "fruit": 1}

    def embed(texts):
        vectors = []
        for text in texts:
            vec = [0.0, 0.0]
            for token in tokenize(text):
                if token in vocab:
                    vec[vocab[token]] += 1.0
            vectors.append(vec)
        return vectors

    with MemoryStore(tmp_path / "sem.db", embedder=CallableEmbedder(embed),
                     hybrid_weight=0.8) as store:
        store.add("The automobile needs new tires", importance=0.7)
        store.add("Banana bread recipe with walnuts", importance=0.7)
        results = store.search("car", k=2)
    assert results
    assert "automobile" in results[0].memory.content


def test_callable_embedder_validation():
    with pytest.raises(TypeError):
        CallableEmbedder("not callable")
    bad = CallableEmbedder(lambda texts: [[1.0]])
    with pytest.raises(ValueError):
        bad.embed(["one", "two"])


def test_normalize_arabic_script_variants():
    # Arabic ي/ك/ة fold to Persian ی/ک/ه; ZWNJ becomes a space.
    assert normalize_text("مي‌خواهم كتاب") == "می خواهم کتاب"
    assert normalize_text("مدرسة") == "مدرسه"
    assert normalize_text("۱۲۳") == "123"
    assert tokenize("كاربر تم تيره را ترجيح مي‌دهد") == tokenize(
        "کاربر تم تیره را ترجیح می‌دهد"
    )


def test_persian_stopwords_dropped():
    tokens = tokenize("این کتاب برای کاربر است و در خانه قرار دارد")
    assert "کتاب" in tokens and "کاربر" in tokens
    assert "این" not in tokens and "برای" not in tokens and "است" not in tokens


def test_persian_recall_across_keyboard_layouts(store):
    store.add("كاربر تم تيره را در همه رابط‌هاي كاربري ترجيح مي‌دهد",
              tags=["ترجیح"], importance=0.9)
    store.add("جلسه تیم هر دوشنبه برگزار می‌شود", tags=["جلسه"], importance=0.5)
    results = store.search("ترجیح تم تیره کاربر", k=2)
    assert results
    assert "تيره" in results[0].memory.content or "تیره" in results[0].memory.content


def test_remember_dedupes_and_reinforces(store):
    first = store.remember("User prefers dark themes", tags=["ui"], importance=0.5)
    second = store.remember("user prefers dark themes", tags=["preference"],
                            importance=0.9)
    assert second.id == first.id
    assert store.count() == 1
    assert second.importance == 0.9
    assert set(second.tags) == {"ui", "preference"}
    assert second.access_count >= 1


def test_forget_and_recall_aliases(store):
    memory = store.remember("temporary fact about deployment")
    assert store.recall("deployment")
    assert store.forget(memory.id) is True
    assert store.forget(memory.id) is False
