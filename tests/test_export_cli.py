"""Export/import round-trip and CLI smoke tests (no network)."""

import json

from memforge import MemoryStore
from memforge.cli import main


def test_export_import_round_trip(store, tmp_path):
    store.add("first memory", tags=["a"], importance=0.3, source="test")
    second = store.add("second memory", tags=["b", "c"], importance=0.9)
    store.search("second memory")  # access_count = 1 on second

    export_file = tmp_path / "export.json"
    store.export_json(export_file)
    payload = json.loads(export_file.read_text(encoding="utf-8"))
    assert payload["format"] == "memforge"
    assert len(payload["memories"]) == 2

    with MemoryStore(tmp_path / "imported.db") as restored:
        assert restored.import_json(export_file) == 2
        memories = restored.list_recent(limit=10)
        assert {m.content for m in memories} == {"first memory", "second memory"}
        restored_second = restored.get(second.id)  # id preserved into empty DB
        assert restored_second is not None
        assert restored_second.tags == ["b", "c"]
        assert restored_second.importance == 0.9
        assert restored_second.access_count == 1
        assert restored_second.created_at == second.created_at


def test_import_into_nonempty_store_assigns_fresh_ids(store):
    store.add("existing memory")
    data = store.export_data()
    assert store.import_data(data) == 1  # id conflict -> fresh id, no overwrite
    assert store.count() == 2


def test_cli_add_search_list_show_delete(tmp_path, capsys):
    db = str(tmp_path / "cli.db")
    assert main(["--db", db, "add", "database migration on Friday",
                 "--tags", "work,deploy", "--importance", "0.8"]) == 0
    added = json.loads(capsys.readouterr().out)
    assert added["content"] == "database migration on Friday"
    assert added["tags"] == ["work", "deploy"]

    assert main(["--db", db, "add", "coffee order espresso"]) == 0
    capsys.readouterr()

    assert main(["--db", db, "search", "database migration"]) == 0
    results = json.loads(capsys.readouterr().out)
    assert len(results) == 1
    assert results[0]["id"] == added["id"]
    assert results[0]["score"] > 0 and results[0]["relevance"] > 0

    assert main(["--db", db, "list"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2

    assert main(["--db", db, "show", str(added["id"])]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == added["id"]

    assert main(["--db", db, "stats"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["count"] == 2 and stats["tags"]["work"] == 1

    assert main(["--db", db, "delete", str(added["id"])]) == 0
    assert json.loads(capsys.readouterr().out)["deleted"] is True
    assert main(["--db", db, "show", str(added["id"])]) == 1
    capsys.readouterr()


def test_cli_compact_export_import(tmp_path, capsys):
    db = str(tmp_path / "cli2.db")
    for i in range(6):
        assert main(["--db", db, "add", f"legacy note {i} about nightly jobs",
                     "--importance", "0.2"]) == 0
    capsys.readouterr()

    assert main(["--db", db, "compact", "--max-memories", "4"]) == 0
    outcome = json.loads(capsys.readouterr().out)
    assert outcome["summary"] is not None
    assert outcome["merged_count"] == 3

    export_file = tmp_path / "out.json"
    assert main(["--db", db, "export", str(export_file)]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 4

    db2 = str(tmp_path / "cli3.db")
    assert main(["--db", db2, "import", str(export_file)]) == 0
    assert json.loads(capsys.readouterr().out)["imported"] == 4


def test_cli_demo_uses_synthetic_in_memory_data(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "synthetic" in out.lower()
    assert "search:" in out
    assert "compact:" in out
    assert '"count"' in out
