"""MCP server: JSON-RPC dispatch, tools, namespace scoping, stdio round-trip."""

import io
import json
import subprocess
import sys

from memforge import MemoryStore
from memforge.mcp import TOOLS, McpServer


def rpc(server, method, params=None, msg_id=1):
    return server.handle(
        {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}}
    )


def call(server, name, arguments=None):
    response = rpc(server, "tools/call", {"name": name, "arguments": arguments or {}})
    assert "result" in response, response
    return response["result"]


def payload(result):
    assert result["isError"] is False, result
    return json.loads(result["content"][0]["text"])


def test_initialize_and_ping(store):
    server = McpServer(store)
    result = rpc(server, "initialize", {"protocolVersion": "2024-11-05"})["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["serverInfo"]["name"] == "memforge"
    assert "tools" in result["capabilities"]
    assert rpc(server, "ping")["result"] == {}


def test_tools_list(store):
    server = McpServer(store)
    tools = rpc(server, "tools/list")["result"]["tools"]
    names = {t["name"] for t in tools}
    assert names == {t["name"] for t in TOOLS}
    assert {"memory_remember", "memory_recall", "memory_forget",
            "memory_list", "memory_compact", "memory_stats"} <= names
    for tool in tools:
        assert tool["description"]
        assert tool["inputSchema"]["type"] == "object"


def test_remember_recall_forget_roundtrip(store):
    server = McpServer(store)
    stored = payload(call(server, "memory_remember", {
        "content": "Deploy only after the database migration finishes",
        "tags": ["deploy"], "importance": 0.9, "source": "test",
    }))
    assert stored["id"] >= 1
    # Re-remembering reinforces instead of duplicating.
    again = payload(call(server, "memory_remember", {
        "content": "Deploy only after the database migration finishes",
        "importance": 0.9,
    }))
    assert again["id"] == stored["id"]
    assert store.count() == 1

    results = payload(call(server, "memory_recall", {"query": "database migration deploy"}))
    assert results and results[0]["id"] == stored["id"]

    listed = payload(call(server, "memory_list", {"limit": 5}))
    assert [m["id"] for m in listed] == [stored["id"]]

    stats = payload(call(server, "memory_stats"))
    assert stats["count"] == 1

    deleted = payload(call(server, "memory_forget", {"id": stored["id"]}))
    assert deleted == {"id": stored["id"], "deleted": True}
    assert store.count() == 0


def test_update_and_compact(store):
    server = McpServer(store)
    a = payload(call(server, "memory_remember", {"content": "old fact one", "importance": 0.2}))
    payload(call(server, "memory_remember", {"content": "old fact two", "importance": 0.2}))
    payload(call(server, "memory_remember", {"content": "old fact three", "importance": 0.2}))
    updated = payload(call(server, "memory_update", {"id": a["id"], "importance": 0.9}))
    assert updated["importance"] == 0.9
    outcome = payload(call(server, "memory_compact", {"max_memories": 2}))
    assert outcome["merged_count"] == 2
    assert store.count() == 2


def test_namespace_scoping(tmp_path):
    with MemoryStore(tmp_path / "shared.db", wal=True) as store:
        project_a = McpServer(store, namespace="project-a")
        project_b = McpServer(store, namespace="project-b")
        payload(call(project_a, "memory_remember", {"content": "alpha deploy key rotation"}))
        payload(call(project_b, "memory_remember", {"content": "beta deploy pipeline notes"}))
        a_results = payload(call(project_a, "memory_recall", {"query": "deploy"}))
        assert a_results and all("ns:project-a" in r["tags"] for r in a_results)
        b_list = payload(call(project_b, "memory_list"))
        assert b_list and all("ns:project-b" in m["tags"] for m in b_list)


def test_errors(store):
    server = McpServer(store)
    assert rpc(server, "no/such/method")["error"]["code"] == -32601
    assert rpc(server, "tools/call", {"name": "nope"})["error"]["code"] == -32602
    bad = call(server, "memory_remember", {"content": "  "})
    assert bad["isError"] is True
    missing = call(server, "memory_update", {"id": 999, "importance": 0.5})
    assert missing["isError"] is True
    # Notifications get no reply; malformed requests get -32600.
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle({"method": "ping"})["error"]["code"] == -32600
    assert server.handle("not a dict")["error"]["code"] == -32600


def test_serve_stdio_in_memory(store):
    server = McpServer(store)
    lines = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        "this is not json",
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        "",
    ])
    out = io.StringIO()
    assert server.serve(io.StringIO(lines), out) == 0
    responses = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["id"] for r in responses] == [1, None, 2]
    assert responses[1]["error"]["code"] == -32700


def test_stdio_subprocess_roundtrip(tmp_path):
    db = tmp_path / "mcp.db"
    requests = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "memory_remember",
                               "arguments": {"content": "shared across tools",
                                             "source": "subprocess-test"}}}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "memory_recall",
                               "arguments": {"query": "shared tools"}}}),
    ]) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "memforge.mcp", "--db", str(db),
         "--namespace", "demo"],
        input=requests, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    responses = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in responses] == [1, 2, 3]
    recalled = json.loads(responses[2]["result"]["content"][0]["text"])
    assert recalled and recalled[0]["content"] == "shared across tools"
    assert "ns:demo" in recalled[0]["tags"]
