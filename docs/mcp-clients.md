# Using memforge from MCP clients

memforge is one local SQLite file that every MCP client on your machine can
share. What Claude Code learns on Monday, Cursor can recall on Thursday —
no account, no API key, no network, nothing leaves the machine.

## Install

```bash
pip install memforge-memory   # import name and commands stay "memforge"
# or from source:
git clone https://github.com/OsamehCode/memforge.git
cd memforge && pip install -e .
```

This installs two commands: `memforge` (CLI) and `memforge-mcp` (the MCP
server, stdio transport).

By default the server uses `~/.memforge/memories.db` (override with
`--db PATH` or the `MEMFORGE_DB` environment variable) with SQLite WAL on,
so several clients can share the file. Add `--namespace NAME` to scope a
client to one project's memories (`ns:NAME` tag) inside a shared file.

## Claude Code

```bash
# Shared, user-level memory (available in every project):
claude mcp add memforge -- memforge-mcp

# Project-scoped memory inside the repo (commit the config, not the db):
claude mcp add memforge -- memforge-mcp --db ./.memforge/memory.db --namespace my-project
```

Or in `.mcp.json` at the project root:

```json
{
  "mcpServers": {
    "memforge": {
      "command": "memforge-mcp",
      "args": ["--db", "./.memforge/memory.db", "--namespace", "my-project"]
    }
  }
}
```

## Cursor

In `~/.cursor/mcp.json` (global) or `.cursor/mcp.json` (per project):

```json
{
  "mcpServers": {
    "memforge": {
      "command": "memforge-mcp",
      "args": ["--namespace", "my-project"]
    }
  }
}
```

## Codex / OpenCode / generic MCP clients

Any client that can launch a stdio MCP server works the same way — the
command is `memforge-mcp`, with optional `--db` / `--namespace` args:

```json
{
  "mcpServers": {
    "memforge": {
      "command": "memforge-mcp",
      "args": []
    }
  }
}
```

If `memforge-mcp` is not on the client's `PATH` (common with GUI apps),
use the absolute path from `which memforge-mcp`, or
`"command": "python", "args": ["-m", "memforge.mcp"]` with the Python
that has memforge installed.

## Tools

| Tool | What it does |
|---|---|
| `memory_remember` | Store a fact/preference/decision (re-remembering reinforces, never duplicates) |
| `memory_recall` | Ranked recall by hybrid relevance, importance, recency |
| `memory_list` | Most recent memories, optional tag filter |
| `memory_update` | Correct a memory in place when a fact changes |
| `memory_forget` | Delete one memory by id |
| `memory_compact` | Merge low-importance old memories into a summary |
| `memory_stats` | Counts, tag histogram, database size |

## Teach your agent to use it

MCP gives the agent the tools; a two-line instruction makes it actually
use them. Add to your `CLAUDE.md` / `AGENTS.md` / Cursor rules:

```markdown
## Memory (memforge)
- Before starting a task, call memory_recall for relevant preferences,
  decisions, and gotchas.
- When you learn a durable fact, preference, decision (and its reason), or
  gotcha, call memory_remember. Update or forget memories that turn out
  wrong. Never store secrets or credentials.
```

## Privacy

Memories are rows in a local SQLite file. The server speaks stdio only and
makes no network calls. Back the file up, encrypt your disk, or delete the
file — it is yours. Do not commit `*.db` files; they can contain sensitive
personal context.
