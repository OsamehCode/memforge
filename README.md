<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:000000,100:1a1a1a&height=200&section=header&text=memforge&fontSize=64&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=Shared%20persistent%20memory%20for%20AI%20agents&descSize=16&descAlignY=56" alt="memforge" width="100%"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=17&pause=1000&color=D4D4D4&center=true&vCenter=true&width=760&lines=One+local+memory+every+agent+can+share;MCP+server+for+Claude+Code%2C+Cursor%2C+Codex+%26+friends;Hybrid+TF-IDF+%2B+local+embedding+recall;Standard+library+only+%E2%80%94+zero+dependencies%2C+zero+network" alt="Typing animation"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-000000?style=for-the-badge&logo=python&logoColor=D4D4D4)
![License](https://img.shields.io/badge/License-MIT-1a1a1a?style=for-the-badge&logoColor=D4D4D4)
![Dependencies](https://img.shields.io/badge/Dependencies-none%20(stdlib%20only)-000000?style=for-the-badge&logoColor=D4D4D4)
![MCP](https://img.shields.io/badge/MCP-server%20(stdio)-1a1a1a?style=for-the-badge&logoColor=D4D4D4)
![Storage](https://img.shields.io/badge/Storage-SQLite%20local-000000?style=for-the-badge&logo=sqlite&logoColor=D4D4D4)

</div>

---

## The problem

AI coding agents forget everything between sessions, and each tool keeps
its own silo. Claude Code learns your preferences and your project's
gotchas on Monday; on Thursday — or in Cursor — it starts from zero,
re-asks what it was already told, and can re-break what it already fixed.
Stuffing everything into the context window does not scale, and sending
your working life to a hosted vector database is a privacy and cost
decision you should not have to make for this.

**memforge** is the shared memory they all plug into: **one local SQLite
file**, exposed as a **real MCP server** (plus a Python library and CLI),
with **hybrid recall** — pure-Python TF-IDF blended with a local,
dependency-free hashing embedder — ranked by relevance, importance, and
recency decay, and **compaction** that merges old low-importance memories
into summaries before the store grows unbounded. No account, no API key,
no network. Standard library only.

Listed in [Awesome-Agent-Memory](https://github.com/TeleAI-UAGI/Awesome-Agent-Memory)
(Emerging projects) after maintainer code review.

## Quickstart

```bash
pip install memforge-memory   # distribution name; import/commands are "memforge"
```

> The PyPI name `memforge` belongs to an unrelated project, so this package
> publishes as **`memforge-memory`**. The import name (`import memforge`)
> and commands (`memforge`, `memforge-mcp`) are unchanged.

From source instead:

```bash
git clone https://github.com/OsamehCode/memforge.git
cd memforge
python -m pip install -e .
python -m memforge demo        # synthetic data, in-memory, saves nothing
```

### Give your agent memory (MCP)

```bash
# Claude Code — shared user-level memory, every project:
claude mcp add memforge -- memforge-mcp

# Project-scoped, namespaced memory:
claude mcp add memforge -- memforge-mcp --db ./.memforge/memory.db --namespace my-project
```

Cursor (`.cursor/mcp.json`), Codex, OpenCode, and any generic MCP client:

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

The server defaults to `~/.memforge/memories.db` (WAL on, so clients can
share the file; override with `--db` or `MEMFORGE_DB`). `--namespace`
scopes a client to one project's memories inside a shared file. Full
per-client setup, tool list, and a copy-paste agent-instructions snippet:
**[docs/mcp-clients.md](docs/mcp-clients.md)**.

Tools: `memory_remember` (re-remembering reinforces, never duplicates),
`memory_recall`, `memory_list`, `memory_update`, `memory_forget`,
`memory_compact`, `memory_stats`.

### Python

```python
from memforge import MemoryStore

with MemoryStore("agent-memory.db", wal=True) as memory:
    memory.remember(
        "Deploy the API on Friday after the database migration",
        tags=["work", "deploy"], importance=0.8, source="claude-code",
    )
    memory.remember("User prefers dark themes in every UI",
                    tags=["preference", "ui"], importance=0.9)

    for result in memory.recall("database migration deploy", k=3):
        print(result.score, result.relevance, result.memory.content)

    # Keep the store bounded: merge low-importance memories past the cap.
    memory.compact(max_memories=500)
    print(memory.stats())
```

### CLI

```bash
memforge --db agent-memory.db add \
  "Deploy the API on Friday after the database migration" \
  --tags work,deploy --importance 0.8

memforge --db agent-memory.db search "database migration deploy" -k 2
memforge --db agent-memory.db mcp --namespace my-project   # MCP server on stdio
```

All CLI output is JSON (except `demo`), so it composes with `jq` and agent
tooling. `--db PATH` goes before the subcommand and defaults to
`memforge.db`; `--wal` enables SQLite WAL journal mode.

| Command | What it does |
|---|---|
| `add CONTENT [--tags a,b] [--importance 0-1] [--source S]` | Store a memory |
| `search QUERY [-k N] [--tags a,b]` | Hybrid recall, ranked (see formula) |
| `list [--limit N] [--tags a,b]` | Most recent memories |
| `show ID` / `delete ID` | Inspect / remove one memory |
| `compact (--max-memories N \| --older-than-days D) [--archive]` | Merge low-importance old memories into a summary |
| `export [PATH]` / `import PATH` | JSON round-trip (`export` defaults to stdout) |
| `stats` | Count, tag histogram, DB size, access totals |
| `mcp [--namespace NAME]` | Run the MCP server on stdio |
| `demo` | Synthetic in-memory walkthrough; saves nothing |

## Features

- **MCP server, stdlib only** — newline-delimited JSON-RPC 2.0 over stdio
  (`initialize`, `tools/list`, `tools/call`, proper error codes). Any MCP
  client shares the same memory file; namespaces isolate projects.
- **Hybrid recall** — TF-IDF cosine (word unigrams + bigrams, tag tokens
  count double) blended with embedding cosine. The default
  `HashingEmbedder` is local and dependency-free (hashed word + character
  n-grams), so typos and morphology ("deploying" vs "deployment") still
  match. Plug in a real semantic model via `CallableEmbedder(your_fn)`;
  `embedder=False` gives pure TF-IDF.
- **Persian/Arabic-aware text** — orthographic normalization (Arabic
  ي/ك/ة → Persian ی/ک/ه, ZWNJ, diacritics, tatweel, Arabic-Indic digits)
  plus Persian/Arabic stopwords: a memory stored with one keyboard layout
  is recalled by a query typed with another.
- **Dedupe-on-remember** — agents re-learn the same fact every session;
  `remember()` reinforces the existing memory (max importance, unioned
  tags, access recorded) instead of piling up duplicates.
- **Access tracking** — recalled memories get `access_count` /
  `last_accessed` updated, so you can see what the agent actually uses.
- **Compaction with provenance** — merge low-importance old memories into
  one summary by count cap or age. Default summarizer is extractive (top
  sentences by TF-IDF); plug in any `callable(texts) -> str`, e.g. an LLM
  call. Originals are deleted or archived, your choice; the summary
  records `metadata["compacted_from"]`.
- **Export / import JSON** — full round-trip including ids, timestamps,
  and access counters; importing into a non-empty store never overwrites.
- **Zero dependencies** — Python ≥ 3.11 standard library only. WAL +
  `busy_timeout` so several agent processes can share one file.

## Examples

Runnable, tested, no network:

```bash
python examples/cross_session_agent.py   # session 1 learns, session 2 recalls
python examples/multi_agent_shared.py    # Claude Code + Cursor + CI, one file, namespaces
python examples/persian_memory.py        # Persian recall across keyboard layouts
```

## Architecture

```mermaid
flowchart LR
    A[Claude Code] -->|MCP stdio| S[memforge-mcp]
    B[Cursor / Codex / OpenCode] -->|MCP stdio| S
    C[Your Python code / CLI] --> D[MemoryStore]
    S --> D
    D --> E[TF-IDF + hashing embedder<br/>or your embedding provider]
    D --> F[Extractive summarizer<br/>or your callable]
    D --> G[(SQLite file<br/>memories table)]
    D -->|export / import| H[JSON]
```

```text
memforge/
├── src/memforge/
│   ├── __init__.py     # public API: MemoryStore, embedders, tokenize
│   ├── store.py        # SQLite storage, hybrid search, compaction
│   ├── mcp.py          # MCP server (stdio JSON-RPC) + tool definitions
│   ├── embeddings.py   # HashingEmbedder, CallableEmbedder, protocol
│   ├── text.py         # normalization + tokenization (EN/FA/AR)
│   ├── cli.py          # argparse CLI (JSON output) + synthetic demo
│   └── __main__.py     # python -m memforge
├── examples/           # cross-session, multi-agent, Persian
├── docs/mcp-clients.md # per-client MCP setup
├── tests/              # pytest, tmp_path databases, no network
└── pyproject.toml      # src layout, zero runtime dependencies
```

## How ranking works

For each candidate memory (after optional tag/namespace filtering):

```text
tfidf     = TF-IDF cosine, query vs (content + tags×2), unigrams + bigrams  ∈ [0, 1]
embedding = cosine(query, memory) from the configured provider             ∈ [-1, 1]
relevance = 0.70 · tfidf + 0.30 · max(0, embedding)        # hybrid_weight = 0.30
recency   = 0.5 ** (age_days / 30)                          # 30-day half-life
score     = 0.70 · relevance + 0.20 · importance + 0.10 · recency
```

- TF is sublinear (`1 + ln(count)`), IDF is smoothed
  (`ln((1 + N) / (1 + df)) + 1`), tokens are Unicode-aware words minus
  English/Persian/Arabic stopwords, after orthographic normalization.
- A memory surfaces for a non-empty query only with a lexical match **or**
  embedding similarity ≥ 0.15 — importance alone never surfaces an
  unrelated memory. An empty query ranks by importance + recency.
- Weights, half-life, embedder, and `hybrid_weight` are constructor
  parameters. Search is a full scan with in-Python scoring — deliberately
  simple and exact, sized for personal/agent-scale stores (thousands to
  tens of thousands of memories), not a distributed vector index.

### Bring your own embeddings

```python
from memforge import CallableEmbedder, MemoryStore

# Any texts -> vectors callable: a local sentence-transformers model,
# an embeddings API you control, ...
store = MemoryStore("agent-memory.db", embedder=CallableEmbedder(my_embed_fn),
                    hybrid_weight=0.6)
```

memforge itself never makes a network call; if your callable does, that is
your explicit choice.

## Compaction

```python
# By age: merge low-importance memories older than 90 days, keep originals archived
store.compact(older_than=90, archive=True)

# By cap, with your own (e.g. LLM-backed) summarizer
store.compact(max_memories=500, summarizer=lambda texts: my_llm_summarize(texts))
```

Candidates are the lowest-importance, oldest memories at or below
`importance_threshold` (default `0.5`); in cap mode the selection only
reaches above the threshold if that is the only way to satisfy the cap.
The summary is tagged `summary`/`compacted`, inherits the union of tags,
and records provenance. Archived originals stay in the file, flagged and
excluded from search/list/count. Fewer than two candidates is a no-op.

## Privacy

Your memories are rows in a local SQLite file. memforge makes **no network
calls**, sends no telemetry, and needs no account or API key. Back it up,
encrypt the disk, or delete the file — it is yours. The `.gitignore` in
this repo excludes `*.db` files so a memory database is not committed by
accident; keep it that way in your own projects, since memories can
contain sensitive personal context. Never store secrets or credentials as
memories.

## Limitations & roadmap

Honest limits of the current design:

- **The default embedder is fuzzy-lexical, not semantic.** Hashed word +
  character n-grams handle typos and morphology, but synonyms with no
  shared characters ("car" vs "automobile") and cross-language recall
  need a real embedding model — plug one in with `CallableEmbedder`.
- **Full-scan search.** Every query scores every memory in Python. Fine
  at agent scale; not a replacement for a vector index at web scale.
  Embeddings are computed per query, not persisted/indexed.
- **Normalization is orthographic, not linguistic.** No stemming or
  lemmatization; Persian/Arabic variants fold, word forms only match via
  character n-grams.
- **Extractive summaries** are verbatim sentences — faithful, but not
  fluent prose. Plug in an LLM summarizer callable if you want
  abstractive text (that choice, and its privacy trade-off, stays with you).
- **Shared-file concurrency** relies on SQLite WAL + busy timeout: fine
  for a handful of agent processes on one machine, not a multi-host store.
- No built-in encryption or contradiction resolution (a preference
  changing over time) — `memory_update` / `memory_forget` are the manual
  tools, and agents are instructed to use them.

## Development

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python -m memforge demo
```

Tests use temporary databases under `tmp_path` and never touch the network.
CI runs the suite plus the demo on Python 3.11 and 3.12. See
[CHANGELOG.md](CHANGELOG.md) for release history.

## Author

**Osameh Zabihizadeh** — Software Engineer at Vision Vanguard, based in
Qeshm, Iran. Building AI/ML systems, computer vision, and LLM-based agents.

- GitHub: [@OsamehCode](https://github.com/OsamehCode)
- LinkedIn: [osameh-zabihizadeh](https://www.linkedin.com/in/osameh-zabihizadeh)

## License

[MIT](LICENSE) © 2026 Osameh Zabihizadeh

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:000000,100:1a1a1a&height=120&section=footer&fontColor=ffffff" alt="" width="100%"/>
</div>
