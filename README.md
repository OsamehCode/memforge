<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:000000,100:1a1a1a&height=200&section=header&text=memforge&fontSize=64&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=Persistent%20memory%20layer%20for%20AI%20agents&descSize=16&descAlignY=56" alt="memforge" width="100%"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=17&pause=1000&color=D4D4D4&center=true&vCenter=true&width=760&lines=Local+SQLite+storage+%E2%80%94+your+data+never+leaves+the+machine;TF-IDF+recall+ranked+by+relevance%2C+importance+%26+recency;Extractive+compaction+when+memory+grows+too+large;Standard+library+only+%E2%80%94+zero+dependencies%2C+zero+network" alt="Typing animation"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-000000?style=for-the-badge&logo=python&logoColor=D4D4D4)
![License](https://img.shields.io/badge/License-MIT-1a1a1a?style=for-the-badge&logoColor=D4D4D4)
![Dependencies](https://img.shields.io/badge/Dependencies-none%20(stdlib%20only)-000000?style=for-the-badge&logoColor=D4D4D4)
![Storage](https://img.shields.io/badge/Storage-SQLite%20local-1a1a1a?style=for-the-badge&logo=sqlite&logoColor=D4D4D4)
![Tests](https://img.shields.io/badge/Tests-pytest-000000?style=for-the-badge&logo=pytest&logoColor=D4D4D4)

</div>

---

## Why agents need memory

An LLM agent without memory starts every session from zero: it re-asks
preferences it was already told, forgets decisions made last week, and has no
way to accumulate knowledge about its user, its codebase, or its own past
actions. Stuffing everything into the context window does not scale, and
sending a user's life history to a hosted vector database is a privacy and
cost decision many projects should not have to make.

**memforge** is a small, honest answer: a persistent memory layer that lives
in **one local SQLite file**, recalls memories with **pure-Python TF-IDF**
ranked by relevance, importance, and recency decay, and **compacts** old
low-importance memories into summaries before the store grows unbounded.
No API keys, no embeddings service, no network — just the Python standard
library.

## Features

- **Local-first storage** — one SQLite file (`memories` table: content, tags,
  importance, timestamps, access counters, source, free-form metadata).
  Optional WAL mode for sharing the file between an agent and the CLI.
- **TF-IDF recall** — cosine similarity over tokenized content + tags
  (tag tokens count double), blended with importance and recency decay.
  Zero-relevance memories are never surfaced by importance alone.
- **Access tracking** — recalled memories get `access_count` /
  `last_accessed` updated, so you can see what the agent actually uses.
- **Compaction** — merge low-importance old memories into one summary record
  by count cap or age. Default summarizer is extractive (top sentences by
  TF-IDF); plug in any `callable(texts) -> str`, e.g. an LLM call, for
  abstractive summaries. Originals are deleted or archived, your choice.
- **Export / import JSON** — full round-trip including ids, timestamps, and
  access counters; importing into a non-empty store never overwrites.
- **CLI + library** — every operation is available from Python and from
  `python -m memforge`, with JSON output that composes with `jq` and agent
  tooling.
- **Zero dependencies** — Python ≥ 3.11 standard library only.

## Architecture

```mermaid
flowchart LR
    A[AI agent / your code] -->|add / search / compact| B[MemoryStore]
    C[CLI<br/>python -m memforge] --> B
    B --> D[Tokenizer + TF-IDF<br/>pure Python]
    B --> E[Extractive summarizer<br/>or your callable]
    B --> F[(SQLite file<br/>memories table)]
    B -->|export / import| G[JSON]
```

```text
memforge/
├── src/memforge/
│   ├── __init__.py     # public API: MemoryStore, Memory, SearchResult
│   ├── store.py        # SQLite storage, TF-IDF search, compaction
│   ├── cli.py          # argparse CLI (JSON output) + synthetic demo
│   └── __main__.py     # python -m memforge
├── tests/              # pytest, tmp_path databases, no network
└── pyproject.toml      # src layout, zero runtime dependencies
```

## Quickstart

```bash
git clone https://github.com/OsamehCode/memforge.git
cd memforge
python -m pip install -e .
python -m memforge demo        # synthetic data, in-memory, saves nothing
```

### Python

```python
from memforge import MemoryStore

with MemoryStore("agent-memory.db", wal=True) as memory:
    memory.add(
        "Deploy the API on Friday after the database migration",
        tags=["work", "deploy"],
        importance=0.8,
        source="chat",
    )
    memory.add("User prefers dark themes in every UI", tags=["preference", "ui"], importance=0.9)

    for result in memory.search("database migration deploy", k=3):
        print(result.score, result.relevance, result.memory.content)
    # 0.753... 0.704... Deploy the API on Friday after the database migration

    # Keep the store bounded: merge low-importance memories past the cap.
    outcome = memory.compact(max_memories=500)
    print(memory.stats())
```

### CLI

```bash
python -m memforge --db agent-memory.db add \
  "Deploy the API on Friday after the database migration" \
  --tags work,deploy --importance 0.8

python -m memforge --db agent-memory.db search "database migration deploy" -k 2
```

Real output shape (timestamps and ids will differ on your machine):

```json
[
  {
    "id": 1,
    "content": "Deploy the API on Friday after the database migration",
    "tags": ["work", "deploy"],
    "importance": 0.8,
    "created_at": "2026-12-28T00:49:17.758075Z",
    "updated_at": "2026-12-28T00:49:17.758075Z",
    "access_count": 1,
    "last_accessed": "2026-12-28T00:49:18.058674Z",
    "source": null,
    "metadata": {},
    "score": 0.753395,
    "relevance": 0.70485,
    "recency": 1.0
  }
]
```

Note `access_count: 1` — recalling a memory records the access.

| Command | What it does |
|---|---|
| `add CONTENT [--tags a,b] [--importance 0-1] [--source S]` | Store a memory |
| `search QUERY [-k N] [--tags a,b]` | TF-IDF recall, ranked (see formula) |
| `list [--limit N] [--tags a,b]` | Most recent memories |
| `show ID` / `delete ID` | Inspect / remove one memory |
| `compact (--max-memories N \| --older-than-days D) [--archive]` | Merge low-importance old memories into a summary |
| `export [PATH]` / `import PATH` | JSON round-trip (`export` defaults to stdout) |
| `stats` | Count, tag histogram, DB size, access totals |
| `demo` | Synthetic in-memory walkthrough; saves nothing |

`--db PATH` goes before the subcommand and defaults to `memforge.db`;
`--wal` enables SQLite WAL journal mode.

### Demo output (abridged, synthetic data)

```text
memforge demo — synthetic data, in-memory database, nothing is saved.

  added #1 [preference, ui] importance=0.9: User prefers dark themes in every UI they build.
  added #2 [work, deploy] importance=0.8: Deploy the API on Friday after the database migration finishes.
  ...

search: "database migration deploy"
  #2 score=0.772 relevance=0.731 :: Deploy the API on Friday after the database migration finishes.
  #3 score=0.334 relevance=0.134 :: The staging database password rotates every 90 days.

compact: max_memories=6 (merges lowest-importance memories into a summary)
  merged ids [7, 8, 5] -> summary #9
```

## How ranking works

For each candidate memory (after optional tag filtering):

```text
relevance = TF-IDF cosine similarity between query and (content + tags×2)   ∈ [0, 1]
recency   = 0.5 ** (age_days / 30)          # 30-day half-life by default
score     = 0.70 · relevance + 0.20 · importance + 0.10 · recency
```

- TF is sublinear (`1 + ln(count)`), IDF is smoothed
  (`ln((1 + N) / (1 + df)) + 1`), tokens are Unicode-aware words minus a
  small English stopword list.
- Memories with **zero relevance are excluded** for non-empty queries, so a
  high-importance but unrelated memory never crowds out a relevant one. An
  empty query ranks by importance + recency alone.
- Weights and the recency half-life are constructor parameters
  (`relevance_weight`, `importance_weight`, `recency_weight`,
  `recency_half_life_days`); weights are normalized to sum to 1.
- Search is a full scan with in-Python scoring — deliberately simple and
  exact, sized for personal/agent-scale stores (thousands to tens of
  thousands of memories), not a distributed vector index.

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
The summary record is tagged `summary`/`compacted`, inherits the union of
tags, and records `metadata["compacted_from"]` so provenance is never lost.
Archived originals stay in the file, flagged and excluded from
search/list/count. Fewer than two candidates is a no-op.

## Example integration: MCP-style tool definitions

memforge ships no server, but its API maps directly onto agent tool calls.
Example tool definitions (JSON Schema) you can register with an MCP server or
any function-calling framework, backed by three thin wrappers over
`MemoryStore`:

```json
[
  {
    "name": "memory_add",
    "description": "Store a fact, preference, or event in long-term memory.",
    "inputSchema": {
      "type": "object",
      "properties": {
        "content": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "importance": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5},
        "source": {"type": "string"}
      },
      "required": ["content"]
    }
  },
  {
    "name": "memory_search",
    "description": "Recall memories relevant to a query, ranked by relevance, importance, and recency.",
    "inputSchema": {
      "type": "object",
      "properties": {
        "query": {"type": "string"},
        "k": {"type": "integer", "minimum": 1, "default": 5},
        "tags": {"type": "array", "items": {"type": "string"}}
      },
      "required": ["query"]
    }
  },
  {
    "name": "memory_compact",
    "description": "Merge low-importance old memories into a summary to bound store size.",
    "inputSchema": {
      "type": "object",
      "properties": {
        "max_memories": {"type": "integer", "minimum": 1},
        "older_than_days": {"type": "number", "minimum": 0},
        "archive": {"type": "boolean", "default": false}
      }
    }
  }
]
```

```python
# Sketch of the handlers behind those tools:
def memory_add(content, tags=None, importance=0.5, source=None):
    return store.add(content, tags=tags, importance=importance, source=source).to_dict()

def memory_search(query, k=5, tags=None):
    return [r.to_dict() for r in store.search(query, k=k, tags=tags)]

def memory_compact(max_memories=None, older_than_days=None, archive=False):
    return store.compact(
        max_memories=max_memories, older_than=older_than_days, archive=archive
    ).to_dict()
```

## Privacy

Your memories are rows in a local SQLite file. memforge makes **no network
calls**, sends no telemetry, and needs no account or API key. Back it up,
encrypt the disk, or delete the file — it is yours. The `.gitignore` in this
repo excludes `*.db` files so a memory database is not committed by accident;
keep it that way in your own projects, since memories can contain sensitive
personal context.

## Limitations & roadmap

Honest limits of the current design:

- **TF-IDF is lexical, not semantic.** "Car" will not match "automobile";
  synonyms, paraphrases, and cross-language recall need embeddings.
  *Roadmap: an optional embedding backend behind the same `search` API,
  still local-first.*
- **Full-scan search.** Every query scores every memory in Python. Fine at
  agent scale; not a replacement for a vector index at web scale.
- **English stopwords only.** Tokenization is Unicode-aware, but the
  stopword list is English, so other languages keep their function words.
- **Extractive summaries** are verbatim sentences — faithful, but not fluent
  prose. Plug in an LLM summarizer callable if you want abstractive text
  (that choice, and its privacy trade-off, stays with you).
- **Single-writer assumption.** WAL mode helps concurrent readers; heavy
  multi-process write contention is out of scope.
- No built-in encryption, deduplication, or contradiction resolution
  (e.g. a preference changing over time) — `update`/`delete` are manual.

## Development

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python -m memforge demo
```

Tests use temporary databases under `tmp_path` and never touch the network.
CI runs the suite plus the demo on Python 3.11 and 3.12.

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
