# Changelog

All notable changes to memforge are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).

## [0.2.0] — 2026-12-31

The "shared memory any agent can plug into" release. Coding agents forget
everything between sessions and are siloed per tool; memforge is now the
one local memory they all share.

### Added

- **Real MCP server** (`memforge-mcp`, `python -m memforge.mcp`,
  `memforge mcp`): stdio JSON-RPC 2.0, standard library only. Tools:
  `memory_remember`, `memory_recall`, `memory_list`, `memory_update`,
  `memory_forget`, `memory_compact`, `memory_stats`. Defaults to
  `~/.memforge/memories.db` with WAL on; `--db`, `--namespace`
  (per-project scoping via `ns:` tags), and `MEMFORGE_DB` supported.
  Ready-to-paste configs for Claude Code, Cursor, and generic MCP clients
  in `docs/mcp-clients.md`, including an agent-instructions snippet.
- **Hybrid recall**: relevance now blends TF-IDF (word unigrams + bigrams)
  with embedding cosine from a pluggable provider. The default
  `HashingEmbedder` is local and dependency-free (hashed word + character
  n-grams), adding typo/morphology robustness. Plug in a real semantic
  model with `CallableEmbedder(your_fn)`; `embedder=False` restores pure
  TF-IDF. `hybrid_weight` controls the blend (default 0.30).
- **Persian/Arabic-aware text handling**: orthographic normalization
  (Arabic ي/ك/ة → Persian ی/ک/ه, ZWNJ, diacritics, tatweel, Arabic-Indic
  digits) and Persian/Arabic stopwords, so a memory stored with one
  keyboard layout is recalled by a query typed with another.
- **Dedupe-on-remember**: `remember()` (and `add(dedupe=True)`) reinforces
  an existing identical memory — max importance, unioned tags, access
  recorded — instead of duplicating it. `recall()` / `forget()` aliases.
- **Examples**: cross-session agent memory, multi-agent shared memory with
  namespaces, Persian memory — all runnable and covered by tests.
- **PyPI-ready packaging**: distribution name `memforge-memory` (the name
  `memforge` is taken on PyPI by an unrelated project; import name and
  commands are unchanged), `py.typed`, full metadata/URLs/classifiers.
- SQLite `busy_timeout`, so several agent processes sharing one file wait
  for a writer instead of failing with "database is locked".

### Changed

- Search exclusion rule: a memory now needs a lexical match **or**
  embedding similarity ≥ 0.15 to surface for a non-empty query (previously
  any zero-TF-IDF memory was excluded). Unrelated memories still never
  surface on importance alone.
- `stats()` reports the active `embedder` and `hybrid_weight`.

### Honest limits (unchanged in spirit)

- The default hashing embedder is lexical/fuzzy, not semantic: synonyms
  with no shared characters ("car" vs "automobile") need a real embedding
  provider via `CallableEmbedder`.
- Full-scan search, sized for agent-scale stores. No built-in encryption
  or contradiction resolution.

## [0.1.0] — 2026-12-28

Initial release: SQLite-backed persistent memory, pure-Python TF-IDF recall
ranked by relevance/importance/recency, extractive compaction with
provenance, JSON export/import, CLI with JSON output. Standard library
only, zero network. Accepted into
[Awesome-Agent-Memory](https://github.com/TeleAI-UAGI/Awesome-Agent-Memory)
(Emerging projects, #191).
