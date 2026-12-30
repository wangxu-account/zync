# zync

[![CI](https://github.com/wangxu-account/zync/actions/workflows/ci.yml/badge.svg)](https://github.com/wangxu-account/zync/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

**English** | [简体中文](README.zh-CN.md)

> **Git-style incremental sync for RAG knowledge bases.** Re-embed only the chunks that changed — and keep snapshots, rollback and index repair when your knowledge base drifts.

`zync` sits between your documents and your vector database. It scans configured file sources, splits documents into structure-aware chunks, compares them with the active snapshot, and sends **only new or changed chunks** to your embedding provider. Deleted documents lose their vectors, moved or retitled sections reuse cached embeddings, and every sync is recorded as an immutable snapshot you can inspect and roll back to.

It is not another RAG framework: `zync` does not retrieve, generate or ship a chat UI. It is the missing sync and versioning layer that plugs into whatever retriever you already use.

## Why zync?

- **Stop paying for unchanged text.** Fixing one paragraph should not re-embed a 400-page handbook. zync plans changes at chunk level and reuses cached vectors whenever a chunk's text is unchanged.
- **Deletes that actually delete.** Removed files and rewritten sections have their stale vectors deleted instead of lingering in the store.
- **History you can use.** Every sync commits a snapshot. `zync log` shows what happened; `zync rollback` restores older content as a new snapshot.
- **Drift detection for free.** `zync verify` checks the vector index against the manifest. `zync repair` restores missing vectors, removes orphans and repairs stale fingerprints.
- **Small, local and hackable.** Python 3.11+, SQLite for state, embedded LanceDB for vectors, no server, no Docker, no account. A single lock file prevents concurrent writes.

## Quickstart

Requires Python 3.11 or newer.

```bash
git clone https://github.com/wangxu-account/zync.git
cd zync
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

Or install the package straight from GitHub (it is not on PyPI yet):

```bash
pip install "zync-rag @ git+https://github.com/wangxu-account/zync.git"
```

Try it without any API key, using the bundled offline hash embedder (for demos and tests only):

```bash
zync init my-kb --offline
cd my-kb
zync diff      # preview what would be embedded
zync sync      # apply changes and commit the first snapshot
zync verify    # confirm the vector index matches the snapshot
```

Or play with the bundled Lumen handbook demo from the repository root:

```bash
zync -c examples/demo/zync.toml sync
zync -c examples/demo/zync.toml status
```

## Use real embeddings

`zync init` writes a config that talks to an OpenAI-compatible `/embeddings` endpoint. With [Ollama](https://ollama.com) that is just:

```bash
ollama pull bge-m3
```

```toml
[embedding]
provider = "openai-compatible"
model = "bge-m3"
base_url = "http://localhost:11434/v1"   # any OpenAI-compatible endpoint
dimensions = 1024                      # optional; pin it when the provider supports it
# api_key_env = "OPENAI_API_KEY"       # env var holding the key; not needed for keyless local servers
```

- For a hosted endpoint, set `base_url` and `model`, export the environment variable named by `api_key_env`, and run `zync sync --rebuild` the first time. The key itself is never written to zync.toml or to the state database.
- Switching embedding provider/model/dimensions, chunking settings, or the vector-store target changes the configuration fingerprint. zync refuses a normal sync in that case and asks for `zync sync --rebuild`, so vectors from different models are never silently mixed.
- Token counts printed by zync are deterministic **heuristics** (CJK characters, word runs and punctuation). They size chunks and batches and estimate cost; they are not tokenizer-specific counts.

## 30-second demo

From `examples/demo`, with 8 documents and 30 chunks. After the first sync, one section of `guides/authentication.md` is edited, a section is appended to `getting-started/quickstart.md`, and `guides/monitoring.md` is added:

```text
$ zync -c examples/demo/zync.toml sync
docs  (0 files, 0 chunks -> 8 files, 30 chunks)
  + docs/getting-started/install.md        new       4 chunks
  + docs/getting-started/quickstart.md     new       4 chunks
  + docs/guides/authentication.md          new       4 chunks
  + docs/guides/deployments.md             new       4 chunks
  + docs/index.md                          new       3 chunks
  + docs/legacy/sso.md                     new       3 chunks
  + docs/operations/runbook.md             new       4 chunks
  + docs/operations/troubleshooting.md     new       4 chunks

Plan (full rebuild)
  embed     30 chunks  (~1,557 tokens)
  reuse     0 chunks  (embedding cache)
  vectors   clear table, upsert 30 rows

snapshot none -> (uncommitted) | embedding: hash-v1 (offline demo embedder, dims=64) | chunker: md-struct-v1
Imported: embedded 30 chunks (~1,557 tokens), reused 0, deleted 0.
Snapshot: a2f8635152ae (first snapshot)

# ... edit guides/authentication.md, append to getting-started/quickstart.md, add guides/monitoring.md ...

$ zync -c examples/demo/zync.toml diff
docs  (8 files, 30 chunks -> 9 files, 34 chunks)
  + docs/guides/monitoring.md              new       3 chunks
  ~ docs/getting-started/quickstart.md     modified  5 chunks
  ~ docs/guides/authentication.md          modified  4 chunks

Plan
  embed     5 chunks  (~209 tokens)
  reuse     0 chunks  (embedding cache)
  delete    1 vectors

snapshot a2f8635152ae -> (uncommitted) | embedding: hash-v1 (offline demo embedder, dims=64) | chunker: md-struct-v1

$ zync -c examples/demo/zync.toml sync
Synced: embedded 5 chunks (~209 tokens), reused 0, deleted 1.
Snapshot: a2f8635152ae -> 846175501212
```

The modified document lines show the document's total chunk count; the `embed`/`reuse`/`delete` numbers show exactly what sync will send to the provider. Snapshot ids depend on content and time, so yours will differ.

## How it works

```text
sources --> connectors --> parsers --> structure-aware chunker
                                            |
                                            v
                          content store (SQLite, content-addressed)
                                            |
             active snapshot --> diff planner --> plan
                                                    |
                       embedding cache + provider <-+
                                                    v
                                  vector store adapter (LanceDB)
                                                    |
                         apply vectors --> commit new snapshot
                                                    |
                                        verify / repair / rollback
```

1. **Scan**: configured file sources are read as UTF-8. Markdown is split into sections by heading hierarchy; code fences and tables are kept intact as atomic blocks, oversized blocks are windowed with overlap. Plain text is supported too.
2. **Fingerprint chunks**: a chunk id is derived from `(source, path, heading path, ordinal, text hash)`. If a section's text changes, only that chunk gets a new id. If a document is renamed or a heading above a section changes, the chunk id changes but its text hash does not, so the cached embedding is reused and only metadata is rewritten.
3. **Plan**: the fresh corpus is compared with the active snapshot's chunks. The plan lists chunks to embed, chunks to reuse from the embedding cache, metadata-only updates, and vectors to delete. On the very first sync or when the configuration fingerprint changed, zync plans a full rebuild (clear table, re-upsert everything, reusing cached vectors where possible).
4. **Apply**: uncached chunks are embedded in batches bounded by both chunk count and estimated tokens, and every successful batch is cached immediately. Only then is the vector store touched: upserts are idempotent deletes-by-id followed by adds, stale vectors are removed, and finally a new immutable snapshot is committed in one SQLite transaction. If a run dies halfway, `zync sync` again; cached embeddings are not paid for twice.
5. **Verify / repair / rollback**: `verify` compares the store ids and embedding fingerprints with the manifest. `repair` re-embeds only what is missing and deletes orphans. `rollback` reconstructs an older snapshot from the content store and embedding cache, then commits it as a **new** snapshot on top of the current one.

Deeper design notes and the SQLite schema are in [docs/design.md](docs/design.md).

## Commands

All commands accept `-c/--config PATH` before the command name (default `zync.toml`).

| Command | What it does |
| --- | --- |
| `zync init [DIR] [--offline] [--force]` | Create `zync.toml` and a sample `docs/` folder. `--offline` uses the hash embedder; `--force` overwrites an existing config. |
| `zync diff [--rebuild] [--json]` | Preview the next sync without changing anything. |
| `zync sync [--rebuild] [-m MSG] [--json]` | Embed changed chunks, update vectors, commit a snapshot. `--rebuild` is required after chunking, embedding or vector-store config changes. |
| `zync status` | Show the active snapshot, configuration, drift status and last run. |
| `zync log [--json]` | List snapshots, newest first; `*` marks the active one. |
| `zync rollback SNAPSHOT [-m MSG] [--json]` | Restore older content as a new snapshot. `SNAPSHOT` may be a unique prefix. |
| `zync verify [--json]` | Compare the vector index with the active snapshot and configuration. Exit code 1 on drift. |
| `zync repair [--json]` | Reconcile missing, orphaned, stale-fingerprint or duplicate vectors. Refuses if configuration drifted; use `sync --rebuild` for that. |
| `zync watch [--interval 2.0]` | Poll sources and sync automatically on changes. |

Exit codes: `0` success, `1` runtime or index-drift error, `2` invalid configuration, `3` rebuild required. `--json` output is pure JSON on stdout; progress goes to stderr.

## Configuration

`zync.toml` is strict: unknown keys are rejected so typos do not silently change behaviour. Relative paths are resolved against the directory containing the config file.

| Section | Keys (defaults) |
| --- | --- |
| `[sources.<id>]` | `type` (`files`), `path` (required), `include` (`["**/*.md", "**/*.txt"]`), `ignore` (`[]`). Source ids may contain letters, digits, `_`, `-`, `.`. `.md`, `.markdown` and `.txt` are parsed; other matched files are skipped with a warning. `.git/` and `.zync/` are always ignored. |
| `[chunking]` | `max_tokens` (`512`, 32–8192), `overlap` (`64`, must be smaller than `max_tokens`). Both use heuristic tokens. |
| `[embedding]` | `provider` (`openai-compatible` or `hash`), `model`, `base_url`, `api_key_env` (`OPENAI_API_KEY`), `dimensions` (optional; `64` for hash), `batch_size` (`32`), `max_batch_tokens` (`8192`), `timeout` (`60.0` seconds). |
| `[vector_store]` | `type` (`lancedb`), `path` (`.zync/vectors`), `table` (`knowledge`; letters, digits, `_`, `-` only). |
| `[state]` | `path` (`.zync/state.db`). |

Runtime files live under `.zync/` (state database, embedding cache, content store, vector table, lock file) and should stay out of version control. The embedding API key is read from the environment variable named by `api_key_env`; leave the variable unset for keyless local servers.

## Benchmark: full re-embedding vs zync

Run the reproducible benchmark yourself:

```bash
python benchmarks/incremental_vs_full.py
```

It copies the demo handbook into a temporary workspace, uses the deterministic offline hash embedder, and applies a sequence of edits while counting how many chunks each approach sends to the provider. Current results:

| Step | Operation | Docs | Chunks | Full re-embed | zync embed | Reused cache |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Initial import | 8 | 30 | 30 | 30 | 0 |
| 1 | Edit one section of authentication.md | 8 | 30 | 30 | 1 | 0 |
| 2 | Append a section to quickstart.md | 8 | 31 | 31 | 1 | 0 |
| 3 | Add guides/monitoring.md (3 chunks) | 9 | 34 | 34 | 3 | 0 |
| 4 | Edit one table row in deployments.md | 9 | 34 | 34 | 1 | 0 |
| 5 | Delete legacy/sso.md | 8 | 31 | 31 | 0 | 0 |
| 6 | Rename operations/runbook.md | 8 | 31 | 31 | 0 | 4 |
| 7 | Edit one section of troubleshooting.md | 8 | 31 | 31 | 1 | 0 |
| 8 | Rename the H1 of index.md | 8 | 31 | 31 | 1 | 2 |

Across the 9 steps, full re-embedding would send **283 chunks** to the embedding provider. zync embedded **38 chunks** — **245 fewer (86.6% reduction)** — in 7 provider calls. Rolling back to the initial snapshot embedded 0 chunks, reused 13 cached vectors and removed 14 stale ones; `verify` passed afterwards.

This measures embedding volume across a fixed edit stream from the bundled [benchmark script](benchmarks/incremental_vs_full.py). It is not a retrieval-quality benchmark, and savings depend on your document churn: a large rewrite that changes many sections will embed more. The script also supports `--json` and `--workdir`.

## Using the index from your retriever

zync writes one row per chunk into the configured LanceDB table. The vector column is named `vector`; the metadata columns form the integration contract:

| Column | Meaning |
| --- | --- |
| `chunk_id` | Stable id for this chunk occurrence inside a snapshot |
| `vector` | Embedding (`fixed_size_list<float32>[dimensions]`) |
| `text_hash` | SHA-256 of the chunk text; join to the state store for the text |
| `token_count` | Heuristic token count used for sizing and cost estimates |
| `source_id`, `path` | Configured source id and file path relative to it |
| `title` | Document title (first H1, or a humanised file stem) |
| `anchor` | Heading path, e.g. `Authentication > Rotating a token` |
| `ordinal` | Position of the chunk among siblings with the same anchor |
| `embed_fingerprint` | Embedding provider/model/dimension fingerprint that produced the vector |

```python
import lancedb

db = lancedb.connect(".zync/vectors")
table = db.open_table("knowledge")            # table name from [vector_store]
hits = table.search(query_vector).limit(5).to_list()
for hit in hits:
    print(hit["source_id"], hit["path"], hit["anchor"], hit["_distance"])
```

`query_vector` must come from the same embedding model configuration as the indexed rows. Full field notes and a metadata example are in [docs/metadata-schema.md](docs/metadata-schema.md).

## Not in v0.1

- **Parsers**: Markdown and plain text only. PDF, DOCX and HTML parsing are not included yet.
- **Sources**: local files only. Git, URL, object-storage and SaaS connectors are roadmap items.
- **Stores and providers**: embedded LanceDB plus OpenAI-compatible `/embeddings` endpoints (and the offline hash embedder). No Chroma, pgvector or Qdrant adapters yet.
- **Retrieval**: no retriever, reranker, prompt or chat interface. Use the metadata contract with your existing stack.
- **Configuration changes**: a normal `sync` refuses after a chunking, embedding or vector-store target change. `rollback` to a snapshot built under a different configuration is refused; restore the matching config or rebuild first.
- **Live-query consistency**: queries against the same table during a sync can briefly see a mix of old and new rows. The manifest advances only after vectors and deletes succeed; `verify`/`repair` reconcile an interrupted run.
- **Misc**: single writer per project via a lock file (a stale lock after a hard kill must be removed manually); approximate token counts; setting a model behind a mutable alias that changes output dimensions is not auto-detected — pin `dimensions` or model versions.

## Roadmap

- v0.2: PDF/DOCX/HTML parsers, Git repository and sitemap sources, `watch` debouncing, Chroma adapter, LangChain/LlamaIndex examples, MCP server for inspecting and syncing knowledge bases from agents.
- v0.3: Notion/Feishu/Confluence connectors, pgvector/Qdrant adapters, zero-downtime embedding model migration, per-source access-control metadata.
- Always welcome: adapter contributions, benchmark scenarios and documentation fixes. Open an issue to discuss larger changes first.

## Development

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"      # or: python -m pip install -e ".[dev]"
pytest -q
ruff check src tests
python benchmarks/incremental_vs_full.py
```

The test suite covers configuration validation, Markdown chunking invariants, planner edge cases, incremental sync, cache reuse on moves, rebuilds after config changes, failure/retry behaviour, rollback, verify/repair, real LanceDB writes, an HTTP mock of the embedding endpoint, and CLI workflows. CI runs the tests on Ubuntu and Windows with Python 3.11–3.13.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and [CHANGELOG.md](CHANGELOG.md) for release notes.

## License

Apache License 2.0 — see [LICENSE](LICENSE). zync is an independent project; the name is short for nothing in particular.
