# zync design notes

This document describes how zync 0.1 works internally: the data model, the sync algorithm, the invariants it tries to keep and the trade-offs behind them. It matches the behaviour of version 0.1.0.

## Goals and non-goals

**Goals**

- Make incremental maintenance of a RAG knowledge base the default: unchanged chunk text must never be sent to an embedding provider again, even after renames or insertions elsewhere.
- Keep a local, inspectable history of knowledge states (snapshots) that can be restored.
- Detect and repair drift between the manifest and the vector index.
- Stay small, local and framework-agnostic: SQLite, embedded LanceDB, a CLI and a small Python API.

**Non-goals for 0.1**

- Retrieval, reranking, prompting or generation.
- A server, scheduler or distributed workers (the lock file enforces a single writer).
- Parsing arbitrary office formats or crawling remote sources.
- Atomic cross-store transactions between SQLite and LanceDB.

## Data model

| Concept | Where it lives | Notes |
| --- | --- | --- |
| Source | `zync.toml` `[sources.<id>]` | Local directory with include/ignore globs. Only `files` sources exist in 0.1. |
| Document | `snapshot_documents` | `(source_id, path)` plus title, content hash and chunk counts. |
| Chunk | `snapshot_chunks` + `texts` | Chunk metadata in the snapshot; text deduplicated by hash in the content store. |
| Embedding | `embeddings` | Cached vector per `(text_hash, embed_fingerprint)`. |
| Snapshot | `snapshots` + `meta.active_snapshot` | Immutable manifest of one knowledge state and the configuration that produced it. |
| Vector index | LanceDB table | Derived data: one row per chunk of the active snapshot. |
| Run | `runs` | Every mutating command records status, snapshots and stats as JSON. |

The manifest is the source of truth for *what the active snapshot contains*. The vector table is a derived index. This is why the index can be verified and repaired, and why a corrupted or emptied vector table never destroys the ability to rebuild.

## State database

A single SQLite file at `.zync/state.db` (WAL journal, foreign keys enabled) holds:

- `snapshots(id, parent_id, created_at, message, chunker_fingerprint, embedding_fingerprint, store_fingerprint, config_json, documents_count, chunks_count, estimated_tokens, source)`
- `snapshot_documents(snapshot_id, source_id, path, title, content_hash, chunks_count, estimated_tokens)`
- `snapshot_chunks(snapshot_id, chunk_id, text_hash, token_count, source_id, path, title, anchor, ordinal)`
- `texts(text_hash, text)` — the content store. It keeps old chunk text so rollback and repair do not need to re-read source files.
- `embeddings(text_hash, embed_fingerprint, dimensions, vector, created_at)` — vectors are packed little-endian float32 blobs.
- `runs(id, command, started_at, finished_at, status, base_snapshot, new_snapshot, stats_json, error)`
- `meta(key, value)` — currently `schema_version` and `active_snapshot`.

`config_json` stores the public configuration (paths, include/ignore globs, chunking, embedding settings without secrets, vector-store settings) for debugging. API keys are only read from the environment variable named by `embedding.api_key_env`.

## Chunking and chunk identity

Markdown is interpreted with a small line-oriented parser:

- ATX headings (`#` to `######`) outside fenced code blocks start a new section. The heading stack gives each section an `anchor` such as `Authentication > Rotating a token`.
- A heading immediately followed by a deeper heading has no body of its own and emits no chunk; its text still appears in the anchors of its descendants. Text before the first heading gets the anchor `(preamble)`; plain-text files use `(text)`.
- A section body is split into blocks: paragraphs, fenced code blocks and tables (consecutive lines starting with `|`). Code fences and tables are atomic as long as they fit in `chunking.max_tokens`.
- Blocks are packed greedily up to `max_tokens`. When a single block exceeds the limit it is split into sliding token windows of size `max_tokens` with stride `max_tokens - overlap`. When a normal chunk is flushed because the next block would overflow, its last `overlap` tokens seed the next chunk if they still fit.
- Token counts use a dependency-free heuristic: each CJK ideograph is a token, each run of other word characters is a token, and each remaining punctuation or symbol character is a token. It is deterministic and offline but is **not** a model tokenizer.

Each chunk gets:

```text
text_hash = sha256(text)
chunk_id  = 'c_' + sha256(source_id, path, anchor, ordinal, text_hash)[:24 hex]
```

The fields are joined with a unit separator before hashing. `ordinal` counts chunks within the same `(source, path, anchor)`, so two identical sections under different headings stay distinct.

Consequences:

- Editing one section changes only that chunk's id. Other chunks keep their ids and are untouched.
- Renaming a file or changing an ancestor heading changes ids, but not text hashes. The new chunks are therefore classified as cache hits: no provider call, only vector metadata is rewritten.
- Changing the chunking algorithm or parameters changes which chunks exist. `CHUNKER_VERSION` and the chunking parameters are part of the chunker fingerprint, so this always triggers a full rebuild (see below). Any change to tokenization must bump `CHUNKER_VERSION`.

Supported files are `.md`, `.markdown` and `.txt`, decoded as UTF-8 with an optional BOM stripped and CRLF/CR normalised to LF. `.git` and `.zync` path components are always skipped. Include/ignore patterns are `fnmatch`-style against the POSIX relative path; a leading `**/` also matches zero directories. Non-empty files that match `include` but have an unsupported suffix produce a warning; unreadable files and binary-looking files (containing NUL) are skipped with a warning.

## Configuration fingerprints and rebuild rules

Three fingerprints are stored with each snapshot:

- **Chunker**: `md-struct-v1|max_tokens=<n>|overlap=<n>`.
- **Embedding**: provider, model, configured dimensions (or `auto`), and the normalised base URL for `openai-compatible`; `hash-v1|dims=<n>` for the offline embedder.
- **Vector-store target**: type, table name and the configured path string.

When the active snapshot's fingerprints differ from the current configuration, `diff` shows the reasons and a full-rebuild preview, and `sync` exits with code 3 unless `--rebuild` is passed. This prevents vectors from different models or dimensions from being mixed into one table without warning.

Rebuild modes:

- **First sync** — the target table is cleared, then every chunk is upserted; cached embeddings are reused where their fingerprint and dimensions match.
- **`sync --rebuild` after a config change** — same as above; a new snapshot is committed with the new fingerprints. With only the chunker changed, or only the store target changed, embedding text is usually identical, so the cache serves most or all vectors. Changing the embedding fingerprint requires new embeddings unless the cache already holds vectors for that fingerprint (for example after switching back).
- **Forced `sync --rebuild` with no config/content change** — the vector table is rebuilt from the cache, but the knowledge state is unchanged, so no new snapshot is committed; the run records `snapshot_created: false`.

## Planning

`build_plan` compares the scanned corpus (`source_id`, `path`, `content_hash`, chunk records) with the active snapshot and produces:

- document diffs grouped as added, changed, removed and unchanged (a document is changed when any stored field differs, including its chunk count);
- `to_embed`: chunks that must be sent to the embedding provider;
- `reused`: new or moved chunks whose `(text_hash, embed_fingerprint)` is already in the cache;
- `meta_updates`: chunks with the same id but changed metadata (title, anchor, ordinal, token count) whose vectors are cached — kept for forward compatibility, though most metadata changes currently also change the chunk id;
- `to_delete`: active chunk ids absent from the new corpus;
- `rebuild_required`/`rebuild_reasons`, `clear_store`, `content_changed`, `snapshot_changed`, and estimated token counts.

A plan is a **no-op** only when no rebuild is requested or required and neither documents nor chunks changed. A document whose content hash changed but whose chunks are identical still produces a snapshot (so the document record stays current) even though no vectors change.

## Applying a plan

The executor deliberately does the expensive remote work before destructive local work:

1. Embed `to_embed` in batches bounded by `embedding.batch_size` and `embedding.max_batch_tokens`. Validate vector count, dimensions and finiteness. Cache each batch in `embeddings` immediately.
2. If `clear_store`, drop the vector table; otherwise leave existing rows in place until step 3.
3. Upsert rows for `to_embed + reused + meta_updates`, in batches of 256 chunks. Every vector is read back from the cache; a missing entry is an internal `StateError`. The LanceDB adapter implements a row upsert as delete-by-`chunk_id` followed by add.
4. Delete the ids in `to_delete` (empty for rebuilds, because the whole table was dropped).
5. Generate the new snapshot id and commit snapshot metadata, snapshot documents/chunks, new text rows and the active pointer in one SQLite transaction. Finish the `runs` row with success or failure.

Failure behaviour:

- If embedding fails, the vector store has not been touched. The active snapshot is unchanged, the run is recorded as failed, and a retry reuses batches that were already cached.
- If a store operation fails halfway, the active snapshot is still the old one. Running `sync` again recomputes the same plan and repeats idempotent upserts/deletes. `verify` exposes the drift in the meantime.
- If the process dies after store operations but before the snapshot transaction, the same reasoning applies: the next sync plans against the old active snapshot and converges.
- There is no two-phase commit across SQLite and LanceDB. Live queries against the vector table can therefore observe a mix of old and new rows during apply; the manifest never points at a partially written snapshot. Atomic cutover (for example a snapshot column plus filtered queries) is future work.

A re-entrant lock file (`.zync/zync.lock`, created with `O_CREAT|O_EXCL`) wraps mutating operations: `sync`, `rollback` and `repair`. Read-only commands do not take the lock. A lock left behind by a hard kill must be removed manually.

## Snapshots, ids and rollback

A snapshot id is the first 12 hex characters of a SHA-256 over the parent id, timestamp, message, three fingerprints, document signatures (`source/path:content_hash`) and chunk signatures (`chunk_id:title`). Snapshots are immutable once committed. `meta.active_snapshot` points at the current one; `parent_id` links history.

`rollback <ref>` works as follows:

1. Resolve the reference by exact id or unique prefix.
2. Require that the target snapshot's three fingerprints match the current configuration; otherwise refuse, because the current embedding model/store cannot safely serve that content. Restore the matching config or rebuild the desired content instead.
3. Load the target's documents, chunks and stored text from the state database and build a normal plan against the active snapshot.
4. Apply the plan (no store clear), then commit a **new** snapshot whose parent is the previous active snapshot and whose `source` is `rollback`. The default message is `Rollback to <target-id>`.

This mirrors `git revert`: history is append-only and a rollback is itself a change you can audit and roll back. If the content is already identical to the active snapshot, rollback is a no-op. Source files are never modified, so the next `sync` will apply whatever the files currently say.

## Verify and repair

`verify` loads the active snapshot's chunk ids and the store's `(chunk_id, embed_fingerprint)` rows and reports:

- `missing`: expected ids absent from the store;
- `orphans`: store ids not in the active snapshot;
- `wrong_fingerprint`: ids present with a fingerprint different from the snapshot's embedding fingerprint;
- `duplicates`: ids that occur more than once in the store;
- `config_drift`: current configuration fingerprints differ from the active snapshot's.

The report is OK only when the index is clean and there is no configuration drift. `verify` does not mutate anything and exits 1 on drift.

`repair` refuses to run when configuration drift exists (use `sync --rebuild` instead). Otherwise:

- A clean report is a no-op.
- Duplicate ids trigger a full clear and re-upsert of all active chunks; duplicates cannot be removed reliably with row-level deletes.
- Otherwise missing and wrong-fingerprint chunks are upserted (re-embedded only when no cached vector exists for the current fingerprint/dimensions) and orphan rows are deleted.
- The report is recomputed afterwards; non-convergence marks the run failed. Repair does not create a snapshot or move the active pointer.

## Embedding providers and cache

- **`hash`** — offline feature hashing with BLAKE2b into a fixed number of dimensions, L2-normalised. Deterministic, no network, no semantic meaning; intended for tests, docs and CI.
- **`openai-compatible`** — POSTs `{"model", "input", optional "dimensions"}` to `{base_url}/embeddings` (a `base_url` already ending in `/embeddings` is used as-is). The API key is read from the environment variable named by `api_key_env` and sent as a bearer token only when present. Responses must contain one non-empty, finite float vector per input; items are ordered by `index`; `usage.prompt_tokens` is recorded when supplied.

HTTP 429, 500, 502, 503, 504 and network errors are retried up to three attempts in total with exponential backoff (1 s, 2 s) and `Retry-After` (capped at 10 s when numeric). Other HTTP errors fail immediately with a hint for 401/403 (API key) and 404 (base URL/model).

The cache key is `(text_hash, embed_fingerprint)`, and the stored embedding also records its dimension. A cached vector with the wrong dimension for the current configuration is treated as a miss and overwritten after re-embedding. Vectors are stored as float32; this is also the precision exposed by the LanceDB table. Because the provider/model/dimension/base URL are part of the fingerprint, changing models never reuses vectors computed by another model. Two limits remain: swapping the model behind a mutable alias without changing the name is not detected until a dimension mismatch surfaces as an error (set `dimensions` or pin model versions), and individual chunks are not given per-item token usage — token totals are estimated heuristically.

## Vector store adapters

The engine talks to a store through `upsert(rows)`, `delete(ids)`, `clear()`, `entries()` and `close()`.

`LanceDBStore` imports `lancedb` lazily so `zync --help` and metadata commands stay fast. The table is created on the first upsert with columns `chunk_id`, `vector` (fixed-size list of float32), `text_hash`, `token_count`, `source_id`, `path`, `title`, `anchor`, `ordinal` and `embed_fingerprint`. Rows are upserted by deleting matching ids with a SQL `IN` predicate (batches of 256 records, 200 ids per delete) and then adding the new rows; stale vectors are deleted in batches of 200 ids. Row updates use delete-then-add instead of LanceDB's `merge_insert`, which failed with a temp-directory permission error on some Windows setups during development; the manual sequence is portable and idempotent. `clear()` drops the table. `entries()` reads the id and fingerprint columns through Arrow. `MemoryVectorStore` implements the same semantics in memory for tests.

The metadata column set is part of the public integration contract; see [metadata-schema.md](metadata-schema.md). Adding columns is considered additive, renaming or removing them requires a major-version note.

## Known limits and future work

- No PDF/DOCX/HTML parsing and no remote connectors yet; the source and parser layers are separate modules to make those additive.
- No atomic snapshot cutover in the vector table and no concurrent-writer coordination beyond the lock file.
- Rollback requires the matching configuration; cross-configuration rollback would need multi-index storage.
- The chunker's structural heuristics target Markdown; heavily edited tables or unclosed fences may produce larger chunks than expected (the token limit still applies to windows of oversized blocks).
- Per-chunk embedding token accounting, priced cost estimates, adapter-level retries and migration tooling for future state schemas are candidates for later releases.
