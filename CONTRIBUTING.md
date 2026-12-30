# Contributing to zync

Thanks for considering a contribution! Bug reports, documentation fixes, adapter pull requests and benchmark scenarios are all welcome.

## Ways to contribute

- **Report a bug** with the OS, Python version, zync version (`zync --version`), the steps you ran, and the relevant output. For index problems, include `zync status` and `zync verify --json` (redact tokens and private document content).
- **Request a feature** by describing the workflow you are trying to support and what currently gets in the way. Larger features are best discussed in an issue before code is written.
- **Send a pull request** for bug fixes, tests, docs, new parsers, embedding providers or vector-store adapters.

## Development setup

Python 3.11+ is required; the test matrix covers 3.11–3.13 on Linux and Windows.

```bash
git clone https://github.com/wangxu-account/zync.git
cd zync
uv venv --python 3.11
uv pip install -e ".[dev]"      # or: python -m pip install -e ".[dev]"
```

## Checks before opening a pull request

```bash
pytest -q
ruff check src tests
python benchmarks/incremental_vs_full.py
```

The test suite must stay offline: tests that need embeddings use the deterministic hash embedder or a local HTTP mock, never a real provider. LanceDB tests write into pytest's temporary directory, so make sure temp is writable in your environment.

## Design principles to preserve

- **Stay a sync layer.** zync owns ingestion state, incremental embedding, snapshots, rollback and index drift. Retrieval, reranking and generation belong to the user's stack.
- **Never mix configurations silently.** Anything that changes chunk boundaries or vectors belongs in a fingerprint and must trigger the `--rebuild` guard.
- **Cache keys must include everything that affects the vector** (text hash, provider, model, dimensions, endpoint). Do not reuse vectors across models.
- **Do expensive remote work before destructive local work.** Embed first, then clear/upsert/delete the vector table, then commit the snapshot.
- **Keep mutations idempotent and crash-safe.** The active snapshot advances only after vectors and deletes succeed. Running the same command again must converge; `verify` and `repair` are the safety net.
- **Snapshots are immutable.** Rollback appends a new snapshot; repair never moves the active pointer.
- **Validate strictly, fail clearly.** Reject unknown config keys, return actionable messages and stable exit codes (0 ok, 1 runtime/drift, 2 config error, 3 rebuild required).

## Adding things

- **A parser**: return documents and chunks with stable ids and the documented metadata fields. Add golden tests for chunk boundaries and id stability, and bump `CHUNKER_VERSION` when tokenization or chunking behaviour changes.
- **An embedding provider**: implement the `Embedder` interface, include every vector-affecting setting in the fingerprint, validate count/dimension/finiteness, and add HTTP-mock tests for success and failure paths.
- **A vector store**: implement `upsert`, `delete`, `clear`, `entries` and `close`; upsert must be idempotent per `chunk_id`; add integration tests mirroring `tests/test_lancedb_store.py`.

## Pull request process

1. Open an issue first for changes that affect the state schema, CLI surface or chunking behaviour.
2. Keep pull requests focused; add tests for new behaviour and update the relevant docs.
3. Add a line under `[Unreleased]` in `CHANGELOG.md` when user-visible behaviour changes.
4. Make sure CI is green on Linux and Windows for all supported Python versions.

By contributing, you agree that your contributions are licensed under the Apache License 2.0.
