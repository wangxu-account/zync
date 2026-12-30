# Changelog

All notable changes to this project are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-30

Initial public release.

### Added

- CLI commands: `init`, `diff`, `sync`, `status`, `log`, `rollback`, `verify`, `repair` and `watch`.
- Structure-aware Markdown chunking (heading anchors, atomic code fences and tables, windowed oversized blocks with overlap) and plain-text chunking.
- Deterministic chunk ids and content-addressed storage so unchanged sections, renamed files and retitled ancestors do not trigger new embeddings.
- SQLite manifest with immutable snapshots, content store, embedding cache keyed by text hash and embedding fingerprint, and sync run history.
- OpenAI-compatible embedding provider with batching, retries, strict response validation and environment-variable API keys; offline hash embedder for demos and tests.
- Embedded LanceDB vector store adapter using idempotent delete-then-add upserts, plus an in-memory test store.
- Configuration fingerprint guard: chunking, embedding or vector-store target changes require `zync sync --rebuild`; `--rebuild` reuses cached vectors when safe.
- Rollback that restores older content as a new snapshot without touching source files.
- `verify` and `repair` for missing, orphaned, stale-fingerprint and duplicate vectors, including real store reconciliation.
- `watch` polling mode; single-writer lock file; crash-safe retry behaviour; JSON output modes and stable exit codes.
- Apache-2.0 license, English and Simplified Chinese READMEs, design notes, metadata schema documentation, reproducible offline benchmark, GitHub Actions CI and issue templates.

### Known limitations

- Markdown and plain text only; local file sources only; embedded LanceDB and OpenAI-compatible embeddings only.
- No atomic cross-store cutover during sync; `verify`/`repair` reconcile interrupted runs.
- Rollback is refused when the current configuration differs from the target snapshot's configuration.

[Unreleased]: https://github.com/wangxu-account/zync/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/wangxu-account/zync/releases/tag/v0.1.0
