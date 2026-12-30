'''Sync engine: plan, apply vectors, commit snapshots, roll back and repair.'''

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from .chunker import Chunk, ChunkMeta, Corpus, build_corpus
from .config import Config, load_config
from .embeddings import Embedder, create_embedder
from .errors import EmbeddingError, LockError, RebuildRequiredError, SnapshotError, StateError, ZyncError
from .planner import Plan, build_plan
from .state import Manifest, SnapshotInfo
from .stores import LanceDBStore, VectorRow, VectorStore
from .util import sha256_text, utc_now_iso

ProgressFn = Callable[[str], None] | None
PlanFn = Callable[[Plan], None] | None

_ROW_BATCH = 256


@dataclass
class SyncResult:
    changed: bool
    snapshot: SnapshotInfo | None
    previous_snapshot_id: str | None
    plan: Plan
    embedded_chunks: int = 0
    embedded_tokens_estimated: int = 0
    embedded_tokens_reported: int | None = None
    reused_chunks: int = 0
    meta_updated_chunks: int = 0
    upserted_vectors: int = 0
    removed_vectors: int = 0
    embed_batches: int = 0
    rebuilt: bool = False
    snapshot_created: bool = False
    message: str = ''
    operation: str = 'sync'

    def to_dict(self) -> dict[str, Any]:
        return {
            'changed': self.changed,
            'operation': self.operation,
            'message': self.message,
            'previous_snapshot_id': self.previous_snapshot_id,
            'snapshot': self.snapshot.to_dict() if self.snapshot else None,
            'snapshot_created': self.snapshot_created,
            'rebuilt': self.rebuilt,
            'embedded_chunks': self.embedded_chunks,
            'embedded_tokens_estimated': self.embedded_tokens_estimated,
            'embedded_tokens_reported': self.embedded_tokens_reported,
            'embed_batches': self.embed_batches,
            'reused_chunks': self.reused_chunks,
            'meta_updated_chunks': self.meta_updated_chunks,
            'upserted_vectors': self.upserted_vectors,
            'removed_vectors': self.removed_vectors,
        }


@dataclass
class VerifyReport:
    active_snapshot: str
    expected_chunks: int
    store_rows: int
    missing: list[str] = field(default_factory=list)
    orphans: list[str] = field(default_factory=list)
    wrong_fingerprint: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    config_drift: list[str] = field(default_factory=list)

    @property
    def index_ok(self) -> bool:
        return not (self.missing or self.orphans or self.wrong_fingerprint or self.duplicates)

    @property
    def ok(self) -> bool:
        return self.index_ok and not self.config_drift

    def to_dict(self) -> dict[str, Any]:
        return {
            'active_snapshot': self.active_snapshot,
            'expected_chunks': self.expected_chunks,
            'store_rows': self.store_rows,
            'missing': list(self.missing),
            'orphans': list(self.orphans),
            'wrong_fingerprint': list(self.wrong_fingerprint),
            'duplicates': list(self.duplicates),
            'config_drift': list(self.config_drift),
            'index_ok': self.index_ok,
            'ok': self.ok,
        }


@dataclass
class RepairResult:
    changed: bool
    report_before: VerifyReport
    report_after: VerifyReport
    embedded_chunks: int = 0
    embedded_tokens_estimated: int = 0
    embedded_tokens_reported: int | None = None
    reused_chunks: int = 0
    upserted_vectors: int = 0
    removed_vectors: int = 0
    rebuilt: bool = False
    message: str = ''

    def to_dict(self) -> dict[str, Any]:
        return {
            'changed': self.changed,
            'message': self.message,
            'report_before': self.report_before.to_dict(),
            'report_after': self.report_after.to_dict(),
            'embedded_chunks': self.embedded_chunks,
            'embedded_tokens_estimated': self.embedded_tokens_estimated,
            'embedded_tokens_reported': self.embedded_tokens_reported,
            'reused_chunks': self.reused_chunks,
            'upserted_vectors': self.upserted_vectors,
            'removed_vectors': self.removed_vectors,
            'rebuilt': self.rebuilt,
        }


class Zync:
    '''Programmatic API for a zync project.'''

    def __init__(
        self,
        config: Config,
        manifest: Manifest | None = None,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
    ):
        self.config = config
        self.manifest = manifest if manifest is not None else Manifest(config.state_path)
        self._embedder = embedder
        self._store = store

    @classmethod
    def from_config(cls, path: str | os.PathLike[str] = 'zync.toml', **kwargs: Any) -> Zync:
        return cls(load_config(path), **kwargs)

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = create_embedder(self.config.embedding)
        return self._embedder

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            if self.config.vector_store.type != 'lancedb':
                raise StateError(f'Unsupported vector store type: {self.config.vector_store.type}')
            self._store = LanceDBStore(self.config.vector_path, self.config.vector_store.table)
        return self._store

    def close(self) -> None:
        if self._store is not None:
            with contextlib.suppress(Exception):
                self._store.close()
        with contextlib.suppress(Exception):
            self.manifest.close()

    def __enter__(self) -> Zync:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # --- helpers ----------------------------------------------------------

    def _configured_dimensions(self) -> int | None:
        if self.config.embedding.provider == 'hash':
            return self.config.embedding.dimensions or 64
        return self.config.embedding.dimensions

    @contextlib.contextmanager
    def _lock(self) -> Iterator[None]:
        lock_path = self.config.lock_path
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise LockError(
                f'Another zync process appears to be running (lock file: {lock_path}). '
                'If you are sure none is running, delete the lock file and retry.'
            ) from exc
        try:
            os.write(fd, f'pid={os.getpid()} started={utc_now_iso()}'.encode())
            os.close(fd)
            yield
        finally:
            with contextlib.suppress(FileNotFoundError, OSError):
                os.unlink(lock_path)

    def _chunk_from_meta(self, meta: ChunkMeta) -> Chunk:
        return Chunk(
            chunk_id=meta.chunk_id,
            text=self.manifest.get_text(meta.text_hash),
            text_hash=meta.text_hash,
            token_count=meta.token_count,
            source_id=meta.source_id,
            path=meta.path,
            title=meta.title,
            anchor=meta.anchor,
            ordinal=meta.ordinal,
        )

    def _corpus_from_snapshot(self, snapshot_id: str) -> Corpus:
        documents = self.manifest.get_documents(snapshot_id)
        metas = self.manifest.get_chunks(snapshot_id)
        chunks = [self._chunk_from_meta(meta) for meta in metas]
        return Corpus(documents=documents, chunks=chunks, warnings=[])

    def _theoretical_snapshot_id(
        self, plan: Plan, parent_id: str | None, created_at: str, message: str
    ) -> str:
        doc_sig = '|'.join(
            f'{doc.source_id}/{doc.path}:{doc.content_hash}'
            for doc in sorted(plan.current_documents, key=lambda d: (d.source_id, d.path))
        )
        chunk_sig = '|'.join(sorted(f'{chunk.chunk_id}:{chunk.title}' for chunk in plan.current_chunks))
        payload = '\n'.join(
            (
                parent_id or '',
                created_at,
                message,
                self.config.chunker_fingerprint(),
                self.config.embedding_fingerprint(),
                self.config.store_fingerprint(),
                doc_sig,
                chunk_sig,
            )
        )
        return sha256_text(payload)[:12]

    def _default_sync_message(self, plan: Plan) -> str:
        if plan.first_sync:
            return 'Initial import'
        if plan.rebuild_required:
            return 'Rebuild after configuration change'
        doc_bits: list[str] = []
        if plan.docs_added:
            doc_bits.append(f'+{len(plan.docs_added)} docs')
        if plan.docs_changed:
            doc_bits.append(f'~{len(plan.docs_changed)} docs')
        if plan.docs_removed:
            doc_bits.append(f'-{len(plan.docs_removed)} docs')
        chunk_bits: list[str] = []
        if plan.to_embed:
            chunk_bits.append(f'{len(plan.to_embed)} embedded')
        if plan.reused:
            chunk_bits.append(f'{len(plan.reused)} reused')
        if plan.to_delete:
            chunk_bits.append(f'{len(plan.to_delete)} deleted')
        prefix = ', '.join(doc_bits) if doc_bits else 'metadata update'
        suffix = ', '.join(chunk_bits) if chunk_bits else 'no chunk changes'
        return f'Sync: {prefix} ({suffix})'

    def _make_batches(self, chunks: list[Chunk]) -> list[list[Chunk]]:
        batch_size = self.config.embedding.batch_size
        max_tokens = self.config.embedding.max_batch_tokens
        batches: list[list[Chunk]] = []
        current: list[Chunk] = []
        current_tokens = 0
        for chunk in chunks:
            if current and (len(current) >= batch_size or current_tokens + chunk.token_count > max_tokens):
                batches.append(current)
                current = []
                current_tokens = 0
            current.append(chunk)
            current_tokens += chunk.token_count
        if current:
            batches.append(current)
        return batches

    def _embed_chunks(self, chunks: list[Chunk], progress: ProgressFn = None) -> tuple[int, int, int | None, int]:
        if not chunks:
            return 0, 0, None, 0
        embedder = self.embedder
        embed_fp = self.config.embedding_fingerprint()
        batches = self._make_batches(chunks)
        embedded = 0
        estimated = 0
        reported_total = 0
        reported_any = False
        expected_dims = embedder.dimensions
        for batch_index, batch in enumerate(batches, start=1):
            if progress is not None:
                progress(f'Embedding batch {batch_index}/{len(batches)} ({len(batch)} chunks) ...')
            response = embedder.embed([chunk.text for chunk in batch])
            if len(response.vectors) != len(batch):
                raise EmbeddingError(
                    f'Embedding provider returned {len(response.vectors)} vectors for a batch of {len(batch)} chunks'
                )
            for chunk, raw_vector in zip(batch, response.vectors, strict=True):
                if not raw_vector:
                    raise EmbeddingError(f'Embedding provider returned an empty vector for chunk {chunk.chunk_id}')
                if expected_dims is None:
                    expected_dims = len(raw_vector)
                elif len(raw_vector) != expected_dims:
                    raise EmbeddingError(
                        f'Embedding dimension mismatch: expected {expected_dims}, got {len(raw_vector)}. '
                        'Set embedding.dimensions explicitly and run `zync sync --rebuild`.'
                    )
                vector = [float(value) for value in raw_vector]
                if not all(math.isfinite(value) for value in vector):
                    raise EmbeddingError('Embedding provider returned NaN or infinite values')
                self.manifest.put_embedding(chunk.text_hash, embed_fp, vector)
            embedded += len(batch)
            estimated += sum(chunk.token_count for chunk in batch)
            if response.prompt_tokens is not None:
                reported_any = True
                reported_total += response.prompt_tokens
        return embedded, estimated, (reported_total if reported_any else None), len(batches)

    def _apply_vectors(
        self,
        *,
        clear_store: bool,
        to_embed: Sequence[Chunk],
        cached_chunks: Sequence[Chunk],
        meta_updates: Sequence[Chunk],
        delete_ids: Sequence[str],
        progress: ProgressFn = None,
    ) -> dict[str, Any]:
        embed_fp = self.config.embedding_fingerprint()
        embedded, estimated, reported, batches = self._embed_chunks(list(to_embed), progress=progress)
        stats: dict[str, Any] = {
            'embedded_chunks': embedded,
            'embedded_tokens_estimated': estimated,
            'embedded_tokens_reported': reported,
            'embed_batches': batches,
            'reused_chunks': len(cached_chunks),
            'meta_updated_chunks': len(meta_updates),
            'upserted_vectors': 0,
            'removed_vectors': 0,
        }
        if clear_store:
            if progress is not None:
                progress('Clearing vector table ...')
            self.store.clear()
        rows_to_write: list[Chunk] = [*to_embed, *cached_chunks, *meta_updates]
        upserted = 0
        for start in range(0, len(rows_to_write), _ROW_BATCH):
            batch = rows_to_write[start:start + _ROW_BATCH]
            rows: list[VectorRow] = []
            for chunk in batch:
                vector = self.manifest.get_embedding(chunk.text_hash, embed_fp, self.embedder.dimensions)
                if vector is None:
                    raise StateError(
                        f'Embedding cache miss for chunk {chunk.chunk_id} during apply; re-run the command to retry.'
                    )
                rows.append(
                    VectorRow(
                        chunk_id=chunk.chunk_id,
                        vector=vector,
                        meta=chunk.meta,
                        embed_fingerprint=embed_fp,
                    )
                )
            if progress is not None:
                progress(f'Writing vectors {min(upserted + len(batch), len(rows_to_write))}/{len(rows_to_write)} ...')
            self.store.upsert(rows)
            upserted += len(batch)
        stats['upserted_vectors'] = upserted
        ids = list(delete_ids)
        if ids:
            if progress is not None:
                progress(f'Deleting {len(ids)} stale vectors ...')
            self.store.delete(ids)
            stats['removed_vectors'] = len(ids)
        return stats

    @staticmethod
    def _result_from_sync(
        plan: Plan,
        active: SnapshotInfo | None,
        snapshot: SnapshotInfo | None,
        stats: dict[str, Any],
        snapshot_created: bool,
        message: str,
    ) -> SyncResult:
        return SyncResult(
            changed=True,
            snapshot=snapshot,
            previous_snapshot_id=active.id if active else None,
            plan=plan,
            embedded_chunks=stats['embedded_chunks'],
            embedded_tokens_estimated=stats['embedded_tokens_estimated'],
            embedded_tokens_reported=stats['embedded_tokens_reported'],
            reused_chunks=stats['reused_chunks'],
            meta_updated_chunks=stats['meta_updated_chunks'],
            upserted_vectors=stats['upserted_vectors'],
            removed_vectors=stats['removed_vectors'],
            embed_batches=stats['embed_batches'],
            rebuilt=bool(plan.rebuild),
            snapshot_created=snapshot_created,
            message=message,
        )

    # --- public operations ------------------------------------------------

    def plan(self, rebuild: bool = False) -> Plan:
        '''Scan sources and return the diff plan without changing anything.'''
        corpus = build_corpus(self.config)
        return build_plan(self.manifest, self.config, corpus, rebuild=rebuild)

    def sync(
        self,
        rebuild: bool = False,
        message: str | None = None,
        progress: ProgressFn = None,
        on_plan: PlanFn = None,
    ) -> SyncResult:
        '''Scan sources, embed only what is needed and commit a new snapshot.'''
        with self._lock():
            corpus = build_corpus(self.config)
            plan = build_plan(self.manifest, self.config, corpus, rebuild=rebuild)
            if on_plan is not None:
                on_plan(plan)
            if plan.rebuild_required and not rebuild:
                raise RebuildRequiredError(
                    'Configuration changed since the active snapshot; run `zync sync --rebuild` to rebuild. Reasons: '
                    + '; '.join(plan.rebuild_reasons)
                )
            active = plan.active
            if plan.is_noop:
                return SyncResult(
                    changed=False,
                    snapshot=active,
                    previous_snapshot_id=active.id if active else None,
                    plan=plan,
                    message='Already up to date.',
                )
            run_id = self.manifest.begin_run('sync', base_snapshot=active.id if active else None)
            try:
                stats = self._apply_vectors(
                    clear_store=plan.clear_store,
                    to_embed=plan.to_embed,
                    cached_chunks=plan.reused,
                    meta_updates=plan.meta_updates,
                    delete_ids=[meta.chunk_id for meta in plan.to_delete],
                    progress=progress,
                )
                created_at = utc_now_iso()
                snapshot_message = (message or '').strip() or self._default_sync_message(plan)
                new_snapshot: SnapshotInfo | None = None
                if plan.snapshot_changed:
                    snapshot_id = self._theoretical_snapshot_id(
                        plan, active.id if active else None, created_at, snapshot_message
                    )
                    new_snapshot = self.manifest.commit_snapshot(
                        snapshot_id=snapshot_id,
                        parent_id=active.id if active else None,
                        created_at=created_at,
                        message=snapshot_message,
                        source='sync',
                        config=self.config,
                        documents=plan.current_documents,
                        chunks=plan.current_chunks,
                    )
                snapshot = new_snapshot or active
                snapshot_created = new_snapshot is not None
                if snapshot_created:
                    result_message = (
                        f'Synced: embedded {stats["embedded_chunks"]} chunks, reused {stats["reused_chunks"]}, '
                        f'deleted {stats["removed_vectors"]}; snapshot {snapshot.id if snapshot else "none"}.'
                    )
                else:
                    result_message = (
                        f'Rebuilt vector index (embedded {stats["embedded_chunks"]}, reused {stats["reused_chunks"]}); '
                        f'knowledge snapshot unchanged ({snapshot.id if snapshot else "none"}).'
                    )
                stats.update({'snapshot_created': snapshot_created, 'rebuilt': plan.rebuild})
                self.manifest.finish_run(
                    run_id,
                    'success',
                    new_snapshot=new_snapshot.id if new_snapshot else None,
                    stats=stats,
                )
                return self._result_from_sync(plan, active, snapshot, stats, snapshot_created, result_message)
            except Exception as exc:
                self.manifest.finish_run(run_id, 'failed', error=f'{type(exc).__name__}: {exc}')
                raise

    def rollback(
        self,
        snapshot_ref: str,
        message: str | None = None,
        progress: ProgressFn = None,
        on_plan: PlanFn = None,
    ) -> SyncResult:
        '''Restore the knowledge content of an older snapshot as a NEW snapshot.'''
        with self._lock():
            target = self.manifest.resolve_snapshot(snapshot_ref)
            active = self.manifest.get_active_snapshot()
            if active is None:
                raise SnapshotError('There is no active snapshot to roll back from')
            reasons: list[str] = []
            if target.chunker_fingerprint != self.config.chunker_fingerprint():
                reasons.append('chunking configuration differs')
            if target.embedding_fingerprint != self.config.embedding_fingerprint():
                reasons.append('embedding configuration differs')
            if target.store_fingerprint != self.config.store_fingerprint():
                reasons.append('vector store target differs')
            if reasons:
                raise ZyncError(
                    f'Cannot roll back to snapshot {target.id}: it was built with a different configuration '
                    f'({"; ".join(reasons)}). Restore the matching zync.toml, or rebuild and sync the content you want.'
                )
            corpus = self._corpus_from_snapshot(target.id)
            plan = build_plan(self.manifest, self.config, corpus, rebuild=False)
            if on_plan is not None:
                on_plan(plan)
            if plan.is_noop:
                return SyncResult(
                    changed=False,
                    snapshot=active,
                    previous_snapshot_id=active.id,
                    plan=plan,
                    message=f'Already at the content of snapshot {target.id}.',
                    operation='rollback',
                )
            run_id = self.manifest.begin_run('rollback', base_snapshot=active.id)
            try:
                stats = self._apply_vectors(
                    clear_store=plan.clear_store,
                    to_embed=plan.to_embed,
                    cached_chunks=plan.reused,
                    meta_updates=plan.meta_updates,
                    delete_ids=[meta.chunk_id for meta in plan.to_delete],
                    progress=progress,
                )
                created_at = utc_now_iso()
                snapshot_message = (message or '').strip() or f'Rollback to {target.id}'
                snapshot_id = self._theoretical_snapshot_id(plan, active.id, created_at, snapshot_message)
                new_snapshot = self.manifest.commit_snapshot(
                    snapshot_id=snapshot_id,
                    parent_id=active.id,
                    created_at=created_at,
                    message=snapshot_message,
                    source='rollback',
                    config=self.config,
                    documents=plan.current_documents,
                    chunks=plan.current_chunks,
                )
                stats.update({'snapshot_created': True, 'rebuilt': False, 'rollback_of': target.id})
                self.manifest.finish_run(run_id, 'success', new_snapshot=new_snapshot.id, stats=stats)
                return SyncResult(
                    changed=True,
                    snapshot=new_snapshot,
                    previous_snapshot_id=active.id,
                    plan=plan,
                    embedded_chunks=stats['embedded_chunks'],
                    embedded_tokens_estimated=stats['embedded_tokens_estimated'],
                    embedded_tokens_reported=stats['embedded_tokens_reported'],
                    reused_chunks=stats['reused_chunks'],
                    meta_updated_chunks=stats['meta_updated_chunks'],
                    upserted_vectors=stats['upserted_vectors'],
                    removed_vectors=stats['removed_vectors'],
                    embed_batches=stats['embed_batches'],
                    rebuilt=False,
                    snapshot_created=True,
                    message=f'Restored the content of snapshot {target.id} as new snapshot {new_snapshot.id}.',
                    operation='rollback',
                )
            except Exception as exc:
                self.manifest.finish_run(run_id, 'failed', error=f'{type(exc).__name__}: {exc}')
                raise

    def verify(self) -> VerifyReport:
        '''Compare the active snapshot with the vector index.'''
        active = self.manifest.get_active_snapshot()
        if active is None:
            raise SnapshotError('No active snapshot yet. Run `zync sync` first.')
        chunks = self.manifest.get_chunks(active.id)
        expected_ids = {chunk.chunk_id for chunk in chunks}
        entries = self.store.entries()
        counts: dict[str, int] = {}
        last_fp: dict[str, str | None] = {}
        for chunk_id, fingerprint in entries:
            counts[chunk_id] = counts.get(chunk_id, 0) + 1
            last_fp[chunk_id] = fingerprint
        store_ids = set(counts)
        duplicates = sorted(chunk_id for chunk_id, count in counts.items() if count > 1)
        missing = sorted(expected_ids - store_ids)
        orphans = sorted(store_ids - expected_ids)
        wrong = sorted(
            chunk_id
            for chunk_id in expected_ids & store_ids
            if last_fp.get(chunk_id) != active.embedding_fingerprint
        )
        drift: list[str] = []
        if active.chunker_fingerprint != self.config.chunker_fingerprint():
            drift.append(f'chunking config changed: {active.chunker_fingerprint} -> {self.config.chunker_fingerprint()}')
        if active.embedding_fingerprint != self.config.embedding_fingerprint():
            drift.append(
                f'embedding config changed: {active.embedding_fingerprint} -> {self.config.embedding_fingerprint()}'
            )
        if active.store_fingerprint != self.config.store_fingerprint():
            drift.append(
                f'vector store target changed: {active.store_fingerprint} -> {self.config.store_fingerprint()}'
            )
        return VerifyReport(
            active_snapshot=active.id,
            expected_chunks=len(expected_ids),
            store_rows=len(entries),
            missing=missing,
            orphans=orphans,
            wrong_fingerprint=wrong,
            duplicates=duplicates,
            config_drift=drift,
        )

    def repair(self, progress: ProgressFn = None) -> RepairResult:
        '''Reconcile the vector index with the active snapshot (missing, orphaned or stale rows).'''
        with self._lock():
            before = self.verify()
            if before.config_drift:
                raise ZyncError(
                    'The configuration differs from the active snapshot, so the index cannot be repaired in place. '
                    'Run `zync sync --rebuild`. Reasons: ' + '; '.join(before.config_drift)
                )
            if before.index_ok:
                return RepairResult(
                    changed=False,
                    report_before=before,
                    report_after=before,
                    message='Nothing to repair: the vector index matches the active snapshot.',
                )
            active = self.manifest.get_active_snapshot()
            if active is None:
                raise SnapshotError('No active snapshot to repair')
            metas = self.manifest.get_chunks(active.id)
            meta_by_id = {meta.chunk_id: meta for meta in metas}
            clear_all = bool(before.duplicates)
            if clear_all:
                selected_ids = [meta.chunk_id for meta in metas]
            else:
                selected_ids = sorted(set(before.missing) | set(before.wrong_fingerprint))
            selected_chunks = [self._chunk_from_meta(meta_by_id[chunk_id]) for chunk_id in selected_ids if chunk_id in meta_by_id]
            fp = self.config.embedding_fingerprint()
            dims = self._configured_dimensions()
            to_embed = [chunk for chunk in selected_chunks if not self.manifest.has_embedding(chunk.text_hash, fp, dims)]
            cached_chunks = [chunk for chunk in selected_chunks if self.manifest.has_embedding(chunk.text_hash, fp, dims)]
            delete_ids = [] if clear_all else list(before.orphans)
            run_id = self.manifest.begin_run('repair', base_snapshot=active.id)
            try:
                stats = self._apply_vectors(
                    clear_store=clear_all,
                    to_embed=to_embed,
                    cached_chunks=cached_chunks,
                    meta_updates=[],
                    delete_ids=delete_ids,
                    progress=progress,
                )
                after = self.verify()
                if not after.index_ok:
                    raise ZyncError('Repair did not converge; run `zync verify` for details.')
                stats.update({'rebuilt': clear_all, 'converged': True})
                self.manifest.finish_run(run_id, 'success', stats=stats)
                return RepairResult(
                    changed=True,
                    report_before=before,
                    report_after=after,
                    embedded_chunks=stats['embedded_chunks'],
                    embedded_tokens_estimated=stats['embedded_tokens_estimated'],
                    embedded_tokens_reported=stats['embedded_tokens_reported'],
                    reused_chunks=stats['reused_chunks'],
                    upserted_vectors=stats['upserted_vectors'],
                    removed_vectors=stats['removed_vectors'],
                    rebuilt=clear_all,
                    message=(
                        f'Repaired vector index: wrote {stats["upserted_vectors"]} vectors, '
                        f'deleted {stats["removed_vectors"]}, embedded {stats["embedded_chunks"]} chunks.'
                    ),
                )
            except Exception as exc:
                self.manifest.finish_run(run_id, 'failed', error=f'{type(exc).__name__}: {exc}')
                raise
