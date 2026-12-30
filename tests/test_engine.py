'''End-to-end tests of the sync engine using an in-memory vector store.'''

from __future__ import annotations

import pytest
from conftest import CountingEmbedder, edit_project_config, engine_for, write_doc

from zync.config import load_config
from zync.engine import Zync
from zync.errors import EmbeddingError, LockError, RebuildRequiredError, SnapshotError, ZyncError
from zync.stores import MemoryVectorStore

ALPHA = '''# Alpha

Alpha intro stays.

## Install

Install with defaults.

## Usage

Use it daily.
'''

ALPHA_V2 = '''# Alpha

Alpha intro stays.

## Install

Install with verbose flags.

## Usage

Use it daily.
'''

BETA = '''# Beta

Beta overview stays.

## Limit

Limit is ten items.
'''

GAMMA = '''# Gamma

Gamma legacy.

## Old

Soon removed.
'''

DELTA = '''# Delta

Delta is new.

## Metrics

Watch latency every day.
'''


class FlakyEmbedder(CountingEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.failures_left = 0

    def embed(self, texts):
        if self.failures_left > 0:
            self.failures_left -= 1
            raise EmbeddingError('simulated provider outage')
        return super().embed(texts)


def test_first_sync_commits_snapshot_and_then_is_noop(make_project):
    project = make_project()
    engine, embedder, store = engine_for(project)
    try:
        plan = engine.plan()
        assert plan.first_sync is True
        assert plan.rebuild is True
        assert plan.active is None
        assert plan.snapshot_changed is True
        assert plan.is_noop is False
        assert plan.clear_store is True
        assert plan.total_documents == 2 and plan.total_chunks == 5
        assert len(plan.to_embed) == 5 and plan.reused == [] and plan.to_delete == []
        assert [item.doc_key for item in plan.docs_added] == ['docs/faq.md', 'docs/guide.md']

        plans = []
        progress: list[str] = []
        result = engine.sync(progress=progress.append, on_plan=plans.append)
        assert result.changed is True and result.snapshot_created is True
        assert result.embedded_chunks == 5
        assert result.embedded_tokens_estimated == sum(c.token_count for c in plan.current_chunks)
        assert result.reused_chunks == 0 and result.removed_vectors == 0
        assert result.embed_batches == 1
        assert result.operation == 'sync'
        assert embedder.calls == 1 and len(embedder.texts) == 5
        assert len(plans) == 1 and plans[0].total_chunks == 5
        assert any('Embedding batch 1/1' in message for message in progress)
        assert any('Clearing vector table' in message for message in progress)
        snapshot = result.snapshot
        assert snapshot is not None
        assert snapshot.documents_count == 2 and snapshot.chunks_count == 5
        assert snapshot.message == 'Initial import'
        assert snapshot.parent_id is None
        assert engine.manifest.get_active_snapshot() == snapshot
        assert engine.manifest.get_documents(snapshot.id) == plan.current_documents
        assert {chunk.chunk_id for chunk in engine.manifest.get_chunks(snapshot.id)} == {
            chunk.chunk_id for chunk in plan.current_chunks
        }
        for chunk in plan.current_chunks:
            assert engine.manifest.get_text(chunk.text_hash) == chunk.text
            assert engine.manifest.has_embedding(chunk.text_hash, 'hash-v1|dims=64', 64)
        assert {chunk_id for chunk_id, _ in store.entries()} == {chunk.chunk_id for chunk in plan.current_chunks}
        assert engine.verify().ok is True
        last_run = engine.manifest.last_run()
        assert last_run is not None and last_run['status'] == 'success' and last_run['command'] == 'sync'
        assert last_run['stats']['embedded_chunks'] == 5

        plan2 = engine.plan()
        assert plan2.is_noop is True and plan2.active is not None and plan2.active.id == snapshot.id
        assert plan2.to_embed == [] and plan2.to_delete == [] and plan2.reused == []
        calls_before = embedder.calls
        result2 = engine.sync()
        assert result2.changed is False
        assert result2.snapshot is not None and result2.snapshot.id == snapshot.id
        assert 'Already up to date' in result2.message
        assert embedder.calls == calls_before
        assert len(engine.manifest.list_snapshots()) == 1
    finally:
        engine.close()


def test_incremental_edit_add_delete_only_embeds_changed_chunks(make_project):
    project = make_project(docs={'alpha.md': ALPHA, 'beta.md': BETA, 'gamma.md': GAMMA})
    engine, embedder, store = engine_for(project)
    try:
        first = engine.sync()
        assert first.snapshot is not None
        first_id = first.snapshot.id
        assert first.embedded_chunks == 7
        assert embedder.calls == 1
        texts_before = list(embedder.texts)

        write_doc(project, 'alpha.md', ALPHA_V2)
        write_doc(project, 'delta.md', DELTA)
        (project / 'docs' / 'gamma.md').unlink()

        plan = engine.plan()
        assert plan.is_noop is False
        assert [item.doc_key for item in plan.docs_added] == ['docs/delta.md']
        assert [item.doc_key for item in plan.docs_changed] == ['docs/alpha.md']
        assert [item.doc_key for item in plan.docs_removed] == ['docs/gamma.md']
        assert plan.docs_unchanged == 1
        assert len(plan.to_embed) == 3  # 1 changed alpha chunk + 2 new delta chunks
        assert plan.reused == [] and plan.meta_updates == []
        assert len(plan.to_delete) == 3  # old alpha install chunk + 2 gamma chunks
        assert plan.content_changed and plan.snapshot_changed and plan.rebuild is False
        assert plan.tokens_to_embed == sum(chunk.token_count for chunk in plan.to_embed)

        calls_before = embedder.calls
        result = engine.sync(message='Add delta, edit alpha, drop gamma')
        assert result.embedded_chunks == 3
        assert result.reused_chunks == 0
        assert result.removed_vectors == 3
        assert result.upserted_vectors == 3
        assert embedder.calls == calls_before + 1
        new_texts = embedder.texts[len(texts_before):]
        assert len(new_texts) == 3
        assert any('verbose' in text for text in new_texts)
        assert not any('Beta overview stays.' in text for text in new_texts)
        assert not any('Install with defaults.' in text for text in new_texts)
        snapshot2 = result.snapshot
        assert snapshot2 is not None
        assert snapshot2.parent_id == first_id
        assert snapshot2.message == 'Add delta, edit alpha, drop gamma'
        assert engine.verify().ok is True
        assert {cid for cid, _ in store.entries()} == {chunk.chunk_id for chunk in plan.current_chunks}
        assert len(store.entries()) == 7

        # Renaming a document reuses cached embeddings and does not call the provider.
        (project / 'docs' / 'beta.md').rename(project / 'docs' / 'beta-renamed.md')
        plan3 = engine.plan()
        assert [item.doc_key for item in plan3.docs_added] == ['docs/beta-renamed.md']
        assert [item.doc_key for item in plan3.docs_removed] == ['docs/beta.md']
        assert plan3.docs_changed == []
        assert plan3.to_embed == []
        assert len(plan3.reused) == 2
        assert len(plan3.to_delete) == 2
        calls_before3 = embedder.calls
        texts_before3 = len(embedder.texts)
        result3 = engine.sync()
        assert result3.embedded_chunks == 0
        assert result3.reused_chunks == 2
        assert result3.removed_vectors == 2
        assert result3.upserted_vectors == 2
        assert embedder.calls == calls_before3
        assert len(embedder.texts) == texts_before3
        assert engine.verify().ok is True
        assert len(engine.manifest.list_snapshots()) == 3
        assert result3.snapshot is not None and result3.snapshot.parent_id == snapshot2.id
    finally:
        engine.close()


def test_chunker_config_change_requires_rebuild_and_reuses_embedding_cache(make_project):
    project = make_project()
    engine, embedder, store = engine_for(project)
    try:
        first = engine.sync()
        assert first.snapshot is not None
        first_id = first.snapshot.id
        assert first.embedded_chunks == 5
        calls_at_first = embedder.calls
        edit_project_config(project, 'max_tokens = 512', 'max_tokens = 256')
        engine.close()
        engine = Zync(load_config(project / 'zync.toml'), embedder=embedder, store=store)

        plan = engine.plan()
        assert plan.rebuild_required is True
        assert any('chunking config changed' in reason for reason in plan.rebuild_reasons)
        assert plan.rebuild is True and plan.clear_store is True
        assert plan.to_embed == [] and len(plan.reused) == 5
        assert plan.snapshot_changed is True

        report = engine.verify()
        assert report.index_ok is True
        assert report.config_drift and report.ok is False

        with pytest.raises(RebuildRequiredError) as excinfo:
            engine.sync()
        assert excinfo.value.exit_code == 3
        assert '--rebuild' in str(excinfo.value)
        active = engine.manifest.get_active_snapshot()
        assert active is not None and active.id == first_id
        assert embedder.calls == calls_at_first
        assert len(engine.manifest.list_snapshots()) == 1
        assert store.entries() and all(fp == 'hash-v1|dims=64' for _, fp in store.entries())

        result = engine.sync(rebuild=True)
        assert result.snapshot_created is True and result.rebuilt is True
        assert result.snapshot is not None
        assert result.snapshot.id != first_id
        assert result.snapshot.parent_id == first_id
        assert result.embedded_chunks == 0 and result.reused_chunks == 5
        assert result.upserted_vectors == 5 and result.removed_vectors == 0
        assert embedder.calls == calls_at_first
        assert len(store.entries()) == 5
        assert engine.verify().ok is True
        assert engine.plan().is_noop is True

        with pytest.raises(ZyncError, match='different configuration'):
            engine.rollback(first_id)
        active = engine.manifest.get_active_snapshot()
        assert active is not None and active.id == result.snapshot.id
    finally:
        engine.close()


def test_embedding_config_change_rebuilds_all_vectors_and_caches_by_fingerprint(make_project):
    project = make_project()
    engine, embedder, store = engine_for(project)
    try:
        first = engine.sync()
        assert first.embedded_chunks == 5
        assert first.snapshot is not None and first.snapshot.embedding_fingerprint == 'hash-v1|dims=64'
        old_hashes = [chunk.text_hash for chunk in first.plan.current_chunks]
        engine.close()

        edit_project_config(project, 'dimensions = 64', 'dimensions = 32')
        embedder32 = CountingEmbedder(32)
        engine = Zync(load_config(project / 'zync.toml'), embedder=embedder32, store=store)
        plan = engine.plan()
        assert plan.rebuild_required is True
        assert any('embedding config changed' in reason for reason in plan.rebuild_reasons)
        assert len(plan.to_embed) == 5 and plan.reused == []
        with pytest.raises(RebuildRequiredError):
            engine.sync()
        result = engine.sync(rebuild=True)
        assert result.embedded_chunks == 5 and result.reused_chunks == 0
        assert result.upserted_vectors == 5
        assert embedder32.calls == 1 and len(embedder32.texts) == 5
        assert all(fp == 'hash-v1|dims=32' for _, fp in store.entries())
        assert all(len(row.vector) == 32 for row in store.rows())
        assert engine.verify().ok is True
        assert result.snapshot is not None
        snap32 = result.snapshot
        assert snap32.embedding_fingerprint == 'hash-v1|dims=32'
        for text_hash in old_hashes:
            assert engine.manifest.has_embedding(text_hash, 'hash-v1|dims=64', 64)
            assert engine.manifest.has_embedding(text_hash, 'hash-v1|dims=32', 32)

        # Switching back to 64 dimensions reuses embeddings cached under that fingerprint.
        engine.close()
        edit_project_config(project, 'dimensions = 32', 'dimensions = 64')
        embedder64 = CountingEmbedder(64)
        engine = Zync(load_config(project / 'zync.toml'), embedder=embedder64, store=store)
        result64 = engine.sync(rebuild=True)
        assert result64.embedded_chunks == 0 and result64.reused_chunks == 5
        assert embedder64.calls == 0
        assert result64.snapshot is not None and result64.snapshot.parent_id == snap32.id
        assert result64.snapshot.embedding_fingerprint == 'hash-v1|dims=64'
        assert all(len(row.vector) == 64 for row in store.rows())
        assert engine.verify().ok is True
        with pytest.raises(ZyncError, match='different configuration'):
            engine.rollback(snap32.id)
        active = engine.manifest.get_active_snapshot()
        assert active is not None and active.id == result64.snapshot.id
    finally:
        engine.close()


def test_forced_rebuild_without_content_change_keeps_snapshot(make_project):
    project = make_project()
    engine, embedder, store = engine_for(project)
    try:
        first = engine.sync()
        assert first.snapshot is not None
        first_id = first.snapshot.id
        calls = embedder.calls
        plan = engine.plan(rebuild=True)
        assert plan.rebuild is True and plan.snapshot_changed is False and plan.is_noop is False
        assert plan.clear_store is True and plan.rebuild_required is False
        assert plan.to_embed == [] and len(plan.reused) == 5

        result = engine.sync(rebuild=True)
        assert result.changed is True and result.snapshot_created is False and result.rebuilt is True
        assert result.snapshot is not None and result.snapshot.id == first_id
        assert result.embedded_chunks == 0 and result.reused_chunks == 5
        assert result.upserted_vectors == 5 and result.removed_vectors == 0
        assert embedder.calls == calls
        assert len(engine.manifest.list_snapshots()) == 1
        assert engine.verify().ok is True
        assert engine.plan().is_noop is True
        run = engine.manifest.last_run()
        assert run is not None and run['command'] == 'sync' and run['new_snapshot'] is None
        assert run['stats']['snapshot_created'] is False and run['stats']['rebuilt'] is True
    finally:
        engine.close()


def test_rollback_creates_a_new_snapshot_and_reuses_old_embeddings(make_project):
    project = make_project(docs={'alpha.md': ALPHA, 'beta.md': BETA, 'gamma.md': GAMMA})
    engine, embedder, store = engine_for(project)
    try:
        first = engine.sync()
        assert first.snapshot is not None
        first_id = first.snapshot.id
        write_doc(project, 'alpha.md', ALPHA_V2)
        write_doc(project, 'delta.md', DELTA)
        (project / 'docs' / 'gamma.md').unlink()
        second = engine.sync()
        assert second.snapshot is not None
        calls_before = embedder.calls
        first_docs = engine.manifest.get_documents(first_id)
        first_chunks = engine.manifest.get_chunks(first_id)

        plans = []
        result = engine.rollback(first_id[:8], on_plan=plans.append)
        assert result.changed is True and result.operation == 'rollback'
        assert result.snapshot_created is True and result.rebuilt is False
        assert result.embedded_chunks == 0
        assert result.reused_chunks == 3
        assert result.removed_vectors == 3 and result.upserted_vectors == 3
        assert embedder.calls == calls_before
        snapshot = result.snapshot
        assert snapshot is not None
        assert snapshot.id not in {first_id, second.snapshot.id}
        assert snapshot.parent_id == second.snapshot.id
        assert snapshot.source == 'rollback'
        assert snapshot.message == f'Rollback to {first_id}'
        assert snapshot.chunks_count == 7 and snapshot.documents_count == 3
        active = engine.manifest.get_active_snapshot()
        assert active is not None and active.id == snapshot.id
        assert engine.manifest.get_documents(snapshot.id) == first_docs
        def fields(chunk):
            return (chunk.chunk_id, chunk.text_hash, chunk.title, chunk.anchor, chunk.ordinal)

        assert {fields(c) for c in engine.manifest.get_chunks(snapshot.id)} == {fields(c) for c in first_chunks}
        assert engine.verify().ok is True
        assert {cid for cid, _ in store.entries()} == {c.chunk_id for c in engine.manifest.get_chunks(snapshot.id)}
        assert len(plans) == 1
        snapshots = engine.manifest.list_snapshots()
        assert len(snapshots) == 3 and snapshots[0].id == snapshot.id
        # Source files still contain the newer edits, so a plan would re-apply them.
        assert engine.plan().is_noop is False

        again = engine.rollback(snapshot.id)
        assert again.changed is False and 'Already at the content' in again.message
        assert embedder.calls == calls_before
        with pytest.raises(SnapshotError):
            engine.rollback('does-not-exist')
        run = engine.manifest.last_run()
        assert run is not None and run['command'] == 'rollback' and run['status'] == 'success'
    finally:
        engine.close()


def test_failed_sync_leaves_active_snapshot_intact_and_can_be_retried(make_project):
    project = make_project(docs={'alpha.md': ALPHA, 'beta.md': BETA})
    embedder = FlakyEmbedder()
    store = MemoryVectorStore()
    engine, _, _ = engine_for(project, embedder=embedder, store=store)
    try:
        embedder.failures_left = 1
        with pytest.raises(EmbeddingError, match='simulated provider outage'):
            engine.sync()
        assert engine.manifest.get_active_snapshot() is None
        assert engine.manifest.list_snapshots() == []
        assert store.entries() == []
        run = engine.manifest.last_run()
        assert run is not None and run['status'] == 'failed' and 'EmbeddingError' in run['error']
        assert not (project / '.zync' / 'zync.lock').exists()

        first = engine.sync()
        assert first.snapshot_created is True and first.snapshot is not None
        first_id = first.snapshot.id
        assert first.embedded_chunks == 5
        entries_before = sorted(store.entries())
        snapshots_before = len(engine.manifest.list_snapshots())

        write_doc(project, 'alpha.md', ALPHA_V2)
        embedder.failures_left = 1
        with pytest.raises(EmbeddingError, match='simulated provider outage'):
            engine.sync()
        active = engine.manifest.get_active_snapshot()
        assert active is not None and active.id == first_id
        assert len(engine.manifest.list_snapshots()) == snapshots_before
        assert sorted(store.entries()) == entries_before
        assert engine.verify().ok is True
        assert not (project / '.zync' / 'zync.lock').exists()
        run = engine.manifest.last_run()
        assert run is not None and run['status'] == 'failed' and run['command'] == 'sync'

        retry = engine.sync()
        assert retry.changed is True and retry.embedded_chunks == 1
        assert retry.snapshot is not None and retry.snapshot.parent_id == first_id
        active = engine.manifest.get_active_snapshot()
        assert active is not None and active.id == retry.snapshot.id
        assert engine.verify().ok is True
        run = engine.manifest.last_run()
        assert run is not None and run['status'] == 'success'
    finally:
        engine.close()


def test_sync_refuses_to_run_when_lock_file_exists(make_project):
    project = make_project()
    engine, _, _ = engine_for(project)
    try:
        lock = project / '.zync' / 'zync.lock'
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text('someone else', encoding='utf-8')
        with pytest.raises(LockError, match='Another zync process'):
            engine.sync()
        assert engine.manifest.get_active_snapshot() is None
        lock.unlink()
        result = engine.sync()
        assert result.changed is True
        assert not lock.exists()
        assert engine.verify().ok is True
    finally:
        engine.close()
