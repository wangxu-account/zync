'''Tests for verify, repair and index drift detection.'''

from __future__ import annotations

import pytest
from conftest import edit_project_config, engine_for

from zync.chunker import ChunkMeta
from zync.config import load_config
from zync.engine import Zync
from zync.errors import SnapshotError, ZyncError
from zync.stores import MemoryVectorStore, VectorRow

FP = 'hash-v1|dims=64'


class DuplicateReportingStore(MemoryVectorStore):
    '''Reports every stored row twice until the store is cleared.'''

    def __init__(self) -> None:
        super().__init__()
        self.report_duplicates = True

    def entries(self):
        base = super().entries()
        if self.report_duplicates and base:
            return base + [base[0]]
        return base

    def clear(self) -> None:
        super().clear()
        self.report_duplicates = False


def test_verify_detects_missing_orphan_and_wrong_fingerprint_then_repair_fixes_them(make_project):
    project = make_project()
    engine, embedder, store = engine_for(project)
    try:
        result = engine.sync()
        assert result.snapshot is not None
        snapshot = result.snapshot
        assert engine.verify().ok is True
        calls_before = embedder.calls
        active_chunks = engine.manifest.get_chunks(snapshot.id)
        missing_victim, wrong_victim = active_chunks[0], active_chunks[1]
        wrong_row = next(row for row in store.rows() if row.chunk_id == wrong_victim.chunk_id)

        store.delete([missing_victim.chunk_id])
        store.upsert(
            [VectorRow(wrong_row.chunk_id, wrong_row.vector, wrong_row.meta, 'some-old-fingerprint')]
        )
        orphan_meta = ChunkMeta(
            chunk_id='c_orphan',
            text_hash='h_orphan',
            token_count=3,
            source_id='docs',
            path='old.md',
            title='Old',
            anchor='Old',
            ordinal=0,
        )
        store.upsert([VectorRow('c_orphan', [0.0] * 64, orphan_meta, FP)])

        report = engine.verify()
        assert report.index_ok is False and report.ok is False
        assert report.missing == [missing_victim.chunk_id]
        assert report.wrong_fingerprint == [wrong_victim.chunk_id]
        assert report.orphans == ['c_orphan']
        assert report.duplicates == []
        assert report.expected_chunks == 5 and report.store_rows == 5

        repair = engine.repair()
        assert repair.changed is True and repair.rebuilt is False
        assert repair.embedded_chunks == 0
        assert repair.reused_chunks == 2
        assert repair.upserted_vectors == 2 and repair.removed_vectors == 1
        assert repair.report_before.missing == [missing_victim.chunk_id]
        assert repair.report_after.ok is True
        assert engine.verify().ok is True
        assert embedder.calls == calls_before
        assert {cid for cid, _ in store.entries()} == {chunk.chunk_id for chunk in active_chunks}
        assert all(fp == snapshot.embedding_fingerprint for _, fp in store.entries())
        run = engine.manifest.last_run()
        assert run is not None and run['command'] == 'repair' and run['status'] == 'success'

        noop = engine.repair()
        assert noop.changed is False and 'Nothing to repair' in noop.message
        assert noop.report_after.ok is True
    finally:
        engine.close()


def test_repair_embeds_again_when_the_cached_vector_is_gone(make_project):
    project = make_project()
    engine, embedder, store = engine_for(project)
    try:
        result = engine.sync()
        assert result.snapshot is not None
        victim = engine.manifest.get_chunks(result.snapshot.id)[0]
        store.delete([victim.chunk_id])
        with engine.manifest.conn:
            engine.manifest.conn.execute(
                'DELETE FROM embeddings WHERE text_hash = ? AND embed_fingerprint = ?',
                (victim.text_hash, FP),
            )
        report = engine.verify()
        assert report.missing == [victim.chunk_id]
        calls_before = embedder.calls

        repair = engine.repair()
        assert repair.changed is True
        assert repair.embedded_chunks == 1
        assert repair.reused_chunks == 0
        assert repair.upserted_vectors == 1 and repair.removed_vectors == 0
        assert embedder.calls == calls_before + 1
        assert engine.manifest.has_embedding(victim.text_hash, FP, 64)
        assert engine.verify().ok is True
    finally:
        engine.close()


def test_repair_clears_and_rebuilds_when_duplicates_are_reported(make_project):
    project = make_project()
    store = DuplicateReportingStore()
    engine, embedder, _ = engine_for(project, store=store)
    try:
        result = engine.sync()
        assert result.snapshot is not None
        active_chunks = engine.manifest.get_chunks(result.snapshot.id)
        assert len(store.rows()) == 5
        store.report_duplicates = True  # the first sync clears the store, which resets the flag
        duplicate_id = store.entries()[0][0]
        report = engine.verify()
        assert report.duplicates == [duplicate_id]
        assert report.missing == [] and report.orphans == [] and report.wrong_fingerprint == []
        assert report.store_rows == 6 and report.index_ok is False
        calls_before = embedder.calls

        repair = engine.repair()
        assert repair.changed is True and repair.rebuilt is True
        assert repair.embedded_chunks == 0 and repair.reused_chunks == 5
        assert repair.upserted_vectors == 5 and repair.removed_vectors == 0
        assert repair.report_after.ok is True
        assert engine.verify().ok is True
        assert store.report_duplicates is False
        assert {cid for cid, _ in store.entries()} == {chunk.chunk_id for chunk in active_chunks}
        assert embedder.calls == calls_before
    finally:
        engine.close()


def test_repairing_an_emptied_store_reuses_all_cached_vectors(make_project):
    project = make_project()
    engine, embedder, store = engine_for(project)
    try:
        result = engine.sync()
        assert result.snapshot is not None
        store.clear()
        report = engine.verify()
        assert report.store_rows == 0 and report.orphans == []
        assert len(report.missing) == 5 and report.index_ok is False
        calls_before = embedder.calls
        repair = engine.repair()
        assert repair.changed is True and repair.rebuilt is False
        assert repair.embedded_chunks == 0 and repair.reused_chunks == 5
        assert repair.upserted_vectors == 5 and repair.removed_vectors == 0
        assert embedder.calls == calls_before
        assert engine.verify().ok is True
    finally:
        engine.close()


def test_config_drift_is_reported_and_blocks_in_place_repair(make_project):
    project = make_project()
    engine, embedder, store = engine_for(project)
    try:
        engine.sync()
        edit_project_config(project, 'table = "knowledge"', 'table = "knowledge_v2"')
        engine.close()
        engine = Zync(load_config(project / 'zync.toml'), embedder=embedder, store=store)
        report = engine.verify()
        assert report.index_ok is True
        assert report.ok is False
        assert any('vector store target changed' in reason for reason in report.config_drift)
        calls_before = embedder.calls
        with pytest.raises(ZyncError, match='cannot be repaired in place'):
            engine.repair()
        assert embedder.calls == calls_before
        assert report.orphans == [] and report.missing == []
    finally:
        engine.close()


def test_verify_and_repair_require_an_active_snapshot(make_project):
    project = make_project()
    engine, _, _ = engine_for(project)
    try:
        with pytest.raises(SnapshotError, match='No active snapshot'):
            engine.verify()
        with pytest.raises(SnapshotError, match='No active snapshot'):
            engine.repair()
    finally:
        engine.close()
