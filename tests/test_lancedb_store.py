'''Integration tests for the LanceDB vector store on real files.'''

from __future__ import annotations

import pytest
from conftest import CountingEmbedder

from zync.chunker import ChunkMeta
from zync.config import load_config
from zync.engine import Zync
from zync.errors import StoreError
from zync.stores import LanceDBStore, VectorRow


def _meta(chunk_id: str, *, title: str | None = None) -> ChunkMeta:
    return ChunkMeta(
        chunk_id=chunk_id,
        text_hash=f'hash-{chunk_id}',
        token_count=3,
        source_id='docs',
        path=f'{chunk_id}.md',
        title=title or f'Title {chunk_id}',
        anchor=f'Anchor {chunk_id}',
        ordinal=0,
    )


def _store(tmp_path) -> LanceDBStore:
    return LanceDBStore(tmp_path / 'vectors', 'chunks')


def test_lancedb_store_upsert_update_delete_clear_and_entries(tmp_path):
    store = _store(tmp_path)
    try:
        assert store.entries() == []
        store.upsert(
            [
                VectorRow('a', [0.1, 0.2, 0.3], _meta('a'), 'fp1'),
                VectorRow('b', [0.4, 0.5, 0.6], _meta('b'), 'fp1'),
            ]
        )
        assert sorted(store.entries()) == [('a', 'fp1'), ('b', 'fp1')]

        # Upserting an existing chunk_id replaces its row (no duplicates).
        store.upsert([VectorRow('b', [0.9, 0.9, 0.9], _meta('b', title='Updated'), 'fp2')])
        assert sorted(store.entries()) == [('a', 'fp1'), ('b', 'fp2')]
        table = store._open()
        rows = table.to_arrow().to_pylist()
        assert len(rows) == 2
        assert set(rows[0].keys()) == {
            'chunk_id',
            'vector',
            'text_hash',
            'token_count',
            'source_id',
            'path',
            'title',
            'anchor',
            'ordinal',
            'embed_fingerprint',
        }
        updated = next(row for row in rows if row['chunk_id'] == 'b')
        assert updated['title'] == 'Updated' and updated['embed_fingerprint'] == 'fp2'
        assert [round(value, 3) for value in updated['vector']] == [0.9, 0.9, 0.9]
        assert updated['anchor'] == 'Anchor b' and updated['path'] == 'b.md' and updated['token_count'] == 3

        store.upsert([VectorRow('c', [0.1, 0.1, 0.1], _meta('c'), 'fp2')])
        assert len(store.entries()) == 3
        assert store.delete(['a', 'c', 'missing']) == 2
        assert sorted(store.entries()) == [('b', 'fp2')]
        assert store.delete(['missing']) == 0
        assert store.delete([]) == 0

        store.clear()
        assert store.entries() == []
        store.clear()  # clearing a missing table is a no-op
        store.upsert([VectorRow('d', [0.2, 0.2, 0.2], _meta('d'), 'fp3')])
        assert store.entries() == [('d', 'fp3')]
        assert store.delete(['d']) == 1
        assert store.entries() == []
    finally:
        store.close()


def test_lancedb_store_rejects_wrong_vector_dimension_without_destroying_rows(tmp_path):
    store = _store(tmp_path)
    try:
        store.upsert([VectorRow('a', [0.1, 0.2, 0.3], _meta('a'), 'fp1')])
        with pytest.raises(StoreError) as excinfo:
            store.upsert([VectorRow('b', [0.1, 0.2], _meta('b'), 'fp1')])
        assert 'LanceDB upsert failed' in str(excinfo.value)
        assert store.entries() == [('a', 'fp1')]
    finally:
        store.close()


def test_lancedb_store_handles_more_rows_than_one_internal_batch(tmp_path):
    store = _store(tmp_path)
    try:
        rows = [
            VectorRow(f'chunk-{index:03d}', [float(index), 1.0], _meta(f'chunk-{index:03d}'), 'fp')
            for index in range(300)
        ]
        store.upsert(rows[:150])
        store.upsert(rows[150:])
        assert len(store.entries()) == 300
        # Replacing all rows spans the internal batch boundary: no duplicates, no lost rows.
        updated = [VectorRow(row.chunk_id, [0.5, 0.5], row.meta, 'fp2') for row in rows]
        store.upsert(updated)
        entries = store.entries()
        assert len(entries) == 300
        assert {fingerprint for _, fingerprint in entries} == {'fp2'}
        assert store.delete([row.chunk_id for row in rows[:250]]) == 250
        assert len(store.entries()) == 50
    finally:
        store.close()


def test_engine_works_with_real_lancedb_store_for_sync_verify_repair_and_rollback(make_project):
    project = make_project()
    config = load_config(project / 'zync.toml')
    embedder = CountingEmbedder()
    store = LanceDBStore(config.vector_path, config.vector_store.table)
    with Zync(config, embedder=embedder, store=store) as engine:
        first = engine.sync()
        assert first.snapshot is not None
        first_id = first.snapshot.id
        assert first.embedded_chunks == 5
        assert engine.verify().ok is True
        table = store._open()
        assert table.count_rows() == 5
        sample = table.to_arrow().to_pylist()[0]
        assert len(sample['vector']) == 64
        assert sample['embed_fingerprint'] == 'hash-v1|dims=64'
        assert {
            'chunk_id',
            'text_hash',
            'source_id',
            'path',
            'title',
            'anchor',
            'ordinal',
            'token_count',
        } <= set(sample)

        # One section edit re-embeds exactly one chunk in the real store.
        doc = project / 'docs' / 'guide.md'
        doc.write_text(doc.read_text(encoding='utf-8').replace('default flags', 'verbose flags'), encoding='utf-8')
        second = engine.sync()
        assert second.embedded_chunks == 1 and second.removed_vectors == 1
        assert second.snapshot is not None
        assert engine.verify().ok is True
        assert store._open().count_rows() == 5

        # Simulate external index corruption directly in LanceDB and repair it.
        active_ids = [chunk.chunk_id for chunk in engine.manifest.get_chunks(second.snapshot.id)]
        victim = active_ids[0]
        store._open().delete("chunk_id = '" + victim + "'")
        report = engine.verify()
        assert report.missing == [victim] and report.index_ok is False
        repair = engine.repair()
        assert repair.changed is True and repair.embedded_chunks == 0
        assert repair.upserted_vectors == 1 and repair.report_after.ok is True
        assert engine.verify().ok is True

        # Rolling back restores the old chunk from the embedding cache.
        calls_before = embedder.calls
        rb = engine.rollback(first_id)
        assert rb.changed is True and rb.embedded_chunks == 0 and rb.reused_chunks == 1
        assert embedder.calls == calls_before
        assert engine.verify().ok is True
        active = engine.manifest.get_active_snapshot()
        assert active is not None and active.chunks_count == 5
        assert {chunk_id for chunk_id, _ in store.entries()} == {
            chunk.chunk_id for chunk in engine.manifest.get_chunks(active.id)
        }
