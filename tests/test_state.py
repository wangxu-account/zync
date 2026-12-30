'''Tests for the SQLite manifest and its embedding cache.'''

from __future__ import annotations

import pytest
from conftest import engine_for

from zync.config import load_config, render_init_config
from zync.errors import SnapshotError, StateError
from zync.state import Manifest


def test_snapshot_resolution_and_ordering(make_project):
    project = make_project()
    config = load_config(project / 'zync.toml')
    manifest = Manifest(config.state_path)
    try:
        assert manifest.get_active_snapshot() is None
        assert manifest.list_snapshots() == []
        first = manifest.commit_snapshot(
            snapshot_id='abc111111111',
            parent_id=None,
            created_at='2026-01-01T00:00:00Z',
            message='first',
            source='sync',
            config=config,
            documents=[],
            chunks=[],
        )
        second = manifest.commit_snapshot(
            snapshot_id='abc222222222',
            parent_id='abc111111111',
            created_at='2026-01-02T00:00:00Z',
            message='second',
            source='sync',
            config=config,
            documents=[],
            chunks=[],
        )
        assert manifest.get_active_snapshot() == second
        assert manifest.get_snapshot('abc111111111') == first
        assert manifest.get_snapshot('missing') is None
        assert [snapshot.id for snapshot in manifest.list_snapshots()] == ['abc222222222', 'abc111111111']
        assert manifest.resolve_snapshot('abc2') == second
        assert manifest.resolve_snapshot('abc111111111') == first
        with pytest.raises(SnapshotError, match='ambiguous'):
            manifest.resolve_snapshot('abc')
        with pytest.raises(SnapshotError, match='No snapshot matches'):
            manifest.resolve_snapshot('zzz')
        with pytest.raises(SnapshotError, match='must not be empty'):
            manifest.resolve_snapshot('   ')
        assert first.documents_count == 0 and first.chunks_count == 0 and first.estimated_tokens == 0
    finally:
        manifest.close()


def test_embedding_cache_roundtrip_and_precision(make_project):
    project = make_project()
    config = load_config(project / 'zync.toml')
    manifest = Manifest(config.state_path)
    try:
        assert manifest.has_embedding('h1', 'fp-a') is False
        assert manifest.get_embedding('h1', 'fp-a') is None
        manifest.put_embedding('h1', 'fp-a', [0.25, -1.5, 2.0])
        assert manifest.has_embedding('h1', 'fp-a') is True
        assert manifest.has_embedding('h1', 'fp-a', 3) is True
        assert manifest.has_embedding('h1', 'fp-a', 4) is False
        assert manifest.get_embedding('h1', 'fp-a') == pytest.approx([0.25, -1.5, 2.0])
        assert manifest.get_embedding('h1', 'fp-a', 3) == pytest.approx([0.25, -1.5, 2.0])
        assert manifest.get_embedding('h1', 'fp-a', 4) is None
        assert manifest.get_embedding('h1', 'other-fp') is None
        assert manifest.has_embedding('h1', 'other-fp') is False

        manifest.put_embedding('h1', 'fp-a', [1.0, 0.0, -1.0])
        assert manifest.get_embedding('h1', 'fp-a') == pytest.approx([1.0, 0.0, -1.0])
        manifest.put_embedding('h1', 'fp-b', [0.1, 0.2])
        assert manifest.has_embedding('h1', 'fp-a') and manifest.has_embedding('h1', 'fp-b')
        with pytest.raises(StateError, match='empty embedding'):
            manifest.put_embedding('h1', 'fp-c', [])

        with manifest.conn:
            manifest.conn.execute(
                'UPDATE embeddings SET vector = ? WHERE text_hash = ? AND embed_fingerprint = ?',
                (b'bad', 'h1', 'fp-a'),
            )
        with pytest.raises(StateError, match='Corrupt cached embedding'):
            manifest.get_embedding('h1', 'fp-a')
    finally:
        manifest.close()


def test_run_records_and_last_run(make_project):
    project = make_project()
    config = load_config(project / 'zync.toml')
    manifest = Manifest(config.state_path)
    try:
        assert manifest.last_run() is None
        run_id = manifest.begin_run('sync', base_snapshot=None)

        manifest.finish_run(run_id, 'success', new_snapshot='snap1', stats={'embedded_chunks': 3})
        last = manifest.last_run()
        assert last is not None
        assert last['id'] == run_id and last['command'] == 'sync' and last['status'] == 'success'
        assert last['base_snapshot'] is None and last['new_snapshot'] == 'snap1'
        assert last['stats'] == {'embedded_chunks': 3}
        assert last['finished_at'] is not None and last['finished_at'] >= last['started_at']
        run2 = manifest.begin_run('repair', base_snapshot='snap1')
        manifest.finish_run(run2, 'failed', error='x' * 3000)
        last = manifest.last_run()
        assert last is not None and last['status'] == 'failed' and last['command'] == 'repair'
        assert last['error'] is not None and len(last['error']) == 2000 and last['error'].endswith('...')
        assert 'x' * 10 in last['error']
    finally:
        manifest.close()


def test_missing_text_raises_state_error(make_project):
    project = make_project()
    config = load_config(project / 'zync.toml')
    manifest = Manifest(config.state_path)
    try:
        with pytest.raises(StateError, match='Missing stored text'):
            manifest.get_text('no-such-hash')
    finally:
        manifest.close()


def test_manifest_reads_utf8_config_with_bom(make_project):
    project = make_project()
    path = project / 'zync.toml'
    path.write_bytes(b'\xef\xbb\xbf' + render_init_config(True).encode('utf-8'))
    config = load_config(path)
    assert config.embedding.provider == 'hash'


def test_engine_manifest_uses_wal_or_rollback_journal(make_project):
    project = make_project()
    engine, _, _ = engine_for(project)
    try:
        journal_mode = engine.manifest.conn.execute('PRAGMA journal_mode').fetchone()[0]
        assert str(journal_mode).lower() in {'wal', 'delete', 'truncate', 'persist', 'memory', 'off'}
        assert engine.manifest.conn.execute('PRAGMA foreign_keys').fetchone()[0] == 1
    finally:
        engine.close()
