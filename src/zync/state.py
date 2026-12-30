'''SQLite manifest: content store, embedding cache, snapshots and sync runs.'''

from __future__ import annotations

import json
import sqlite3
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunker import Chunk, ChunkMeta, Doc
from .config import Config
from .errors import SnapshotError, StateError
from .util import utc_now_iso

SCHEMA_VERSION = '1'

_SCHEMA = '''
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    id TEXT PRIMARY KEY,
    parent_id TEXT,
    created_at TEXT NOT NULL,
    message TEXT NOT NULL,
    chunker_fingerprint TEXT NOT NULL,
    embedding_fingerprint TEXT NOT NULL,
    store_fingerprint TEXT NOT NULL,
    config_json TEXT NOT NULL,
    documents_count INTEGER NOT NULL,
    chunks_count INTEGER NOT NULL,
    estimated_tokens INTEGER NOT NULL,
    source TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshot_documents (
    snapshot_id TEXT NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
    source_id TEXT NOT NULL,
    path TEXT NOT NULL,
    title TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    chunks_count INTEGER NOT NULL,
    estimated_tokens INTEGER NOT NULL,
    PRIMARY KEY (snapshot_id, source_id, path)
);
CREATE TABLE IF NOT EXISTS snapshot_chunks (
    snapshot_id TEXT NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    source_id TEXT NOT NULL,
    path TEXT NOT NULL,
    title TEXT NOT NULL,
    anchor TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    PRIMARY KEY (snapshot_id, chunk_id)
);
CREATE TABLE IF NOT EXISTS texts (
    text_hash TEXT PRIMARY KEY,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    text_hash TEXT NOT NULL,
    embed_fingerprint TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    vector BLOB NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (text_hash, embed_fingerprint)
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    command TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    base_snapshot TEXT,
    new_snapshot TEXT,
    stats_json TEXT,
    error TEXT
);
'''

_SNAPSHOT_COLUMNS = (
    'id, parent_id, created_at, message, chunker_fingerprint, embedding_fingerprint, '
    'store_fingerprint, documents_count, chunks_count, estimated_tokens, source'
)


@dataclass(frozen=True)
class SnapshotInfo:
    id: str
    parent_id: str | None
    created_at: str
    message: str
    chunker_fingerprint: str
    embedding_fingerprint: str
    store_fingerprint: str
    documents_count: int
    chunks_count: int
    estimated_tokens: int
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'parent_id': self.parent_id,
            'created_at': self.created_at,
            'message': self.message,
            'chunker_fingerprint': self.chunker_fingerprint,
            'embedding_fingerprint': self.embedding_fingerprint,
            'store_fingerprint': self.store_fingerprint,
            'documents_count': self.documents_count,
            'chunks_count': self.chunks_count,
            'estimated_tokens': self.estimated_tokens,
            'source': self.source,
        }


def _snapshot_from_row(row: sqlite3.Row) -> SnapshotInfo:
    return SnapshotInfo(
        id=row['id'],
        parent_id=row['parent_id'],
        created_at=row['created_at'],
        message=row['message'],
        chunker_fingerprint=row['chunker_fingerprint'],
        embedding_fingerprint=row['embedding_fingerprint'],
        store_fingerprint=row['store_fingerprint'],
        documents_count=row['documents_count'],
        chunks_count=row['chunks_count'],
        estimated_tokens=row['estimated_tokens'],
        source=row['source'],
    )


class Manifest:
    '''Local state stored in a single SQLite database.'''

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.conn = sqlite3.connect(str(self.path), timeout=15.0)
        except sqlite3.Error as exc:
            raise StateError(f'Could not open state database {self.path}: {exc}') from exc
        self.conn.row_factory = sqlite3.Row
        self.conn.execute('PRAGMA foreign_keys = ON')
        try:
            self.conn.execute('PRAGMA journal_mode = WAL')
        except sqlite3.Error:
            pass
        self.conn.execute('PRAGMA synchronous = NORMAL')
        self._init_schema()

    def _init_schema(self) -> None:
        try:
            self.conn.executescript(_SCHEMA)
            self.conn.execute(
                'INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)', ('schema_version', SCHEMA_VERSION)
            )
            self.conn.commit()
        except sqlite3.Error as exc:
            raise StateError(f'Could not initialize state database {self.path}: {exc}') from exc

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Manifest:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # --- snapshots -------------------------------------------------------

    def get_snapshot(self, snapshot_id: str) -> SnapshotInfo | None:
        row = self.conn.execute(
            f'SELECT {_SNAPSHOT_COLUMNS} FROM snapshots WHERE id = ?', (snapshot_id,)
        ).fetchone()
        return _snapshot_from_row(row) if row is not None else None

    def get_active_snapshot(self) -> SnapshotInfo | None:
        row = self.conn.execute('SELECT value FROM meta WHERE key = ?', ('active_snapshot',)).fetchone()
        if row is None or not row['value']:
            return None
        snapshot = self.get_snapshot(row['value'])
        if snapshot is None:
            raise StateError('active_snapshot points at a snapshot that does not exist')
        return snapshot

    def list_snapshots(self) -> list[SnapshotInfo]:
        rows = self.conn.execute(
            f'SELECT {_SNAPSHOT_COLUMNS} FROM snapshots ORDER BY created_at DESC, rowid DESC'
        ).fetchall()
        return [_snapshot_from_row(row) for row in rows]

    def resolve_snapshot(self, ref: str) -> SnapshotInfo:
        ref = ref.strip().lower()
        if not ref:
            raise SnapshotError('Snapshot id must not be empty')
        snapshot = self.get_snapshot(ref)
        if snapshot is not None:
            return snapshot
        rows = self.conn.execute('SELECT id FROM snapshots').fetchall()
        matches = sorted(row['id'] for row in rows if row['id'].startswith(ref))
        if not matches:
            raise SnapshotError(f'No snapshot matches "{ref}". Run `zync log` to list snapshots.')
        if len(matches) > 1:
            raise SnapshotError(f'Snapshot prefix "{ref}" is ambiguous: {", ".join(matches)}')
        snapshot = self.get_snapshot(matches[0])
        if snapshot is None:
            raise SnapshotError(f'Snapshot "{matches[0]}" disappeared')
        return snapshot

    def get_documents(self, snapshot_id: str) -> list[Doc]:
        rows = self.conn.execute(
            'SELECT source_id, path, title, content_hash, chunks_count, estimated_tokens '
            'FROM snapshot_documents WHERE snapshot_id = ? ORDER BY source_id, path',
            (snapshot_id,),
        ).fetchall()
        return [
            Doc(
                source_id=row['source_id'],
                path=row['path'],
                title=row['title'],
                content_hash=row['content_hash'],
                chunks_count=row['chunks_count'],
                estimated_tokens=row['estimated_tokens'],
            )
            for row in rows
        ]

    def get_chunks(self, snapshot_id: str) -> list[ChunkMeta]:
        rows = self.conn.execute(
            'SELECT chunk_id, text_hash, token_count, source_id, path, title, anchor, ordinal '
            'FROM snapshot_chunks WHERE snapshot_id = ? ORDER BY source_id, path, anchor, ordinal, chunk_id',
            (snapshot_id,),
        ).fetchall()
        return [
            ChunkMeta(
                chunk_id=row['chunk_id'],
                text_hash=row['text_hash'],
                token_count=row['token_count'],
                source_id=row['source_id'],
                path=row['path'],
                title=row['title'],
                anchor=row['anchor'],
                ordinal=row['ordinal'],
            )
            for row in rows
        ]

    def commit_snapshot(
        self,
        *,
        snapshot_id: str,
        parent_id: str | None,
        created_at: str,
        message: str,
        source: str,
        config: Config,
        documents: Sequence[Doc],
        chunks: Sequence[Chunk],
    ) -> SnapshotInfo:
        '''Atomically store a snapshot, its content and point active_snapshot at it.'''
        chunker_fp = config.chunker_fingerprint()
        embed_fp = config.embedding_fingerprint()
        store_fp = config.store_fingerprint()
        docs_count = len(documents)
        chunks_count = len(chunks)
        estimated_tokens = sum(chunk.token_count for chunk in chunks)
        config_json = json.dumps(config.to_public_dict(), ensure_ascii=False, sort_keys=True)
        try:
            with self.conn:
                self.conn.execute(
                    'INSERT INTO snapshots (id, parent_id, created_at, message, chunker_fingerprint, '
                    'embedding_fingerprint, store_fingerprint, config_json, documents_count, chunks_count, '
                    'estimated_tokens, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (
                        snapshot_id,
                        parent_id,
                        created_at,
                        message,
                        chunker_fp,
                        embed_fp,
                        store_fp,
                        config_json,
                        docs_count,
                        chunks_count,
                        estimated_tokens,
                        source,
                    ),
                )
                self.conn.executemany(
                    'INSERT INTO snapshot_documents (snapshot_id, source_id, path, title, content_hash, '
                    'chunks_count, estimated_tokens) VALUES (?, ?, ?, ?, ?, ?, ?)',
                    [
                        (snapshot_id, doc.source_id, doc.path, doc.title, doc.content_hash, doc.chunks_count, doc.estimated_tokens)
                        for doc in documents
                    ],
                )
                self.conn.executemany(
                    'INSERT OR IGNORE INTO texts (text_hash, text) VALUES (?, ?)',
                    [(chunk.text_hash, chunk.text) for chunk in chunks],
                )
                self.conn.executemany(
                    'INSERT INTO snapshot_chunks (snapshot_id, chunk_id, text_hash, token_count, source_id, '
                    'path, title, anchor, ordinal) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    [
                        (
                            snapshot_id,
                            chunk.chunk_id,
                            chunk.text_hash,
                            chunk.token_count,
                            chunk.source_id,
                            chunk.path,
                            chunk.title,
                            chunk.anchor,
                            chunk.ordinal,
                        )
                        for chunk in chunks
                    ],
                )
                self.conn.execute(
                    'INSERT INTO meta (key, value) VALUES (?, ?) '
                    'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                    ('active_snapshot', snapshot_id),
                )
        except sqlite3.Error as exc:
            raise StateError(f'Could not commit snapshot: {exc}') from exc
        return SnapshotInfo(
            id=snapshot_id,
            parent_id=parent_id,
            created_at=created_at,
            message=message,
            chunker_fingerprint=chunker_fp,
            embedding_fingerprint=embed_fp,
            store_fingerprint=store_fp,
            documents_count=docs_count,
            chunks_count=chunks_count,
            estimated_tokens=estimated_tokens,
            source=source,
        )

    # --- content store and embedding cache --------------------------------

    def get_text(self, text_hash: str) -> str:
        row = self.conn.execute('SELECT text FROM texts WHERE text_hash = ?', (text_hash,)).fetchone()
        if row is None:
            raise StateError(f'Missing stored text for hash {text_hash}')
        return row['text']

    def has_embedding(self, text_hash: str, embed_fingerprint: str, dimensions: int | None = None) -> bool:
        row = self.conn.execute(
            'SELECT dimensions FROM embeddings WHERE text_hash = ? AND embed_fingerprint = ?',
            (text_hash, embed_fingerprint),
        ).fetchone()
        if row is None:
            return False
        return dimensions is None or row['dimensions'] == dimensions

    def get_embedding(
        self, text_hash: str, embed_fingerprint: str, dimensions: int | None = None
    ) -> list[float] | None:
        row = self.conn.execute(
            'SELECT dimensions, vector FROM embeddings WHERE text_hash = ? AND embed_fingerprint = ?',
            (text_hash, embed_fingerprint),
        ).fetchone()
        if row is None:
            return None
        stored_dimensions = int(row['dimensions'])
        if dimensions is not None and stored_dimensions != dimensions:
            return None
        blob = row['vector']
        if stored_dimensions <= 0 or len(blob) != stored_dimensions * 4:
            raise StateError(f'Corrupt cached embedding for text hash {text_hash}')
        return list(struct.unpack(f'<{stored_dimensions}f', blob))

    def put_embedding(
        self, text_hash: str, embed_fingerprint: str, vector: Sequence[float]
    ) -> None:
        dimensions = len(vector)
        if dimensions == 0:
            raise StateError('Refusing to cache an empty embedding vector')
        blob = struct.pack(f'<{dimensions}f', *[float(value) for value in vector])
        try:
            with self.conn:
                self.conn.execute(
                    'INSERT INTO embeddings (text_hash, embed_fingerprint, dimensions, vector, created_at) '
                    'VALUES (?, ?, ?, ?, ?) '
                    'ON CONFLICT(text_hash, embed_fingerprint) DO UPDATE SET '
                    'dimensions = excluded.dimensions, vector = excluded.vector, created_at = excluded.created_at',
                    (text_hash, embed_fingerprint, dimensions, blob, utc_now_iso()),
                )
        except sqlite3.Error as exc:
            raise StateError(f'Could not cache embedding: {exc}') from exc

    # --- runs -------------------------------------------------------------

    def begin_run(self, command: str, base_snapshot: str | None) -> int:
        try:
            with self.conn:
                cursor = self.conn.execute(
                    'INSERT INTO runs (command, started_at, status, base_snapshot) VALUES (?, ?, ?, ?)',
                    (command, utc_now_iso(), 'running', base_snapshot),
                )
                return int(cursor.lastrowid)
        except sqlite3.Error as exc:
            raise StateError(f'Could not start run record: {exc}') from exc

    def finish_run(
        self,
        run_id: int,
        status: str,
        new_snapshot: str | None = None,
        stats: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        stats_json = json.dumps(stats or {}, ensure_ascii=False, sort_keys=True)
        if error is not None and len(error) > 2000:
            error = error[:1997] + '...'
        try:
            with self.conn:
                self.conn.execute(
                    'UPDATE runs SET finished_at = ?, status = ?, new_snapshot = ?, stats_json = ?, error = ? '
                    'WHERE id = ?',
                    (utc_now_iso(), status, new_snapshot, stats_json, error, run_id),
                )
        except sqlite3.Error as exc:
            raise StateError(f'Could not finish run record: {exc}') from exc

    def last_run(self) -> dict[str, Any] | None:
        row = self.conn.execute('SELECT * FROM runs ORDER BY id DESC LIMIT 1').fetchone()
        if row is None:
            return None
        stats: dict[str, Any] = {}
        if row['stats_json']:
            try:
                parsed = json.loads(row['stats_json'])
                if isinstance(parsed, dict):
                    stats = parsed
            except json.JSONDecodeError:
                stats = {}
        return {
            'id': row['id'],
            'command': row['command'],
            'started_at': row['started_at'],
            'finished_at': row['finished_at'],
            'status': row['status'],
            'base_snapshot': row['base_snapshot'],
            'new_snapshot': row['new_snapshot'],
            'stats': stats,
            'error': row['error'],
        }
