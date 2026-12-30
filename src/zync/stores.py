'''Vector store adapters: LanceDB (production) and an in-memory store (tests).'''

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .chunker import ChunkMeta
from .errors import StoreError

_DELETE_BATCH = 200
_UPSERT_BATCH = 256


@dataclass(frozen=True)
class VectorRow:
    chunk_id: str
    vector: list[float]
    meta: ChunkMeta
    embed_fingerprint: str

    def to_record(self) -> dict[str, Any]:
        return {
            'chunk_id': self.chunk_id,
            'vector': [float(value) for value in self.vector],
            'text_hash': self.meta.text_hash,
            'token_count': int(self.meta.token_count),
            'source_id': self.meta.source_id,
            'path': self.meta.path,
            'title': self.meta.title,
            'anchor': self.meta.anchor,
            'ordinal': int(self.meta.ordinal),
            'embed_fingerprint': self.embed_fingerprint,
        }


class VectorStore(Protocol):
    def upsert(self, rows: Sequence[VectorRow]) -> None: ...

    def delete(self, chunk_ids: Sequence[str]) -> int: ...

    def clear(self) -> None: ...

    def entries(self) -> list[tuple[str, str | None]]: ...

    def close(self) -> None: ...


def _sql_in(values: Sequence[str]) -> str:
    return ', '.join("'" + value.replace("'", "''") + "'" for value in values)


def _table_names(db: Any) -> list[str]:
    try:
        result = db.list_tables()
    except AttributeError:
        return list(db.table_names())
    if isinstance(result, (list, tuple, set)):
        return list(result)
    tables = getattr(result, 'tables', None)
    if tables is not None:
        return list(tables)
    if isinstance(result, dict) and 'tables' in result:
        return list(result['tables'])
    return list(result)


class LanceDBStore:
    '''Embedded LanceDB vector store; one table per zync project.'''

    def __init__(self, path: str | Path, table: str):
        self.path = Path(path)
        self.table_name = table
        self.path.mkdir(parents=True, exist_ok=True)
        try:
            import lancedb  # imported lazily so `zync --help` stays fast
        except ImportError as exc:
            raise StoreError('lancedb is not installed. Install it with: pip install lancedb') from exc
        self._lancedb = lancedb
        try:
            self._db = lancedb.connect(str(self.path))
        except Exception as exc:
            raise StoreError(f'Could not open LanceDB at {self.path}: {exc}') from exc

    def _open(self) -> Any | None:
        try:
            if self.table_name not in _table_names(self._db):
                return None
            return self._db.open_table(self.table_name)
        except Exception as exc:
            raise StoreError(f'Could not open LanceDB table {self.table_name!r}: {exc}') from exc

    def upsert(self, rows: Sequence[VectorRow]) -> None:
        if not rows:
            return
        records = [row.to_record() for row in rows]
        try:
            table = self._open()
            if table is None:
                self._db.create_table(self.table_name, data=records, mode='overwrite')
                return
            # Delete-then-add is used instead of merge_insert: LanceDB's merge_insert
            # can fail with a temp-file permission error on some Windows setups.
            for start in range(0, len(records), _UPSERT_BATCH):
                batch = records[start:start + _UPSERT_BATCH]
                ids = [record['chunk_id'] for record in batch]
                table.delete('chunk_id IN (' + _sql_in(ids) + ')')
                table.add(batch)
        except StoreError:
            raise
        except Exception as exc:
            hint = ''
            lowered = str(exc).lower()
            if 'dimension' in lowered or 'vector' in lowered or 'fixed size' in lowered or 'type' in lowered:
                hint = ' If the embedding model or vector size changed, run `zync sync --rebuild`.'
            raise StoreError(f'LanceDB upsert failed: {exc}.{hint}') from exc

    def delete(self, chunk_ids: Sequence[str]) -> int:
        unique_ids = list(dict.fromkeys(chunk_ids))
        if not unique_ids:
            return 0
        try:
            table = self._open()
            if table is None:
                return 0
            before = table.count_rows()
            for start in range(0, len(unique_ids), _DELETE_BATCH):
                batch = unique_ids[start:start + _DELETE_BATCH]
                table.delete('chunk_id IN (' + _sql_in(batch) + ')')
            after = table.count_rows()
        except StoreError:
            raise
        except Exception as exc:
            raise StoreError(f'LanceDB delete failed: {exc}') from exc
        return max(0, before - after)

    def clear(self) -> None:
        try:
            self._db.drop_table(self.table_name, ignore_missing=True)
        except Exception as exc:
            raise StoreError(f'Could not clear LanceDB table {self.table_name!r}: {exc}') from exc

    def entries(self) -> list[tuple[str, str | None]]:
        try:
            table = self._open()
            if table is None:
                return []
            data = table.to_arrow()
            ids = data.column('chunk_id').to_pylist()
            if 'embed_fingerprint' in data.column_names:
                fingerprints = data.column('embed_fingerprint').to_pylist()
            else:
                fingerprints = [None] * len(ids)
            return list(zip(ids, fingerprints, strict=True))
        except StoreError:
            raise
        except Exception as exc:
            raise StoreError(f'Could not read LanceDB table {self.table_name!r}: {exc}') from exc

    def close(self) -> None:
        self._db = None


class MemoryVectorStore:
    '''In-memory vector store with the same semantics as LanceDBStore (for tests).'''

    def __init__(self) -> None:
        self._rows: dict[str, VectorRow] = {}

    def upsert(self, rows: Sequence[VectorRow]) -> None:
        for row in rows:
            self._rows[row.chunk_id] = row

    def delete(self, chunk_ids: Sequence[str]) -> int:
        removed = 0
        for chunk_id in chunk_ids:
            if self._rows.pop(chunk_id, None) is not None:
                removed += 1
        return removed

    def clear(self) -> None:
        self._rows.clear()

    def entries(self) -> list[tuple[str, str | None]]:
        return [(chunk_id, row.embed_fingerprint) for chunk_id, row in self._rows.items()]

    def rows(self) -> list[VectorRow]:
        return list(self._rows.values())

    def close(self) -> None:
        # In-memory data is intentionally kept so tests can reopen a new engine
        # against the same store object, mirroring a persisted vector store.
        pass
