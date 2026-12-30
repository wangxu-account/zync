'''Configuration loading, validation and fingerprints.'''

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ConfigError

CHUNKER_VERSION = 'md-struct-v1'
DEFAULT_INCLUDE = ('**/*.md', '**/*.txt')
_SOURCE_ID_RE = re.compile(r'^[A-Za-z0-9_.-]+$')
_TABLE_NAME_RE = re.compile(r'^[A-Za-z0-9_-]+$')


@dataclass(frozen=True)
class SourceConfig:
    id: str
    type: str
    path: str
    include: tuple[str, ...]
    ignore: tuple[str, ...]


@dataclass(frozen=True)
class ChunkingConfig:
    max_tokens: int = 512
    overlap: int = 64

    @property
    def fingerprint(self) -> str:
        return f'{CHUNKER_VERSION}|max_tokens={self.max_tokens}|overlap={self.overlap}'


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str = 'openai-compatible'
    model: str = ''
    base_url: str | None = None
    api_key_env: str = 'OPENAI_API_KEY'
    dimensions: int | None = None
    batch_size: int = 32
    max_batch_tokens: int = 8192
    timeout: float = 60.0

    @property
    def fingerprint(self) -> str:
        if self.provider == 'hash':
            return f'hash-v1|dims={self.dimensions or 64}'
        base = (self.base_url or '').rstrip('/')
        dims = self.dimensions if self.dimensions else 'auto'
        return f'openai-compatible|{self.model}|dims={dims}|{base}'

    def describe(self) -> str:
        if self.provider == 'hash':
            return f'hash-v1 offline demo embedder (dims={self.dimensions or 64})'
        return f'{self.model} @ {self.base_url}'


@dataclass(frozen=True)
class VectorStoreConfig:
    type: str = 'lancedb'
    path: str = '.zync/vectors'
    table: str = 'knowledge'

    @property
    def fingerprint(self) -> str:
        norm = self.path.replace('\\', '/')
        return f'{self.type}|table={self.table}|path={norm}'


@dataclass(frozen=True)
class StateConfig:
    path: str = '.zync/state.db'


@dataclass(frozen=True)
class Config:
    root: Path
    config_path: Path
    sources: tuple[SourceConfig, ...]
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    state: StateConfig

    @property
    def state_path(self) -> Path:
        return (self.root / self.state.path).resolve()

    @property
    def vector_path(self) -> Path:
        return (self.root / self.vector_store.path).resolve()

    @property
    def lock_path(self) -> Path:
        return self.state_path.parent / 'zync.lock'

    def chunker_fingerprint(self) -> str:
        return self.chunking.fingerprint

    def embedding_fingerprint(self) -> str:
        return self.embedding.fingerprint

    def store_fingerprint(self) -> str:
        return self.vector_store.fingerprint

    def source_path(self, source: SourceConfig) -> Path:
        return (self.root / source.path).resolve()

    def to_public_dict(self) -> dict[str, Any]:
        '''Config snapshot without secrets or local state paths.'''
        return {
            'chunker_version': CHUNKER_VERSION,
            'sources': [
                {
                    'id': s.id,
                    'type': s.type,
                    'path': s.path,
                    'include': list(s.include),
                    'ignore': list(s.ignore),
                }
                for s in self.sources
            ],
            'chunking': {'max_tokens': self.chunking.max_tokens, 'overlap': self.chunking.overlap},
            'embedding': {
                'provider': self.embedding.provider,
                'model': self.embedding.model,
                'base_url': self.embedding.base_url,
                'api_key_env': self.embedding.api_key_env,
                'dimensions': self.embedding.dimensions,
                'batch_size': self.embedding.batch_size,
                'max_batch_tokens': self.embedding.max_batch_tokens,
                'timeout': self.embedding.timeout,
            },
            'vector_store': {
                'type': self.vector_store.type,
                'path': self.vector_store.path,
                'table': self.vector_store.table,
            },
        }


def _as_table(raw: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key, {})
    if not isinstance(value, dict):
        raise ConfigError(f'[{key}] must be a TOML table')
    return value


def _check_keys(table: Mapping[str, Any], allowed: set[str], where: str) -> None:
    extra = sorted(set(table) - allowed)
    if extra:
        raise ConfigError(f'{where}: unknown option(s): {", ".join(extra)}')


def _int(table: Mapping[str, Any], key: str, default: int | None, where: str, minimum: int | None = None) -> int | None:
    if key not in table:
        return default
    value = table[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f'{where}.{key} must be an integer')
    if minimum is not None and value < minimum:
        raise ConfigError(f'{where}.{key} must be >= {minimum}')
    return value


def _float(table: Mapping[str, Any], key: str, default: float, where: str) -> float:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f'{where}.{key} must be a number')
    if value <= 0:
        raise ConfigError(f'{where}.{key} must be > 0')
    return float(value)


def _str(table: Mapping[str, Any], key: str, default: str | None, where: str) -> str | None:
    if key not in table:
        return default
    value = table[key]
    if not isinstance(value, str):
        raise ConfigError(f'{where}.{key} must be a string')
    return value


def _str_list(table: Mapping[str, Any], key: str, default: tuple[str, ...], where: str) -> tuple[str, ...]:
    value = table.get(key, list(default))
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ConfigError(f'{where}.{key} must be a list of non-empty strings')
    return tuple(value)


def load_config(path: str | Path = 'zync.toml') -> Config:
    '''Load and validate a zync.toml file.'''
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise ConfigError(f'Config file not found: {config_path}. Run `zync init` to create one.')
    try:
        raw = tomllib.loads(config_path.read_text(encoding='utf-8-sig'))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f'Invalid TOML in {config_path}: {exc}') from exc
    except OSError as exc:
        raise ConfigError(f'Could not read {config_path}: {exc}') from exc
    if not isinstance(raw, dict):
        raise ConfigError('The configuration root must be a TOML table')
    allowed_top = {'sources', 'chunking', 'embedding', 'vector_store', 'state'}
    extra = sorted(set(raw) - allowed_top)
    if extra:
        raise ConfigError(f'Unknown top-level option(s): {", ".join(extra)}')

    # --- sources ---------------------------------------------------------
    raw_sources = raw.get('sources')
    if not isinstance(raw_sources, dict) or not raw_sources:
        raise ConfigError('At least one [sources.<id>] table is required')
    sources: list[SourceConfig] = []
    for source_id, source_raw in raw_sources.items():
        where = f'sources.{source_id}'
        if not _SOURCE_ID_RE.match(source_id):
            raise ConfigError(f'{where}: source ids may only contain letters, digits, "_", "-" and "."')
        if not isinstance(source_raw, dict):
            raise ConfigError(f'[{where}] must be a TOML table')
        _check_keys(source_raw, {'type', 'path', 'include', 'ignore'}, where)
        source_type = _str(source_raw, 'type', 'files', where)
        if source_type != 'files':
            raise ConfigError(f'{where}.type: only "files" is supported in this version')
        source_path = _str(source_raw, 'path', None, where)
        if not source_path or not source_path.strip():
            raise ConfigError(f'{where}.path is required')
        include = _str_list(source_raw, 'include', DEFAULT_INCLUDE, where)
        if not include:
            raise ConfigError(f'{where}.include must not be empty')
        ignore = _str_list(source_raw, 'ignore', (), where)
        sources.append(SourceConfig(source_id, source_type, source_path, include, ignore))
    sources.sort(key=lambda s: s.id)

    # --- chunking --------------------------------------------------------
    ct = _as_table(raw, 'chunking')
    _check_keys(ct, {'max_tokens', 'overlap'}, 'chunking')
    max_tokens = _int(ct, 'max_tokens', 512, 'chunking', minimum=32)
    assert max_tokens is not None
    if max_tokens > 8192:
        raise ConfigError('chunking.max_tokens must be <= 8192')
    overlap = _int(ct, 'overlap', 64, 'chunking', minimum=0)
    assert overlap is not None
    if overlap >= max_tokens:
        raise ConfigError('chunking.overlap must be smaller than chunking.max_tokens')
    chunking = ChunkingConfig(max_tokens=max_tokens, overlap=overlap)

    # --- embedding -------------------------------------------------------
    et = _as_table(raw, 'embedding')
    _check_keys(
        et,
        {'provider', 'model', 'base_url', 'api_key_env', 'dimensions', 'batch_size', 'max_batch_tokens', 'timeout'},
        'embedding',
    )
    provider = _str(et, 'provider', 'openai-compatible', 'embedding') or 'openai-compatible'
    if provider == 'hash':
        dimensions = _int(et, 'dimensions', 64, 'embedding', minimum=4)
        if dimensions is not None and dimensions > 8192:
            raise ConfigError('embedding.dimensions must be <= 8192')
        model = _str(et, 'model', 'hash-v1', 'embedding') or 'hash-v1'
        base_url = None
    elif provider == 'openai-compatible':
        model = _str(et, 'model', None, 'embedding')
        if not model or not model.strip():
            raise ConfigError('embedding.model is required for provider = "openai-compatible"')
        base_url = _str(et, 'base_url', None, 'embedding')
        if not base_url or not base_url.strip():
            raise ConfigError('embedding.base_url is required for provider = "openai-compatible"')
        base_url = base_url.strip()
        if not (base_url.startswith('http://') or base_url.startswith('https://')):
            raise ConfigError('embedding.base_url must start with http:// or https://')
        dimensions = _int(et, 'dimensions', None, 'embedding', minimum=1)
        if dimensions is not None and dimensions > 8192:
            raise ConfigError('embedding.dimensions must be <= 8192')
    else:
        raise ConfigError(f'embedding.provider: unsupported provider "{provider}" (use "openai-compatible" or "hash")')
    api_key_env = _str(et, 'api_key_env', 'OPENAI_API_KEY', 'embedding') or 'OPENAI_API_KEY'
    batch_size = _int(et, 'batch_size', 32, 'embedding', minimum=1)
    assert batch_size is not None
    max_batch_tokens = _int(et, 'max_batch_tokens', 8192, 'embedding', minimum=64)
    assert max_batch_tokens is not None
    timeout = _float(et, 'timeout', 60.0, 'embedding')
    embedding = EmbeddingConfig(provider, model or '', base_url, api_key_env, dimensions, batch_size, max_batch_tokens, timeout)

    # --- vector store ----------------------------------------------------
    vt = _as_table(raw, 'vector_store')
    _check_keys(vt, {'type', 'path', 'table'}, 'vector_store')
    vector_type = _str(vt, 'type', 'lancedb', 'vector_store') or 'lancedb'
    if vector_type != 'lancedb':
        raise ConfigError('vector_store.type: only "lancedb" is supported in this version')
    vector_path = _str(vt, 'path', '.zync/vectors', 'vector_store') or '.zync/vectors'
    table = _str(vt, 'table', 'knowledge', 'vector_store') or 'knowledge'
    if not _TABLE_NAME_RE.match(table):
        raise ConfigError('vector_store.table may only contain letters, digits, "_" and "-"')
    vector_store = VectorStoreConfig(vector_type, vector_path, table)

    # --- state -----------------------------------------------------------
    st = _as_table(raw, 'state')
    _check_keys(st, {'path'}, 'state')
    state_path = _str(st, 'path', '.zync/state.db', 'state') or '.zync/state.db'
    state = StateConfig(state_path)

    return Config(config_path.parent, config_path, tuple(sources), chunking, embedding, vector_store, state)


def render_init_config(offline: bool = False) -> str:
    '''Return the zync.toml template written by `zync init`.'''
    if offline:
        embedding_block = [
            '[embedding]',
            'provider = "hash"          # offline demo/testing embedder; NOT semantic',
            'model = "hash-v1"',
            'dimensions = 64',
            'batch_size = 32',
            'max_batch_tokens = 8192',
            'timeout = 60.0',
        ]
    else:
        embedding_block = [
            '[embedding]',
            'provider = "openai-compatible"',
            'model = "bge-m3"',
            'base_url = "http://localhost:11434/v1"   # Ollama; or any OpenAI-compatible endpoint',
            '# api_key_env = "OPENAI_API_KEY"          # env var holding the key; not needed for keyless local servers',
            'batch_size = 32',
            'max_batch_tokens = 8192',
            'timeout = 60.0',
        ]
    lines = [
        '# zync.toml - generated by `zync init`',
        '# Run `zync diff` to preview and `zync sync` to apply changes.',
        '',
        '[sources.docs]',
        'type = "files"',
        'path = "./docs"',
        'include = ["**/*.md", "**/*.txt"]',
        'ignore = ["**/drafts/**"]',
        '',
        '[chunking]',
        'max_tokens = 512',
        'overlap = 64',
        '',
        *embedding_block,
        '',
        '[vector_store]',
        'type = "lancedb"',
        'path = ".zync/vectors"',
        'table = "knowledge"',
        '',
        '[state]',
        'path = ".zync/state.db"',
        '',
    ]
    return '\n'.join(lines)


SAMPLE_DOC = '''# Getting started with zync

zync keeps a RAG knowledge base in sync with your documents.
Edit this file, run `zync diff` to preview the plan, then `zync sync`.

## How incremental sync works

Each document is split into structure-aware chunks. A chunk is only re-embedded
when its text changes; deleted documents have their vectors removed.

## Next steps

- Point `[embedding]` in zync.toml at a real embedding model.
- Add your Markdown files under `docs/`.
- Commit the snapshot history with `zync log` and restore with `zync rollback`.
'''
