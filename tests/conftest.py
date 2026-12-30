'''Shared pytest fixtures and helpers.'''

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zync.config import render_init_config  # noqa: E402
from zync.embeddings import Embedder, EmbedResponse, HashEmbedder  # noqa: E402
from zync.stores import MemoryVectorStore  # noqa: E402

DEFAULT_DOCS = {
    'guide.md': (
        '# Guide\n\nWelcome to the guide.\n\n'
        '## Install\n\nRun the installer with default flags.\n\n'
        '## Usage\n\nUse the tool every day.\n'
    ),
    'faq.md': (
        '# FAQ\n\nFrequently asked questions live here.\n\n'
        '## Billing\n\nBilling happens monthly.\n'
    ),
}


class CountingEmbedder(Embedder):
    '''Deterministic hash embedder that records every call.'''

    def __init__(self, dimensions: int = 64):
        self._base = HashEmbedder(dimensions)
        self.provider = self._base.provider
        self.model = self._base.model
        self.dimensions = self._base.dimensions
        self.fingerprint = self._base.fingerprint
        self.calls = 0
        self.texts: list[str] = []

    def embed(self, texts: Sequence[str]) -> EmbedResponse:
        self.calls += 1
        self.texts.extend(texts)
        return self._base.embed(texts)


@pytest.fixture
def make_project(tmp_path):
    '''Return a factory that creates a zync project directory.'''

    def _make(
        docs: dict[str, str] | None = None,
        *,
        offline: bool = True,
        config_text: str | None = None,
        files: dict[str, str] | None = None,
        name: str = 'proj',
    ) -> Path:
        project = tmp_path / name
        (project / 'docs').mkdir(parents=True, exist_ok=True)
        for rel, text in (DEFAULT_DOCS if docs is None else docs).items():
            path = project / 'docs' / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf-8')
        for rel, text in (files or {}).items():
            path = project / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf-8')
        template = render_init_config(offline=offline) if config_text is None else config_text
        (project / 'zync.toml').write_text(template, encoding='utf-8')
        return project

    return _make


def write_doc(project: Path, rel: str, text: str) -> Path:
    path = project / 'docs' / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


def edit_project_config(project: Path, old: str, new: str) -> None:
    path = project / 'zync.toml'
    text = path.read_text(encoding='utf-8')
    assert old in text, f'{old!r} not found in zync.toml'
    path.write_text(text.replace(old, new, 1), encoding='utf-8')


def engine_for(project: Path, *, embedder: CountingEmbedder | None = None, store: MemoryVectorStore | None = None):
    from zync.config import load_config
    from zync.engine import Zync

    actual_embedder = embedder if embedder is not None else CountingEmbedder()
    actual_store = store if store is not None else MemoryVectorStore()
    engine = Zync(load_config(project / 'zync.toml'), embedder=actual_embedder, store=actual_store)
    return engine, actual_embedder, actual_store
