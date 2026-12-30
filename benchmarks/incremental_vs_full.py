#!/usr/bin/env python3
'''Benchmark: full re-embedding vs zync incremental sync on the demo docs.

The benchmark uses the offline HashEmbedder so it is deterministic and needs no
API key. It measures embedding volume (chunks sent to the provider, the main
cost driver) across a sequence of realistic document edits. It does NOT measure
retrieval quality. Run it with: python benchmarks/incremental_vs_full.py
'''

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
DEMO_DOCS = ROOT / 'examples' / 'demo' / 'docs'

from zync.config import load_config, render_init_config  # noqa: E402
from zync.embeddings import Embedder, EmbedResponse, HashEmbedder  # noqa: E402
from zync.engine import Zync  # noqa: E402
from zync.stores import MemoryVectorStore  # noqa: E402


class CountingEmbedder(Embedder):
    '''Hash embedder that records how many chunks it was asked to embed.'''

    def __init__(self, dimensions: int = 64):
        self._base = HashEmbedder(dimensions)
        self.provider = self._base.provider
        self.model = self._base.model
        self.dimensions = self._base.dimensions
        self.fingerprint = self._base.fingerprint
        self.calls = 0
        self.chunks = 0

    def embed(self, texts: Sequence[str]) -> EmbedResponse:
        self.calls += 1
        self.chunks += len(texts)
        return self._base.embed(texts)


@dataclass
class Row:
    step: int
    operation: str
    docs: int
    chunks: int
    full_embed: int
    zync_embed: int
    reused: int
    removed: int


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding='utf-8')
    if old not in text:
        raise RuntimeError(f'benchmark fixture text not found in {path}: {old[:60]!r}')
    path.write_text(text.replace(old, new, 1), encoding='utf-8')


def _edit_auth(docs: Path) -> None:
    _replace(
        docs / 'guides' / 'authentication.md',
        'Tokens shown in the console are only visible once; rotate any token you suspect\nhas leaked.',
        'Tokens shown in the console are visible once; rotate any token that may have leaked\nimmediately.',
    )


def _append_quickstart(docs: Path) -> None:
    path = docs / 'getting-started' / 'quickstart.md'
    addition = '''## Reset a workspace

Delete the local index without touching your notes, then rebuild it from the
cached embeddings:

```bash
$ lumen workspace reset demo --keep-cache
```
'''
    path.write_text(path.read_text(encoding='utf-8') + '\n' + addition, encoding='utf-8')


def _add_monitoring(docs: Path) -> None:
    path = docs / 'guides' / 'monitoring.md'
    if path.exists():
        raise RuntimeError('monitoring.md should not exist before this step; keep examples/demo/docs free of it')
    path.write_text(
        '''# Monitoring

Monitor sync health rather than only query latency; a stale index is harder to
notice than a slow answer.

## Signals to watch

- Sections embedded per sync, split by provider and model.
- The number of vectors deleted because a source disappeared.
- The age of the active snapshot compared with the newest source change.

## Alert thresholds

Page on-call when a sync fails twice in a row, when the active snapshot is more
than one hour older than the newest change, or when `verify` reports missing
vectors for two consecutive runs.
''',
        encoding='utf-8',
    )


def _edit_deployments(docs: Path) -> None:
    _replace(
        docs / 'guides' / 'deployments.md',
        '| staging     | Release candidates   | internal gateway           | 30 days   |',
        '| staging     | Release candidates   | internal gateway, canaried | 30 days   |',
    )


def _delete_legacy(docs: Path) -> None:
    (docs / 'legacy' / 'sso.md').unlink()


def _rename_runbook(docs: Path) -> None:
    source = docs / 'operations' / 'runbook.md'
    target = docs / 'operations' / 'on-call-runbook.md'
    if target.exists():
        raise RuntimeError('on-call-runbook.md already exists')
    source.rename(target)


def _edit_troubleshooting(docs: Path) -> None:
    _replace(
        docs / 'operations' / 'troubleshooting.md',
        (
            'command again. Embedded sections are cached by content hash, so the second run\n'
            'does not pay for embeddings that already succeeded.'
        ),
        (
            'command again. Embedded sections are cached by content hash, so the second run\n'
            'does not pay for embeddings that already succeeded, and only the sections whose\n'
            'text changed are sent to the provider again.'
        ),
    )


def _retitle_index(docs: Path) -> None:
    _replace(docs / 'index.md', '# Lumen handbook', '# Lumen operations handbook')


OPERATIONS: list[tuple[str, Callable[[Path], None]]] = [
    ('Edit one section of authentication.md', _edit_auth),
    ('Append a section to quickstart.md', _append_quickstart),
    ('Add guides/monitoring.md (3 chunks)', _add_monitoring),
    ('Edit one table row in deployments.md', _edit_deployments),
    ('Delete legacy/sso.md', _delete_legacy),
    ('Rename operations/runbook.md', _rename_runbook),
    ('Edit one section of troubleshooting.md', _edit_troubleshooting),
    ('Rename the H1 of index.md', _retitle_index),
]


def _write_config(workdir: Path) -> None:
    text = render_init_config(offline=True)
    text = text.replace('max_tokens = 512', 'max_tokens = 256')
    text = text.replace('include = ["**/*.md", "**/*.txt"]', 'include = ["**/*.md"]')
    (workdir / 'zync.toml').write_text(text, encoding='utf-8')


def run_benchmark(parent: Path | None = None) -> dict:
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix='zync-bench-', dir=str(parent) if parent else None))
    try:
        shutil.copytree(DEMO_DOCS, workdir / 'docs')
        _write_config(workdir)
        config = load_config(workdir / 'zync.toml')
        embedder = CountingEmbedder()
        rows: list[Row] = []
        with Zync(config, embedder=embedder, store=MemoryVectorStore()) as engine:
            first = engine.sync(message='Benchmark: initial import')
            if first.snapshot is None:
                raise RuntimeError('initial import did not create a snapshot')
            first_id = first.snapshot.id
            rows.append(
                Row(
                    0,
                    'Initial import',
                    first.plan.total_documents,
                    first.plan.total_chunks,
                    first.plan.total_chunks,
                    first.embedded_chunks,
                    first.reused_chunks,
                    first.removed_vectors,
                )
            )
            for step, (operation, action) in enumerate(OPERATIONS, start=1):
                action(workdir / 'docs')
                result = engine.sync(message=f'Benchmark: {operation}')
                if not result.changed:
                    raise RuntimeError(f'step {step} did not change anything: {operation}')
                rows.append(
                    Row(
                        step,
                        operation,
                        result.plan.total_documents,
                        result.plan.total_chunks,
                        result.plan.total_chunks,
                        result.embedded_chunks,
                        result.reused_chunks,
                        result.removed_vectors,
                    )
                )
            rollback = engine.rollback(first_id, message='Benchmark: rollback to initial snapshot')
            report = engine.verify()
            if not report.ok:
                raise RuntimeError('verify failed after benchmark')
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    full_total = sum(row.full_embed for row in rows)
    zync_total = sum(row.zync_embed for row in rows)
    saved = full_total - zync_total
    reduction = (saved / full_total * 100.0) if full_total else 0.0
    return {
        'rows': [asdict(row) for row in rows],
        'full_embed_total': full_total,
        'zync_embed_total': zync_total,
        'saved_chunk_embeddings': saved,
        'reduction_percent': round(reduction, 1),
        'provider_calls': embedder.calls,
        'rollback': {
            'embedded_chunks': rollback.embedded_chunks,
            'reused_chunks': rollback.reused_chunks,
            'removed_vectors': rollback.removed_vectors,
        },
        'verified_after_rollback': report.ok,
    }


def _render_markdown(result: dict) -> str:
    lines = [
        '| Step | Operation | Docs | Chunks | Full re-embed | zync embed | Reused cache |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in result['rows']:
        lines.append(
            f"| {row['step']} | {row['operation']} | {row['docs']} | {row['chunks']} | "
            f"{row['full_embed']} | {row['zync_embed']} | {row['reused']} |"
        )
    rb = result['rollback']
    lines.extend(
        [
            '',
            f"Across {len(result['rows'])} steps, full re-embedding would send **{result['full_embed_total']} chunks** "
            'to the embedding provider.',
            f"zync embedded **{result['zync_embed_total']} chunks**: **{result['saved_chunk_embeddings']} fewer** "
            f"({result['reduction_percent']}% reduction) in {result['provider_calls']} provider call(s).",
            f"Rolling back to the initial snapshot embedded {rb['embedded_chunks']} chunks, reused "
            f"{rb['reused_chunks']} cached vectors and removed {rb['removed_vectors']} stale ones; "
            f"verify after rollback: {'OK' if result['verified_after_rollback'] else 'FAILED'}.",
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Compare full re-embedding with zync incremental sync on the demo docs.'
    )
    parser.add_argument('--json', action='store_true', help='Print JSON instead of a Markdown table.')
    parser.add_argument(
        '--workdir',
        type=Path,
        default=None,
        help='Parent directory for the temporary benchmark workspace (default: system temp).',
    )
    args = parser.parse_args()
    parent = args.workdir.expanduser().resolve() if args.workdir else None
    result = run_benchmark(parent)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(_render_markdown(result))


if __name__ == '__main__':
    main()
