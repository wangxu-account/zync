'''Regression test for the reproducible incremental-vs-full benchmark.'''

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / 'benchmarks'
if str(BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS))

import incremental_vs_full as bench  # noqa: E402


def test_benchmark_reports_a_large_reduction_and_a_clean_rollback(tmp_path):
    parent = tmp_path / 'bench'
    result = bench.run_benchmark(parent)
    rows = result['rows']
    assert rows[0]['step'] == 0 and rows[0]['operation'] == 'Initial import'
    assert rows[0]['full_embed'] == rows[0]['zync_embed'] == 30
    assert len(rows) == 1 + len(bench.OPERATIONS)
    assert result['full_embed_total'] == sum(row['full_embed'] for row in rows)
    assert result['zync_embed_total'] == sum(row['zync_embed'] for row in rows)
    assert result['zync_embed_total'] < result['full_embed_total'] / 2
    assert result['reduction_percent'] > 50
    assert result['rollback']['embedded_chunks'] == 0
    assert result['rollback']['reused_chunks'] > 0
    assert result['rollback']['removed_vectors'] > 0
    assert result['verified_after_rollback'] is True
    # The benchmark only leaves the parent directory it was asked to create;
    # its temporary workspace is cleaned up.
    assert parent.is_dir() and list(parent.iterdir()) == []
    rendered = bench._render_markdown(result)
    assert 'Full re-embed' in rendered and 'verify after rollback: OK' in rendered
