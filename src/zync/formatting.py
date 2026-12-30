'''Human-readable terminal output for the zync CLI.'''

from __future__ import annotations

from .config import Config, EmbeddingConfig
from .engine import RepairResult, SyncResult, VerifyReport
from .planner import DocDiff, Plan
from .state import Manifest, SnapshotInfo
from .util import format_int

_MAX_DOC_LINES = 15


def describe_embedding(config: EmbeddingConfig) -> str:
    if config.provider == 'hash':
        return f'hash-v1 (offline demo embedder, dims={config.dimensions or 64})'
    suffix = f', dims={config.dimensions}' if config.dimensions else ''
    return f'{config.model} @ {config.base_url}{suffix}'


def config_drift_reasons(active: SnapshotInfo, config: Config) -> list[str]:
    reasons: list[str] = []
    if active.chunker_fingerprint != config.chunker_fingerprint():
        reasons.append(f'chunking config changed: {active.chunker_fingerprint} -> {config.chunker_fingerprint()}')
    if active.embedding_fingerprint != config.embedding_fingerprint():
        reasons.append(
            f'embedding config changed: {active.embedding_fingerprint} -> {config.embedding_fingerprint()}'
        )
    if active.store_fingerprint != config.store_fingerprint():
        reasons.append(
            f'vector store target changed: {active.store_fingerprint} -> {config.store_fingerprint()}'
        )
    return reasons


def format_plan(plan: Plan) -> str:
    '''Render a diff plan as a compact terminal summary.'''
    active = plan.active
    before_docs = active.documents_count if active else 0
    before_chunks = active.chunks_count if active else 0
    lines: list[str] = [
        f'docs  ({before_docs} files, {before_chunks} chunks -> {plan.total_documents} files, {plan.total_chunks} chunks)'
    ]
    entries: list[tuple[str, str, DocDiff]] = []
    entries.extend(('+', 'new', item) for item in plan.docs_added)
    entries.extend(('~', 'modified', item) for item in plan.docs_changed)
    entries.extend(('-', 'deleted', item) for item in plan.docs_removed)
    for sign, label, item in entries[:_MAX_DOC_LINES]:
        lines.append(f'  {sign} {item.doc_key:<38} {label:<9} {item.chunks} chunks')
    if len(entries) > _MAX_DOC_LINES:
        lines.append(f'  ... and {len(entries) - _MAX_DOC_LINES} more document(s)')
    if not entries and active is not None:
        lines.append('  (no document changes)')
    lines.append('')
    if plan.rebuild_required:
        lines.append('Configuration differs from the active snapshot:')
        for reason in plan.rebuild_reasons:
            lines.append(f'  ! {reason}')
        lines.append('Full rebuild required: run `zync sync --rebuild`.')
        lines.append('')
    if plan.is_noop:
        lines.append('No changes. Everything is up to date.')
    else:
        lines.append('Plan' + (' (full rebuild)' if plan.rebuild else ''))
        lines.append(f'  embed     {len(plan.to_embed)} chunks  (~{format_int(plan.tokens_to_embed)} tokens)')
        lines.append(f'  reuse     {len(plan.reused)} chunks  (embedding cache)')
        if plan.meta_updates:
            lines.append(f'  metadata  {len(plan.meta_updates)} chunks  (vectors already cached)')
        if plan.rebuild:
            if plan.clear_store:
                lines.append(f'  vectors   clear table, upsert {plan.vectors_to_upsert} rows')
        else:
            lines.append(f'  delete    {len(plan.to_delete)} vectors')
    for warning in plan.warnings:
        lines.append(f'warning: {warning}')
    lines.append('')
    snapshot_before = active.id if active else 'none'
    chunker_name = plan.config.chunking.fingerprint.split('|')[0]
    lines.append(
        f'snapshot {snapshot_before} -> (uncommitted) | embedding: {describe_embedding(plan.config.embedding)} '
        f'| chunker: {chunker_name}'
    )
    return '\n'.join(lines)


def format_sync_result(result: SyncResult) -> str:
    '''Render the outcome of sync or rollback.'''
    if not result.changed:
        return result.message or 'Already up to date.'
    snapshot_id = result.snapshot.id if result.snapshot else 'none'
    if result.snapshot_created:
        if result.operation == 'rollback':
            prefix = 'Rolled back'
        elif result.rebuilt and result.previous_snapshot_id is not None:
            prefix = 'Rebuilt and synced'
        elif result.previous_snapshot_id is None:
            prefix = 'Imported'
        else:
            prefix = 'Synced'
        bits = [
            f'embedded {result.embedded_chunks} chunks (~{format_int(result.embedded_tokens_estimated)} tokens)',
            f'reused {result.reused_chunks}',
            f'deleted {result.removed_vectors}',
        ]
        if result.meta_updated_chunks:
            bits.append(f'metadata updates {result.meta_updated_chunks}')
        lines = [f'{prefix}: ' + ', '.join(bits) + '.']
        previous = result.previous_snapshot_id
        if previous is None:
            lines.append(f'Snapshot: {snapshot_id} (first snapshot)')
        else:
            lines.append(f'Snapshot: {previous} -> {snapshot_id}')
        return '\n'.join(lines)
    return (
        f'Rebuilt vector index: embedded {result.embedded_chunks}, reused {result.reused_chunks}, '
        f'upserted {result.upserted_vectors} vectors. Snapshot unchanged: {snapshot_id}'
    )


def format_verify(report: VerifyReport) -> str:
    lines = [
        f'Active snapshot: {report.active_snapshot} ({report.expected_chunks} chunks) | vectors in store: {report.store_rows}'
    ]
    if report.ok:
        lines.append('OK: vector index matches the active snapshot and configuration.')
        return '\n'.join(lines)

    def add_issue(label: str, items: list[str]) -> None:
        if not items:
            return
        sample = ', '.join(items[:5]) + (' ...' if len(items) > 5 else '')
        lines.append(f'{label}: {len(items)}  [{sample}]')

    add_issue('missing vectors', report.missing)
    add_issue('orphan vectors', report.orphans)
    add_issue('wrong embedding fingerprint', report.wrong_fingerprint)
    add_issue('duplicate chunk ids', report.duplicates)
    for reason in report.config_drift:
        lines.append(f'config drift: {reason}')
    if report.config_drift:
        lines.append('Configuration drift: run `zync sync --rebuild` to bring the index up to date.')
    elif not report.index_ok:
        lines.append('Run `zync repair` to reconcile the vector index.')
    return '\n'.join(lines)


def format_repair(result: RepairResult) -> str:
    return result.message


def format_log(snapshots: list[SnapshotInfo], active_id: str | None) -> str:
    if not snapshots:
        return 'No snapshots yet. Run `zync sync` to create the first one.'
    lines = [f"{'':1} {'ID':<12} {'CREATED':<21} {'DOCS':>5} {'CHUNKS':>7}  {'SOURCE':<8} MESSAGE"]
    for snapshot in snapshots:
        mark = '*' if snapshot.id == active_id else ' '
        message = ' '.join(snapshot.message.split())
        if len(message) > 60:
            message = message[:57] + '...'
        lines.append(
            f'{mark} {snapshot.id:<12} {snapshot.created_at:<21} {snapshot.documents_count:>5} '
            f'{snapshot.chunks_count:>7}  {snapshot.source:<8} {message}'
        )
    lines.append('')
    lines.append('* = active snapshot')
    return '\n'.join(lines)


def format_status(config: Config, manifest: Manifest) -> str:
    active = manifest.get_active_snapshot()
    lines = [
        f'project root : {config.root}',
        f'config       : {config.config_path}',
        f'embedding    : {describe_embedding(config.embedding)}',
        f'vector store : lancedb table {config.vector_store.table!r} at {config.vector_path}',
        f'state        : {config.state_path}',
        '---',
    ]
    if active is None:
        lines.append('active snapshot: none (run `zync sync` to create one)')
    else:
        lines.append(f'active snapshot: {active.id}  created {active.created_at}  source {active.source}')
        lines.append(
            f'  documents: {active.documents_count}   chunks: {active.chunks_count}   '
            f'message: {active.message}'
        )
        lines.append(f'  parent: {active.parent_id or "none"}')
        drift = config_drift_reasons(active, config)
        if drift:
            lines.append('config drift (run `zync sync --rebuild`):')
            for reason in drift:
                lines.append(f'  ! {reason}')
        else:
            lines.append('config matches the active snapshot')
    last = manifest.last_run()
    if last is None:
        lines.append('last run: none')
    else:
        finished = last['finished_at'] or last['started_at']
        summary = f"last run: {last['status']} {last['command']} at {finished}"
        stats = last['stats']
        if isinstance(stats, dict) and stats:
            bits: list[str] = []
            for key in ('embedded_chunks', 'reused_chunks', 'removed_vectors', 'upserted_vectors'):
                if key in stats:
                    bits.append(f'{key}={stats[key]}')
            if bits:
                summary += ' (' + ', '.join(bits) + ')'
        lines.append(summary)
        if last.get('error'):
            lines.append(f"last error: {last['error']}")
    return '\n'.join(lines)
