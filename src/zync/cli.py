'''The zync command line interface (built with Typer).'''

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import NoReturn

import typer

from ._version import __version__
from .config import SAMPLE_DOC, load_config, render_init_config
from .engine import Zync
from .errors import ConfigError, ZyncError
from .formatting import (
    format_log,
    format_plan,
    format_repair,
    format_status,
    format_sync_result,
    format_verify,
)
from .planner import Plan
from .state import Manifest

app = typer.Typer(
    name='zync',
    help='Git-style incremental sync for RAG knowledge bases.',
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f'zync {__version__}')
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    config: Path = typer.Option(
        Path('zync.toml'), '--config', '-c', help='Path to the zync.toml file.'
    ),
    version: bool = typer.Option(
        False,
        '--version',
        callback=_version_callback,
        is_eager=True,
        help='Show the zync version and exit.',
    ),
) -> None:
    '''Incremental, versioned sync for RAG knowledge bases.'''
    ctx.obj = config


def _fail(exc: ZyncError) -> NoReturn:
    typer.secho(f'Error: {exc}', fg=typer.colors.RED, err=True)
    raise typer.Exit(code=exc.exit_code)


def _emit_json(data: object) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2))


def _progress(enabled: bool):
    def callback(message: str) -> None:
        if enabled:
            typer.echo(message, err=True)

    return callback


@app.command()
def init(
    ctx: typer.Context,
    directory: Path = typer.Argument(Path('.'), help='Directory to initialize (default: current directory).'),
    offline: bool = typer.Option(
        False, '--offline', help='Use the offline hash embedder (demo/testing only, not semantic).'
    ),
    force: bool = typer.Option(False, '--force', help='Overwrite an existing zync.toml.'),
) -> None:
    '''Create zync.toml and a sample docs/ folder.'''
    target = directory.expanduser().resolve()
    config_path = target / 'zync.toml'
    if config_path.exists() and not force:
        _fail(ConfigError(f'{config_path} already exists. Use --force to overwrite it.'))
    try:
        target.mkdir(parents=True, exist_ok=True)
        docs_dir = target / 'docs'
        docs_dir.mkdir(parents=True, exist_ok=True)
        sample_path = docs_dir / 'getting-started.md'
        if not sample_path.exists():
            sample_path.write_text(SAMPLE_DOC, encoding='utf-8')
        config_path.write_text(render_init_config(offline=offline), encoding='utf-8')
    except OSError as exc:
        _fail(ConfigError(f'Could not initialize {target}: {exc}'))
    typer.echo(f'Initialized zync project in {target}')
    if offline:
        typer.echo('Embedding: offline hash embedder (demo/testing only; switch to openai-compatible for real use).')
    else:
        typer.echo('Embedding: openai-compatible endpoint (edit zync.toml before the first sync).')
    typer.echo('Next steps:')
    typer.echo('  1. Edit zync.toml: set [embedding] and [sources].')
    typer.echo('  2. zync diff    # preview what will be embedded')
    typer.echo('  3. zync sync    # apply changes and commit a snapshot')
    typer.echo('  4. zync verify  # check the vector index against the snapshot')
    typer.echo(f'Config written to {config_path}')


@app.command()
def diff(
    ctx: typer.Context,
    rebuild: bool = typer.Option(False, '--rebuild', help='Preview a full rebuild.'),
    as_json: bool = typer.Option(False, '--json', help='Print the plan as JSON.'),
) -> None:
    '''Preview what the next sync would do, without changing anything.'''
    try:
        with Zync.from_config(ctx.obj) as zync:
            plan = zync.plan(rebuild=rebuild)
        if as_json:
            _emit_json(plan.to_dict())
        else:
            typer.echo(format_plan(plan))
    except ZyncError as exc:
        _fail(exc)


@app.command()
def sync(
    ctx: typer.Context,
    rebuild: bool = typer.Option(False, '--rebuild', help='Rebuild the whole vector index for the current configuration.'),
    message: str | None = typer.Option(None, '--message', '-m', help='Message stored with the new snapshot.'),
    as_json: bool = typer.Option(False, '--json', help='Print machine-readable JSON (suppresses plan/progress text).'),
) -> None:
    '''Embed changed chunks, update the vector index and commit a snapshot.'''
    def show_plan(plan: Plan) -> None:
        if not as_json:
            typer.echo(format_plan(plan))

    try:
        with Zync.from_config(ctx.obj) as zync:
            result = zync.sync(
                rebuild=rebuild,
                message=message,
                progress=_progress(not as_json),
                on_plan=show_plan,
            )
        if as_json:
            payload = result.to_dict()
            payload['plan'] = result.plan.to_dict()
            _emit_json(payload)
        else:
            typer.echo(format_sync_result(result))
    except ZyncError as exc:
        _fail(exc)


@app.command()
def status(ctx: typer.Context) -> None:
    '''Show the active snapshot, configuration and last run.'''
    try:
        config = load_config(ctx.obj)
        with Manifest(config.state_path) as manifest:
            typer.echo(format_status(config, manifest))
    except ZyncError as exc:
        _fail(exc)


@app.command(name='log')
def log_command(
    ctx: typer.Context,
    as_json: bool = typer.Option(False, '--json', help='Print snapshots as JSON.'),
) -> None:
    '''List snapshots, newest first (the active snapshot is marked with *).'''
    try:
        config = load_config(ctx.obj)
        with Manifest(config.state_path) as manifest:
            active = manifest.get_active_snapshot()
            snapshots = manifest.list_snapshots()
        if as_json:
            _emit_json(
                {
                    'active_snapshot': active.id if active else None,
                    'snapshots': [snapshot.to_dict() for snapshot in snapshots],
                }
            )
        else:
            typer.echo(format_log(snapshots, active.id if active else None))
    except ZyncError as exc:
        _fail(exc)


@app.command()
def rollback(
    ctx: typer.Context,
    snapshot: str = typer.Argument(..., help='Snapshot id (or a unique prefix) whose content should be restored.'),
    message: str | None = typer.Option(None, '--message', '-m', help='Message for the new snapshot.'),
    as_json: bool = typer.Option(False, '--json', help='Print machine-readable JSON.'),
) -> None:
    '''Restore the knowledge content of an older snapshot as a new snapshot.'''
    def show_plan(plan: Plan) -> None:
        if not as_json:
            typer.echo(format_plan(plan))

    try:
        with Zync.from_config(ctx.obj) as zync:
            result = zync.rollback(
                snapshot,
                message=message,
                progress=_progress(not as_json),
                on_plan=show_plan,
            )
        if as_json:
            payload = result.to_dict()
            payload['plan'] = result.plan.to_dict()
            _emit_json(payload)
        else:
            typer.echo(format_sync_result(result))
    except ZyncError as exc:
        _fail(exc)


@app.command()
def verify(
    ctx: typer.Context,
    as_json: bool = typer.Option(False, '--json', help='Print the report as JSON.'),
) -> None:
    '''Check the vector index against the active snapshot.'''
    try:
        with Zync.from_config(ctx.obj) as zync:
            report = zync.verify()
        if as_json:
            _emit_json(report.to_dict())
        else:
            typer.echo(format_verify(report))
        if not report.ok:
            raise typer.Exit(code=1)
    except ZyncError as exc:
        _fail(exc)


@app.command()
def repair(
    ctx: typer.Context,
    as_json: bool = typer.Option(False, '--json', help='Print the result as JSON.'),
) -> None:
    '''Reconcile missing, orphaned, stale or duplicate vectors with the active snapshot.'''
    try:
        with Zync.from_config(ctx.obj) as zync:
            result = zync.repair(progress=_progress(not as_json))
        if as_json:
            _emit_json(result.to_dict())
        else:
            typer.echo(format_repair(result))
        if not result.report_after.ok:
            raise typer.Exit(code=1)
    except ZyncError as exc:
        _fail(exc)


@app.command()
def watch(
    ctx: typer.Context,
    interval: float = typer.Option(2.0, '--interval', help='Polling interval in seconds (minimum 0.2).'),
) -> None:
    '''Poll the sources and sync automatically whenever something changes.'''
    if interval < 0.2:
        _fail(ConfigError('--interval must be at least 0.2 seconds'))
    try:
        zync = Zync.from_config(ctx.obj)
    except ZyncError as exc:
        _fail(exc)
    typer.echo(f'Watching {zync.config.root} every {interval:g}s. Press Ctrl+C to stop.')
    try:
        while True:
            try:
                plan = zync.plan()
                if plan.rebuild_required or not plan.is_noop:
                    result = zync.sync(
                        rebuild=plan.rebuild_required,
                        on_plan=lambda current: typer.echo(format_plan(current)),
                    )
                    typer.echo(format_sync_result(result))
            except ZyncError as exc:
                typer.secho(f'Error: {exc}', fg=typer.colors.RED, err=True)
            time.sleep(interval)
    except KeyboardInterrupt:
        typer.echo('Stopped watching.')
    finally:
        zync.close()
