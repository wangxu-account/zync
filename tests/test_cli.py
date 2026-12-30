'''CLI tests driven through Typer's CliRunner (real LanceDB state).'''

from __future__ import annotations

import json

from typer.testing import CliRunner

from zync.cli import app
from zync.config import load_config
from zync.state import Manifest
from zync.stores import LanceDBStore

runner = CliRunner()


def test_version_and_help():
    result = runner.invoke(app, ['--version'])
    assert result.exit_code == 0
    assert result.stdout.strip() == 'zync 0.1.0'
    result = runner.invoke(app, ['--help'])
    assert result.exit_code == 0
    for command in ['init', 'diff', 'sync', 'status', 'log', 'rollback', 'verify', 'repair', 'watch']:
        assert command in result.stdout


def test_init_creates_config_and_sample_docs_and_guards_overwrite(tmp_path):
    target = tmp_path / 'newproj'
    result = runner.invoke(app, ['init', str(target), '--offline'])
    assert result.exit_code == 0, result.output
    assert (target / 'zync.toml').is_file()
    assert (target / 'docs' / 'getting-started.md').is_file()
    config_text = (target / 'zync.toml').read_text(encoding='utf-8')
    assert 'provider = "hash"' in config_text
    assert 'offline' in result.stdout.lower()

    again = runner.invoke(app, ['init', str(target), '--offline'])
    assert again.exit_code == 2
    assert 'already exists' in again.stderr

    forced = runner.invoke(app, ['init', str(target), '--force'])
    assert forced.exit_code == 0, forced.output
    assert 'provider = "openai-compatible"' in (target / 'zync.toml').read_text(encoding='utf-8')
    assert (target / 'docs' / 'getting-started.md').is_file()


def test_offline_cli_full_workflow(monkeypatch, tmp_path):
    project = tmp_path / 'cli-proj'
    project.mkdir()
    monkeypatch.chdir(project)

    assert runner.invoke(app, ['init', '--offline']).exit_code == 0

    result = runner.invoke(app, ['diff', '--json'])
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan['first_sync'] is True and plan['noop'] is False
    assert plan['chunks']['to_embed'] == 3 and plan['documents']['after'] == 1
    assert plan['documents']['added'][0]['doc_key'] == 'docs/getting-started.md'

    result = runner.invoke(app, ['sync'])
    assert result.exit_code == 0, result.output
    assert 'Imported:' in result.stdout and 'Snapshot:' in result.stdout
    assert 'Embedding batch 1/1' in result.stderr

    log_result = runner.invoke(app, ['log', '--json'])
    assert log_result.exit_code == 0, log_result.output
    log = json.loads(log_result.stdout)
    first_id = log['snapshots'][0]['id']
    assert log['active_snapshot'] == first_id and log['snapshots'][0]['source'] == 'sync'
    assert log['snapshots'][0]['message'] == 'Initial import'

    result = runner.invoke(app, ['sync'])
    assert result.exit_code == 0 and 'Already up to date.' in result.stdout

    result = runner.invoke(app, ['log'])
    assert result.exit_code == 0 and first_id in result.stdout and '*' in result.stdout

    result = runner.invoke(app, ['verify'])
    assert result.exit_code == 0 and result.stdout.startswith('Active snapshot:') and 'OK:' in result.stdout

    # Edit one document and add another one.
    guide = project / 'docs' / 'getting-started.md'
    guide.write_text(
        guide.read_text(encoding='utf-8') + '\n## New section\n\nBrand new paragraph for the second sync.\n',
        encoding='utf-8',
    )
    (project / 'docs' / 'extra.md').write_text('# Extra\n\nExtra doc content.\n', encoding='utf-8')

    result = runner.invoke(app, ['diff'])
    assert result.exit_code == 0, result.output
    assert 'docs/extra.md' in result.stdout and 'new' in result.stdout and 'embed' in result.stdout
    assert 'embed     2 chunks' in result.stdout

    result = runner.invoke(app, ['sync', '--json'])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload['changed'] is True and payload['embedded_chunks'] == 2
    assert payload['snapshot_created'] is True
    assert payload['plan']['documents']['added'][0]['doc_key'] == 'docs/extra.md'
    assert payload['snapshot']['parent_id'] == first_id
    second_id = payload['snapshot']['id']

    result = runner.invoke(app, ['verify', '--json'])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report['ok'] is True and report['expected_chunks'] == 5 and report['store_rows'] == 5

    result = runner.invoke(app, ['status'])
    assert result.exit_code == 0, result.output
    assert f'active snapshot: {second_id}' in result.stdout
    assert 'hash-v1' in result.stdout and 'last run: success sync' in result.stdout

    result = runner.invoke(app, ['rollback', first_id, '--json'])
    assert result.exit_code == 0, result.output
    rolled_back = json.loads(result.stdout)
    assert rolled_back['changed'] is True and rolled_back['operation'] == 'rollback'
    assert rolled_back['embedded_chunks'] == 0 and rolled_back['snapshot_created'] is True
    assert rolled_back['snapshot']['parent_id'] == second_id
    assert rolled_back['snapshot']['chunks_count'] == 3
    assert rolled_back['snapshot']['source'] == 'rollback'

    result = runner.invoke(app, ['verify'])
    assert result.exit_code == 0 and 'OK:' in result.stdout
    log = json.loads(runner.invoke(app, ['log', '--json']).stdout)
    assert len(log['snapshots']) == 3 and log['snapshots'][0]['id'] == log['active_snapshot']


def test_rebuild_required_exit_codes(monkeypatch, tmp_path):
    project = tmp_path / 'rebuild-proj'
    project.mkdir()
    monkeypatch.chdir(project)
    assert runner.invoke(app, ['init', '--offline']).exit_code == 0
    assert runner.invoke(app, ['sync']).exit_code == 0
    config_path = project / 'zync.toml'
    config_path.write_text(
        config_path.read_text(encoding='utf-8').replace('max_tokens = 512', 'max_tokens = 256'),
        encoding='utf-8',
    )
    result = runner.invoke(app, ['sync'])
    assert result.exit_code == 3 and '--rebuild' in result.stderr

    result = runner.invoke(app, ['verify'])
    assert result.exit_code == 1
    assert 'config drift:' in result.stdout and 'OK:' not in result.stdout

    result = runner.invoke(app, ['repair'])
    assert result.exit_code == 1 and 'sync --rebuild' in result.stderr

    result = runner.invoke(app, ['sync', '--rebuild'])
    assert result.exit_code == 0, result.output
    assert 'Rebuilt and synced' in result.stdout and 'reused 3' in result.stdout
    assert runner.invoke(app, ['verify']).exit_code == 0


def test_cli_verify_and_repair_real_store_drift(monkeypatch, tmp_path):
    project = tmp_path / 'drift-proj'
    project.mkdir()
    monkeypatch.chdir(project)
    assert runner.invoke(app, ['init', '--offline']).exit_code == 0
    assert runner.invoke(app, ['sync']).exit_code == 0
    config = load_config(project / 'zync.toml')
    with Manifest(config.state_path) as manifest:
        active = manifest.get_active_snapshot()
        assert active is not None
        victim = manifest.get_chunks(active.id)[0].chunk_id
    store = LanceDBStore(config.vector_path, config.vector_store.table)
    try:
        assert store.delete([victim]) == 1
        assert len(store.entries()) == 2
    finally:
        store.close()

    result = runner.invoke(app, ['verify', '--json'])
    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    assert report['missing'] == [victim] and report['ok'] is False

    result = runner.invoke(app, ['repair'])
    assert result.exit_code == 0, result.output
    assert 'Repaired vector index' in result.stdout and 'embedded 0 chunks' in result.stdout
    result = runner.invoke(app, ['verify'])
    assert result.exit_code == 0 and 'OK:' in result.stdout


def test_watch_syncs_initial_snapshot_then_stops_on_keyboard_interrupt(monkeypatch, tmp_path):
    import zync.cli as cli_module

    project = tmp_path / 'watch-proj'
    project.mkdir()
    monkeypatch.chdir(project)
    assert runner.invoke(app, ['init', '--offline']).exit_code == 0
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module.time, 'sleep', fake_sleep)
    result = runner.invoke(app, ['watch', '--interval', '0.2'])
    assert result.exit_code == 0, result.output
    assert 'Watching' in result.stdout and 'Imported:' in result.stdout
    assert 'Stopped watching.' in result.stdout
    assert sleeps == [0.2]
    assert runner.invoke(app, ['verify']).exit_code == 0


def test_cli_error_exit_codes_and_messages(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ['sync'])
    assert result.exit_code == 2 and 'Config file not found' in result.stderr
    result = runner.invoke(app, ['diff'])
    assert result.exit_code == 2 and 'Config file not found' in result.stderr

    project = tmp_path / 'empty-proj'
    assert runner.invoke(app, ['init', str(project), '--offline']).exit_code == 0
    monkeypatch.chdir(project)
    result = runner.invoke(app, ['verify'])
    assert result.exit_code == 1 and 'No active snapshot' in result.stderr
    result = runner.invoke(app, ['rollback', 'abc'])
    assert result.exit_code == 1 and 'No snapshot matches' in result.stderr

    bad = tmp_path / 'bad-proj'
    bad.mkdir()
    (bad / 'zync.toml').write_text('not = [valid toml', encoding='utf-8')
    monkeypatch.chdir(bad)
    result = runner.invoke(app, ['status'])
    assert result.exit_code == 2 and 'Invalid TOML' in result.stderr


def test_custom_config_path_option(monkeypatch, tmp_path):
    project = tmp_path / 'custom-proj'
    project.mkdir()
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ['init', str(project), '--offline']).exit_code == 0
    config_arg = str(project / 'zync.toml')
    result = runner.invoke(app, ['--config', config_arg, 'sync', '--json'])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload['embedded_chunks'] == 3
    result = runner.invoke(app, ['-c', config_arg, 'status'])
    assert result.exit_code == 0 and 'active snapshot:' in result.stdout
    assert (project / '.zync' / 'state.db').is_file()
