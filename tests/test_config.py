'''Tests for configuration loading, validation and fingerprints.'''

import pytest
from conftest import edit_project_config

from zync.config import CHUNKER_VERSION, load_config, render_init_config
from zync.embeddings import HashEmbedder, OpenAICompatEmbedder, create_embedder
from zync.errors import ConfigError


def test_offline_template_loads_with_defaults(make_project):
    project = make_project()
    config = load_config(project / 'zync.toml')
    assert [source.id for source in config.sources] == ['docs']
    source = config.sources[0]
    assert source.type == 'files'
    assert source.include == ('**/*.md', '**/*.txt')
    assert source.ignore == ('**/drafts/**',)
    assert config.chunking.max_tokens == 512
    assert config.chunking.overlap == 64
    assert config.embedding.provider == 'hash'
    assert config.embedding.dimensions == 64
    assert config.embedding.batch_size == 32
    assert config.embedding.max_batch_tokens == 8192
    assert config.vector_store.type == 'lancedb'
    assert config.vector_store.table == 'knowledge'
    assert config.state_path == (project / '.zync/state.db').resolve()
    assert config.vector_path == (project / '.zync/vectors').resolve()
    assert config.lock_path == (project / '.zync/zync.lock').resolve()
    assert config.chunker_fingerprint() == CHUNKER_VERSION + '|max_tokens=512|overlap=64'
    assert config.embedding_fingerprint() == 'hash-v1|dims=64'
    assert config.source_path(source) == (project / 'docs').resolve()


def test_online_template_builds_openai_compatible_embedder(make_project):
    project = make_project(offline=False)
    config = load_config(project / 'zync.toml')
    assert config.embedding.provider == 'openai-compatible'
    assert config.embedding.model == 'bge-m3'
    assert config.embedding.base_url == 'http://localhost:11434/v1'
    embedder = create_embedder(config.embedding)
    assert isinstance(embedder, OpenAICompatEmbedder)
    assert embedder.endpoint == 'http://localhost:11434/v1/embeddings'
    assert 'dims=auto' in embedder.fingerprint
    assert 'bge-m3' in embedder.fingerprint


def test_public_dict_has_no_state_or_secret_values(make_project):
    project = make_project(offline=False)
    config = load_config(project / 'zync.toml')
    public = config.to_public_dict()
    assert 'state' not in public
    assert public['embedding']['api_key_env'] == 'OPENAI_API_KEY'
    assert 'api_key' not in public['embedding']
    assert public['chunker_version'] == CHUNKER_VERSION


def test_bom_prefixed_config_loads(make_project):
    project = make_project()
    path = project / 'zync.toml'
    path.write_bytes(b'\xef\xbb\xbf' + path.read_bytes())
    config = load_config(path)
    assert config.embedding.provider == 'hash'


def test_missing_config_raises_config_error(tmp_path):
    with pytest.raises(ConfigError, match='Config file not found'):
        load_config(tmp_path / 'nope.toml')


@pytest.mark.parametrize(
    ('old', 'new', 'message'),
    [
        ('max_tokens = 512', 'max_tokens = 512\nbogus = 1', 'unknown option'),
        ('max_tokens = 512', 'max_tokens = 8', 'must be >= 32'),
        ('overlap = 64', 'overlap = 512', 'overlap must be smaller'),
        ('provider = "hash"', 'provider = "magic"', 'unsupported provider'),
        ('batch_size = 32', 'batch_size = 0', 'must be >= 1'),
        ('timeout = 60.0', 'timeout = -1', 'must be > 0'),
        ('dimensions = 64', 'dimensions = 2', 'must be >= 4'),
        ('type = "files"', 'type = "web"', 'only "files" is supported'),
        ('include = ["**/*.md", "**/*.txt"]', 'include = []', 'include must not be empty'),
        ('table = "knowledge"', 'table = "bad name"', 'vector_store.table'),
        ('type = "lancedb"', 'type = "other"', 'only "lancedb" is supported'),
    ],
)
def test_invalid_values_are_rejected(make_project, old, new, message):
    project = make_project()
    edit_project_config(project, old, new)
    with pytest.raises(ConfigError, match=message):
        load_config(project / 'zync.toml')


def test_unknown_top_level_key_rejected(make_project):
    project = make_project()
    path = project / 'zync.toml'
    path.write_text('mystery = 1\n' + path.read_text(encoding='utf-8'), encoding='utf-8')
    with pytest.raises(ConfigError, match='Unknown top-level option'):
        load_config(path)


def test_missing_sources_rejected(make_project):
    text = '\n'.join(line for line in render_init_config(True).splitlines() if not line.startswith(('type = "files"', 'path = "./docs"', 'include =', 'ignore =')))
    text = text.replace('[sources.docs]\n', '')
    project = make_project(config_text=text)
    with pytest.raises(ConfigError):
        load_config(project / 'zync.toml')


def test_online_requires_model_and_base_url(make_project):
    project = make_project(offline=False)
    edit_project_config(project, 'model = "bge-m3"', 'model = ""')
    with pytest.raises(ConfigError, match='embedding.model is required'):
        load_config(project / 'zync.toml')
    project2 = make_project(offline=False, name='proj2')
    edit_project_config(project2, 'base_url = "http://localhost:11434/v1"', 'base_url = ""')
    with pytest.raises(ConfigError, match='embedding.base_url is required'):
        load_config(project2 / 'zync.toml')
    project3 = make_project(offline=False, name='proj3')
    edit_project_config(project3, 'base_url = "http://localhost:11434/v1"', 'base_url = "ftp://localhost"')
    with pytest.raises(ConfigError, match='must start with http'):
        load_config(project3 / 'zync.toml')


def test_too_many_chunk_tokens_rejected(make_project):
    project = make_project()
    edit_project_config(project, 'max_tokens = 512', 'max_tokens = 9000')
    with pytest.raises(ConfigError, match='must be <= 8192'):
        load_config(project / 'zync.toml')


def test_fingerprints_react_to_each_config_section(make_project):
    base = load_config(make_project(name='base') / 'zync.toml')
    assert base.chunker_fingerprint() != load_config(make_project(name='c', config_text=render_init_config(True).replace('max_tokens = 512', 'max_tokens = 256')) / 'zync.toml').chunker_fingerprint()
    assert base.embedding_fingerprint() != load_config(make_project(name='e', config_text=render_init_config(True).replace('dimensions = 64', 'dimensions = 32')) / 'zync.toml').embedding_fingerprint()
    assert base.store_fingerprint() != load_config(make_project(name='v', config_text=render_init_config(True).replace('table = "knowledge"', 'table = "other"')) / 'zync.toml').store_fingerprint()
    assert base.store_fingerprint() != load_config(make_project(name='p', config_text=render_init_config(True).replace('path = ".zync/vectors"', 'path = ".zync/other"')) / 'zync.toml').store_fingerprint()


def test_hash_embedder_dimensions_follow_config(make_project):
    project = make_project(config_text=render_init_config(True).replace('dimensions = 64', 'dimensions = 16'))
    config = load_config(project / 'zync.toml')
    embedder = create_embedder(config.embedding)
    assert isinstance(embedder, HashEmbedder)
    assert embedder.dimensions == 16
    assert config.embedding_fingerprint() == 'hash-v1|dims=16'
