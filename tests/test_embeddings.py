'''Tests for the offline hash embedder and the OpenAI-compatible HTTP embedder.'''

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import edit_project_config

from zync.config import EmbeddingConfig, load_config
from zync.embeddings import HashEmbedder, OpenAICompatEmbedder, create_embedder
from zync.errors import ConfigError, EmbeddingError
from zync.stores import MemoryVectorStore


class _EmbeddingHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):
        state = self.server.state
        length = int(self.headers.get('Content-Length') or 0)
        raw = self.rfile.read(length)
        payload = None
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        state['requests'].append(
            {
                'path': self.path,
                'headers': {key.lower(): value for key, value in self.headers.items()},
                'payload': payload,
            }
        )
        queued = state.get('responses') or []
        if queued:
            status, body_obj, extra_headers = queued.pop(0)
            body = body_obj if isinstance(body_obj, bytes) else json.dumps(body_obj).encode('utf-8')
        else:
            status = 200
            extra_headers = {}
            inputs = payload.get('input', []) if isinstance(payload, dict) else []
            vectors = HashEmbedder(8).embed(inputs).vectors
            response_obj = {
                'object': 'list',
                'data': [
                    {'object': 'embedding', 'index': index, 'embedding': [float(v) for v in vector]}
                    for index, vector in enumerate(vectors)
                ],
                'model': payload.get('model') if isinstance(payload, dict) else 'unknown',
                'usage': {'prompt_tokens': 7, 'total_tokens': 7},
            }
            body = json.dumps(response_obj).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        for header_name, header_value in (extra_headers or {}).items():
            self.send_header(header_name, header_value)
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def embedding_server():
    server = ThreadingHTTPServer(('127.0.0.1', 0), _EmbeddingHandler)
    server.state = {'requests': [], 'responses': []}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f'http://127.0.0.1:{server.server_address[1]}/v1'
    try:
        yield base_url, server.state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def make_config(base_url: str, **overrides) -> EmbeddingConfig:
    values = {
        'provider': 'openai-compatible',
        'model': 'test-model',
        'base_url': base_url,
        'api_key_env': 'ZYNC_TEST_KEY',
        'dimensions': 8,
        'batch_size': 32,
        'max_batch_tokens': 8192,
        'timeout': 5.0,
    }
    values.update(overrides)
    return EmbeddingConfig(**values)


def test_hash_embedder_is_deterministic_normalized_and_dimensioned():
    embedder = HashEmbedder(16)
    response = embedder.embed(['hello world', 'hello world', ''])
    assert len(response.vectors) == 3 and response.prompt_tokens is None
    assert response.vectors[0] == response.vectors[1]
    assert len(response.vectors[0]) == 16
    assert math.isclose(sum(value * value for value in response.vectors[0]), 1.0, rel_tol=1e-9)
    assert all(value == 0.0 for value in response.vectors[2])
    assert embedder.fingerprint == 'hash-v1|dims=16'
    assert embedder.provider == 'hash' and embedder.dimensions == 16
    assert HashEmbedder(16).embed(['alpha']).vectors[0] != HashEmbedder(16).embed(['beta']).vectors[0]
    assert HashEmbedder(16).embed(['alpha']).vectors[0] == embedder.embed(['alpha']).vectors[0]
    with pytest.raises(ConfigError):
        HashEmbedder(0)


def test_create_embedder_factory_errors():
    config = make_config('http://127.0.0.1:1/v1', provider='magic')
    with pytest.raises(ConfigError, match='Unsupported embedding provider'):
        create_embedder(config)
    with pytest.raises(ConfigError, match='base_url is required'):
        OpenAICompatEmbedder(make_config('', dimensions=None))
    hash_config = EmbeddingConfig(
        provider='hash',
        model='hash-v1',
        base_url=None,
        api_key_env='OPENAI_API_KEY',
        dimensions=12,
        batch_size=32,
        max_batch_tokens=8192,
        timeout=60.0,
    )
    embedder = create_embedder(hash_config)
    assert isinstance(embedder, HashEmbedder) and embedder.dimensions == 12


def test_openai_compat_request_headers_payload_and_usage(embedding_server, monkeypatch):
    base_url, state = embedding_server
    monkeypatch.setenv('ZYNC_TEST_KEY', 'secret-key')
    embedder = OpenAICompatEmbedder(make_config(base_url))
    assert embedder.endpoint == base_url + '/embeddings'
    assert embedder.fingerprint == f'openai-compatible|test-model|dims=8|{base_url}'
    response = embedder.embed(['alpha text', 'beta text'])
    assert len(response.vectors) == 2 and len(response.vectors[0]) == 8
    assert response.prompt_tokens == 7
    assert len(state['requests']) == 1
    request = state['requests'][0]
    assert request['path'] == '/v1/embeddings'
    assert request['headers']['authorization'] == 'Bearer secret-key'
    assert request['headers']['content-type'] == 'application/json'
    assert request['headers']['user-agent'].startswith('zync/')
    assert request['payload'] == {
        'model': 'test-model',
        'input': ['alpha text', 'beta text'],
        'dimensions': 8,
    }
    expected = HashEmbedder(8).embed(['alpha text', 'beta text']).vectors
    assert response.vectors[0] == pytest.approx(expected[0])
    assert response.vectors[1] == pytest.approx(expected[1])


def test_openai_compat_omits_optional_auth_and_dimensions(embedding_server, monkeypatch):
    base_url, state = embedding_server
    monkeypatch.delenv('ZYNC_TEST_KEY', raising=False)
    embedder = OpenAICompatEmbedder(make_config(base_url, dimensions=None))
    assert embedder.fingerprint == f'openai-compatible|test-model|dims=auto|{base_url}'
    response = embedder.embed(['abc'])
    assert len(response.vectors) == 1 and len(response.vectors[0]) == 8
    request = state['requests'][0]
    assert 'authorization' not in request['headers']
    assert request['payload'] == {'model': 'test-model', 'input': ['abc']}


def test_openai_compat_full_endpoint_url_is_not_duplicated(embedding_server):
    base_url, state = embedding_server
    embedder = OpenAICompatEmbedder(make_config(base_url + '/embeddings'))
    embedder.embed(['x'])
    assert embedder.endpoint == base_url + '/embeddings'
    assert state['requests'][0]['path'] == '/v1/embeddings'


def test_response_items_are_sorted_by_index(embedding_server):
    base_url, state = embedding_server
    state['responses'].append(
        (
            200,
            {
                'data': [
                    {'index': 1, 'embedding': [0.1] * 8},
                    {'index': 0, 'embedding': [0.2] * 8},
                ],
                'usage': {'prompt_tokens': 3},
            },
            {},
        )
    )
    response = OpenAICompatEmbedder(make_config(base_url)).embed(['first', 'second'])
    assert response.vectors[0] == pytest.approx([0.2] * 8)
    assert response.vectors[1] == pytest.approx([0.1] * 8)
    assert response.prompt_tokens == 3


def test_http_401_is_reported_with_key_hint_and_not_retried(embedding_server, monkeypatch):
    base_url, state = embedding_server
    monkeypatch.delenv('ZYNC_TEST_KEY', raising=False)
    state['responses'].append((401, {'error': {'message': 'bad key'}}, {}))
    embedder = OpenAICompatEmbedder(make_config(base_url))
    with pytest.raises(EmbeddingError) as excinfo:
        embedder.embed(['a'])
    message = str(excinfo.value)
    assert 'HTTP 401' in message and 'ZYNC_TEST_KEY' in message and 'bad key' in message
    assert len(state['requests']) == 1


def test_server_errors_are_retried_then_succeed(embedding_server):
    base_url, state = embedding_server
    state['responses'].extend(
        [(503, {'error': 'busy'}, {'Retry-After': '0'}), (503, {'error': 'busy'}, {'Retry-After': '0'})]
    )
    response = OpenAICompatEmbedder(make_config(base_url)).embed(['retry me'])
    assert len(response.vectors) == 1 and len(response.vectors[0]) == 8
    assert len(state['requests']) == 3


def test_retries_are_exhausted_after_three_attempts(embedding_server, monkeypatch):
    base_url, state = embedding_server
    monkeypatch.setattr('zync.embeddings.time.sleep', lambda seconds: None)
    state['responses'].extend([(500, {'error': 'boom'}, {}) for _ in range(3)])
    embedder = OpenAICompatEmbedder(make_config(base_url))
    with pytest.raises(EmbeddingError, match='HTTP 500'):
        embedder.embed(['x'])
    assert len(state['requests']) == 3


def test_network_errors_are_wrapped_after_three_attempts(monkeypatch):
    import urllib.error

    attempts = {'count': 0}

    def fake_urlopen(*args, **kwargs):
        attempts['count'] += 1
        raise urllib.error.URLError('connection refused')

    monkeypatch.setattr('urllib.request.urlopen', fake_urlopen)
    monkeypatch.setattr('zync.embeddings.time.sleep', lambda seconds: None)
    embedder = OpenAICompatEmbedder(make_config('http://127.0.0.1:9/v1'))
    with pytest.raises(EmbeddingError, match='Could not reach embedding endpoint'):
        embedder.embed(['x'])
    assert attempts['count'] == 3


@pytest.mark.parametrize(
    ('body', 'message'),
    [
        ({'data': [{'index': 0, 'embedding': [0.1] * 8}]}, 'returned 1 vectors for 2 inputs'),
        ({'data': [{'index': 0, 'embedding': []}, {'index': 1, 'embedding': [0.1] * 8}]}, 'non-empty float array'),
        ({'data': [{'index': 0, 'embedding': ['x'] * 8}, {'index': 1, 'embedding': [0.1] * 8}]}, 'non-numeric'),
        (b'not json', 'returned invalid JSON'),
        ([1, 2, 3], 'expected a JSON object'),
        ({'data': 'nope'}, 'returned no vectors'),
    ],
)
def test_malformed_responses_raise_embedding_error(embedding_server, body, message):
    base_url, state = embedding_server
    state['responses'].append((200, body, {}))
    embedder = OpenAICompatEmbedder(make_config(base_url))
    with pytest.raises(EmbeddingError, match=message):
        embedder.embed(['a', 'b'])


def test_dimension_mismatch_in_response_is_rejected(embedding_server):
    base_url, state = embedding_server
    state['responses'].append(
        (
            200,
            {'data': [{'index': 0, 'embedding': [0.1] * 8}, {'index': 1, 'embedding': [0.1] * 4}]},
            {},
        )
    )
    embedder = OpenAICompatEmbedder(make_config(base_url))
    with pytest.raises(EmbeddingError, match='does not match embedding.dimensions=8'):
        embedder.embed(['a', 'b'])


def test_non_finite_values_are_rejected(embedding_server):
    base_url, state = embedding_server
    state['responses'].append(
        (
            200,
            {'data': [{'index': 0, 'embedding': [float('nan')] * 8}, {'index': 1, 'embedding': [0.1] * 8}]},
            {},
        )
    )
    with pytest.raises(EmbeddingError, match='NaN or infinite'):
        OpenAICompatEmbedder(make_config(base_url)).embed(['a', 'b'])


def test_engine_sync_through_openai_compatible_endpoint(make_project, embedding_server, monkeypatch):
    base_url, state = embedding_server
    monkeypatch.setenv('ZYNC_TEST_KEY', 'end-to-end-key')
    project = make_project(offline=False)
    edit_project_config(project, 'model = "bge-m3"', 'model = "test-model"')
    edit_project_config(project, 'base_url = "http://localhost:11434/v1"', f'base_url = "{base_url}"')
    edit_project_config(project, '# api_key_env = "OPENAI_API_KEY"', 'api_key_env = "ZYNC_TEST_KEY"')
    edit_project_config(project, 'batch_size = 32', 'dimensions = 8\nbatch_size = 32')
    from zync.engine import Zync

    store = MemoryVectorStore()
    with Zync(load_config(project / 'zync.toml'), store=store) as engine:
        result = engine.sync()
        assert result.embedded_chunks == 5
        assert result.snapshot is not None
        assert result.snapshot.embedding_fingerprint.startswith('openai-compatible|test-model|dims=8|')
        assert engine.verify().ok is True
        assert len(state['requests']) == 1
        request = state['requests'][0]
        assert request['payload']['model'] == 'test-model'
        assert request['payload']['dimensions'] == 8
        assert len(request['payload']['input']) == 5
        assert request['headers']['authorization'] == 'Bearer end-to-end-key'
        assert all(len(row.vector) == 8 for row in store.rows())
        # Touching one section sends exactly one chunk on the next sync.
        doc = project / 'docs' / 'guide.md'
        doc.write_text(doc.read_text(encoding='utf-8').replace('default flags', 'verbose flags'), encoding='utf-8')
        second = engine.sync()
        assert second.embedded_chunks == 1
        assert len(state['requests']) == 2
        assert len(state['requests'][1]['payload']['input']) == 1
        assert 'verbose flags' in state['requests'][1]['payload']['input'][0]
        assert engine.verify().ok is True
