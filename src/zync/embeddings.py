'''Embedding providers: OpenAI-compatible HTTP endpoints and an offline hash embedder.'''

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ._version import __version__
from .config import EmbeddingConfig
from .errors import ConfigError, EmbeddingError

_HASH_TOKEN_RE = re.compile(r'[a-z0-9_]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]', re.UNICODE)


@dataclass(frozen=True)
class EmbedResponse:
    vectors: list[list[float]]
    prompt_tokens: int | None = None


class Embedder:
    '''Interface implemented by embedding providers.'''

    provider: str
    model: str
    dimensions: int | None
    fingerprint: str

    def embed(self, texts: Sequence[str]) -> EmbedResponse:
        raise NotImplementedError


class HashEmbedder(Embedder):
    '''Offline feature-hashing embedder for demos and tests. NOT semantic.'''

    def __init__(self, dimensions: int = 64):
        if dimensions <= 0:
            raise ConfigError('embedding.dimensions must be > 0 for the hash provider')
        self.provider = 'hash'
        self.model = 'hash-v1'
        self.dimensions = dimensions
        self.fingerprint = f'hash-v1|dims={dimensions}'

    def embed(self, texts: Sequence[str]) -> EmbedResponse:
        vectors: list[list[float]] = []
        dims = self.dimensions or 64
        for text in texts:
            vector = [0.0] * dims
            for token in _HASH_TOKEN_RE.findall(text.lower()):
                digest = hashlib.blake2b(token.encode('utf-8'), digest_size=8).digest()
                value = int.from_bytes(digest, 'big')
                index = value % dims
                vector[index] += 1.0 if ((value >> 63) & 1) == 0 else -1.0
            norm = math.sqrt(sum(component * component for component in vector))
            if norm > 0:
                vector = [component / norm for component in vector]
            vectors.append(vector)
        return EmbedResponse(vectors=vectors, prompt_tokens=None)


def _retry_delay(attempt: int, headers: Any) -> float:
    retry_after = None
    if headers is not None:
        try:
            retry_after = headers.get('Retry-After')
        except Exception:
            retry_after = None
    if retry_after:
        try:
            value = float(retry_after)
            if 0 <= value <= 10:
                return value
        except (TypeError, ValueError):
            pass
    return float(2 ** attempt)


class OpenAICompatEmbedder(Embedder):
    '''Embed through any endpoint implementing POST {base_url}/embeddings.'''

    def __init__(self, config: EmbeddingConfig):
        if not config.base_url:
            raise ConfigError('embedding.base_url is required for the openai-compatible provider')
        base = config.base_url.strip().rstrip('/')
        self.endpoint = base if base.endswith('/embeddings') else base + '/embeddings'
        self.provider = 'openai-compatible'
        self.model = config.model
        self.dimensions = config.dimensions
        self._timeout = float(config.timeout)
        self._api_key_env = config.api_key_env
        self._max_attempts = 3
        dims = self.dimensions if self.dimensions else 'auto'
        self.fingerprint = f'openai-compatible|{self.model}|dims={dims}|{base}'

    def embed(self, texts: Sequence[str]) -> EmbedResponse:
        if not texts:
            return EmbedResponse(vectors=[], prompt_tokens=None)
        payload: dict[str, Any] = {'model': self.model, 'input': list(texts)}
        if self.dimensions is not None:
            payload['dimensions'] = self.dimensions
        body = json.dumps(payload).encode('utf-8')
        headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json',
            'User-Agent': f'zync/{__version__}',
        }
        api_key = os.environ.get(self._api_key_env, '').strip()
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'
        raw = self._post_with_retries(body, headers)
        return self._parse_response(raw, len(texts))

    def _post_with_retries(self, body: bytes, headers: dict[str, str]) -> bytes:
        last_error = ''
        for attempt in range(self._max_attempts):
            request = urllib.request.Request(self.endpoint, data=body, headers=headers, method='POST')
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    return response.read()
            except urllib.error.HTTPError as exc:
                detail = ''
                try:
                    detail = exc.read().decode('utf-8', errors='replace').strip()[:600]
                except Exception:
                    detail = ''
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self._max_attempts:
                    last_error = f'HTTP {exc.code}'
                    time.sleep(_retry_delay(attempt, exc.headers))
                    continue
                hint = ''
                if exc.code in (401, 403):
                    hint = (
                        ' Check the API key in the environment variable named by embedding.api_key_env '
                        f'({self._api_key_env}).'
                    )
                elif exc.code == 404:
                    hint = ' Check embedding.base_url and embedding.model.'
                message = f'Embedding request failed with HTTP {exc.code} at {self.endpoint}.{hint}'
                if detail:
                    message += f' Response: {detail}'
                raise EmbeddingError(message) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = str(exc)
                if attempt + 1 < self._max_attempts:
                    time.sleep(_retry_delay(attempt, None))
                    continue
                raise EmbeddingError(f'Could not reach embedding endpoint {self.endpoint}: {exc}') from exc
        raise EmbeddingError(
            f'Embedding request to {self.endpoint} failed after {self._max_attempts} attempts: {last_error}'
        )

    def _parse_response(self, raw: bytes, expected: int) -> EmbedResponse:
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise EmbeddingError(f'Embedding endpoint {self.endpoint} returned invalid JSON: {exc}') from exc
        if not isinstance(parsed, dict):
            raise EmbeddingError('Embedding endpoint returned an unexpected response (expected a JSON object)')
        items = parsed.get('data')
        if not isinstance(items, list) or len(items) != expected:
            count = len(items) if isinstance(items, list) else 'no'
            raise EmbeddingError(f'Embedding endpoint returned {count} vectors for {expected} inputs')
        try:
            ordered = sorted(items, key=lambda item: item.get('index', 0) if isinstance(item, dict) else 0)
        except TypeError:
            ordered = items
        vectors: list[list[float]] = []
        for item in ordered:
            embedding = item.get('embedding') if isinstance(item, dict) else None
            if not isinstance(embedding, list) or not embedding:
                raise EmbeddingError('Embedding response item is missing a non-empty float array in data[].embedding')
            try:
                vector = [float(value) for value in embedding]
            except (TypeError, ValueError) as exc:
                raise EmbeddingError('Embedding endpoint returned a non-numeric vector value') from exc
            if not all(math.isfinite(value) for value in vector):
                raise EmbeddingError('Embedding endpoint returned NaN or infinite values')
            vectors.append(vector)
        if self.dimensions is not None and any(len(vector) != self.dimensions for vector in vectors):
            raise EmbeddingError(
                f'Embedding endpoint returned vectors whose size does not match embedding.dimensions={self.dimensions}'
            )
        usage = parsed.get('usage')
        prompt_tokens: int | None = None
        if isinstance(usage, dict):
            value = usage.get('prompt_tokens')
            if isinstance(value, int) and not isinstance(value, bool):
                prompt_tokens = value
        return EmbedResponse(vectors=vectors, prompt_tokens=prompt_tokens)


def create_embedder(config: EmbeddingConfig) -> Embedder:
    '''Build the embedder described by the configuration.'''
    if config.provider == 'hash':
        return HashEmbedder(config.dimensions or 64)
    if config.provider == 'openai-compatible':
        return OpenAICompatEmbedder(config)
    raise ConfigError(f'Unsupported embedding provider: {config.provider}')
