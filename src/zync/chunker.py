'''Source scanning and deterministic, structure-aware chunking.'''

from __future__ import annotations

import fnmatch
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .errors import ConfigError
from .tokens import count_tokens, token_spans
from .util import normalize_newlines, sha256_text

SUPPORTED_SUFFIXES = {'.md': 'markdown', '.markdown': 'markdown', '.txt': 'text'}
_FENCE_OPEN_RE = re.compile(r'^[ \t]{0,3}(`{3,}|~{3,})(.*)$')
_HEADING_RE = re.compile(r'^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$')
_LINK_RE = re.compile(r'!?\[([^\]]*)\]\([^)]*\)')
_EMPHASIS_RE = re.compile(r'(\*\*|__|\*|`)')


@dataclass(frozen=True)
class Doc:
    source_id: str
    path: str
    title: str
    content_hash: str
    chunks_count: int
    estimated_tokens: int

    @property
    def doc_key(self) -> str:
        return f'{self.source_id}/{self.path}'


@dataclass(frozen=True)
class ChunkMeta:
    chunk_id: str
    text_hash: str
    token_count: int
    source_id: str
    path: str
    title: str
    anchor: str
    ordinal: int

    @property
    def doc_key(self) -> str:
        return f'{self.source_id}/{self.path}'


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    text_hash: str
    token_count: int
    source_id: str
    path: str
    title: str
    anchor: str
    ordinal: int

    @property
    def meta(self) -> ChunkMeta:
        return ChunkMeta(
            chunk_id=self.chunk_id,
            text_hash=self.text_hash,
            token_count=self.token_count,
            source_id=self.source_id,
            path=self.path,
            title=self.title,
            anchor=self.anchor,
            ordinal=self.ordinal,
        )

    @property
    def doc_key(self) -> str:
        return f'{self.source_id}/{self.path}'


@dataclass
class Corpus:
    documents: list[Doc]
    chunks: list[Chunk]
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Section:
    anchor: str
    lines: list[str]


def _clean_heading(text: str) -> str:
    cleaned = _LINK_RE.sub(r'\1', text)
    cleaned = _EMPHASIS_RE.sub('', cleaned)
    return cleaned.strip()


def _fallback_title(stem: str) -> str:
    title = stem.replace('-', ' ').replace('_', ' ').strip()
    return title or 'Untitled'


def _make_chunk_id(source_id: str, path: str, anchor: str, ordinal: int, text_hash: str) -> str:
    raw = '\x1f'.join((source_id, path, anchor, str(ordinal), text_hash))
    return 'c_' + hashlib.sha256(raw.encode('utf-8')).hexdigest()[:24]


def _is_fence_close(line: str, char: str, length: int) -> bool:
    stripped = line.strip()
    return len(stripped) >= length and set(stripped) == {char}


def _parse_markdown_sections(text: str, fallback_anchor: str) -> tuple[list[_Section], str | None]:
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current: _Section | None = None
    fence: tuple[str, int] | None = None
    first_h1: str | None = None
    for line in text.split('\n'):
        if fence is not None:
            assert current is not None
            current.lines.append(line)
            if _is_fence_close(line, fence[0], fence[1]):
                fence = None
            continue
        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            if current is None:
                current = _Section(fallback_anchor, [])
                sections.append(current)
            current.lines.append(line)
            marker = fence_match.group(1)
            fence = (marker[0], len(marker))
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            raw_title = heading.group(2).strip()
            title = _clean_heading(raw_title) or raw_title
            if level == 1 and first_h1 is None:
                first_h1 = title
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            anchor = ' > '.join(part for _, part in stack)
            current = _Section(anchor, [line])
            sections.append(current)
            continue
        if current is None:
            if not line.strip():
                continue
            current = _Section(fallback_anchor, [])
            sections.append(current)
        current.lines.append(line)
    return sections, first_h1


def _split_blocks(body: str) -> list[str]:
    '''Split a section body into atomic blocks (paragraphs, code fences, tables).'''
    lines = body.split('\n')
    blocks: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            block = '\n'.join(buffer).strip('\n')
            if block.strip():
                blocks.append(block)
            buffer.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        if stripped.startswith('```') or stripped.startswith('~~~'):
            flush()
            fence_block = [line]
            fence_match = _FENCE_OPEN_RE.match(line)
            if fence_match:
                marker = fence_match.group(1)
                char, length = marker[0], len(marker)
                i += 1
                while i < len(lines):
                    fence_block.append(lines[i])
                    closing = _is_fence_close(lines[i], char, length)
                    i += 1
                    if closing:
                        break
                blocks.append('\n'.join(fence_block).strip('\n'))
                continue
        if stripped.startswith('|'):
            flush()
            table = [line]
            i += 1
            while i < len(lines) and lines[i].lstrip().startswith('|'):
                table.append(lines[i])
                i += 1
            blocks.append('\n'.join(table).strip('\n'))
            continue
        if not line.strip():
            flush()
            i += 1
            continue
        buffer.append(line)
        i += 1
    flush()
    return blocks


def _tail_tokens(text: str, n: int) -> str:
    if n <= 0 or not text:
        return ''
    spans = token_spans(text)
    if not spans:
        return ''
    if len(spans) <= n:
        return text.strip()
    return text[spans[-n][0]:spans[-1][1]].strip()


def _split_long_block(block: str, max_tokens: int, overlap: int) -> list[str]:
    spans = token_spans(block)
    if len(spans) <= max_tokens:
        return [block.strip()]
    step = max(1, max_tokens - overlap)
    pieces: list[str] = []
    start = 0
    total = len(spans)
    while start < total:
        end = min(start + max_tokens, total)
        piece = block[spans[start][0]:spans[end - 1][1]].strip()
        if piece:
            pieces.append(piece)
        if end >= total:
            break
        start += step
    return pieces


def _chunk_body(body: str, max_tokens: int, overlap: int) -> list[str]:
    '''Pack blocks into token-bounded chunks, preserving code blocks and tables.'''
    blocks = _split_blocks(body)
    chunks: list[str] = []
    buffer = ''

    def flush() -> None:
        nonlocal buffer
        piece = buffer.strip()
        if piece:
            chunks.append(piece)
        buffer = ''

    for block in blocks:
        block_tokens = count_tokens(block)
        if block_tokens == 0:
            continue
        if block_tokens > max_tokens:
            flush()
            chunks.extend(_split_long_block(block, max_tokens, overlap))
            continue
        if not buffer:
            buffer = block
            continue
        combined = buffer + '\n\n' + block
        if count_tokens(combined) <= max_tokens:
            buffer = combined
            continue
        tail = _tail_tokens(buffer, overlap)
        flush()
        if tail and count_tokens(tail + '\n\n' + block) <= max_tokens:
            buffer = tail + '\n\n' + block
        else:
            buffer = block
    flush()
    return chunks


def chunk_markdown(
    text: str,
    source_id: str,
    path: str,
    stem_title: str,
    max_tokens: int,
    overlap: int,
) -> tuple[str, list[Chunk]]:
    '''Chunk a Markdown document by heading sections with block-aware packing.'''
    body_text = normalize_newlines(text)
    sections, first_h1 = _parse_markdown_sections(body_text, '(preamble)')
    title = first_h1 or _fallback_title(stem_title)
    ordinals: dict[str, int] = defaultdict(int)
    chunks: list[Chunk] = []
    for section in sections:
        # A heading immediately followed by a sub-heading carries no body of its own.
        # Skip it; its text still lives on in the heading path (anchor) of child chunks.
        first_line = section.lines[0] if section.lines else ''
        if _HEADING_RE.match(first_line) and not any(line.strip() for line in section.lines[1:]):
            continue
        section_text = '\n'.join(section.lines).strip('\n')
        if not section_text.strip():
            continue
        for piece in _chunk_body(section_text, max_tokens, overlap):
            piece = piece.strip()
            if not piece:
                continue
            ordinal = ordinals[section.anchor]
            ordinals[section.anchor] += 1
            text_hash = sha256_text(piece)
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(source_id, path, section.anchor, ordinal, text_hash),
                    text=piece,
                    text_hash=text_hash,
                    token_count=count_tokens(piece),
                    source_id=source_id,
                    path=path,
                    title=title,
                    anchor=section.anchor,
                    ordinal=ordinal,
                )
            )
    return title, chunks


def chunk_plain_text(
    text: str,
    source_id: str,
    path: str,
    stem_title: str,
    max_tokens: int,
    overlap: int,
) -> tuple[str, list[Chunk]]:
    '''Chunk a plain-text document.'''
    title = _fallback_title(stem_title)
    body_text = normalize_newlines(text)
    chunks: list[Chunk] = []
    if not body_text.strip():
        return title, chunks
    for ordinal, piece in enumerate(_chunk_body(body_text, max_tokens, overlap)):
        piece = piece.strip()
        if not piece:
            continue
        text_hash = sha256_text(piece)
        chunks.append(
            Chunk(
                chunk_id=_make_chunk_id(source_id, path, '(text)', ordinal, text_hash),
                text=piece,
                text_hash=text_hash,
                token_count=count_tokens(piece),
                source_id=source_id,
                path=path,
                title=title,
                anchor='(text)',
                ordinal=ordinal,
            )
        )
    return title, chunks


def _matches(rel_path: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        pat = pattern.replace('\\', '/')
        if pat.startswith('./'):
            pat = pat[2:]
        if fnmatch.fnmatchcase(rel_path, pat):
            return True
        if pat.startswith('**/') and fnmatch.fnmatchcase(rel_path, pat[3:]):
            return True
    return False


def build_corpus(config: Config) -> Corpus:
    '''Scan all configured file sources and produce documents and chunks.'''
    documents: list[Doc] = []
    chunks: list[Chunk] = []
    warnings: list[str] = []
    for source in sorted(config.sources, key=lambda s: s.id):
        root = config.source_path(source)
        if not root.exists():
            raise ConfigError(f'Source "{source.id}" path does not exist: {root}')
        if not root.is_dir():
            raise ConfigError(f'Source "{source.id}" path is not a directory: {root}')
        candidates: list[tuple[str, Path, str]] = []
        for file_path in root.rglob('*'):
            if not file_path.is_file():
                continue
            try:
                rel_path = file_path.relative_to(root).as_posix()
            except ValueError:
                continue
            parts = rel_path.split('/')
            if any(part in {'.git', '.zync'} for part in parts):
                continue
            if not _matches(rel_path, source.include):
                continue
            if source.ignore and _matches(rel_path, source.ignore):
                continue
            suffix = file_path.suffix.lower()
            kind = SUPPORTED_SUFFIXES.get(suffix)
            if kind is None:
                warnings.append(f'skipped unsupported file type: {source.id}/{rel_path}')
                continue
            candidates.append((rel_path, file_path, kind))
        for rel_path, file_path, kind in sorted(candidates, key=lambda item: item[0]):
            try:
                raw = file_path.read_bytes()
            except OSError as exc:
                warnings.append(f'could not read {source.id}/{rel_path}: {exc}')
                continue
            text = normalize_newlines(raw.decode('utf-8-sig', errors='replace'))
            if '\x00' in text:
                warnings.append(f'skipped binary-looking file: {source.id}/{rel_path}')
                continue
            if not text.strip():
                continue
            if kind == 'markdown':
                title, doc_chunks = chunk_markdown(
                    text, source.id, rel_path, file_path.stem, config.chunking.max_tokens, config.chunking.overlap
                )
            else:
                title, doc_chunks = chunk_plain_text(
                    text, source.id, rel_path, file_path.stem, config.chunking.max_tokens, config.chunking.overlap
                )
            if not doc_chunks:
                continue
            chunks.extend(doc_chunks)
            documents.append(
                Doc(
                    source_id=source.id,
                    path=rel_path,
                    title=title,
                    content_hash=sha256_text(text),
                    chunks_count=len(doc_chunks),
                    estimated_tokens=sum(chunk.token_count for chunk in doc_chunks),
                )
            )
    return Corpus(documents=documents, chunks=chunks, warnings=warnings)
