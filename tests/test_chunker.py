'''Tests for source scanning, Markdown parsing and chunking.'''

import shutil

import pytest

from zync.chunker import _matches, build_corpus, chunk_markdown, chunk_plain_text
from zync.config import load_config, render_init_config
from zync.errors import ConfigError
from zync.tokens import count_tokens


def test_markdown_keeps_code_fences_tables_and_skips_heading_only_sections():
    md = '''# Guide

## Install

Run this command.

```bash
# not a heading
pip install zync
```

## API

| key | value |
| --- | --- |
| a | 1 |
| b | 2 |

Final paragraph after the table.
'''
    title, chunks = chunk_markdown(md, 'docs', 'guide.md', 'guide', 512, 0)
    assert title == 'Guide'
    assert [chunk.anchor for chunk in chunks] == ['Guide > Install', 'Guide > API']
    install, api = chunks
    assert install.text.startswith('## Install')
    assert '# not a heading' in install.text
    assert install.text.count('```') == 2
    assert api.text.startswith('## API')
    assert '| a | 1 |' in api.text
    assert 'Final paragraph after the table.' in api.text
    assert all(chunk.ordinal == 0 for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == 2
    assert all(chunk.token_count == count_tokens(chunk.text) for chunk in chunks)
    assert all(chunk.title == 'Guide' for chunk in chunks)


def test_preamble_nested_headings_and_duplicate_anchors():
    md = '\n'.join(
        [
            'Intro before headings.',
            '',
            '# Title',
            '',
            'Body text.',
            '',
            '## Setup',
            '',
            'First setup.',
            '',
            '### Deep',
            '',
            'Deep text.',
            '',
            '## Setup',
            '',
            'Second setup.',
            '',
        ]
    )
    title, chunks = chunk_markdown(md, 'docs', 'deep.md', 'deep', 512, 0)
    assert title == 'Title'
    assert [chunk.anchor for chunk in chunks] == [
        '(preamble)',
        'Title',
        'Title > Setup',
        'Title > Setup > Deep',
        'Title > Setup',
    ]
    assert chunks[0].text == 'Intro before headings.'
    assert chunks[2].ordinal == 0
    assert chunks[4].ordinal == 1
    assert chunks[4].text == '## Setup\n\nSecond setup.'
    assert len({chunk.chunk_id for chunk in chunks}) == 5


def test_unchanged_sections_keep_stable_chunk_ids():
    def document(beta: str) -> str:
        return '\n'.join(
            [
                '# Guide',
                '',
                '## Alpha',
                '',
                'Alpha is unchanged.',
                '',
                '## Beta',
                '',
                beta,
                '',
                '## Gamma',
                '',
                'Gamma is unchanged.',
                '',
            ]
        )

    _, before = chunk_markdown(document('Beta original text.'), 'docs', 'stable.md', 'stable', 512, 0)
    _, after = chunk_markdown(document('Beta changed words.'), 'docs', 'stable.md', 'stable', 512, 0)
    before_by_anchor = {chunk.anchor: chunk for chunk in before}
    after_by_anchor = {chunk.anchor: chunk for chunk in after}
    assert before_by_anchor['Guide > Alpha'].chunk_id == after_by_anchor['Guide > Alpha'].chunk_id
    assert before_by_anchor['Guide > Gamma'].chunk_id == after_by_anchor['Guide > Gamma'].chunk_id
    assert before_by_anchor['Guide > Beta'].chunk_id != after_by_anchor['Guide > Beta'].chunk_id
    assert after_by_anchor['Guide > Beta'].text.endswith('Beta changed words.')

    # CRLF input is normalized, so IDs match the LF version.
    _, crlf = chunk_markdown(document('Beta original text.').replace('\n', '\r\n'), 'docs', 'stable.md', 'stable', 512, 0)
    assert [chunk.chunk_id for chunk in crlf] == [chunk.chunk_id for chunk in before]

    # The same text under a different path gets different IDs.
    _, moved = chunk_markdown(document('Beta original text.'), 'docs', 'renamed.md', 'renamed', 512, 0)
    assert {chunk.chunk_id for chunk in moved}.isdisjoint({chunk.chunk_id for chunk in before})


def test_oversized_paragraph_is_split_with_overlap_and_token_limit():
    words = ' '.join(f'tok{index:03d}' for index in range(120))
    md = '# Long\n\n## Section\n\n' + words + '\n'
    _, chunks = chunk_markdown(md, 'docs', 'long.md', 'long', 32, 8)
    assert all(chunk.token_count <= 32 for chunk in chunks)
    section_chunks = [chunk for chunk in chunks if chunk.anchor == 'Long > Section']
    assert section_chunks[0].text == '## Section'
    windows = section_chunks[1:]
    assert len(windows) == 5
    assert windows[0].token_count == 32
    assert windows[-1].token_count == 24
    for previous, following in zip(windows, windows[1:], strict=False):
        assert previous.text.split()[-8:] == following.text.split()[:8]
    assert windows[-1].text.endswith('tok119')
    assert [chunk.ordinal for chunk in windows] == [1, 2, 3, 4, 5]
    reconstructed = ' '.join(chunk.text for chunk in windows)
    assert all(f'tok{index:03d}' in reconstructed for index in range(120))


def test_paragraph_packing_respects_limit_and_keeps_all_content():
    paragraphs = [f'Paragraph number {index} with several words to fill space.' for index in range(12)]
    md = '# Packing\n\n## Section\n\n' + '\n\n'.join(paragraphs) + '\n'
    _, chunks = chunk_markdown(md, 'docs', 'pack.md', 'pack', 20, 4)
    assert len(chunks) > 2
    assert all(chunk.token_count <= 20 for chunk in chunks)
    for index in range(12):
        assert any(f'Paragraph number {index} ' in chunk.text for chunk in chunks)


def test_chunk_ids_differ_when_identical_text_appears_twice_in_one_document():
    md = '# Duplicate\n\n## Section\n\nSame text.\n\n## Section\n\nSame text.\n'
    _, chunks = chunk_markdown(md, 'docs', 'dup.md', 'dup', 512, 0)
    assert len(chunks) == 2
    assert chunks[0].text_hash == chunks[1].text_hash
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_plain_text_chunking():
    title, chunks = chunk_plain_text('First paragraph.\n\nSecond paragraph.', 'docs', 'release_notes.txt', 'release_notes', 512, 0)
    assert title == 'release notes'
    assert len(chunks) == 1
    assert chunks[0].anchor == '(text)'
    assert chunks[0].ordinal == 0
    assert chunks[0].text == 'First paragraph.\n\nSecond paragraph.'
    title, chunks = chunk_plain_text('   \n\n', 'docs', 'empty.txt', 'empty', 512, 0)
    assert title == 'empty'
    assert chunks == []


def test_matches_globs_with_zero_or_more_directories():
    assert _matches('a.md', ('**/*.md',))
    assert _matches('nested/deeper/a.md', ('**/*.md',))
    assert not _matches('a.txt', ('**/*.md',))
    assert _matches('drafts/wip.md', ('**/drafts/**',))
    assert _matches('notes/drafts/wip.md', ('**/drafts/**',))
    assert not _matches('drafts2/wip.md', ('**/drafts/**',))


def test_build_corpus_applies_globs_ignores_special_files_and_collects_warnings(make_project):
    template = render_init_config(offline=True).replace(
        'include = ["**/*.md", "**/*.txt"]', 'include = ["**/*.md", "**/*.txt", "**/*"]'
    )
    project = make_project(
        docs={
            'a.md': '# A\n\nAlpha content.',
            'nested/b.md': '# B\n\nBeta content.',
            'drafts/wip.md': '# WIP\n\nShould be ignored.',
            '.zync/secret.md': '# Secret\n\nShould be ignored.',
            'note.txt': 'Plain note content.',
        },
        config_text=template,
    )
    docs_dir = project / 'docs'
    (docs_dir / '.git').mkdir()
    (docs_dir / '.git' / 'x.md').write_text('# X\n\nIgnored git dir.', encoding='utf-8')
    (docs_dir / 'empty.md').write_text('', encoding='utf-8')
    (docs_dir / 'binary.md').write_bytes(b'# Bin\x00\x01\x02')
    (docs_dir / 'image.png').write_bytes(b'\x89PNG\r\n\x1a\n-fake')
    (docs_dir / 'bom.md').write_bytes(b'\xef\xbb\xbf# Bom Title\n\nBom body text.\n')
    corpus = build_corpus(load_config(project / 'zync.toml'))
    assert [doc.doc_key for doc in corpus.documents] == [
        'docs/a.md',
        'docs/bom.md',
        'docs/nested/b.md',
        'docs/note.txt',
    ]
    assert corpus.documents[1].title == 'Bom Title'
    assert len(corpus.chunks) == sum(doc.chunks_count for doc in corpus.documents)
    assert any('binary-looking' in warning for warning in corpus.warnings)
    assert any('image.png' in warning and 'unsupported' in warning for warning in corpus.warnings)
    assert not any('empty.md' in warning for warning in corpus.warnings)
    assert not any('secret.md' in warning or 'wip.md' in warning or 'x.md' in warning for warning in corpus.warnings)
    text_anchors = {chunk.anchor for chunk in corpus.chunks if chunk.path == 'note.txt'}
    assert text_anchors == {'(text)'}


def test_build_corpus_raises_for_missing_source_directory(make_project):
    project = make_project()
    shutil.rmtree(project / 'docs')
    with pytest.raises(ConfigError, match='does not exist'):
        build_corpus(load_config(project / 'zync.toml'))


def test_cjk_characters_split_across_windows_when_oversized():
    text = '字' * 50
    md = '# W\n\n## S\n\n' + text + '\n'
    _, chunks = chunk_markdown(md, 'docs', 'w.md', 'w', 8, 2)
    section = [chunk for chunk in chunks if chunk.anchor == 'W > S']
    assert section[0].text == '## S'
    windows = section[1:]
    assert len(windows) == 8
    assert all(chunk.token_count == 8 for chunk in windows)
    assert all(set(chunk.text) == {'字'} for chunk in windows)
    assert windows[0].text == '字' * 8 and windows[-1].text == '字' * 8
    assert [chunk.ordinal for chunk in windows] == list(range(1, 9))
