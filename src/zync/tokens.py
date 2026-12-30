'''Dependency-free approximate token counting.

The counts are deterministic heuristics: each CJK ideograph is one token, each
run of other word characters is one token, and each punctuation/symbol
character is one token. They are NOT model tokenizer counts; they are used for
chunk sizing, batching and cost estimates so zync works fully offline.
'''

from __future__ import annotations

import re

_CJK = r'\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff'
_TOKEN_RE = re.compile(rf'[{_CJK}]|[^\W{_CJK}]+|[^\s]', re.UNICODE)


def token_spans(text: str) -> list[tuple[int, int]]:
    '''Return (start, end) character offsets of approximate tokens.'''
    return [(match.start(), match.end()) for match in _TOKEN_RE.finditer(text)]


def count_tokens(text: str) -> int:
    '''Return the approximate token count of *text*.'''
    return sum(1 for _ in _TOKEN_RE.finditer(text))
