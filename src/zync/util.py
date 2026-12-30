'''Small shared helpers.'''

from __future__ import annotations

import hashlib
from datetime import UTC, datetime


def utc_now_iso() -> str:
    '''Return the current UTC time as a compact ISO-8601 string.'''
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def sha256_text(text: str) -> str:
    '''Hash UTF-8 text with SHA-256.'''
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def normalize_newlines(text: str) -> str:
    '''Normalize CRLF/CR line endings to LF.'''
    return text.replace('\r\n', '\n').replace('\r', '\n')


def format_int(value: int) -> str:
    '''Format an integer with thousands separators.'''
    return f'{value:,}'
