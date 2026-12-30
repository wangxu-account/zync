'''Exception hierarchy for zync.'''

from __future__ import annotations


class ZyncError(Exception):
    '''Base class for expected, user-facing errors.'''

    exit_code = 1


class ConfigError(ZyncError):
    '''The configuration file is missing or invalid.'''

    exit_code = 2


class RebuildRequiredError(ZyncError):
    '''The active snapshot was built with a different configuration.'''

    exit_code = 3


class EmbeddingError(ZyncError):
    '''The embedding provider failed or returned malformed data.'''


class StoreError(ZyncError):
    '''The vector store failed.'''


class LockError(ZyncError):
    '''Another zync process is already modifying this project.'''


class SnapshotError(ZyncError):
    '''A snapshot could not be found or used.'''


class StateError(ZyncError):
    '''The local zync state is inconsistent.'''
