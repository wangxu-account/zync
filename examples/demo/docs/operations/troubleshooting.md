# Troubleshooting

Start with the first section that matches your symptom. Each section ends with
a check that tells you whether the problem is really fixed.

## Embedding endpoint returns 401

The endpoint rejected the token. Check that the environment variable named in
`api_key_env` is set in the same shell or service that runs Lumen, then run
`lumen doctor`. A 401 is never retried automatically because retrying a bad
credential only makes noise.

## LanceDB reports a dimension mismatch

The existing vector table was built with a different embedding model. Either
switch back to the model recorded in the last snapshot, or rebuild the index
from scratch with the new model. The `lumen index --rebuild` command clears the
table and reuses every cached vector whose model fingerprint still matches.

## Sync fails halfway

Indexing writes new vectors first, then deletes stale ones, and only then writes
the new snapshot. If the process stops halfway, run the same `lumen index`
command again. Embedded sections are cached by content hash, so the second run
does not pay for embeddings that already succeeded.
