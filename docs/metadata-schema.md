# Vector metadata schema (v0.1)

zync writes one row per chunk into the configured LanceDB table. This schema is the contract between zync and your retrieval code; it is versioned with the package and should remain additive within the 0.x series.

## Columns

| Column | Arrow type | Source | Description |
| --- | --- | --- | --- |
| `chunk_id` | `string` | Plan | Chunk occurrence id: `c_` plus a truncated SHA-256. Unique within the table; the upsert key. |
| `vector` | `fixed_size_list<float32>[dimensions]` | Embedding provider | Embedding used for nearest-neighbour search. The dimension is fixed when the table is created. |
| `text_hash` | `string` | Content store | SHA-256 of the chunk text. Look up the text in `.zync/state.db` table `texts`. |
| `token_count` | `int64` | Chunker | Heuristic token count (not a model tokenizer count). |
| `source_id` | `string` | Config | Id of the `[sources.<id>]` table the file came from. |
| `path` | `string` | Source scan | File path relative to the source directory, POSIX separators. |
| `title` | `string` | Chunker | Document title: first level-1 heading, or a humanised file stem. |
| `anchor` | `string` | Chunker | Heading path such as `Authentication > Rotating a token`; `(preamble)` before the first heading in Markdown, `(text)` for plain-text files. |
| `ordinal` | `int64` | Chunker | Zero-based index of this chunk among chunks under the same anchor in the same document. |
| `embed_fingerprint` | `string` | Config | Fingerprint of the embedding provider/model/dimensions/base URL that produced `vector`. |

LanceDB adds a query-time `_distance` field to search results; it is not stored in the table.

## Example row

For `examples/demo` (offline hash embedder, 64 dimensions), a row corresponding to the demo's token-rotation section looks like this when printed as JSON:

```json
{
  "chunk_id": "c_8bf75e9e29b23c27a5451ef1",
  "vector": [0.0, 0.12, ...],
  "text_hash": "78ac7be7028351759c3375081ed92d76f09c56a571a0e185c993f5761674e8b4",
  "token_count": 71,
  "source_id": "docs",
  "path": "guides/authentication.md",
  "title": "Authentication",
  "anchor": "Authentication > Rotating a token",
  "ordinal": 0,
  "embed_fingerprint": "hash-v1|dims=64"
}
```

This row comes from the bundled demo (vector values abbreviated with `...`). Real ids depend on the exact file content and path; query LanceDB for real rows.

## Querying

```python
import sqlite3

import lancedb

db = lancedb.connect(".zync/vectors")
table = db.open_table("knowledge")             # [vector_store].table
hits = table.search(query_vector).limit(5).to_list()

conn = sqlite3.connect(".zync/state.db")
for hit in hits:
    row = conn.execute("SELECT text FROM texts WHERE text_hash = ?", (hit["text_hash"],)).fetchone()
    text = row[0] if row else ""
    print(hit["source_id"], hit["path"], hit["anchor"], round(hit["_distance"], 4))
    print(text[:300])
```

Notes:

- `query_vector` must be produced by the same embedding configuration as the indexed rows (check `embed_fingerprint` in the table against your config). zync does not call embedding providers at query time.
- Row text is not duplicated into LanceDB; the content store is keyed by `text_hash` and lives in the same `.zync/state.db`. If you need a self-contained index for another consumer, copy the text at ingestion time in your own code.
- The table reflects the active snapshot only after `zync sync` (or `repair`/`rollback`) completes. There are no historical rows, deleted markers or snapshot columns in the table; history lives in the SQLite manifest.
- `chunk_id` is the row identity. Rows with the same `chunk_id` should not exist; `zync verify` reports duplicates and `zync repair` rebuilds the table if duplicates are found.
- Rows are keyed for a fixed vector dimension. After changing the embedding model or dimension, run `zync sync --rebuild`; zync refuses an ordinary sync in that situation.
- `anchor` and `title` are derived from headings in the current source text. When a heading changes, the anchor in the rows changes too even if the body text (and therefore the vector) was reused from cache.

See [design.md](design.md) for the planner and snapshot semantics behind these columns.
