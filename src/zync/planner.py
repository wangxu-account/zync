'''Diff planning between the active snapshot and a freshly scanned corpus.'''

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .chunker import Chunk, ChunkMeta, Corpus, Doc
from .config import Config
from .state import Manifest, SnapshotInfo


@dataclass
class DocDiff:
    doc_key: str
    source_id: str
    path: str
    title: str
    chunks: int
    tokens: int

    @classmethod
    def from_doc(cls, doc: Doc) -> DocDiff:
        return cls(
            doc_key=doc.doc_key,
            source_id=doc.source_id,
            path=doc.path,
            title=doc.title,
            chunks=doc.chunks_count,
            tokens=doc.estimated_tokens,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            'doc_key': self.doc_key,
            'source_id': self.source_id,
            'path': self.path,
            'title': self.title,
            'chunks': self.chunks,
            'tokens': self.tokens,
        }


@dataclass
class Plan:
    active: SnapshotInfo | None
    config: Config
    rebuild_required: bool
    rebuild_reasons: list[str]
    rebuild: bool
    first_sync: bool
    content_changed: bool
    snapshot_changed: bool
    current_documents: list[Doc]
    current_chunks: list[Chunk]
    to_embed: list[Chunk]
    reused: list[Chunk]
    meta_updates: list[Chunk]
    to_delete: list[ChunkMeta]
    docs_added: list[DocDiff]
    docs_changed: list[DocDiff]
    docs_removed: list[DocDiff]
    docs_unchanged: int
    warnings: list[str]
    tokens_to_embed: int
    tokens_reused: int
    tokens_to_delete: int
    clear_store: bool
    total_documents: int
    total_chunks: int

    @property
    def is_noop(self) -> bool:
        return not self.rebuild and not self.content_changed

    @property
    def vectors_to_upsert(self) -> int:
        return len(self.to_embed) + len(self.reused) + len(self.meta_updates)

    def to_dict(self) -> dict[str, Any]:
        active = self.active
        return {
            'active_snapshot': active.id if active else None,
            'first_sync': self.first_sync,
            'rebuild_required': self.rebuild_required,
            'rebuild_reasons': list(self.rebuild_reasons),
            'rebuild': self.rebuild,
            'content_changed': self.content_changed,
            'snapshot_changed': self.snapshot_changed,
            'noop': self.is_noop,
            'documents': {
                'before': active.documents_count if active else 0,
                'after': self.total_documents,
                'added': [item.to_dict() for item in self.docs_added],
                'changed': [item.to_dict() for item in self.docs_changed],
                'removed': [item.to_dict() for item in self.docs_removed],
                'unchanged': self.docs_unchanged,
            },
            'chunks': {
                'before': active.chunks_count if active else 0,
                'after': self.total_chunks,
                'to_embed': len(self.to_embed),
                'reused': len(self.reused),
                'metadata_updates': len(self.meta_updates),
                'to_delete': None if self.clear_store else len(self.to_delete),
                'clear_store': self.clear_store,
                'vectors_to_upsert': self.vectors_to_upsert,
            },
            'tokens': {
                'to_embed': self.tokens_to_embed,
                'reused': self.tokens_reused,
                'to_delete': self.tokens_to_delete,
            },
            'warnings': list(self.warnings),
        }


def build_plan(manifest: Manifest, config: Config, corpus: Corpus, rebuild: bool = False) -> Plan:
    '''Compare *corpus* with the active snapshot and classify all required work.'''
    active = manifest.get_active_snapshot()
    first_sync = active is None
    embed_fp = config.embedding_fingerprint()
    if config.embedding.provider == 'hash':
        dims: int | None = config.embedding.dimensions or 64
    else:
        dims = config.embedding.dimensions

    reasons: list[str] = []
    if active is not None:
        if active.chunker_fingerprint != config.chunker_fingerprint():
            reasons.append(
                f'chunking config changed: {active.chunker_fingerprint} -> {config.chunker_fingerprint()}'
            )
        if active.embedding_fingerprint != embed_fp:
            reasons.append(f'embedding config changed: {active.embedding_fingerprint} -> {embed_fp}')
        if active.store_fingerprint != config.store_fingerprint():
            reasons.append(
                f'vector store target changed: {active.store_fingerprint} -> {config.store_fingerprint()}'
            )
    rebuild_required = bool(reasons)
    full_rebuild = first_sync or rebuild_required or rebuild

    old_chunks = manifest.get_chunks(active.id) if active is not None else []
    old_chunk_by_id = {chunk.chunk_id: chunk for chunk in old_chunks}
    old_docs = manifest.get_documents(active.id) if active is not None else []
    old_doc_by_key = {doc.doc_key: doc for doc in old_docs}
    new_doc_by_key = {doc.doc_key: doc for doc in corpus.documents}
    new_chunk_by_id = {chunk.chunk_id: chunk for chunk in corpus.chunks}

    docs_added: list[DocDiff] = []
    docs_changed: list[DocDiff] = []
    docs_removed: list[DocDiff] = []
    docs_unchanged = 0
    for key in sorted(new_doc_by_key.keys() - old_doc_by_key.keys()):
        docs_added.append(DocDiff.from_doc(new_doc_by_key[key]))
    for key in sorted(old_doc_by_key.keys() - new_doc_by_key.keys()):
        docs_removed.append(DocDiff.from_doc(old_doc_by_key[key]))
    for key in sorted(new_doc_by_key.keys() & old_doc_by_key.keys()):
        new_doc = new_doc_by_key[key]
        old_doc = old_doc_by_key[key]
        if new_doc != old_doc:
            docs_changed.append(DocDiff.from_doc(new_doc))
        else:
            docs_unchanged += 1

    to_embed: list[Chunk] = []
    reused: list[Chunk] = []
    meta_updates: list[Chunk] = []
    to_delete: list[ChunkMeta] = []
    clear_store = False
    if full_rebuild:
        clear_store = True
        for chunk in corpus.chunks:
            if manifest.has_embedding(chunk.text_hash, embed_fp, dims):
                reused.append(chunk)
            else:
                to_embed.append(chunk)
    else:
        for chunk in corpus.chunks:
            old_meta = old_chunk_by_id.get(chunk.chunk_id)
            if old_meta is None:
                if manifest.has_embedding(chunk.text_hash, embed_fp, dims):
                    reused.append(chunk)
                else:
                    to_embed.append(chunk)
            elif chunk.meta != old_meta:
                if manifest.has_embedding(chunk.text_hash, embed_fp, dims):
                    meta_updates.append(chunk)
                else:
                    to_embed.append(chunk)
        to_delete = [meta for chunk_id, meta in old_chunk_by_id.items() if chunk_id not in new_chunk_by_id]

    chunks_changed = set(old_chunk_by_id) != set(new_chunk_by_id) or any(
        chunk.meta != old_chunk_by_id[chunk.chunk_id]
        for chunk in corpus.chunks
        if chunk.chunk_id in old_chunk_by_id
    )
    content_changed = bool(docs_added or docs_changed or docs_removed or chunks_changed)
    snapshot_changed = first_sync or rebuild_required or content_changed

    tokens_to_embed = sum(chunk.token_count for chunk in to_embed)
    tokens_reused = sum(chunk.token_count for chunk in reused) + sum(chunk.token_count for chunk in meta_updates)
    if clear_store:
        tokens_to_delete = sum(meta.token_count for meta in old_chunks)
    else:
        tokens_to_delete = sum(meta.token_count for meta in to_delete)

    return Plan(
        active=active,
        config=config,
        rebuild_required=rebuild_required,
        rebuild_reasons=reasons,
        rebuild=full_rebuild,
        first_sync=first_sync,
        content_changed=content_changed,
        snapshot_changed=snapshot_changed,
        current_documents=corpus.documents,
        current_chunks=corpus.chunks,
        to_embed=to_embed,
        reused=reused,
        meta_updates=meta_updates,
        to_delete=to_delete,
        docs_added=docs_added,
        docs_changed=docs_changed,
        docs_removed=docs_removed,
        docs_unchanged=docs_unchanged,
        warnings=list(corpus.warnings),
        tokens_to_embed=tokens_to_embed,
        tokens_reused=tokens_reused,
        tokens_to_delete=tokens_to_delete,
        clear_store=clear_store,
        total_documents=len(corpus.documents),
        total_chunks=len(corpus.chunks),
    )
