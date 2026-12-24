"""Idempotent Knowledge Ingestion Pipeline & Embedding Index Builder."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from stratx.core.config import Settings
from stratx.knowledge.config import DEFAULT_EMBEDDING_MODEL
from stratx.knowledge.embeddings.providers import get_embedding_provider
from stratx.knowledge.ingestion.chunker import chunk_document
from stratx.knowledge.schemas import KnowledgeDocument
from stratx.knowledge.sources.analytical_sources import (
    build_grid_historical_documents,
    build_ml_knowledge_documents,
    build_operator_knowledge_documents,
    build_tactical_scouting_documents,
    build_utility_knowledge_documents,
)
from stratx.knowledge.sources.domain_source import build_domain_knowledge_documents
from stratx.knowledge.sources.registry import (
    get_effective_sources,
    load_source_overrides,
    save_source_overrides,
)
from stratx.knowledge.storage.store import KnowledgeStore

ALL_BUILDABLE_SOURCES: tuple[str, ...] = (
    "domain_valorant",
    "grid_historical",
    "tactical_scouting",
    "utility_intelligence",
    "operator_intelligence",
    "ml_intelligence",
)

SOURCE_ALIAS_MAP: dict[str, str] = {
    "domain": "domain_valorant",
    "domain_valorant": "domain_valorant",
    "grid": "grid_historical",
    "historical": "grid_historical",
    "grid_historical": "grid_historical",
    "tactical": "tactical_scouting",
    "tactical_scouting": "tactical_scouting",
    "utility": "utility_intelligence",
    "utility_intelligence": "utility_intelligence",
    "operator": "operator_intelligence",
    "operator_intelligence": "operator_intelligence",
    "ml": "ml_intelligence",
    "ml_intelligence": "ml_intelligence",
}


class KnowledgeIngestionPipeline:
    """Idempotent checksum-tracked knowledge ingestion and local embedding indexer."""

    def __init__(self, settings: Settings, *, store: KnowledgeStore | None = None) -> None:
        self.settings = settings
        self.store = store or KnowledgeStore(settings)

    def sync_sources(self) -> list[dict[str, Any]]:
        sources = get_effective_sources(self.settings)
        for src in sources:
            self.store.upsert_source(src)
        return [s.model_dump(mode="json") for s in sources]

    def ingest_sources(
        self,
        source_names: Sequence[str] | None = None,
        *,
        limit_per_source: int | None = None,
        build_embeddings: bool = True,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        force_reindex: bool = False,
        custom_docs: Sequence[KnowledgeDocument] | None = None,
    ) -> dict[str, Any]:
        """Discover, validate permissions, chunk, persist, and optionally embed sources."""
        started = datetime.now(UTC)
        t0 = time.perf_counter()
        self.sync_sources()
        effective = {s.source_id: s for s in get_effective_sources(self.settings)}

        if source_names:
            targets = [SOURCE_ALIAS_MAP.get(s.strip().lower(), s.strip()) for s in source_names]
        else:
            targets = list(ALL_BUILDABLE_SOURCES)

        overrides = load_source_overrides(self.settings)
        processed = 0
        skipped = 0
        chunks_written = 0
        failed = 0
        per_source: dict[str, Any] = {}

        if custom_docs is not None:
            docs_by_source: dict[str, list[KnowledgeDocument]] = {}
            for d in custom_docs:
                docs_by_source.setdefault(d.source_id, []).append(d)
            targets = list(docs_by_source.keys())
        else:
            docs_by_source = {}

        for sid in targets:
            spec = effective.get(sid)
            if (
                spec is None
                or not spec.enabled
                or spec.permission_classification in {"RESTRICTED", "UNAVAILABLE"}
            ):
                per_source[sid] = {
                    "status": "SKIPPED_BLOCKED_OR_DISABLED",
                    "permission": spec.permission_classification if spec else "UNKNOWN",
                }
                continue

            if custom_docs is not None:
                docs = docs_by_source.get(sid, [])
            else:
                docs = self._build_docs_for_source(sid, limit=limit_per_source)

            existing = {} if force_reindex else self.store.existing_document_checksums(sid)
            src_proc = 0
            src_skip = 0
            src_chunks = 0
            for doc in docs:
                if existing.get(doc.document_id) == doc.content_checksum and not force_reindex:
                    src_skip += 1
                    continue
                try:
                    chunks = chunk_document(doc)
                    self.store.upsert_document_and_chunks(doc, chunks)
                    src_proc += 1
                    src_chunks += len(chunks)
                except Exception as exc:
                    failed += 1
                    per_source.setdefault("errors", []).append(f"{doc.document_id}: {exc}")

            processed += src_proc
            skipped += src_skip
            chunks_written += src_chunks
            now_iso = datetime.now(UTC).isoformat()
            overrides[sid] = {
                "enabled": True,
                "indexing_status": "INDEXED",
                "last_indexed_at": now_iso,
            }
            per_source[sid] = {
                "status": "INDEXED",
                "documents_processed": src_proc,
                "documents_skipped_unchanged": src_skip,
                "chunks_written": src_chunks,
            }

        save_source_overrides(self.settings, overrides)
        self.sync_sources()

        emb_meta: dict[str, Any] = {"embeddings_written": 0}
        if build_embeddings:
            emb_meta = self.build_embeddings(model_id=embedding_model)

        duration = round(time.perf_counter() - t0, 4)
        completed = datetime.now(UTC)
        run_id = f"ingest_{started.strftime('%Y%m%dT%H%M%S')}"
        manifest = {
            "run_id": run_id,
            "source_id": ",".join(targets),
            "status": "COMPLETED" if failed == 0 else "COMPLETED_WITH_ERRORS",
            "documents_processed": processed,
            "documents_skipped": skipped,
            "chunks_written": chunks_written,
            "embeddings_written": int(emb_meta.get("embeddings_written", 0)),
            "failed_documents": failed,
            "duration_seconds": duration,
            "per_source": per_source,
            "embedding_index": emb_meta,
            "started_at": started.isoformat(),
            "completed_at": completed.isoformat(),
        }
        self.store.record_ingestion_run(manifest)
        self.store.paths.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    def _build_docs_for_source(self, sid: str, *, limit: int | None) -> list[KnowledgeDocument]:
        if sid == "domain_valorant":
            return build_domain_knowledge_documents(self.settings)
        if sid == "grid_historical":
            return build_grid_historical_documents(
                self.settings, series_limit=limit or 35, team_limit=limit or 20
            )
        if sid == "tactical_scouting":
            return build_tactical_scouting_documents(self.settings, team_limit=limit or 12)
        if sid == "utility_intelligence":
            return build_utility_knowledge_documents(self.settings, team_limit=limit or 10)
        if sid == "operator_intelligence":
            return build_operator_knowledge_documents(
                self.settings, team_limit=limit or 10, player_limit=limit or 10
            )
        if sid == "ml_intelligence":
            return build_ml_knowledge_documents(self.settings)
        return []

    def build_embeddings(self, *, model_id: str = DEFAULT_EMBEDDING_MODEL) -> dict[str, Any]:
        """Generate CPU embeddings strictly for local-permitted active chunks."""
        t0 = time.perf_counter()
        rows = self.store.list_active_chunks()
        if not rows:
            return {"embeddings_written": 0, "model_id": model_id, "duration_seconds": 0.0}
        provider = get_embedding_provider(self.settings, model_id=model_id)
        texts = [f"{r['title']}\n{r['heading']}\n{r['content']}" for r in rows]
        chunk_pairs = [(str(r["chunk_id"]), str(r["content_checksum"])) for r in rows]
        vectors = provider.embed_documents(texts)
        meta = self.store.save_vectors(chunk_pairs, vectors, model_id=provider.spec.model_id)
        duration = round(time.perf_counter() - t0, 4)
        return {
            **meta,
            "embeddings_written": len(chunk_pairs),
            "duration_seconds": duration,
        }
