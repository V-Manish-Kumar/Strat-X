"""Persistent Knowledge Store: SQLite + FTS5 + NumPy vector store + Okapi BM25 + PG sync."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import tempfile
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError, StorageError
from stratx.knowledge.config import KnowledgePaths, resolve_knowledge_paths
from stratx.knowledge.schemas import (
    EvidenceContract,
    KnowledgeChunk,
    KnowledgeDocument,
    KnowledgeSourceSpec,
    RetrievalFilter,
    RetrievalHit,
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_/\-]+")


def _tokenize_bm25(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) >= 2]


def _authority_score(authority: str, access: str) -> float:
    low = authority.lower()
    if "grid_stl_official" in low or "corpus" in low:
        return 1.0
    if "registry" in low or "verified" in low:
        return 0.92
    if access == "EDUCATIONAL_DERIVED":
        return 0.85
    return 0.75


class KnowledgeStore:
    """Thread/process-safe local persistent vector + lexical + evidence knowledge store."""

    def __init__(self, settings: Settings, *, paths: KnowledgePaths | None = None) -> None:
        self.settings = settings
        self.paths = paths or resolve_knowledge_paths(settings)
        self.paths.base_dir.mkdir(parents=True, exist_ok=True)
        self._init_sqlite()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.paths.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS knowledge_sources (
                    source_id TEXT PRIMARY KEY,
                    source_name TEXT NOT NULL,
                    source_category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    original_location TEXT NOT NULL,
                    source_authority TEXT NOT NULL,
                    source_version TEXT NOT NULL,
                    publication_date TEXT,
                    retrieval_date TEXT NOT NULL,
                    historical_coverage TEXT NOT NULL,
                    licensing_restrictions TEXT NOT NULL,
                    redistribution_permitted INTEGER NOT NULL,
                    embedding_permitted_local INTEGER NOT NULL,
                    external_ai_processing_permitted INTEGER NOT NULL,
                    permission_classification TEXT NOT NULL,
                    access_classification TEXT NOT NULL,
                    content_checksum TEXT NOT NULL,
                    last_indexed_at TEXT,
                    indexing_status TEXT NOT NULL,
                    update_policy TEXT NOT NULL,
                    limitations_json TEXT NOT NULL,
                    enabled INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_documents (
                    document_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    document_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    structured_facts_json TEXT NOT NULL,
                    knowledge_category TEXT NOT NULL,
                    team_ids_json TEXT NOT NULL,
                    player_ids_json TEXT NOT NULL,
                    agent_ids_json TEXT NOT NULL,
                    ability_ids_json TEXT NOT NULL,
                    weapon_ids_json TEXT NOT NULL,
                    map_ids_json TEXT NOT NULL,
                    side TEXT,
                    round_phase TEXT,
                    series_ids_json TEXT NOT NULL,
                    game_ids_json TEXT NOT NULL,
                    round_ids_json TEXT NOT NULL,
                    date_start TEXT,
                    date_end TEXT,
                    game_patch TEXT,
                    dataset_version TEXT,
                    model_version TEXT,
                    evidence_refs_json TEXT NOT NULL,
                    statistical_coverage TEXT,
                    limitations_json TEXT NOT NULL,
                    source_authority TEXT NOT NULL,
                    access_classification TEXT NOT NULL,
                    content_checksum TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL,
                    FOREIGN KEY(source_id) REFERENCES knowledge_sources(source_id)
                );
                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    heading TEXT NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    structured_facts_json TEXT NOT NULL,
                    evidence_refs_json TEXT NOT NULL,
                    limitations_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    access_classification TEXT NOT NULL,
                    content_checksum TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES knowledge_documents(document_id),
                    FOREIGN KEY(source_id) REFERENCES knowledge_sources(source_id)
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    title,
                    heading,
                    content,
                    tokenize='unicode61'
                );
                CREATE TABLE IF NOT EXISTS knowledge_embeddings (
                    chunk_id TEXT PRIMARY KEY,
                    vector_row INTEGER NOT NULL,
                    embedding_model_id TEXT NOT NULL,
                    embedding_model_version TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    content_checksum TEXT NOT NULL,
                    indexed_at TEXT NOT NULL,
                    FOREIGN KEY(chunk_id) REFERENCES knowledge_chunks(chunk_id)
                );
                CREATE TABLE IF NOT EXISTS knowledge_evidence (
                    evidence_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chunk_id TEXT,
                    source_id TEXT NOT NULL,
                    claim_id TEXT,
                    metric_id TEXT,
                    dataset_version TEXT,
                    model_version TEXT,
                    series_id TEXT,
                    game_id TEXT,
                    round_id TEXT,
                    observation_category TEXT,
                    numerical_facts_json TEXT NOT NULL,
                    sample_size INTEGER,
                    coverage TEXT,
                    source_authority TEXT NOT NULL,
                    limitations_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_ingestion_runs (
                    run_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    documents_processed INTEGER NOT NULL,
                    documents_skipped INTEGER NOT NULL,
                    chunks_written INTEGER NOT NULL,
                    embeddings_written INTEGER NOT NULL,
                    failed_documents INTEGER NOT NULL,
                    duration_seconds REAL NOT NULL,
                    manifest_json TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_index_versions (
                    index_version_id TEXT PRIMARY KEY,
                    embedding_model_id TEXT NOT NULL,
                    embedding_model_version TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    document_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    content_checksum TEXT NOT NULL,
                    storage_bytes INTEGER NOT NULL,
                    is_current INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_evaluation_runs (
                    eval_run_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    query_count INTEGER NOT NULL,
                    duration_seconds REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_query_runs (
                    query_run_id TEXT PRIMARY KEY,
                    intent TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    result_count INTEGER NOT NULL,
                    cited_count INTEGER NOT NULL,
                    unsupported_flagged INTEGER NOT NULL,
                    abstained INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    llm_used INTEGER NOT NULL,
                    llm_duration_ms REAL NOT NULL,
                    prompt_version TEXT NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_source(self, spec: KnowledgeSourceSpec) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO knowledge_sources (
                    source_id, source_name, source_category, description, original_location,
                    source_authority, source_version, publication_date, retrieval_date,
                    historical_coverage, licensing_restrictions, redistribution_permitted,
                    embedding_permitted_local, external_ai_processing_permitted,
                    permission_classification, access_classification, content_checksum,
                    last_indexed_at, indexing_status, update_policy, limitations_json, enabled
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    spec.source_id,
                    spec.source_name,
                    spec.source_category,
                    spec.description,
                    spec.original_location,
                    spec.source_authority,
                    spec.source_version,
                    spec.publication_date,
                    spec.retrieval_date,
                    spec.historical_coverage,
                    spec.licensing_restrictions,
                    int(spec.redistribution_permitted),
                    int(spec.embedding_permitted_local),
                    int(spec.external_ai_processing_permitted),
                    spec.permission_classification,
                    spec.access_classification,
                    spec.content_checksum,
                    spec.last_indexed_at.isoformat() if spec.last_indexed_at else None,
                    spec.indexing_status,
                    spec.update_policy,
                    json.dumps(spec.known_limitations),
                    int(spec.enabled),
                ),
            )

    def set_source_enabled(self, source_id: str, *, enabled: bool) -> None:
        status = "INDEXED" if enabled else "DISABLED"
        with self._connect() as conn:
            conn.execute(
                "UPDATE knowledge_sources SET enabled=?, indexing_status=? WHERE source_id=?",
                (int(enabled), status, source_id),
            )

    def remove_source(self, source_id: str) -> int:
        with self._connect() as conn:
            doc_rows = conn.execute(
                "SELECT document_id FROM knowledge_documents WHERE source_id=?", (source_id,)
            ).fetchall()
            doc_ids = [r["document_id"] for r in doc_rows]
            chunk_rows = conn.execute(
                "SELECT chunk_id FROM knowledge_chunks WHERE source_id=?", (source_id,)
            ).fetchall()
            chunk_ids = [r["chunk_id"] for r in chunk_rows]
            for cid in chunk_ids:
                conn.execute("DELETE FROM knowledge_embeddings WHERE chunk_id=?", (cid,))
                conn.execute("DELETE FROM knowledge_chunks_fts WHERE chunk_id=?", (cid,))
            conn.execute("DELETE FROM knowledge_evidence WHERE source_id=?", (source_id,))
            conn.execute("DELETE FROM knowledge_chunks WHERE source_id=?", (source_id,))
            conn.execute("DELETE FROM knowledge_documents WHERE source_id=?", (source_id,))
            conn.execute(
                "UPDATE knowledge_sources SET enabled=0, indexing_status='DISABLED' "
                "WHERE source_id=?",
                (source_id,),
            )
            return len(doc_ids)

    def existing_document_checksums(self, source_id: str) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT document_id, content_checksum FROM knowledge_documents "
                "WHERE source_id=? AND is_active=1",
                (source_id,),
            ).fetchall()
            return {str(r["document_id"]): str(r["content_checksum"]) for r in rows}

    def upsert_document_and_chunks(
        self, doc: KnowledgeDocument, chunks: list[KnowledgeChunk]
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO knowledge_documents (
                    document_id, source_id, document_type, title, content,
                    structured_facts_json, knowledge_category, team_ids_json, player_ids_json,
                    agent_ids_json, ability_ids_json, weapon_ids_json, map_ids_json,
                    side, round_phase, series_ids_json, game_ids_json, round_ids_json,
                    date_start, date_end, game_patch, dataset_version, model_version,
                    evidence_refs_json, statistical_coverage, limitations_json,
                    source_authority, access_classification, content_checksum, schema_version,
                    created_at, updated_at, is_active
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    doc.document_id,
                    doc.source_id,
                    doc.document_type,
                    doc.title,
                    doc.content,
                    json.dumps(doc.structured_facts, sort_keys=True),
                    doc.knowledge_category,
                    json.dumps(doc.team_ids),
                    json.dumps(doc.player_ids),
                    json.dumps(doc.agent_ids),
                    json.dumps(doc.ability_ids),
                    json.dumps(doc.weapon_ids),
                    json.dumps(doc.map_ids),
                    doc.side,
                    doc.round_phase,
                    json.dumps(doc.series_ids),
                    json.dumps(doc.game_ids),
                    json.dumps(doc.round_ids),
                    doc.date_start,
                    doc.date_end,
                    doc.game_patch,
                    doc.dataset_version,
                    doc.model_version,
                    json.dumps(doc.evidence_refs),
                    doc.statistical_coverage,
                    json.dumps(doc.limitations),
                    doc.source_authority,
                    doc.access_classification,
                    doc.content_checksum,
                    doc.schema_version,
                    doc.created_at.isoformat(),
                    doc.updated_at.isoformat(),
                    int(doc.is_active),
                ),
            )

            old_chunks = conn.execute(
                "SELECT chunk_id FROM knowledge_chunks WHERE document_id=?", (doc.document_id,)
            ).fetchall()
            for row in old_chunks:
                cid = str(row["chunk_id"])
                conn.execute("DELETE FROM knowledge_embeddings WHERE chunk_id=?", (cid,))
                conn.execute("DELETE FROM knowledge_chunks_fts WHERE chunk_id=?", (cid,))
            conn.execute("DELETE FROM knowledge_chunks WHERE document_id=?", (doc.document_id,))
            conn.execute("DELETE FROM knowledge_evidence WHERE document_id=?", (doc.document_id,))

            for ch in chunks:
                conn.execute(
                    """
                    INSERT INTO knowledge_chunks (
                        chunk_id, document_id, source_id, chunk_index, heading, content,
                        token_count, structured_facts_json, evidence_refs_json,
                        limitations_json, metadata_json, access_classification,
                        content_checksum, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ch.chunk_id,
                        ch.document_id,
                        ch.source_id,
                        ch.chunk_index,
                        ch.heading,
                        ch.content,
                        ch.token_count,
                        json.dumps(ch.structured_facts, sort_keys=True),
                        json.dumps(ch.evidence_refs),
                        json.dumps(ch.limitations),
                        json.dumps(ch.metadata, sort_keys=True),
                        ch.access_classification,
                        ch.content_checksum,
                        now_iso,
                    ),
                )
                conn.execute(
                    "INSERT INTO knowledge_chunks_fts (chunk_id, title, heading, content) "
                    "VALUES (?, ?, ?, ?)",
                    (ch.chunk_id, doc.title, ch.heading, ch.content),
                )

            # Register primary evidence references for this document
            first_chunk_id = chunks[0].chunk_id if chunks else None
            for ev_ref in doc.evidence_refs or [f"doc:{doc.document_id}"]:
                ev_id = f"{doc.document_id}::{ev_ref}"[:120]
                conn.execute(
                    """
                    INSERT OR REPLACE INTO knowledge_evidence (
                        evidence_id, document_id, chunk_id, source_id, claim_id, metric_id,
                        dataset_version, model_version, series_id, game_id, round_id,
                        observation_category, numerical_facts_json, sample_size, coverage,
                        source_authority, limitations_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev_id,
                        doc.document_id,
                        first_chunk_id,
                        doc.source_id,
                        doc.document_type,
                        None,
                        doc.dataset_version,
                        doc.model_version,
                        doc.series_ids[0] if doc.series_ids else None,
                        doc.game_ids[0] if doc.game_ids else None,
                        doc.round_ids[0] if doc.round_ids else None,
                        str(doc.structured_facts.get("observation_category"))
                        if doc.structured_facts.get("observation_category")
                        else None,
                        json.dumps(doc.structured_facts, sort_keys=True),
                        None,
                        doc.statistical_coverage,
                        doc.source_authority,
                        json.dumps(doc.limitations),
                        now_iso,
                    ),
                )

    def save_vectors(
        self,
        chunk_rows: list[tuple[str, str]],
        vectors: np.ndarray,
        *,
        model_id: str,
        model_version: str = "1.0.0",
    ) -> dict[str, Any]:
        """Atomically persist float32 chunk vector matrix aligned with SQLite index."""
        if len(chunk_rows) != int(vectors.shape[0]):
            raise DataValidationError("Chunk row count does not match embedding matrix rows.")
        dim = int(vectors.shape[1]) if vectors.ndim == 2 and vectors.shape[0] > 0 else 0
        # Atomic NumPy file write
        with tempfile.NamedTemporaryFile(
            dir=self.paths.base_dir, prefix="vecs_", suffix=".npy", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        np.save(tmp_path, vectors.astype(np.float32))
        tmp_path.replace(self.paths.vectors_path)

        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM knowledge_embeddings")
            for idx, (cid, chash) in enumerate(chunk_rows):
                conn.execute(
                    """
                    INSERT INTO knowledge_embeddings (
                        chunk_id, vector_row, embedding_model_id, embedding_model_version,
                        dimension, content_checksum, indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (cid, idx, model_id, model_version, dim, chash, now_iso),
                )
            doc_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM knowledge_documents WHERE is_active=1"
                ).fetchone()[0]
            )
            conn.execute("UPDATE knowledge_index_versions SET is_current=0")
            ver_id = f"idx_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"
            storage_bytes = self.paths.sqlite_path.stat().st_size + (
                self.paths.vectors_path.stat().st_size if self.paths.vectors_path.is_file() else 0
            )
            conn.execute(
                """
                INSERT INTO knowledge_index_versions (
                    index_version_id, embedding_model_id, embedding_model_version,
                    dimension, document_count, chunk_count, content_checksum,
                    storage_bytes, is_current, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    ver_id,
                    model_id,
                    model_version,
                    dim,
                    doc_cnt,
                    len(chunk_rows),
                    model_id,
                    storage_bytes,
                    now_iso,
                ),
            )
        meta = {
            "index_version_id": ver_id,
            "embedding_model_id": model_id,
            "embedding_model_version": model_version,
            "dimension": dim,
            "chunk_count": len(chunk_rows),
            "document_count": doc_cnt,
            "indexed_at": now_iso,
        }
        self.paths.vector_index_meta_path.write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )
        return meta

    def list_active_chunks(self, filters: RetrievalFilter | None = None) -> list[sqlite3.Row]:
        """Load active permitted chunks passing source enablement and metadata filters."""
        flt = filters or RetrievalFilter()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.chunk_id, c.document_id, c.source_id, c.chunk_index, c.heading, c.content,
                    c.token_count, c.structured_facts_json, c.evidence_refs_json,
                    c.limitations_json, c.metadata_json, c.access_classification,
                    c.content_checksum,
                    d.title, d.document_type, d.knowledge_category, d.team_ids_json,
                    d.player_ids_json, d.agent_ids_json, d.ability_ids_json,
                    d.weapon_ids_json, d.map_ids_json, d.side, d.round_phase,
                    d.date_start, d.date_end, d.game_patch, d.dataset_version,
                    d.model_version, d.source_authority,
                    e.vector_row, e.embedding_model_id, e.dimension
                FROM knowledge_chunks c
                JOIN knowledge_documents d ON d.document_id = c.document_id
                JOIN knowledge_sources s ON s.source_id = c.source_id
                LEFT JOIN knowledge_embeddings e ON e.chunk_id = c.chunk_id
                WHERE s.enabled = 1
                  AND d.is_active = 1
                  AND s.permission_classification NOT IN ('RESTRICTED', 'UNAVAILABLE')
                ORDER BY c.document_id, c.chunk_index
                """
            ).fetchall()

        allowed_acc = set(flt.allowed_access)
        filtered: list[sqlite3.Row] = []
        for r in rows:
            if str(r["access_classification"]) not in allowed_acc:
                continue
            if flt.knowledge_categories and r["knowledge_category"] not in flt.knowledge_categories:
                continue
            if flt.source_ids and r["source_id"] not in flt.source_ids:
                continue
            if flt.side and r["side"] and str(r["side"]).upper() != flt.side.upper():
                continue
            if flt.game_patch and r["game_patch"] and str(r["game_patch"]) != flt.game_patch:
                continue
            if flt.as_of_date and r["date_start"] and str(r["date_start"]) > flt.as_of_date:
                continue
            if flt.date_start and r["date_end"] and str(r["date_end"]) < flt.date_start:
                continue
            if flt.date_end and r["date_start"] and str(r["date_start"]) > flt.date_end:
                continue
            if flt.team_ids and not _json_intersects(r["team_ids_json"], flt.team_ids):
                continue
            if flt.player_ids and not _json_intersects(r["player_ids_json"], flt.player_ids):
                continue
            if flt.agent_ids and not _json_intersects(r["agent_ids_json"], flt.agent_ids):
                continue
            if flt.ability_ids and not _json_intersects(r["ability_ids_json"], flt.ability_ids):
                continue
            if flt.weapon_ids and not _json_intersects(r["weapon_ids_json"], flt.weapon_ids):
                continue
            if flt.map_ids and not _json_intersects(r["map_ids_json"], flt.map_ids):
                continue
            filtered.append(r)
        return filtered

    def _row_to_hit(
        self,
        r: sqlite3.Row,
        *,
        method: str,
        semantic_score: float | None = None,
        keyword_score: float | None = None,
    ) -> RetrievalHit:
        auth = _authority_score(str(r["source_authority"]), str(r["access_classification"]))
        return RetrievalHit(
            chunk_id=str(r["chunk_id"]),
            document_id=str(r["document_id"]),
            source_id=str(r["source_id"]),
            title=str(r["title"]),
            document_type=str(r["document_type"]),
            source_category=r["knowledge_category"],
            content=str(r["content"]),
            structured_facts=json.loads(str(r["structured_facts_json"])),
            evidence_refs=json.loads(str(r["evidence_refs_json"])),
            limitations=json.loads(str(r["limitations_json"])),
            metadata=json.loads(str(r["metadata_json"])),
            retrieval_method=method,
            semantic_score=round(semantic_score, 6) if semantic_score is not None else None,
            keyword_score=round(keyword_score, 6) if keyword_score is not None else None,
            authority_score=auth,
            access_classification=r["access_classification"],
        )

    def keyword_search(
        self,
        query: str,
        *,
        filters: RetrievalFilter | None = None,
        top_k: int = 10,
    ) -> list[RetrievalHit]:
        """Exact Okapi BM25 + entity/exact-identifier boost over filtered active chunks."""
        rows = self.list_active_chunks(filters)
        if not rows or not query.strip():
            return []
        q_tokens = _tokenize_bm25(query)
        if not q_tokens:
            return []

        docs_tokens: list[list[str]] = []
        for r in rows:
            txt = f"{r['title']} {r['heading']} {r['content']}"
            docs_tokens.append(_tokenize_bm25(txt))

        n_docs = len(docs_tokens)
        avgdl = sum(len(d) for d in docs_tokens) / max(1, n_docs)
        df: Counter[str] = Counter()
        for dt in docs_tokens:
            for tok in set(dt):
                df[tok] += 1

        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, sqlite3.Row]] = []
        q_low = query.lower()
        for idx, r in enumerate(rows):
            dt = docs_tokens[idx]
            if not dt:
                continue
            tf = Counter(dt)
            dl = len(dt)
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                freq = tf[qt]
                denom = freq + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
                score += idf * (freq * (k1 + 1.0)) / max(1e-9, denom)
            if q_low in str(r["title"]).lower():
                score += 1.5
            if score > 0.0:
                scored.append((score, r))
        scored.sort(key=lambda x: (-x[0], str(x[1]["chunk_id"])))
        return [
            self._row_to_hit(r, method="keyword_bm25", keyword_score=s) for s, r in scored[:top_k]
        ]

    def semantic_search(
        self,
        query_vector: np.ndarray,
        *,
        embedding_model_id: str,
        filters: RetrievalFilter | None = None,
        top_k: int = 10,
        metric: str = "cosine",
    ) -> list[RetrievalHit]:
        """Exact vector search validating matching model_id and vector dimension."""
        if not self.paths.vectors_path.is_file():
            return []
        rows = self.list_active_chunks(filters)
        if not rows:
            return []
        mat = np.load(self.paths.vectors_path)
        if mat.ndim != 2 or mat.shape[0] == 0:
            return []
        if int(mat.shape[1]) != int(query_vector.shape[0]):
            raise DataValidationError(
                f"Incompatible embedding dimensions: index={mat.shape[1]}, "
                f"query={query_vector.shape[0]}"
            )

        q = query_vector.astype(np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0 and metric == "cosine":
            q = q / q_norm

        scored: list[tuple[float, sqlite3.Row]] = []
        for r in rows:
            vrow = r["vector_row"]
            emod = r["embedding_model_id"]
            if vrow is None or emod != embedding_model_id:
                continue
            vidx = int(vrow)
            if vidx < 0 or vidx >= mat.shape[0]:
                continue
            vec = mat[vidx]
            if metric == "euclidean":
                sim = float(-np.linalg.norm(vec - q))
            else:
                v_norm = float(np.linalg.norm(vec))
                sim = (
                    float(np.dot(vec, q) / v_norm)
                    if (metric == "cosine" and v_norm > 0)
                    else float(np.dot(vec, q))
                )
            scored.append((sim, r))
        scored.sort(key=lambda x: (-x[0], str(x[1]["chunk_id"])))
        return [
            self._row_to_hit(r, method=f"semantic_{metric}", semantic_score=s)
            for s, r in scored[:top_k]
        ]

    def get_evidence(self, evidence_id: str) -> list[EvidenceContract]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.*, s.source_category
                FROM knowledge_evidence e
                JOIN knowledge_sources s ON s.source_id = e.source_id
                WHERE (
                    e.evidence_id = ?
                    OR e.evidence_id LIKE ?
                    OR e.series_id = ?
                    OR e.document_id = ?
                )
                  AND s.enabled = 1
                LIMIT 25
                """,
                (
                    evidence_id,
                    f"%::{evidence_id}",
                    evidence_id.replace("series:", ""),
                    evidence_id,
                ),
            ).fetchall()
        out: list[EvidenceContract] = []
        for r in rows:
            out.append(
                EvidenceContract(
                    evidence_id=str(r["evidence_id"]),
                    document_id=str(r["document_id"]),
                    chunk_id=str(r["chunk_id"]) if r["chunk_id"] else None,
                    source_id=str(r["source_id"]),
                    source_category=r["source_category"],
                    claim_id=str(r["claim_id"]) if r["claim_id"] else None,
                    metric_id=str(r["metric_id"]) if r["metric_id"] else None,
                    dataset_version=str(r["dataset_version"]) if r["dataset_version"] else None,
                    model_version=str(r["model_version"]) if r["model_version"] else None,
                    series_id=str(r["series_id"]) if r["series_id"] else None,
                    game_id=str(r["game_id"]) if r["game_id"] else None,
                    round_id=str(r["round_id"]) if r["round_id"] else None,
                    observation_category=str(r["observation_category"])
                    if r["observation_category"]
                    else None,
                    numerical_facts=json.loads(str(r["numerical_facts_json"])),
                    sample_size=int(r["sample_size"]) if r["sample_size"] is not None else None,
                    coverage=str(r["coverage"]) if r["coverage"] else None,
                    source_authority=str(r["source_authority"]),
                    retrieval_method="direct_evidence_lookup",
                    retrieval_relevance=1.0,
                    known_limitations=json.loads(str(r["limitations_json"])),
                )
            )
        return out

    def record_ingestion_run(self, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO knowledge_ingestion_runs (
                    run_id, source_id, status, documents_processed, documents_skipped,
                    chunks_written, embeddings_written, failed_documents, duration_seconds,
                    manifest_json, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["run_id"],
                    payload["source_id"],
                    payload["status"],
                    int(payload["documents_processed"]),
                    int(payload["documents_skipped"]),
                    int(payload["chunks_written"]),
                    int(payload["embeddings_written"]),
                    int(payload["failed_documents"]),
                    float(payload["duration_seconds"]),
                    json.dumps(payload, sort_keys=True),
                    payload["started_at"],
                    payload["completed_at"],
                ),
            )

    def record_evaluation_run(
        self,
        *,
        mode: str,
        dataset_name: str,
        metrics: dict[str, Any],
        query_count: int,
        duration_seconds: float,
    ) -> str:
        run_id = f"eval_{mode}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO knowledge_evaluation_runs (
                    eval_run_id, mode, dataset_name, metrics_json,
                    query_count, duration_seconds, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    mode,
                    dataset_name,
                    json.dumps(metrics, sort_keys=True),
                    int(query_count),
                    float(duration_seconds),
                    datetime.now(UTC).isoformat(),
                ),
            )
        return run_id

    def record_query_run(self, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO knowledge_query_runs (
                    query_run_id, intent, retrieval_mode, result_count, cited_count,
                    unsupported_flagged, abstained, latency_ms, llm_used, llm_duration_ms,
                    prompt_version, cache_hit, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["query_run_id"],
                    payload["intent"],
                    payload["retrieval_mode"],
                    int(payload["result_count"]),
                    int(payload["cited_count"]),
                    int(payload["unsupported_flagged"]),
                    int(payload["abstained"]),
                    float(payload["latency_ms"]),
                    int(payload["llm_used"]),
                    float(payload["llm_duration_ms"]),
                    payload["prompt_version"],
                    int(payload["cache_hit"]),
                    datetime.now(UTC).isoformat(),
                ),
            )

    def status_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            sources = conn.execute(
                "SELECT source_id, source_category, permission_classification, "
                "indexing_status, enabled FROM knowledge_sources ORDER BY source_id"
            ).fetchall()
            doc_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM knowledge_documents WHERE is_active=1"
                ).fetchone()[0]
            )
            chunk_cnt = int(conn.execute("SELECT COUNT(*) FROM knowledge_chunks").fetchone()[0])
            emb_cnt = int(conn.execute("SELECT COUNT(*) FROM knowledge_embeddings").fetchone()[0])
            ev_cnt = int(conn.execute("SELECT COUNT(*) FROM knowledge_evidence").fetchone()[0])
            idx_row = conn.execute(
                "SELECT * FROM knowledge_index_versions WHERE is_current=1 "
                "ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            runs = conn.execute(
                "SELECT run_id, source_id, status, documents_processed, "
                "chunks_written, duration_seconds "
                "FROM knowledge_ingestion_runs ORDER BY completed_at DESC LIMIT 10"
            ).fetchall()
            q_cnt = int(conn.execute("SELECT COUNT(*) FROM knowledge_query_runs").fetchone()[0])
            e_cnt = int(
                conn.execute("SELECT COUNT(*) FROM knowledge_evaluation_runs").fetchone()[0]
            )
        storage_bytes = (
            self.paths.sqlite_path.stat().st_size if self.paths.sqlite_path.is_file() else 0
        ) + (self.paths.vectors_path.stat().st_size if self.paths.vectors_path.is_file() else 0)
        return {
            "scope": self.paths.scope,
            "sqlite_path": str(self.paths.sqlite_path),
            "vectors_path": str(self.paths.vectors_path),
            "storage_bytes": storage_bytes,
            "registered_sources": len(sources),
            "active_documents": doc_cnt,
            "indexed_chunks": chunk_cnt,
            "embedded_chunks": emb_cnt,
            "evidence_records": ev_cnt,
            "query_runs_logged": q_cnt,
            "evaluation_runs_logged": e_cnt,
            "current_index_version": dict(idx_row) if idx_row else None,
            "sources": [dict(s) for s in sources],
            "recent_ingestion_runs": [dict(r) for r in runs],
        }

    def list_documents(
        self, *, source_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if source_id:
                rows = conn.execute(
                    "SELECT document_id, source_id, document_type, title, access_classification, "
                    "content_checksum, updated_at FROM knowledge_documents "
                    "WHERE is_active=1 AND source_id=? ORDER BY document_id LIMIT ?",
                    (source_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT document_id, source_id, document_type, title, access_classification, "
                    "content_checksum, updated_at FROM knowledge_documents "
                    "WHERE is_active=1 ORDER BY document_id LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def inspect_document(self, document_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            doc = conn.execute(
                "SELECT * FROM knowledge_documents WHERE document_id=?", (document_id,)
            ).fetchone()
            if doc is None:
                raise StorageError(f"Knowledge document not found: {document_id}")
            chunks = conn.execute(
                "SELECT chunk_id, chunk_index, heading, token_count, content_checksum "
                "FROM knowledge_chunks WHERE document_id=? ORDER BY chunk_index",
                (document_id,),
            ).fetchall()
            return {"document": dict(doc), "chunks": [dict(c) for c in chunks]}


def _json_intersects(json_list_str: str, targets: list[str]) -> bool:
    try:
        vals = {str(x).lower() for x in json.loads(json_list_str)}
    except Exception:
        return False
    return any(t.lower() in vals for t in targets)
