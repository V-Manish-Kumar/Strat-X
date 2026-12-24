"""SQLAlchemy 2.0 ORM tables for Phase 7 Knowledge Base, Vectors, Evidence, and Observability."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from stratx.database.models import Base


class KnowledgeSourceORM(Base):
    """Registered knowledge source with governance permissions and indexing status."""

    __tablename__ = "knowledge_sources"

    source_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    source_name: Mapped[str] = mapped_column(String(256), nullable=False)
    source_category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    original_location: Mapped[str] = mapped_column(Text, nullable=False)
    source_authority: Mapped[str] = mapped_column(String(128), nullable=False)
    source_version: Mapped[str] = mapped_column(String(64), nullable=False)
    publication_date: Mapped[str | None] = mapped_column(String(64))
    retrieval_date: Mapped[str] = mapped_column(String(64), nullable=False)
    historical_coverage: Mapped[str] = mapped_column(Text, nullable=False)
    licensing_restrictions: Mapped[str] = mapped_column(Text, nullable=False)
    redistribution_permitted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    embedding_permitted_local: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    external_ai_processing_permitted: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    permission_classification: Mapped[str] = mapped_column(String(64), nullable=False)
    access_classification: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    content_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    last_indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    indexing_status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")
    update_policy: Mapped[str] = mapped_column(String(64), nullable=False)
    limitations_json: Mapped[str] = mapped_column(Text, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)


class KnowledgeDocumentORM(Base):
    """Normalized knowledge document preserving prose content separately from structured facts."""

    __tablename__ = "knowledge_documents"
    __table_args__ = (
        Index("ix_knowledge_docs_source_active", "source_id", "is_active"),
        Index("ix_knowledge_docs_category", "knowledge_category"),
    )

    document_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    source_id: Mapped[str] = mapped_column(
        String(96), ForeignKey("knowledge_sources.source_id"), nullable=False, index=True
    )
    document_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    structured_facts_json: Mapped[str] = mapped_column(Text, nullable=False)
    knowledge_category: Mapped[str] = mapped_column(String(64), nullable=False)
    team_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    player_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    agent_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    ability_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    weapon_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    map_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    side: Mapped[str | None] = mapped_column(String(16), index=True)
    round_phase: Mapped[str | None] = mapped_column(String(32))
    series_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    game_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    round_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    date_start: Mapped[str | None] = mapped_column(String(64), index=True)
    date_end: Mapped[str | None] = mapped_column(String(64), index=True)
    game_patch: Mapped[str | None] = mapped_column(String(32), index=True)
    dataset_version: Mapped[str | None] = mapped_column(String(64))
    model_version: Mapped[str | None] = mapped_column(String(64))
    evidence_refs_json: Mapped[str] = mapped_column(Text, nullable=False)
    statistical_coverage: Mapped[str | None] = mapped_column(Text)
    limitations_json: Mapped[str] = mapped_column(Text, nullable=False)
    source_authority: Mapped[str] = mapped_column(String(128), nullable=False)
    access_classification: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    content_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)


class KnowledgeChunkORM(Base):
    """Document-aware text and fact chunk indexed for keyword and vector search."""

    __tablename__ = "knowledge_chunks"
    __table_args__ = (Index("ix_knowledge_chunks_doc_pos", "document_id", "chunk_index"),)

    chunk_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("knowledge_documents.document_id"), nullable=False, index=True
    )
    source_id: Mapped[str] = mapped_column(
        String(96), ForeignKey("knowledge_sources.source_id"), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    heading: Mapped[str] = mapped_column(String(256), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    structured_facts_json: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_refs_json: Mapped[str] = mapped_column(Text, nullable=False)
    limitations_json: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False)
    access_classification: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    content_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class KnowledgeEmbeddingORM(Base):
    """Dense vector embedding aligned with chunk checksum and model version."""

    __tablename__ = "knowledge_embeddings"

    chunk_id: Mapped[str] = mapped_column(
        String(160), ForeignKey("knowledge_chunks.chunk_id"), primary_key=True
    )
    embedding_model_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    embedding_model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding_json: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False)
    content_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class KnowledgeEvidenceORM(Base):
    """Normalized retrieval evidence records anchored to source claims and series/games."""

    __tablename__ = "knowledge_evidence"

    evidence_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("knowledge_documents.document_id"), nullable=False, index=True
    )
    chunk_id: Mapped[str | None] = mapped_column(
        String(160), ForeignKey("knowledge_chunks.chunk_id"), nullable=True
    )
    source_id: Mapped[str] = mapped_column(
        String(96), ForeignKey("knowledge_sources.source_id"), nullable=False, index=True
    )
    claim_id: Mapped[str | None] = mapped_column(String(128))
    metric_id: Mapped[str | None] = mapped_column(String(128))
    dataset_version: Mapped[str | None] = mapped_column(String(64))
    model_version: Mapped[str | None] = mapped_column(String(64))
    series_id: Mapped[str | None] = mapped_column(String(64), index=True)
    game_id: Mapped[str | None] = mapped_column(String(64))
    round_id: Mapped[str | None] = mapped_column(String(96))
    observation_category: Mapped[str | None] = mapped_column(String(64))
    numerical_facts_json: Mapped[str] = mapped_column(Text, nullable=False)
    sample_size: Mapped[int | None] = mapped_column(Integer)
    coverage: Mapped[str | None] = mapped_column(Text)
    source_authority: Mapped[str] = mapped_column(String(128), nullable=False)
    limitations_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class KnowledgeIngestionRunORM(Base):
    """Audit log of idempotent knowledge ingestion runs."""

    __tablename__ = "knowledge_ingestion_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_id: Mapped[str] = mapped_column(String(96), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    documents_processed: Mapped[int] = mapped_column(Integer, nullable=False)
    documents_skipped: Mapped[int] = mapped_column(Integer, nullable=False)
    chunks_written: Mapped[int] = mapped_column(Integer, nullable=False)
    embeddings_written: Mapped[int] = mapped_column(Integer, nullable=False)
    failed_documents: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    manifest_json: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class KnowledgeIndexVersionORM(Base):
    """Index version snapshots tracking embedding dimension, count, and storage size."""

    __tablename__ = "knowledge_index_versions"

    index_version_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    embedding_model_id: Mapped[str] = mapped_column(String(128), nullable=False)
    embedding_model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    document_count: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False)
    content_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    storage_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class KnowledgeEvaluationRunORM(Base):
    """Measured retrieval and grounding quality evaluation runs."""

    __tablename__ = "knowledge_evaluation_runs"

    eval_run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    mode: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    dataset_name: Mapped[str] = mapped_column(String(128), nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    query_count: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class KnowledgeQueryRunORM(Base):
    """Redacted observability metrics for retrieval and answer runs (no sensitive payloads)."""

    __tablename__ = "knowledge_query_runs"

    query_run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    intent: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    retrieval_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    result_count: Mapped[int] = mapped_column(Integer, nullable=False)
    cited_count: Mapped[int] = mapped_column(Integer, nullable=False)
    unsupported_flagged: Mapped[int] = mapped_column(Integer, nullable=False)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    llm_used: Mapped[bool] = mapped_column(Boolean, nullable=False)
    llm_duration_ms: Mapped[float] = mapped_column(Float, nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(32), nullable=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
