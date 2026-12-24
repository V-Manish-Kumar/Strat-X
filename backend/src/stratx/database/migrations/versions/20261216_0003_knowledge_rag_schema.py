"""Add Phase 7 knowledge sources, documents, chunks, embeddings (pgvector), and audit tables.

Revision ID: 20261216_0003
Revises: 20261215_0002
Create Date: 2026-12-16
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261216_0003"
down_revision: str | Sequence[str] | None = "20261215_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _is_postgresql() -> bool:
    bind = op.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if _is_postgresql():
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "knowledge_sources",
        sa.Column("source_id", sa.String(length=96), primary_key=True),
        sa.Column("source_name", sa.String(length=256), nullable=False),
        sa.Column("source_category", sa.String(length=64), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("original_location", sa.Text(), nullable=False),
        sa.Column("source_authority", sa.String(length=128), nullable=False),
        sa.Column("source_version", sa.String(length=64), nullable=False),
        sa.Column("publication_date", sa.String(length=64), nullable=True),
        sa.Column("retrieval_date", sa.String(length=64), nullable=False),
        sa.Column("historical_coverage", sa.Text(), nullable=False),
        sa.Column("licensing_restrictions", sa.Text(), nullable=False),
        sa.Column("redistribution_permitted", sa.Boolean(), nullable=False),
        sa.Column("embedding_permitted_local", sa.Boolean(), nullable=False),
        sa.Column("external_ai_processing_permitted", sa.Boolean(), nullable=False),
        sa.Column("permission_classification", sa.String(length=64), nullable=False),
        sa.Column("access_classification", sa.String(length=64), nullable=False),
        sa.Column("content_checksum", sa.String(length=64), nullable=False),
        sa.Column("last_indexed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("indexing_status", sa.String(length=32), nullable=False),
        sa.Column("update_policy", sa.String(length=64), nullable=False),
        sa.Column("limitations_json", sa.Text(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
    )
    op.create_index("ix_knowledge_sources_category", "knowledge_sources", ["source_category"])
    op.create_index("ix_knowledge_sources_access", "knowledge_sources", ["access_classification"])

    op.create_table(
        "knowledge_documents",
        sa.Column("document_id", sa.String(length=128), primary_key=True),
        sa.Column(
            "source_id",
            sa.String(length=96),
            sa.ForeignKey("knowledge_sources.source_id"),
            nullable=False,
        ),
        sa.Column("document_type", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("structured_facts_json", sa.Text(), nullable=False),
        sa.Column("knowledge_category", sa.String(length=64), nullable=False),
        sa.Column("team_ids_json", sa.Text(), nullable=False),
        sa.Column("player_ids_json", sa.Text(), nullable=False),
        sa.Column("agent_ids_json", sa.Text(), nullable=False),
        sa.Column("ability_ids_json", sa.Text(), nullable=False),
        sa.Column("weapon_ids_json", sa.Text(), nullable=False),
        sa.Column("map_ids_json", sa.Text(), nullable=False),
        sa.Column("side", sa.String(length=16), nullable=True),
        sa.Column("round_phase", sa.String(length=32), nullable=True),
        sa.Column("series_ids_json", sa.Text(), nullable=False),
        sa.Column("game_ids_json", sa.Text(), nullable=False),
        sa.Column("round_ids_json", sa.Text(), nullable=False),
        sa.Column("date_start", sa.String(length=64), nullable=True),
        sa.Column("date_end", sa.String(length=64), nullable=True),
        sa.Column("game_patch", sa.String(length=32), nullable=True),
        sa.Column("dataset_version", sa.String(length=64), nullable=True),
        sa.Column("model_version", sa.String(length=64), nullable=True),
        sa.Column("evidence_refs_json", sa.Text(), nullable=False),
        sa.Column("statistical_coverage", sa.Text(), nullable=True),
        sa.Column("limitations_json", sa.Text(), nullable=False),
        sa.Column("source_authority", sa.String(length=128), nullable=False),
        sa.Column("access_classification", sa.String(length=64), nullable=False),
        sa.Column("content_checksum", sa.String(length=64), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
    )
    op.create_index(
        "ix_knowledge_docs_source_active", "knowledge_documents", ["source_id", "is_active"]
    )
    op.create_index("ix_knowledge_docs_category", "knowledge_documents", ["knowledge_category"])
    op.create_index("ix_knowledge_docs_type", "knowledge_documents", ["document_type"])
    op.create_index("ix_knowledge_docs_patch", "knowledge_documents", ["game_patch"])

    op.create_table(
        "knowledge_chunks",
        sa.Column("chunk_id", sa.String(length=160), primary_key=True),
        sa.Column(
            "document_id",
            sa.String(length=128),
            sa.ForeignKey("knowledge_documents.document_id"),
            nullable=False,
        ),
        sa.Column(
            "source_id",
            sa.String(length=96),
            sa.ForeignKey("knowledge_sources.source_id"),
            nullable=False,
        ),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("heading", sa.String(length=256), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("structured_facts_json", sa.Text(), nullable=False),
        sa.Column("evidence_refs_json", sa.Text(), nullable=False),
        sa.Column("limitations_json", sa.Text(), nullable=False),
        sa.Column("metadata_json", sa.Text(), nullable=False),
        sa.Column("access_classification", sa.String(length=64), nullable=False),
        sa.Column("content_checksum", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_knowledge_chunks_doc_pos", "knowledge_chunks", ["document_id", "chunk_index"]
    )
    op.create_index("ix_knowledge_chunks_source", "knowledge_chunks", ["source_id"])
    if _is_postgresql():
        op.execute(
            "ALTER TABLE knowledge_chunks ADD COLUMN search_tsv tsvector "
            "GENERATED ALWAYS AS (to_tsvector('english', "
            "coalesce(heading, '') || ' ' || content)) STORED"
        )
        op.execute(
            "CREATE INDEX ix_knowledge_chunks_tsv ON knowledge_chunks USING GIN (search_tsv)"
        )

    op.create_table(
        "knowledge_embeddings",
        sa.Column(
            "chunk_id",
            sa.String(length=160),
            sa.ForeignKey("knowledge_chunks.chunk_id"),
            primary_key=True,
        ),
        sa.Column("embedding_model_id", sa.String(length=128), nullable=False),
        sa.Column("embedding_model_version", sa.String(length=64), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("embedding_json", sa.Text(), nullable=False),
        sa.Column("metadata_json", sa.Text(), nullable=False),
        sa.Column("content_checksum", sa.String(length=64), nullable=False),
        sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_knowledge_embeddings_model", "knowledge_embeddings", ["embedding_model_id"])
    if _is_postgresql():
        op.execute("ALTER TABLE knowledge_embeddings ADD COLUMN embedding_vector vector(384)")

    op.create_table(
        "knowledge_evidence",
        sa.Column("evidence_id", sa.String(length=128), primary_key=True),
        sa.Column(
            "document_id",
            sa.String(length=128),
            sa.ForeignKey("knowledge_documents.document_id"),
            nullable=False,
        ),
        sa.Column(
            "chunk_id",
            sa.String(length=160),
            sa.ForeignKey("knowledge_chunks.chunk_id"),
            nullable=True,
        ),
        sa.Column(
            "source_id",
            sa.String(length=96),
            sa.ForeignKey("knowledge_sources.source_id"),
            nullable=False,
        ),
        sa.Column("claim_id", sa.String(length=128), nullable=True),
        sa.Column("metric_id", sa.String(length=128), nullable=True),
        sa.Column("dataset_version", sa.String(length=64), nullable=True),
        sa.Column("model_version", sa.String(length=64), nullable=True),
        sa.Column("series_id", sa.String(length=64), nullable=True),
        sa.Column("game_id", sa.String(length=64), nullable=True),
        sa.Column("round_id", sa.String(length=96), nullable=True),
        sa.Column("observation_category", sa.String(length=64), nullable=True),
        sa.Column("numerical_facts_json", sa.Text(), nullable=False),
        sa.Column("sample_size", sa.Integer(), nullable=True),
        sa.Column("coverage", sa.Text(), nullable=True),
        sa.Column("source_authority", sa.String(length=128), nullable=False),
        sa.Column("limitations_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_knowledge_evidence_doc", "knowledge_evidence", ["document_id"])
    op.create_index("ix_knowledge_evidence_series", "knowledge_evidence", ["series_id"])

    op.create_table(
        "knowledge_ingestion_runs",
        sa.Column("run_id", sa.String(length=64), primary_key=True),
        sa.Column("source_id", sa.String(length=96), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("documents_processed", sa.Integer(), nullable=False),
        sa.Column("documents_skipped", sa.Integer(), nullable=False),
        sa.Column("chunks_written", sa.Integer(), nullable=False),
        sa.Column("embeddings_written", sa.Integer(), nullable=False),
        sa.Column("failed_documents", sa.Integer(), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("manifest_json", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "knowledge_index_versions",
        sa.Column("index_version_id", sa.String(length=64), primary_key=True),
        sa.Column("embedding_model_id", sa.String(length=128), nullable=False),
        sa.Column("embedding_model_version", sa.String(length=64), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("document_count", sa.Integer(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("content_checksum", sa.String(length=64), nullable=False),
        sa.Column("storage_bytes", sa.Integer(), nullable=False),
        sa.Column("is_current", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "knowledge_evaluation_runs",
        sa.Column("eval_run_id", sa.String(length=64), primary_key=True),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column("dataset_name", sa.String(length=128), nullable=False),
        sa.Column("metrics_json", sa.Text(), nullable=False),
        sa.Column("query_count", sa.Integer(), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "knowledge_query_runs",
        sa.Column("query_run_id", sa.String(length=64), primary_key=True),
        sa.Column("intent", sa.String(length=64), nullable=False),
        sa.Column("retrieval_mode", sa.String(length=32), nullable=False),
        sa.Column("result_count", sa.Integer(), nullable=False),
        sa.Column("cited_count", sa.Integer(), nullable=False),
        sa.Column("unsupported_flagged", sa.Integer(), nullable=False),
        sa.Column("abstained", sa.Boolean(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("llm_used", sa.Boolean(), nullable=False),
        sa.Column("llm_duration_ms", sa.Float(), nullable=False),
        sa.Column("prompt_version", sa.String(length=32), nullable=False),
        sa.Column("cache_hit", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("knowledge_query_runs")
    op.drop_table("knowledge_evaluation_runs")
    op.drop_table("knowledge_index_versions")
    op.drop_table("knowledge_ingestion_runs")
    op.drop_table("knowledge_evidence")
    op.drop_table("knowledge_embeddings")
    op.drop_table("knowledge_chunks")
    op.drop_table("knowledge_documents")
    op.drop_table("knowledge_sources")
