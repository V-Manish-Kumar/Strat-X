"""Strict Pydantic contracts for STRAT-X Knowledge Base, Retrieval, and Grounding."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PermissionClassification = Literal[
    "APPROVED_FOR_INDEXING",
    "APPROVED_FOR_LOCAL_RETRIEVAL_ONLY",
    "APPROVED_FOR_EXTERNAL_AI_PROCESSING",
    "RESTRICTED",
    "REQUIRES_PERMISSION_VERIFICATION",
    "UNAVAILABLE",
]

AccessClassification = Literal[
    "PUBLIC_DOMAIN",
    "EDUCATIONAL_DERIVED",
    "INTERNAL_ANALYTICAL",
    "HACKATHON_RESTRICTED_LOCAL_ONLY",
]

SourceCategory = Literal[
    "official_game_knowledge",
    "historical_match_evidence",
    "tactical_analytics",
    "utility_intelligence",
    "operator_intelligence",
    "statistical_analysis",
    "machine_learning_predictions",
    "model_documentation",
    "educational_tactical_knowledge",
]

IndexingStatus = Literal["PENDING", "INDEXED", "PARTIAL", "DISABLED", "BLOCKED", "FAILED"]

RetrievalMode = Literal["keyword", "semantic", "structured", "hybrid", "hybrid_reranked"]


class KnowledgeSourceSpec(BaseModel):
    """Registered knowledge source metadata and explicit governance permissions."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    source_name: str
    source_category: SourceCategory
    description: str
    original_location: str
    source_authority: str
    source_version: str
    publication_date: str | None = None
    retrieval_date: str
    historical_coverage: str
    licensing_restrictions: str
    redistribution_permitted: bool
    embedding_permitted_local: bool
    external_ai_processing_permitted: bool
    permission_classification: PermissionClassification
    access_classification: AccessClassification
    content_checksum: str = ""
    last_indexed_at: datetime | None = None
    indexing_status: IndexingStatus = "PENDING"
    update_policy: str = "idempotent_checksum"
    known_limitations: list[str] = Field(default_factory=list)
    enabled: bool = True


class KnowledgeDocument(BaseModel):
    """Standardized knowledge document separating prose content from structured numerical facts."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    source_id: str
    document_type: str
    title: str
    content: str
    structured_facts: dict[str, Any] = Field(default_factory=dict)
    knowledge_category: SourceCategory
    team_ids: list[str] = Field(default_factory=list)
    player_ids: list[str] = Field(default_factory=list)
    agent_ids: list[str] = Field(default_factory=list)
    ability_ids: list[str] = Field(default_factory=list)
    weapon_ids: list[str] = Field(default_factory=list)
    map_ids: list[str] = Field(default_factory=list)
    side: str | None = None
    round_phase: str | None = None
    series_ids: list[str] = Field(default_factory=list)
    game_ids: list[str] = Field(default_factory=list)
    round_ids: list[str] = Field(default_factory=list)
    date_start: str | None = None
    date_end: str | None = None
    game_patch: str | None = None
    dataset_version: str | None = None
    model_version: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    statistical_coverage: str | None = None
    limitations: list[str] = Field(default_factory=list)
    source_authority: str
    access_classification: AccessClassification
    content_checksum: str = ""
    schema_version: str = "7.0.0"
    created_at: datetime
    updated_at: datetime
    is_active: bool = True


class KnowledgeChunk(BaseModel):
    """Document-aware chunk preserving parent identity, facts, evidence, and limitations."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    source_id: str
    chunk_index: int
    heading: str
    content: str
    token_count: int
    structured_facts: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    access_classification: AccessClassification
    content_checksum: str


class EvidenceContract(BaseModel):
    """Traceable retrieval evidence record attached to every grounded claim."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    document_id: str
    chunk_id: str | None = None
    source_id: str
    source_category: SourceCategory
    claim_id: str | None = None
    metric_id: str | None = None
    dataset_version: str | None = None
    model_version: str | None = None
    series_id: str | None = None
    game_id: str | None = None
    round_id: str | None = None
    event_references: list[str] = Field(default_factory=list)
    historical_date_range: str | None = None
    calculation_methodology: str | None = None
    observation_category: str | None = None
    numerical_facts: dict[str, Any] = Field(default_factory=dict)
    sample_size: int | None = None
    coverage: str | None = None
    source_authority: str
    retrieval_method: str
    retrieval_relevance: float = 0.0
    known_limitations: list[str] = Field(default_factory=list)


def _default_allowed_access() -> list[AccessClassification]:
    return [
        "PUBLIC_DOMAIN",
        "EDUCATIONAL_DERIVED",
        "INTERNAL_ANALYTICAL",
        "HACKATHON_RESTRICTED_LOCAL_ONLY",
    ]


class RetrievalFilter(BaseModel):
    """Unified metadata and governance filter applied across vector, keyword, and structured."""

    model_config = ConfigDict(extra="forbid")

    knowledge_categories: list[SourceCategory] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    team_ids: list[str] = Field(default_factory=list)
    player_ids: list[str] = Field(default_factory=list)
    agent_ids: list[str] = Field(default_factory=list)
    ability_ids: list[str] = Field(default_factory=list)
    weapon_ids: list[str] = Field(default_factory=list)
    map_ids: list[str] = Field(default_factory=list)
    side: str | None = None
    round_phase: str | None = None
    as_of_date: str | None = None
    date_start: str | None = None
    date_end: str | None = None
    game_patch: str | None = None
    dataset_version: str | None = None
    model_version: str | None = None
    source_authority: str | None = None
    observation_category: str | None = None
    allowed_access: list[AccessClassification] = Field(default_factory=_default_allowed_access)


class EntityCandidate(BaseModel):
    """Single resolved entity match with confidence and canonical identifier."""

    model_config = ConfigDict(extra="forbid")

    entity_type: Literal["team", "player", "agent", "ability", "weapon", "map", "metric", "task"]
    canonical_id: str
    canonical_name: str
    matched_text: str
    ambiguous: bool = False
    candidates: list[dict[str, str]] = Field(default_factory=list)


class ParsedQuery(BaseModel):
    """Deterministic query understanding & entity resolution output."""

    model_config = ConfigDict(extra="forbid")

    raw_query: str
    intent: str
    resolved_entities: list[EntityCandidate] = Field(default_factory=list)
    filters: RetrievalFilter = Field(default_factory=RetrievalFilter)
    sub_queries: list[str] = Field(default_factory=list)
    unsupported_reason: str | None = None
    ambiguity_warnings: list[str] = Field(default_factory=list)
    injection_flags: list[str] = Field(default_factory=list)


class RetrievalHit(BaseModel):
    """Single ranked retrieval hit with separated relevance and authority metadata."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    source_id: str
    title: str
    document_type: str
    source_category: SourceCategory
    content: str
    structured_facts: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    retrieval_method: str
    semantic_score: float | None = None
    keyword_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    authority_score: float = 0.0
    access_classification: AccessClassification = "INTERNAL_ANALYTICAL"


class GroundedContext(BaseModel):
    """Token-budgeted, deduplicated context assembled for answer generation."""

    model_config = ConfigDict(extra="forbid")

    query: str
    parsed_query: ParsedQuery
    hits: list[RetrievalHit] = Field(default_factory=list)
    structured_results: list[dict[str, Any]] = Field(default_factory=list)
    evidence_contracts: list[EvidenceContract] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    conflicting_notes: list[str] = Field(default_factory=list)
    context_text: str = ""
    token_estimate: int = 0
    token_budget: int = 3000
    external_ai_permitted: bool = False
    injection_warnings: list[str] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0


class CitationReference(BaseModel):
    """Verified citation linking an answer claim to retrieved source/evidence."""

    model_config = ConfigDict(extra="forbid")

    citation_id: str
    source_id: str
    document_id: str
    chunk_id: str | None = None
    title: str
    evidence_refs: list[str] = Field(default_factory=list)
    verified: bool = False
    verification_note: str = ""


class GroundedAnswer(BaseModel):
    """Single-stage RAG answer response with explicit claims, citations, and abstentions."""

    model_config = ConfigDict(extra="forbid")

    query: str
    intent: str
    status: Literal[
        "ANSWERED_WITH_EVIDENCE",
        "QUALIFIED_PARTIAL_ANSWER",
        "ABSTAINED_UNSUPPORTED",
        "ABSTAINED_INSUFFICIENT_EVIDENCE",
        "BLOCKED_SECURITY_OR_PERMISSION",
    ]
    answer_text: str
    observed_facts: list[str] = Field(default_factory=list)
    interpretations: list[str] = Field(default_factory=list)
    predictions: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[CitationReference] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unsupported_claims_detected: list[str] = Field(default_factory=list)
    numerical_checks_passed: bool = True
    numerical_check_details: list[str] = Field(default_factory=list)
    provider_name: str = "deterministic_extractive"
    model_name: str = "none"
    prompt_version: str = "7.0.0"
    llm_duration_ms: float = 0.0
    total_latency_ms: float = 0.0
