"""Centralized knowledge source registry and Task 1 knowledge readiness assessment."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from typing import Any

from stratx.core.config import Settings
from stratx.knowledge.config import resolve_knowledge_paths
from stratx.knowledge.schemas import KnowledgeSourceSpec
from stratx.ml.corpus_service import CorpusMLService
from stratx.storage.analytical import resolve_analytical_paths


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_default_sources(settings: Settings) -> list[KnowledgeSourceSpec]:
    """Discover all candidate knowledge sources with explicit governance classifications."""
    now_iso = datetime.now(UTC).isoformat()
    analytical = resolve_analytical_paths(settings)
    has_stl = analytical.duckdb_path.is_file()
    commit_sha = "af2355877299e99b27e247951415e6fb5a40fc82" if has_stl else "unavailable"
    coverage_stl = (
        "817 valid series / 1,983 games / 40,595 rounds (2025-01-17 to 2026-09-03)"
        if has_stl
        else "Local GRID_STL_OFFICIAL analytical corpus not found."
    )
    stl_perm = "APPROVED_FOR_LOCAL_RETRIEVAL_ONLY" if has_stl else "UNAVAILABLE"

    model_cards = CorpusMLService(settings).registry.list_cards() if has_stl else []
    approved_models = [c for c in model_cards if c.lifecycle_state == "APPROVED_FOR_INFERENCE"]
    model_docs_dir = settings.project_root / "docs" / "MODEL_CARDS"
    has_model_cards = model_docs_dir.is_dir() and any(model_docs_dir.glob("*.md"))

    sources: list[KnowledgeSourceSpec] = [
        KnowledgeSourceSpec(
            source_id="domain_valorant",
            source_name="STRAT-X Verified VALORANT Domain & Tactical Fundamentals",
            source_category="official_game_knowledge",
            description=(
                "Verified game mechanics, economy rules, 29-agent/111-ability catalog, "
                "51-weapon metadata, 13-map inventory, metric definitions, and general "
                "coaching tactical concepts clearly separated from raw GRID matches."
            ),
            original_location=(
                "stratx.intelligence.{utility.ability_registry,operator.weapon_registry} "
                "+ docs/METRIC_DEFINITIONS.md"
            ),
            source_authority="STRAT-X Verified Domain Registry v5.0 / v7.0",
            source_version="7.0.0",
            retrieval_date=now_iso,
            historical_coverage="Current supported competitive ruleset & 29-agent registry",
            licensing_restrictions=(
                "Derived factual game metadata and internal definitions; no copyrighted "
                "third-party guides copied."
            ),
            redistribution_permitted=True,
            embedding_permitted_local=True,
            external_ai_processing_permitted=True,
            permission_classification="APPROVED_FOR_EXTERNAL_AI_PROCESSING",
            access_classification="EDUCATIONAL_DERIVED",
            content_checksum=_sha256_text("domain_valorant:7.0.0"),
            known_limitations=[
                "Distinguishes verified game rules from general tactical interpretations.",
                "STL datasets omit named A/B/C site callout polygons.",
            ],
        ),
        KnowledgeSourceSpec(
            source_id="grid_historical",
            source_name="GRID_STL_OFFICIAL Historical Series, Team & Player Summaries",
            source_category="historical_match_evidence",
            description=(
                "Structured series, team, map, and player-level historical match summaries "
                "from verified DuckDB/Parquet tables (excluding raw 1.4M event vectors)."
            ),
            original_location=str(analytical.duckdb_path),
            source_authority=f"GRID_STL_OFFICIAL ({commit_sha[:12]})",
            source_version=commit_sha,
            retrieval_date=now_iso,
            historical_coverage=coverage_stl,
            licensing_restrictions=(
                "HACKATHON_ONLY_GRID_STL_OFFICIAL: Local training, evaluation, and "
                "local RAG retrieval only; zero external LLM upload or redistribution."
            ),
            redistribution_permitted=False,
            embedding_permitted_local=has_stl,
            external_ai_processing_permitted=False,
            permission_classification=stl_perm,  # type: ignore[arg-type]
            access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
            content_checksum=_sha256_text(f"grid_historical:{commit_sha}:{has_stl}"),
            known_limitations=[
                "40 invalid-session series quarantined cleanly out of 857 cataloged.",
                "External embedding and external LLM API transmission strictly prohibited.",
            ],
            enabled=has_stl,
        ),
        KnowledgeSourceSpec(
            source_id="tactical_scouting",
            source_name="Phase 4 Tactical Scouting Summaries & Statistical Weaknesses",
            source_category="tactical_analytics",
            description=(
                "Deterministic CorpusTacticalEngine team attack/defence, opening duel, "
                "economy, post-plant, and DEFF/BH-FDR statistical findings."
            ),
            original_location="stratx.intelligence.tactical.{corpus_engine,corpus_patterns}",
            source_authority="CorpusTacticalEngine v4.3 (DEFF-adjusted)",
            source_version=commit_sha,
            retrieval_date=now_iso,
            historical_coverage=coverage_stl,
            licensing_restrictions=(
                "Derived from GRID_STL_OFFICIAL; local retrieval and local embeddings only."
            ),
            redistribution_permitted=False,
            embedding_permitted_local=has_stl,
            external_ai_processing_permitted=False,
            permission_classification=stl_perm,  # type: ignore[arg-type]
            access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
            content_checksum=_sha256_text(f"tactical_scouting:{commit_sha}:{has_stl}"),
            known_limitations=[
                "Site preferences, continuous rotations, and map control fail closed.",
                "FDR screens indicate statistical association, not causal proof.",
            ],
            enabled=has_stl,
        ),
        KnowledgeSourceSpec(
            source_id="utility_intelligence",
            source_name="Phase 5 Utility Intelligence & Cast-Origin Placement Library",
            source_category="utility_intelligence",
            description=(
                "CorpusUtilityEngine usage, timing, verified activation_origin 500cm x 15s "
                "placement clusters, recurring sequences, and outcome associations."
            ),
            original_location="stratx.intelligence.utility.corpus_utility",
            source_authority="CorpusUtilityEngine v5.0 (GRID_STL_OFFICIAL)",
            source_version=commit_sha,
            retrieval_date=now_iso,
            historical_coverage="1,450,242 ability casts across 817 analytical series"
            if has_stl
            else "Unavailable",
            licensing_restrictions=(
                "Derived from GRID_STL_OFFICIAL; local retrieval and local embeddings only."
            ),
            redistribution_permitted=False,
            embedding_permitted_local=has_stl,
            external_ai_processing_permitted=False,
            permission_classification=stl_perm,  # type: ignore[arg-type]
            access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
            content_checksum=_sha256_text(f"utility_intelligence:{commit_sha}:{has_stl}"),
            known_limitations=[
                "Records caster activation_origin only; 0 confirmed projectile landing coords.",
                "190,304 ability casts exhibit 1 Hz timestamp quantization.",
            ],
            enabled=has_stl,
        ),
        KnowledgeSourceSpec(
            source_id="operator_intelligence",
            source_name="Phase 5 Operator Profiler & Cross-Engine Interactions",
            source_category="operator_intelligence",
            description=(
                "CorpusOperatorEngine freeze-time POSSESSION vs KILL/DAMAGE metrics, "
                "opening duels, economy tiers, and Utility x Operator temporal interactions."
            ),
            original_location="stratx.intelligence.operator.corpus_operator + interactions",
            source_authority="CorpusOperatorEngine v5.0 (GRID_STL_OFFICIAL)",
            source_version=commit_sha,
            retrieval_date=now_iso,
            historical_coverage="28,703 Operator rows across 817 analytical series"
            if has_stl
            else "Unavailable",
            licensing_restrictions=(
                "Derived from GRID_STL_OFFICIAL; local retrieval and local embeddings only."
            ),
            redistribution_permitted=False,
            embedding_permitted_local=has_stl,
            external_ai_processing_permitted=False,
            permission_classification=stl_perm,  # type: ignore[arg-type]
            access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
            content_checksum=_sha256_text(f"operator_intelligence:{commit_sha}:{has_stl}"),
            known_limitations=[
                "0 FIRE/PURCHASE/EQUIP rows and 0 kill/damage coordinates exist in STL.",
                "Interactions reflect TEMPORAL_ROUND_ASSOCIATION_NOT_EFFECT only.",
            ],
            enabled=has_stl,
        ),
        KnowledgeSourceSpec(
            source_id="ml_intelligence",
            source_name="Phase 6 ML Task Specs, Model Cards & Evaluation Reports",
            source_category="machine_learning_predictions",
            description=(
                "Formal prediction task boundaries, approved Model Cards, evaluation "
                "metrics, drift checks, and feature schemas with live inference tool hooks."
            ),
            original_location="docs/MODEL_CARDS/ + stratx.ml.config + corpus_registry",
            source_authority=f"STRAT-X ML Registry ({len(approved_models)} approved models)",
            source_version="6.0.0",
            retrieval_date=now_iso,
            historical_coverage=(
                f"{len(model_cards)} registered STL models ({len(approved_models)} approved)"
            ),
            licensing_restrictions=(
                "Model card documentation & task boundaries are internal analytical; raw "
                "prediction calls inherit GRID_STL_OFFICIAL local-only restrictions."
            ),
            redistribution_permitted=False,
            embedding_permitted_local=has_model_cards or has_stl,
            external_ai_processing_permitted=False,
            permission_classification=(
                "APPROVED_FOR_LOCAL_RETRIEVAL_ONLY"
                if (has_model_cards or has_stl)
                else "APPROVED_FOR_INDEXING"
            ),
            access_classification="INTERNAL_ANALYTICAL",
            content_checksum=_sha256_text(
                f"ml_intelligence:{len(model_cards)}:{len(approved_models)}"
            ),
            known_limitations=[
                "Experimental/unapproved models are never served as approved predictions.",
                "Live round predictions invoke inference service rather than static caches.",
            ],
        ),
        KnowledgeSourceSpec(
            source_id="grid_live_api_download",
            source_name="Live GRID File Download Raw Event Streams",
            source_category="historical_match_evidence",
            description="External authenticated GRID File Download API endpoint (https://api.grid.gg).",
            original_location="https://api.grid.gg",
            source_authority="GRID Esports Open Access API",
            source_version="unavailable",
            retrieval_date=now_iso,
            historical_coverage="Unavailable (HTTP 403 Forbidden on file_download.list_files)",
            licensing_restrictions="External raw redistribution and AI upload rights unverified.",
            redistribution_permitted=False,
            embedding_permitted_local=False,
            external_ai_processing_permitted=False,
            permission_classification="RESTRICTED",
            access_classification="HACKATHON_RESTRICTED_LOCAL_ONLY",
            content_checksum=_sha256_text("grid_live_api_download:403"),
            indexing_status="BLOCKED",
            known_limitations=[
                "PROB-006: Live File Download returns HTTP 403 Forbidden on current key.",
                "PROB-007: External embedding/LLM processing prohibited.",
            ],
            enabled=False,
        ),
    ]
    return sources


def assess_knowledge_readiness(settings: Settings) -> dict[str, Any]:
    """Execute Task 1 audit across all candidate knowledge sources and infrastructure."""
    sources = build_default_sources(settings)
    paths = resolve_knowledge_paths(settings)
    analytical = resolve_analytical_paths(settings)
    by_perm: dict[str, int] = {}
    for src in sources:
        by_perm[src.permission_classification] = by_perm.get(src.permission_classification, 0) + 1

    from stratx.database.session import check_database_status
    from stratx.knowledge.generation.provider import describe_llm_configuration

    db_status = check_database_status(settings)
    llm_info = describe_llm_configuration(settings)
    llm_configured = bool(llm_info["configured"])
    llm_label = (
        f"{llm_info['primary_provider']} (chain: {' -> '.join(llm_info['fallback_chain'])})"
        if llm_configured
        else "none (deterministic extractive fallback)"
    )

    # The capability registry must reflect the actual index, without creating a
    # store (or migrating its tables) on a readiness probe.
    active_documents = 0
    if paths.sqlite_path.is_file():
        try:
            uri = paths.sqlite_path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=0.25)) as db:
                active_documents = int(
                    db.execute(
                        "SELECT COUNT(*) FROM knowledge_documents WHERE is_active=1"
                    ).fetchone()[0]
                )
        except sqlite3.Error:
            # An unreadable or uninitialized index cannot serve retrieval.
            active_documents = 0
    return {
        "active_documents": active_documents,
        "assessed_at": datetime.now(UTC).isoformat(),
        "scope": paths.scope,
        "knowledge_dir": str(paths.base_dir),
        "duckdb_corpus_available": analytical.duckdb_path.is_file(),
        "postgres_status": db_status.as_dict(),
        "local_embedding_primary": "BAAI/bge-small-en-v1.5",
        "llm_provider_configured": llm_configured,
        "llm_provider_name": llm_label,
        "llm_configuration": llm_info,
        "external_ai_allowed_sources": [
            s.source_id for s in sources if s.external_ai_processing_permitted
        ],
        "local_only_restricted_sources": [
            s.source_id
            for s in sources
            if s.embedding_permitted_local and not s.external_ai_processing_permitted
        ],
        "blocked_or_unavailable_sources": [
            s.source_id
            for s in sources
            if s.permission_classification in {"RESTRICTED", "UNAVAILABLE"}
        ],
        "permission_summary": by_perm,
        "sources": [s.model_dump(mode="json") for s in sources],
        "governance_note": (
            "GRID_STL_OFFICIAL sources permit local CPU indexing & retrieval ONLY; external "
            "embedding APIs and external LLM uploads are strictly blocked for restricted docs."
        ),
    }


def save_source_overrides(settings: Settings, overrides: dict[str, dict[str, Any]]) -> None:
    """Persist enable/disable state for registered knowledge sources locally."""
    paths = resolve_knowledge_paths(settings)
    paths.base_dir.mkdir(parents=True, exist_ok=True)
    override_file = paths.base_dir / "source_overrides.json"
    override_file.write_text(json.dumps(overrides, indent=2, sort_keys=True), encoding="utf-8")


def load_source_overrides(settings: Settings) -> dict[str, dict[str, Any]]:
    """Read local source enable/disable overrides."""
    paths = resolve_knowledge_paths(settings)
    override_file = paths.base_dir / "source_overrides.json"
    if not override_file.is_file():
        return {}
    return json.loads(override_file.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def get_effective_sources(settings: Settings) -> list[KnowledgeSourceSpec]:
    """Return discovered sources merged with local enable/disable state."""
    sources = build_default_sources(settings)
    overrides = load_source_overrides(settings)
    result: list[KnowledgeSourceSpec] = []
    for src in sources:
        ov = overrides.get(src.source_id)
        if ov:
            data = src.model_dump()
            for key in ("enabled", "indexing_status", "last_indexed_at"):
                if key in ov:
                    data[key] = ov[key]
            result.append(KnowledgeSourceSpec(**data))
        else:
            result.append(src)
    return result
