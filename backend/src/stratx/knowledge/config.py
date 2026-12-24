"""Configuration, model specs, and access rules for Phase 7 Knowledge & RAG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from stratx.core.config import Settings
from stratx.storage.analytical import resolve_analytical_paths

EmbeddingBackend = Literal["fastembed", "tfidf_svd", "deterministic_fake", "external_api"]


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """Verified metadata for supported CPU-compatible local embedding models."""

    model_id: str
    backend: EmbeddingBackend
    dimension: int
    max_tokens: int
    license_name: str
    size_gb: float
    normalize: bool
    similarity_metric: Literal["cosine", "dot", "euclidean"]
    query_prefix: str = ""
    passage_prefix: str = ""
    description: str = ""


EMBEDDING_MODELS: dict[str, EmbeddingModelSpec] = {
    "BAAI/bge-small-en-v1.5": EmbeddingModelSpec(
        model_id="BAAI/bge-small-en-v1.5",
        backend="fastembed",
        dimension=384,
        max_tokens=512,
        license_name="MIT",
        size_gb=0.067,
        normalize=True,
        similarity_metric="cosine",
        query_prefix="Represent this sentence for searching relevant passages: ",
        passage_prefix="",
        description=(
            "Quantized ONNX CPU embedding model via fastembed (~67 MB, 384d, MIT). "
            "Selected primary local embedding model for STRAT-X."
        ),
    ),
    "sentence-transformers/all-MiniLM-L6-v2": EmbeddingModelSpec(
        model_id="sentence-transformers/all-MiniLM-L6-v2",
        backend="fastembed",
        dimension=384,
        max_tokens=256,
        license_name="Apache-2.0",
        size_gb=0.090,
        normalize=True,
        similarity_metric="cosine",
        query_prefix="",
        passage_prefix="",
        description="Alternative fast ONNX CPU sentence transformer (~90 MB, 384d, Apache-2.0).",
    ),
    "tfidf_svd_384": EmbeddingModelSpec(
        model_id="tfidf_svd_384",
        backend="tfidf_svd",
        dimension=384,
        max_tokens=2048,
        license_name="BSD-3-Clause (scikit-learn)",
        size_gb=0.001,
        normalize=True,
        similarity_metric="cosine",
        description=(
            "Zero-download scikit-learn TF-IDF + TruncatedSVD CPU dense baseline fitted "
            "locally on indexed chunks."
        ),
    ),
    "deterministic_fake_64": EmbeddingModelSpec(
        model_id="deterministic_fake_64",
        backend="deterministic_fake",
        dimension=64,
        max_tokens=4096,
        license_name="Internal-Test-Only",
        size_gb=0.0,
        normalize=True,
        similarity_metric="cosine",
        description="Deterministic unit-test embedding provider without network or weights.",
    ),
}

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
KNOWLEDGE_SCHEMA_VERSION = "7.0.0"
PROMPT_VERSION = "7.0.0"

CHUNK_BUDGETS_BY_DOC_TYPE: dict[str, tuple[int, int]] = {
    "domain_fundamental": (260, 40),
    "agent_ability": (220, 30),
    "weapon_spec": (200, 25),
    "map_spec": (240, 35),
    "historical_series": (280, 40),
    "tactical_team_profile": (320, 45),
    "utility_intelligence": (320, 45),
    "operator_intelligence": (320, 45),
    "ml_model_card": (320, 40),
    "synthetic_fixture": (240, 30),
}


@dataclass(frozen=True)
class KnowledgePaths:
    """Resolved local paths for knowledge storage, vector caches, and reports."""

    base_dir: Path
    sqlite_path: Path
    vectors_path: Path
    vector_index_meta_path: Path
    embedding_cache_dir: Path
    manifest_path: Path
    reports_dir: Path
    scope: Literal["GRID_STL_OFFICIAL", "LOCAL_UNRESTRICTED"]


def resolve_knowledge_paths(
    settings: Settings,
    *,
    scope: Literal["auto", "GRID_STL_OFFICIAL", "LOCAL_UNRESTRICTED"] = "auto",
) -> KnowledgePaths:
    """Resolve knowledge persistence inside gitignored restricted or processed dirs."""
    analytical = resolve_analytical_paths(settings)
    has_stl = analytical.duckdb_path.is_file() or (
        (analytical.parquet_dir / "series").is_dir()
        and any((analytical.parquet_dir / "series").rglob("*.parquet"))
    )
    resolved_scope: Literal["GRID_STL_OFFICIAL", "LOCAL_UNRESTRICTED"]
    if scope == "auto":
        resolved_scope = "GRID_STL_OFFICIAL" if has_stl else "LOCAL_UNRESTRICTED"
    else:
        resolved_scope = scope

    if resolved_scope == "GRID_STL_OFFICIAL":
        base = analytical.root / "knowledge"
    else:
        base = settings.resolve_path(settings.data_dir) / "processed" / "knowledge"

    return KnowledgePaths(
        base_dir=base,
        sqlite_path=base / "knowledge_store.sqlite3",
        vectors_path=base / "chunk_vectors.npy",
        vector_index_meta_path=base / "vector_index_meta.json",
        embedding_cache_dir=settings.resolve_path(settings.data_dir) / "cache" / "knowledge",
        manifest_path=base / "ingestion_manifest.json",
        reports_dir=base / "reports",
        scope=resolved_scope,
    )
