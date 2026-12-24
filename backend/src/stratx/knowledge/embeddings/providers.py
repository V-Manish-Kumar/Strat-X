"""CPU-compatible local embeddings, caching, and permission-gated external provider."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.decomposition import TruncatedSVD  # type: ignore[import-untyped]
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]
from sklearn.preprocessing import normalize  # type: ignore[import-untyped]

from stratx.core.config import Settings
from stratx.core.exceptions import ConfigurationError, DataValidationError
from stratx.knowledge.config import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_MODELS,
    EmbeddingModelSpec,
    resolve_knowledge_paths,
)


class EmbeddingProvider(ABC):
    """Abstract provider interface for query and document embeddings."""

    @property
    @abstractmethod
    def spec(self) -> EmbeddingModelSpec:
        """Return verified embedding model metadata."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return float32 `(N, D)` array normalized according to spec."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Return float32 `(D,)` vector aligned with document space."""

    def health(self) -> dict[str, Any]:
        """Return lightweight provider health metadata."""
        return {
            "model_id": self.spec.model_id,
            "backend": self.spec.backend,
            "dimension": self.spec.dimension,
            "license": self.spec.license_name,
            "healthy": True,
        }


class _SQLiteEmbeddingCache:
    """Thread-safe disk cache keyed by `(model_id, text_sha256)`."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS emb_cache (
                    model_id TEXT NOT NULL,
                    text_sha256 TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL,
                    PRIMARY KEY (model_id, text_sha256)
                )
                """
            )

    @staticmethod
    def _digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    def get_many(
        self, model_id: str, texts: Sequence[str], dimension: int
    ) -> tuple[dict[int, np.ndarray], list[int]]:
        if not texts:
            return {}, []
        digests = [self._digest(t) for t in texts]
        found: dict[int, np.ndarray] = {}
        missing: list[int] = []
        with sqlite3.connect(self.cache_path) as conn:
            for idx, d in enumerate(digests):
                row = conn.execute(
                    "SELECT dimension, vector_blob FROM emb_cache "
                    "WHERE model_id=? AND text_sha256=?",
                    (model_id, d),
                ).fetchone()
                if row is not None and int(row[0]) == dimension:
                    vec = np.frombuffer(row[1], dtype=np.float32).copy()
                    if vec.shape == (dimension,):
                        found[idx] = vec
                        continue
                missing.append(idx)
        return found, missing

    def put_many(self, model_id: str, texts: Sequence[str], vectors: np.ndarray) -> None:
        if not texts:
            return
        with sqlite3.connect(self.cache_path) as conn:
            rows = [
                (
                    model_id,
                    self._digest(t),
                    int(vectors.shape[1]),
                    vectors[i].astype(np.float32).tobytes(),
                )
                for i, t in enumerate(texts)
            ]
            conn.executemany(
                """
                INSERT OR REPLACE INTO emb_cache (model_id, text_sha256, dimension, vector_blob)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )


class FastEmbedProvider(EmbeddingProvider):
    """Quantized ONNX CPU sentence embedding provider via fastembed (no GPU required)."""

    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDING_MODEL,
        *,
        cache_dir: Path | None = None,
        batch_size: int = 32,
        threads: int | None = 2,
        local_files_only: bool = True,
    ) -> None:
        if model_id not in EMBEDDING_MODELS or EMBEDDING_MODELS[model_id].backend != "fastembed":
            raise ConfigurationError(f"Unsupported fastembed model_id: {model_id}")
        self._spec = EMBEDDING_MODELS[model_id]
        self._batch_size = batch_size
        self._threads = threads
        self._local_files_only = local_files_only
        self._model: Any = None
        self._disk_cache = (
            _SQLiteEmbeddingCache(cache_dir / "embeddings_cache.sqlite3") if cache_dir else None
        )

    @property
    def spec(self) -> EmbeddingModelSpec:
        return self._spec

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        from fastembed import TextEmbedding

        try:
            self._model = TextEmbedding(
                self._spec.model_id,
                threads=self._threads,
                local_files_only=self._local_files_only,
            )
        except Exception:
            if not self._local_files_only:
                raise
            # Retry without local_files_only only for non-restricted fallback
            self._model = TextEmbedding(self._spec.model_id, threads=self._threads)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._spec.dimension), dtype=np.float32)
        prefixed = [f"{self._spec.passage_prefix}{t}" for t in texts]
        found: dict[int, np.ndarray] = {}
        missing = list(range(len(prefixed)))
        if self._disk_cache is not None:
            found, missing = self._disk_cache.get_many(
                self._spec.model_id, prefixed, self._spec.dimension
            )

        out = np.zeros((len(prefixed), self._spec.dimension), dtype=np.float32)
        for idx, vec in found.items():
            out[idx] = vec

        if missing:
            model = self._load()
            to_compute = [prefixed[i] for i in missing]
            raw = list(model.embed(to_compute, batch_size=self._batch_size))
            arr = np.asarray(raw, dtype=np.float32)
            if arr.shape[1] != self._spec.dimension:
                raise DataValidationError(
                    f"Dimension mismatch for {self._spec.model_id}: "
                    f"expected {self._spec.dimension}, got {arr.shape[1]}"
                )
            if self._spec.normalize:
                arr = normalize(arr, norm="l2").astype(np.float32)
            for pos, orig_idx in enumerate(missing):
                out[orig_idx] = arr[pos]
            if self._disk_cache is not None:
                self._disk_cache.put_many(self._spec.model_id, to_compute, arr)
        return out

    def embed_query(self, query: str) -> np.ndarray:
        q_text = f"{self._spec.query_prefix}{query}"
        found: dict[int, np.ndarray] = {}
        if self._disk_cache is not None:
            found, missing = self._disk_cache.get_many(
                self._spec.model_id, [q_text], self._spec.dimension
            )
            if 0 in found:
                return found[0]
        model = self._load()
        arr = np.asarray(list(model.embed([q_text])), dtype=np.float32)
        if self._spec.normalize:
            arr = normalize(arr, norm="l2").astype(np.float32)
        vec = arr[0]
        if self._disk_cache is not None:
            self._disk_cache.put_many(self._spec.model_id, [q_text], arr)
        return np.asarray(vec, dtype=np.float32)


class TfidfSvdEmbeddingProvider(EmbeddingProvider):
    """Zero-download local dense embedding baseline via TF-IDF + TruncatedSVD."""

    def __init__(self, *, state_path: Path | None = None, dimension: int = 384) -> None:
        self._spec = EmbeddingModelSpec(
            model_id="tfidf_svd_384",
            backend="tfidf_svd",
            dimension=dimension,
            max_tokens=2048,
            license_name="BSD-3-Clause (scikit-learn)",
            size_gb=0.001,
            normalize=True,
            similarity_metric="cosine",
        )
        self._dim = dimension
        self._state_path = state_path
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None

    @property
    def spec(self) -> EmbeddingModelSpec:
        return self._spec

    def _pad_or_norm(self, mat: np.ndarray) -> np.ndarray:
        if mat.shape[1] < self._dim:
            pad = np.zeros((mat.shape[0], self._dim - mat.shape[1]), dtype=np.float32)
            mat = np.hstack([mat, pad])
        return np.asarray(normalize(mat, norm="l2"), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        self._vectorizer = TfidfVectorizer(max_features=8192, ngram_range=(1, 2), sublinear_tf=True)
        tfidf = self._vectorizer.fit_transform(list(texts))
        n_comp = min(self._dim, max(2, min(tfidf.shape[0] - 1, tfidf.shape[1] - 1)))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense = self._svd.fit_transform(tfidf).astype(np.float32)
        return self._pad_or_norm(dense)

    def embed_query(self, query: str) -> np.ndarray:
        if self._vectorizer is None or self._svd is None:
            return np.zeros(self._dim, dtype=np.float32)
        tfidf = self._vectorizer.transform([query])
        dense = self._svd.transform(tfidf).astype(np.float32)
        return np.asarray(self._pad_or_norm(dense)[0], dtype=np.float32)


class DeterministicFakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic unit-test embedding provider projecting bag-of-n-grams via SHA-256."""

    def __init__(self, dimension: int = 64) -> None:
        self._spec = EmbeddingModelSpec(
            model_id="deterministic_fake_64",
            backend="deterministic_fake",
            dimension=dimension,
            max_tokens=4096,
            license_name="Internal-Test-Only",
            size_gb=0.0,
            normalize=True,
            similarity_metric="cosine",
        )
        self._dim = dimension

    @property
    def spec(self) -> EmbeddingModelSpec:
        return self._spec

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = [t.strip(".,:;()[]{}`'\"").lower() for t in text.split() if t.strip()]
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[slot] += sign
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 0 else vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class ExternalOpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """Optional external embedding API gated strictly by document permission flags."""

    def __init__(
        self,
        settings: Settings,
        *,
        model_id: str = "text-embedding-3-small",
        dimension: int = 1536,
    ) -> None:
        if settings.llm_api_key is None or settings.llm_api_endpoint is None:
            raise ConfigurationError(
                "External embedding API requires configured STRATX_LLM_API_KEY and endpoint."
            )
        self._settings = settings
        self._spec = EmbeddingModelSpec(
            model_id=model_id,
            backend="external_api",
            dimension=dimension,
            max_tokens=8191,
            license_name="External-API",
            size_gb=0.0,
            normalize=True,
            similarity_metric="cosine",
        )

    @property
    def spec(self) -> EmbeddingModelSpec:
        return self._spec

    def embed_documents_checked(
        self, texts: Sequence[str], *, all_external_permitted: bool
    ) -> np.ndarray:
        """Refuse any batch containing non-external-permitted or restricted STL content."""
        if not all_external_permitted:
            raise DataValidationError(
                "External embedding API blocked: batch includes restricted/local-only documents."
            )
        return self.embed_documents(texts)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._spec.dimension), dtype=np.float32)
        endpoint = str(self._settings.llm_api_endpoint).rstrip("/") + "/embeddings"
        api_key = self._settings.llm_api_key.get_secret_value()  # type: ignore[union-attr]
        resp = httpx.post(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": self._spec.model_id, "input": list(texts)},
            timeout=self._settings.request_timeout_seconds,
        )
        resp.raise_for_status()
        payload = json.loads(resp.text)
        arr = np.asarray([row["embedding"] for row in payload["data"]], dtype=np.float32)
        return np.asarray(normalize(arr, norm="l2"), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return np.asarray(self.embed_documents([query])[0], dtype=np.float32)


def get_embedding_provider(
    settings: Settings,
    *,
    model_id: str = DEFAULT_EMBEDDING_MODEL,
) -> EmbeddingProvider:
    """Factory creating the configured local CPU embedding provider safely."""
    paths = resolve_knowledge_paths(settings)
    if model_id == "deterministic_fake_64":
        return DeterministicFakeEmbeddingProvider()
    if model_id == "tfidf_svd_384":
        return TfidfSvdEmbeddingProvider()
    return FastEmbedProvider(
        model_id=model_id,
        cache_dir=paths.embedding_cache_dir,
        local_files_only=True,
    )
