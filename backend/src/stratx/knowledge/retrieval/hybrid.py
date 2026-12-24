"""Hybrid RRF retrieval engine, deterministic reranking, caching, and context builder."""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any

from stratx.core.config import Settings
from stratx.knowledge.config import DEFAULT_EMBEDDING_MODEL
from stratx.knowledge.embeddings.providers import EmbeddingProvider, get_embedding_provider
from stratx.knowledge.retrieval.query_parser import parse_and_resolve_query
from stratx.knowledge.retrieval.structured_retriever import StructuredAnalyticalRetriever
from stratx.knowledge.schemas import (
    EvidenceContract,
    GroundedContext,
    ParsedQuery,
    RetrievalFilter,
    RetrievalHit,
    RetrievalMode,
)
from stratx.knowledge.storage.store import KnowledgeStore


class HybridRetrievalEngine:
    """Unified semantic + BM25 keyword + structured retrieval with RRF fusion and caching."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: KnowledgeStore | None = None,
        embedding_model_id: str = DEFAULT_EMBEDDING_MODEL,
        embedding_provider: EmbeddingProvider | None = None,
        cache_maxsize: int = 64,
    ) -> None:
        self.settings = settings
        self.store = store or KnowledgeStore(settings)
        self.embedding_model_id = embedding_model_id
        self._emb_provider = embedding_provider
        self.structured = StructuredAnalyticalRetriever(settings)
        self._cache: OrderedDict[str, GroundedContext] = OrderedDict()
        self._cache_maxsize = cache_maxsize

    def _provider(self) -> EmbeddingProvider:
        if self._emb_provider is None:
            self._emb_provider = get_embedding_provider(
                self.settings, model_id=self.embedding_model_id
            )
        return self._emb_provider

    def _index_fingerprint(self) -> str:
        summary = self.store.status_summary()
        ver = summary.get("current_index_version") or {}
        return f"{ver.get('index_version_id', 'none')}:{summary.get('active_documents', 0)}"

    def _cache_key(
        self, query: str, mode: RetrievalMode, filters: RetrievalFilter, top_k: int
    ) -> str:
        raw = json.dumps(
            {
                "q": query,
                "mode": mode,
                "filters": filters.model_dump(mode="json"),
                "top_k": top_k,
                "idx": self._index_fingerprint(),
                "model": self.embedding_model_id,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def clear_cache(self) -> None:
        self._cache.clear()

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_reranked",
        filters: RetrievalFilter | None = None,
        top_k: int = 8,
        token_budget: int = 2800,
        max_chunks_per_doc: int = 2,
    ) -> GroundedContext:
        """Parse query, run hybrid retrieval with bounded subqueries, and build context."""
        t0 = time.perf_counter()
        parsed = parse_and_resolve_query(self.settings, query, explicit_filters=filters)
        ckey = self._cache_key(query, mode, parsed.filters, top_k)
        if ckey in self._cache:
            cached = self._cache[ckey].model_copy(deep=True)
            self._cache.move_to_end(ckey)
            return cached

        # Structured retrieval (always safe & allowlisted)
        structured_results: list[dict[str, Any]] = []
        structured_evidence: list[EvidenceContract] = []
        if mode in {"structured", "hybrid", "hybrid_reranked"}:
            structured_results, structured_evidence = self.structured.retrieve_for_query(parsed)

        # Single or bounded multi-step sub-query vector/BM25 retrieval
        queries_to_run = [query]
        if parsed.sub_queries:
            queries_to_run.extend(parsed.sub_queries[:3])

        all_kw: list[RetrievalHit] = []
        all_sem: list[RetrievalHit] = []
        pool_k = max(12, top_k * 3)

        hard_filters = filters.model_copy(deep=True) if filters else RetrievalFilter()
        if parsed.filters.as_of_date and not hard_filters.as_of_date:
            hard_filters.as_of_date = parsed.filters.as_of_date
        if parsed.filters.game_patch and not hard_filters.game_patch:
            hard_filters.game_patch = parsed.filters.game_patch

        for sub_q in queries_to_run:
            if mode in {"keyword", "hybrid", "hybrid_reranked"}:
                all_kw.extend(self.store.keyword_search(sub_q, filters=hard_filters, top_k=pool_k))
            if mode in {"semantic", "hybrid", "hybrid_reranked"}:
                try:
                    prov = self._provider()
                    q_vec = prov.embed_query(sub_q)
                    all_sem.extend(
                        self.store.semantic_search(
                            q_vec,
                            embedding_model_id=prov.spec.model_id,
                            filters=hard_filters,
                            top_k=pool_k,
                            metric=prov.spec.similarity_metric,
                        )
                    )
                except Exception:
                    # Do not fail keyword/structured retrieval if index lacks matching model vectors
                    pass

        ranked_hits = self._fuse_and_rerank(
            mode=mode,
            parsed=parsed,
            kw_hits=all_kw,
            sem_hits=all_sem,
            top_k=top_k,
            max_chunks_per_doc=max_chunks_per_doc,
        )

        ctx = self._build_context(
            query=query,
            parsed=parsed,
            hits=ranked_hits,
            structured_results=structured_results,
            structured_evidence=structured_evidence,
            token_budget=token_budget,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        self._cache[ckey] = ctx
        if len(self._cache) > self._cache_maxsize:
            self._cache.popitem(last=False)
        return ctx

    def _fuse_and_rerank(
        self,
        *,
        mode: RetrievalMode,
        parsed: ParsedQuery,
        kw_hits: list[RetrievalHit],
        sem_hits: list[RetrievalHit],
        top_k: int,
        max_chunks_per_doc: int,
    ) -> list[RetrievalHit]:
        if mode == "keyword":
            candidates = _dedup_hits(kw_hits)
        elif mode == "semantic":
            candidates = _dedup_hits(sem_hits)
        elif mode == "structured":
            candidates = []
        else:
            # Reciprocal Rank Fusion (RRF, k=60) combining lexical and semantic rank lists
            k_rrf = 60.0
            by_chunk: dict[str, RetrievalHit] = {}
            rrf_scores: dict[str, float] = {}
            for rank, h in enumerate(_dedup_hits(kw_hits)):
                by_chunk[h.chunk_id] = h
                rrf_scores[h.chunk_id] = rrf_scores.get(h.chunk_id, 0.0) + 1.0 / (k_rrf + rank + 1)
            for rank, h in enumerate(_dedup_hits(sem_hits)):
                if h.chunk_id in by_chunk:
                    existing = by_chunk[h.chunk_id]
                    existing.semantic_score = h.semantic_score
                    existing.retrieval_method = "hybrid_rrf"
                else:
                    by_chunk[h.chunk_id] = h
                rrf_scores[h.chunk_id] = rrf_scores.get(h.chunk_id, 0.0) + 1.0 / (k_rrf + rank + 1)
            candidates = []
            for cid, h in by_chunk.items():
                h.rrf_score = round(rrf_scores[cid], 6)
                candidates.append(h)

        if mode == "hybrid_reranked":
            # Lightweight deterministic reranker separating relevance from entity match & authority
            wanted_teams = set(parsed.filters.team_ids)
            wanted_players = set(parsed.filters.player_ids)
            wanted_maps = set(parsed.filters.map_ids)
            wanted_agents = set(parsed.filters.agent_ids)
            for h in candidates:
                meta = h.metadata
                overlap = 0.0
                if wanted_teams and set(meta.get("team_ids", [])).intersection(wanted_teams):
                    overlap += 0.25
                if wanted_players and set(meta.get("player_ids", [])).intersection(wanted_players):
                    overlap += 0.25
                if wanted_maps and set(meta.get("map_ids", [])).intersection(wanted_maps):
                    overlap += 0.15
                if wanted_agents and set(meta.get("agent_ids", [])).intersection(wanted_agents):
                    overlap += 0.15
                if parsed.intent == "game_knowledge" and h.source_id == "domain_valorant":
                    overlap += 0.30
                if parsed.intent == "ml_prediction" and h.source_id == "ml_intelligence":
                    overlap += 0.20
                if parsed.intent == "utility_analysis" and h.source_id == "utility_intelligence":
                    overlap += 0.15
                if parsed.intent == "operator_profiling" and h.source_id == "operator_intelligence":
                    overlap += 0.15
                h.rerank_score = round(h.rrf_score + 0.05 * overlap + 0.005 * h.authority_score, 6)
            candidates.sort(key=lambda x: (-x.rerank_score, -x.rrf_score, x.chunk_id))
        else:
            candidates.sort(
                key=lambda x: (
                    -(x.rrf_score or (x.semantic_score or 0.0) or (x.keyword_score or 0.0)),
                    x.chunk_id,
                )
            )

        # Enforce per-document diversity cap so one report does not crowd out other sources
        selected: list[RetrievalHit] = []
        per_doc_counts: dict[str, int] = {}
        for h in candidates:
            cnt = per_doc_counts.get(h.document_id, 0)
            if cnt >= max_chunks_per_doc:
                continue
            per_doc_counts[h.document_id] = cnt + 1
            selected.append(h)
            if len(selected) >= top_k:
                break
        return selected

    def _build_context(
        self,
        *,
        query: str,
        parsed: ParsedQuery,
        hits: list[RetrievalHit],
        structured_results: list[dict[str, Any]],
        structured_evidence: list[EvidenceContract],
        token_budget: int,
        latency_ms: float,
    ) -> GroundedContext:
        limitations: list[str] = []
        if parsed.unsupported_reason:
            limitations.append(parsed.unsupported_reason)
        limitations.extend(parsed.ambiguity_warnings)

        evidence_contracts = list(structured_evidence)
        injection_warnings = list(parsed.injection_flags)

        external_permitted = True
        for sr in structured_results:
            limitations.extend(sr.get("limitations", []))
            if sr.get("source_id") != "domain_valorant":
                external_permitted = False

        sections: list[str] = []
        used_tokens = 0

        for sr in structured_results:
            blk = (
                f"[STRUCTURED_FACT source={sr['source_id']} op={sr['operation']}]\n"
                f"{json.dumps(sr['facts'], sort_keys=True)}"
            )
            used_tokens += max(1, len(blk.split()))
            sections.append(blk)

        for idx, h in enumerate(hits, start=1):
            if h.access_classification == "HACKATHON_RESTRICTED_LOCAL_ONLY":
                external_permitted = False
            elif h.source_id != "domain_valorant":
                external_permitted = False
            limitations.extend(h.limitations)
            injection_warnings.extend(h.metadata.get("ingestion_injection_flags", []))
            facts_str = (
                f"\n[Structured Facts]: {json.dumps(h.structured_facts, sort_keys=True)}"
                if h.structured_facts
                else ""
            )
            chunk_blk = (
                f"[CIT-{idx} doc={h.document_id} chunk={h.chunk_id} source={h.source_id} "
                f"access={h.access_classification}]\nTitle: {h.title}\n{h.content}{facts_str}"
            )
            tok = max(1, int(len(chunk_blk.split()) * 1.25))
            if used_tokens + tok > token_budget and sections:
                continue
            sections.append(chunk_blk)
            used_tokens += tok
            evidence_contracts.append(
                EvidenceContract(
                    evidence_id=h.evidence_refs[0] if h.evidence_refs else h.chunk_id,
                    document_id=h.document_id,
                    chunk_id=h.chunk_id,
                    source_id=h.source_id,
                    source_category=h.source_category,
                    dataset_version=h.metadata.get("dataset_version"),
                    model_version=h.metadata.get("model_version"),
                    series_id=(h.metadata.get("series_ids") or [None])[0],
                    event_references=list(h.evidence_refs),
                    numerical_facts=h.structured_facts,
                    source_authority=str(h.metadata.get("source_authority") or h.source_id),
                    retrieval_method=h.retrieval_method,
                    retrieval_relevance=h.rerank_score
                    or h.rrf_score
                    or (h.semantic_score or h.keyword_score or 0.0),
                    known_limitations=list(h.limitations),
                )
            )

        dedup_limits = list(dict.fromkeys(limitations))
        if dedup_limits:
            sections.append("[MANDATORY_LIMITATIONS]\n- " + "\n- ".join(dedup_limits[:8]))

        return GroundedContext(
            query=query,
            parsed_query=parsed,
            hits=hits,
            structured_results=structured_results,
            evidence_contracts=evidence_contracts,
            limitations=dedup_limits,
            context_text="\n\n".join(sections),
            token_estimate=used_tokens,
            token_budget=token_budget,
            external_ai_permitted=external_permitted,
            injection_warnings=list(dict.fromkeys(injection_warnings)),
            retrieval_latency_ms=latency_ms,
        )


def _dedup_hits(hits: list[RetrievalHit]) -> list[RetrievalHit]:
    seen: set[str] = set()
    out: list[RetrievalHit] = []
    for h in hits:
        if h.chunk_id in seen:
            continue
        seen.add(h.chunk_id)
        out.append(h)
    return out
