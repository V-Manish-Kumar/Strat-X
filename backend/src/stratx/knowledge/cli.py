"""Phase 7 CLI commands under `stratx knowledge`."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import ConfigurationError, StratXError
from stratx.knowledge.config import DEFAULT_EMBEDDING_MODEL
from stratx.knowledge.evaluation.benchmark import (
    evaluate_grounding_quality,
    evaluate_retrieval_modes,
)
from stratx.knowledge.generation.answer_service import GroundedAnswerService
from stratx.knowledge.ingestion.pipeline import KnowledgeIngestionPipeline
from stratx.knowledge.retrieval.hybrid import HybridRetrievalEngine
from stratx.knowledge.schemas import RetrievalFilter
from stratx.knowledge.sources.registry import assess_knowledge_readiness, get_effective_sources
from stratx.knowledge.storage.store import KnowledgeStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratx knowledge",
        description="Manage Phase 7 Knowledge Base, embeddings, retrieval & answers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    r_p = sub.add_parser("readiness", help="assess all candidate knowledge sources and permissions")
    r_p.add_argument("--json", action="store_true", dest="json_output")

    src_p = sub.add_parser("sources", help="inspect or manage registered knowledge sources")
    src_sub = src_p.add_subparsers(dest="sources_cmd", required=True)
    sl = src_sub.add_parser("list", help="list registered sources")
    sl.add_argument("--json", action="store_true", dest="json_output")
    for op in ("inspect", "enable", "disable", "remove"):
        sp = src_sub.add_parser(op, help=f"{op} a registered source")
        sp.add_argument("--source", required=True)
        sp.add_argument("--json", action="store_true", dest="json_output")

    ing = sub.add_parser("ingest", help="ingest and chunk approved knowledge sources")
    ing.add_argument("--source", action="append", default=[])
    ing.add_argument("--all-approved", action="store_true")
    ing.add_argument("--limit", type=int, default=None)
    ing.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    ing.add_argument("--no-embeddings", action="store_true")
    ing.add_argument("--force", action="store_true")
    ing.add_argument("--json", action="store_true", dest="json_output")

    doc_p = sub.add_parser("documents", help="list or inspect indexed knowledge documents")
    doc_sub = doc_p.add_subparsers(dest="doc_cmd", required=True)
    dl = doc_sub.add_parser("list", help="list active documents")
    dl.add_argument("--source", default=None)
    dl.add_argument("--limit", type=int, default=50)
    dl.add_argument("--json", action="store_true", dest="json_output")
    di = doc_sub.add_parser("inspect", help="inspect one knowledge document")
    di.add_argument("--document", required=True)
    di.add_argument("--json", action="store_true", dest="json_output")

    emb_p = sub.add_parser("embeddings", help="build local CPU embeddings for active chunks")
    emb_sub = emb_p.add_subparsers(dest="emb_cmd", required=True)
    eb = emb_sub.add_parser("build", help="embed active chunks locally")
    eb.add_argument("--model-id", default=DEFAULT_EMBEDDING_MODEL)
    eb.add_argument("--json", action="store_true", dest="json_output")

    idx_p = sub.add_parser("index", help="inspect or rebuild the local knowledge index")
    idx_sub = idx_p.add_subparsers(dest="idx_cmd", required=True)
    ist = idx_sub.add_parser("status", help="report knowledge index statistics")
    ist.add_argument("--json", action="store_true", dest="json_output")
    irb = idx_sub.add_parser("rebuild", help="force re-ingest all approved sources & embeddings")
    irb.add_argument("--model-id", default=DEFAULT_EMBEDDING_MODEL)
    irb.add_argument("--limit", type=int, default=None)
    irb.add_argument("--json", action="store_true", dest="json_output")

    def _add_filter_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--query", required=True)
        p.add_argument(
            "--mode",
            choices=["keyword", "semantic", "structured", "hybrid", "hybrid_reranked"],
            default="hybrid_reranked",
        )
        p.add_argument("--team-id", default=None)
        p.add_argument("--player-id", default=None)
        p.add_argument("--map-id", default=None)
        p.add_argument("--agent-id", default=None)
        p.add_argument("--ability-id", default=None)
        p.add_argument("--weapon-id", default=None)
        p.add_argument("--side", default=None)
        p.add_argument("--patch", default=None)
        p.add_argument("--as-of", default=None)
        p.add_argument("--top-k", type=int, default=6)
        p.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
        p.add_argument("--json", action="store_true", dest="json_output")

    srch = sub.add_parser("search", help="run keyword, semantic, structured, or hybrid search")
    _add_filter_args(srch)

    ctx_p = sub.add_parser("context", help="build token-budgeted grounded context for a query")
    _add_filter_args(ctx_p)
    ctx_p.add_argument("--token-budget", type=int, default=2800)

    ask_p = sub.add_parser("ask", help="generate a single-stage grounded RAG answer with citations")
    _add_filter_args(ask_p)

    ev_p = sub.add_parser("evidence", help="retrieve stored EvidenceContract rows by ID")
    ev_p.add_argument("--id", required=True)
    ev_p.add_argument("--json", action="store_true", dest="json_output")

    eval_p = sub.add_parser("evaluate", help="run retrieval and grounding evaluation benchmarks")
    eval_p.add_argument("--mode", choices=["retrieval", "grounding", "all"], default="all")
    eval_p.add_argument("--top-k", type=int, default=5)
    eval_p.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    eval_p.add_argument("--json", action="store_true", dest="json_output")

    hp = sub.add_parser("health", help="report knowledge storage, embedding & LLM health")
    hp.add_argument("--json", action="store_true", dest="json_output")

    rp = sub.add_parser("report", help="write local knowledge status and evaluation report")
    rp.add_argument("--json", action="store_true", dest="json_output")

    return parser


def _filters_from_args(args: argparse.Namespace) -> RetrievalFilter:
    return RetrievalFilter(
        team_ids=[args.team_id] if getattr(args, "team_id", None) else [],
        player_ids=[args.player_id] if getattr(args, "player_id", None) else [],
        map_ids=[args.map_id] if getattr(args, "map_id", None) else [],
        agent_ids=[args.agent_id] if getattr(args, "agent_id", None) else [],
        ability_ids=[args.ability_id] if getattr(args, "ability_id", None) else [],
        weapon_ids=[args.weapon_id] if getattr(args, "weapon_id", None) else [],
        side=getattr(args, "side", None),
        game_patch=getattr(args, "patch", None),
        as_of_date=getattr(args, "as_of", None),
    )


def _run(args: argparse.Namespace, settings: Settings) -> Any:
    cmd = args.command
    if cmd == "readiness":
        return assess_knowledge_readiness(settings)

    store = KnowledgeStore(settings)
    if cmd == "sources":
        sources = {s.source_id: s for s in get_effective_sources(settings)}
        sc = args.sources_cmd
        if sc == "list":
            return {"sources": [s.model_dump(mode="json") for s in sources.values()]}
        sid = args.source
        if sc == "inspect":
            if sid not in sources:
                raise StratXError(f"Unknown source: {sid}")
            return sources[sid].model_dump(mode="json")
        if sc == "disable":
            store.set_source_enabled(sid, enabled=False)
            return {"source_id": sid, "enabled": False}
        if sc == "enable":
            store.set_source_enabled(sid, enabled=True)
            return {"source_id": sid, "enabled": True}
        if sc == "remove":
            deleted = store.remove_source(sid)
            return {"source_id": sid, "removed_documents": deleted}

    if cmd == "ingest":
        pipe = KnowledgeIngestionPipeline(settings, store=store)
        srcs = None if args.all_approved or not args.source else list(args.source)
        return pipe.ingest_sources(
            srcs,
            limit_per_source=args.limit,
            build_embeddings=not args.no_embeddings,
            embedding_model=args.embedding_model,
            force_reindex=args.force,
        )

    if cmd == "documents":
        if args.doc_cmd == "list":
            return {"documents": store.list_documents(source_id=args.source, limit=args.limit)}
        return store.inspect_document(args.document)

    if cmd == "embeddings":
        pipe = KnowledgeIngestionPipeline(settings, store=store)
        return pipe.build_embeddings(model_id=args.model_id)

    if cmd == "index":
        if args.idx_cmd == "status":
            return store.status_summary()
        pipe = KnowledgeIngestionPipeline(settings, store=store)
        return pipe.ingest_sources(
            None,
            limit_per_source=args.limit,
            build_embeddings=True,
            embedding_model=args.model_id,
            force_reindex=True,
        )

    if cmd in {"search", "context"}:
        engine = HybridRetrievalEngine(
            settings, store=store, embedding_model_id=args.embedding_model
        )
        ctx = engine.search(
            args.query,
            mode=args.mode,
            filters=_filters_from_args(args),
            top_k=args.top_k,
            token_budget=getattr(args, "token_budget", 2800),
        )
        return ctx.model_dump(mode="json")

    if cmd == "ask":
        engine = HybridRetrievalEngine(
            settings, store=store, embedding_model_id=args.embedding_model
        )
        svc = GroundedAnswerService(settings, retriever=engine)
        ans = svc.answer(
            args.query,
            mode=args.mode,
            filters=_filters_from_args(args),
            top_k=args.top_k,
        )
        return ans.model_dump(mode="json")

    if cmd == "evidence":
        recs = store.get_evidence(args.id)
        return {"evidence_id": args.id, "records": [r.model_dump(mode="json") for r in recs]}

    if cmd == "evaluate":
        out: dict[str, Any] = {}
        if args.mode in {"retrieval", "all"}:
            out["retrieval"] = evaluate_retrieval_modes(
                settings, top_k=args.top_k, embedding_model_id=args.embedding_model
            )
        if args.mode in {"grounding", "all"}:
            engine = HybridRetrievalEngine(
                settings, store=store, embedding_model_id=args.embedding_model
            )
            svc = GroundedAnswerService(settings, retriever=engine)
            out["grounding"] = evaluate_grounding_quality(settings, answer_service=svc)
        return out

    if cmd in {"health", "report"}:
        summary = store.status_summary()
        readiness = assess_knowledge_readiness(settings)
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "status": summary,
            "llm_configured": readiness["llm_provider_configured"],
            "llm_provider": readiness["llm_provider_name"],
            "permission_summary": readiness["permission_summary"],
        }
        if cmd == "report":
            store.paths.reports_dir.mkdir(parents=True, exist_ok=True)
            out_path = store.paths.reports_dir / "knowledge_status_report.json"
            out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            payload["report_path"] = str(out_path)
        return payload

    raise StratXError(f"Unsupported knowledge command: {cmd}")


def main(argv: Sequence[str] | None = None) -> int:
    """Execute `stratx knowledge ...` cleanly with standardized exit codes."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        result = _run(args, settings)
    except StratXError as exc:
        if getattr(args, "json_output", False):
            print(json.dumps({"status": "error", "detail": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 3

    if getattr(args, "json_output", False):
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0
