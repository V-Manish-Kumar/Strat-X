"""Tasks 21-23: Approved ML inference, Knowledge/RAG retrieval & Agent discovery APIs."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException

from stratx.agents.config import AGENT_REGISTRY, assess_agent_readiness
from stratx.agents.tools.registry import AgentToolRegistry
from stratx.api.dependencies import (
    AgentsReadDep,
    AiProviderDep,
    ContainerDep,
    EvidenceReadDep,
    HeavyRateLimitDep,
    KnowledgeRateLimitDep,
    KnowledgeReadDep,
    MlPredictDep,
    MlPredictRateLimitDep,
    MlReadDep,
)
from stratx.api.schemas_v1 import (
    KnowledgeAskV1Request,
    KnowledgeSearchV1Request,
    MlPredictV1Request,
)
from stratx.core.exceptions import DataValidationError, StorageError, StratXError
from stratx.knowledge.generation.answer_service import GroundedAnswerService
from stratx.knowledge.retrieval.hybrid import HybridRetrievalEngine
from stratx.knowledge.schemas import RetrievalFilter
from stratx.knowledge.sources.registry import build_default_sources
from stratx.ml.config import PREDICTION_TASK_SPECS, resolve_task_spec
from stratx.ml.inference import predict_standardized
from stratx.ml.promotion import evaluate_promotion_eligibility

router = APIRouter(tags=["ml-rag-and-agents"])


@router.get("/ml/tasks")
def list_ml_tasks(principal: MlReadDep) -> dict[str, Any]:
    _ = principal
    items = [asdict(spec) for spec in PREDICTION_TASK_SPECS.values()]
    return {"items": items, "count": len(items)}


@router.get("/ml/models")
def list_ml_models(
    principal: MlReadDep,
    container: ContainerDep,
    approved_only: bool = False,
) -> dict[str, Any]:
    _ = principal
    cards = container.get_ml_service().registry.list_cards()
    if approved_only:
        cards = [c for c in cards if c.lifecycle_state == "APPROVED_FOR_INFERENCE"]
    return {
        "items": [c.model_dump(mode="json") for c in cards],
        "count": len(cards),
    }


@router.get("/ml/models/{model_id}")
def get_ml_model(
    model_id: str,
    principal: MlReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    reg = container.get_ml_service().registry
    try:
        card = reg.load_card(model_id)
        promo = evaluate_promotion_eligibility(container.settings, model_id=model_id, apply=False)
    except (DataValidationError, FileNotFoundError, StratXError) as exc:
        raise StorageError(f"ML model `{model_id}` not found.") from exc
    return {"card": card.model_dump(mode="json"), "promotion": promo.model_dump(mode="json")}


@router.get("/ml/models/{model_id}/evaluation")
def get_ml_model_evaluation(
    model_id: str,
    principal: MlReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    data = get_ml_model(model_id=model_id, principal=principal, container=container)
    card = data["card"]
    return {
        "model_id": card["model_id"],
        "prediction_task": card["prediction_task"],
        "lifecycle_state": card["lifecycle_state"],
        "validation_metrics": card.get("validation_metrics", {}),
        "test_metrics": card.get("test_metrics"),
        "baseline_metrics": card.get("baseline_metrics", {}),
        "calibration_metrics": card.get("calibration_metrics", {}),
        "known_limitations": card.get("known_limitations", []),
    }


@router.post("/ml/predict")
def predict_ml(
    body: MlPredictV1Request,
    _rl: MlPredictRateLimitDep,
    principal: MlPredictDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = (_rl, principal)
    try:
        spec = resolve_task_spec(body.task)
        if not spec.supported:
            raise DataValidationError(
                f"UNSUPPORTED_CAPABILITY: ML task `{spec.task_id}` "
                f"is `{spec.readiness_classification}`."
            )
    except KeyError as exc:
        if body.task.strip().upper() == "IN_ROUND":
            raise DataValidationError(
                "UNSUPPORTED_CAPABILITY: `IN_ROUND` ML prediction is blocked."
            ) from exc

    ml_svc = container.get_ml_service()
    model_id = body.model_id
    if model_id is None:
        for c in ml_svc.registry.list_cards():
            if c.prediction_task == body.task and c.lifecycle_state == "APPROVED_FOR_INFERENCE":
                model_id = c.model_id
                break

    def _run_predict() -> dict[str, Any]:
        pred = predict_standardized(
            container.settings,
            model_id=model_id,
            task=body.task,
            target_id=body.target_id,
            feature_payload=body.feature_payload,
            require_approved=True,
            registry=ml_svc.registry,
            bundle_cache=ml_svc._bundle_cache,
        )
        if pred.availability_status == "UNSUPPORTED_TASK":
            raise DataValidationError(f"UNSUPPORTED_CAPABILITY: {pred.unavailable_reason}")
        return pred.model_dump(mode="json")

    return container.cached_dataset_value(
        "ml_predict",
        params={
            "model_id": model_id,
            "task": body.task,
            "target_id": body.target_id,
            "feature_payload": body.feature_payload,
        },
        compute_fn=_run_predict,
    )


@router.post("/ml/explain")
def explain_ml(
    body: MlPredictV1Request,
    rl: MlPredictRateLimitDep,
    principal: MlPredictDep,
    container: ContainerDep,
) -> dict[str, Any]:
    pred = predict_ml(body=body, _rl=rl, principal=principal, container=container)
    return {
        "prediction_id": pred["prediction_id"],
        "model_id": pred.get("model_id"),
        "status": pred.get("availability_status"),
        "explanations": pred.get("explanations", []),
        "reason": pred.get("unavailable_reason"),
        "non_causal_note": "Feature attributions explain model weights only, not causation.",
    }


@router.post("/knowledge/search")
def knowledge_search(
    body: KnowledgeSearchV1Request,
    _rl: KnowledgeRateLimitDep,
    principal: KnowledgeReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = (_rl, principal)
    flt = RetrievalFilter(
        team_ids=[body.team_id] if body.team_id else [],
        player_ids=[body.player_id] if body.player_id else [],
        map_ids=[body.map_id] if body.map_id else [],
        as_of_date=body.as_of_date,
    )

    def _run_search() -> dict[str, Any]:
        ret = HybridRetrievalEngine(container.settings)
        return ret.search(body.query, mode=body.mode, filters=flt, top_k=body.top_k).model_dump(
            mode="json"
        )

    return container.cached_dataset_value(
        "knowledge_search",
        params={
            "query": body.query,
            "mode": body.mode,
            "team_id": body.team_id,
            "player_id": body.player_id,
            "map_id": body.map_id,
            "as_of_date": body.as_of_date,
            "top_k": body.top_k,
        },
        compute_fn=_run_search,
    )


@router.post("/knowledge/ask")
def knowledge_ask(
    body: KnowledgeAskV1Request,
    _rl: HeavyRateLimitDep,
    principal: KnowledgeReadDep,
    ai_provider: AiProviderDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = (_rl, principal)
    flt = RetrievalFilter(
        team_ids=[body.team_id] if body.team_id else [],
        map_ids=[body.map_id] if body.map_id else [],
    )
    svc = GroundedAnswerService(container.settings, llm_provider=ai_provider)
    return svc.answer(body.query, mode=body.mode, filters=flt, top_k=body.top_k).model_dump(
        mode="json"
    )


@router.get("/knowledge/sources")
def knowledge_sources(
    principal: KnowledgeReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    sources = [s.model_dump(mode="json") for s in build_default_sources(container.settings)]
    return {"items": sources, "count": len(sources)}


@router.get("/knowledge/documents/{document_id}")
def knowledge_document(
    document_id: str,
    principal: KnowledgeReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    store = HybridRetrievalEngine(container.settings).store
    docs = store.list_documents(limit=500)
    match = next((d for d in docs if d["document_id"] == document_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Document `{document_id}` not found.")
    if match.get("access_classification") == "RESTRICTED":
        raise PermissionError("Document is classified RESTRICTED and excluded from retrieval.")
    return match


@router.get("/knowledge/evidence/{evidence_id}")
def knowledge_evidence_lookup(
    evidence_id: str,
    principal: EvidenceReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    store = HybridRetrievalEngine(container.settings).store
    recs = store.get_evidence(evidence_id)
    if not recs:
        raise StorageError(f"Evidence `{evidence_id}` not found.")
    return {"evidence_id": evidence_id, "records": [r.model_dump(mode="json") for r in recs]}


@router.get("/agents/tools")
def list_agent_tools(
    principal: AgentsReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    reg = AgentToolRegistry(container.settings)
    return {
        "items": [
            {
                "tool_name": t.tool_name,
                "description": t.description,
                "required_capabilities": list(t.required_capabilities),
                "evidence_contract": t.evidence_contract,
                "timeout_seconds": t.timeout_seconds,
            }
            for t in reg.list_tools()
        ],
        "direct_public_execution_allowed": False,
    }


@router.get("/agents/workflows")
def list_supported_workflows(principal: AgentsReadDep) -> dict[str, Any]:
    _ = principal
    workflows = [
        {"workflow_type": "direct_question", "description": "Fast single-tool lookup."},
        {"workflow_type": "opponent_scouting", "description": "Team profile & openings."},
        {"workflow_type": "map_preparation", "description": "Map scouting & cast-origin bins."},
        {"workflow_type": "utility_analysis", "description": "Ability usage & sequences."},
        {"workflow_type": "operator_analysis", "description": "Operator POSSESSION/KILL profile."},
        {"workflow_type": "player_profiling", "description": "Individual stint player profile."},
        {"workflow_type": "team_comparison", "description": "Comparable two-team metrics."},
        {"workflow_type": "player_comparison", "description": "Comparable two-player metrics."},
        {"workflow_type": "counter_strategy", "description": "Prioritized recommendations."},
        {"workflow_type": "scenario_analysis", "description": "Historical & ML estimates."},
        {"workflow_type": "full_coaching_report", "description": "Verified coaching report."},
    ]
    return {"items": workflows, "count": len(workflows)}


@router.get("/agents")
def list_agents(
    principal: AgentsReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    readiness = assess_agent_readiness(container.settings)
    statuses = readiness["agent_statuses"]
    return {
        "items": [
            {
                "agent_id": a.agent_id,
                "role_title": a.role_title,
                "availability": statuses.get(a.agent_id, "UNKNOWN"),
                "required_capabilities": list(a.required_capabilities),
                "output_contract": a.output_contract,
                "known_limitations": list(a.known_limitations),
            }
            for a in AGENT_REGISTRY
        ],
        "count": len(AGENT_REGISTRY),
    }


@router.get("/agents/{agent_id}")
def get_agent(
    agent_id: str,
    principal: AgentsReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    readiness = assess_agent_readiness(container.settings)
    statuses = readiness["agent_statuses"]
    entry = next((a for a in AGENT_REGISTRY if a.agent_id == agent_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Agent `{agent_id}` not found.")
    return {
        "agent_id": entry.agent_id,
        "role_title": entry.role_title,
        "availability": statuses.get(entry.agent_id, "UNKNOWN"),
        "responsibilities": list(entry.responsibilities),
        "required_capabilities": list(entry.required_capabilities),
        "allowed_tools": list(entry.allowed_tools),
        "output_contract": entry.output_contract,
        "known_limitations": list(entry.known_limitations),
    }
