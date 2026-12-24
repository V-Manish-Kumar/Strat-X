"""Tasks 24-32: Workflows, Jobs, SSE real-time updates, Conversations, Reports & Evidence."""

from __future__ import annotations

import asyncio
import csv
import io
import json
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Header, Query, Request, Response
from fastapi.responses import StreamingResponse

from stratx.agents.schemas import WorkflowRequest
from stratx.api.dependencies import (
    AiProviderDep,
    ContainerDep,
    ConversationManageDep,
    EvidenceReadDep,
    ReportCreateDep,
    ReportExportDep,
    WorkflowCancelDep,
    WorkflowCreateDep,
    WorkflowRateLimitDep,
    WorkflowReviewDep,
)
from stratx.api.schemas_v1 import (
    BatchEvidenceRequest,
    ConversationCreateRequest,
    ConversationMessageCreateRequest,
    ConversationPatchRequest,
    ReportCreateRequest,
    ReportPatchRequest,
    WorkflowCreateV1Request,
    WorkflowReviewV1Request,
)
from stratx.core.exceptions import StorageError
from stratx.core.security import sanitize_csv_cell, sanitize_export_filename
from stratx.intelligence.tactical.corpus_engine import CorpusTacticalEngine
from stratx.intelligence.tactical.corpus_patterns import build_corpus_scouting_report
from stratx.knowledge.retrieval.hybrid import HybridRetrievalEngine
from stratx.knowledge.tools import AgentKnowledgeToolkit
from stratx.repositories.discovery import parse_filter_context

router = APIRouter(tags=["workflows-conversations-and-reports"])

_TERMINAL_STATES = frozenset(
    {"SUCCEEDED", "PARTIALLY_SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT"}
)


@router.post("/workflows", status_code=202)
def create_workflow(
    body: WorkflowCreateV1Request,
    request: Request,
    _: WorkflowRateLimitDep,
    principal: WorkflowCreateDep,
    _ai_provider: AiProviderDep,
    container: ContainerDep,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", max_length=128)] = None,
) -> dict[str, Any]:
    req = WorkflowRequest(
        query=body.query,
        workflow_type=body.workflow_type,  # type: ignore[arg-type]
        team_id=body.team_id,
        opponent_id=body.opponent_id,
        player_id=body.player_id,
        map_id=body.map_id,
        side=body.side,
        game_patch=body.game_patch,
        as_of_date=body.as_of_date,
        user_composition=body.user_composition,
        require_human_review=body.require_human_review,
        short_report=body.short_report,
    )
    created = container.platform.enqueue_workflow(
        actor=principal,
        request=req,
        correlation_id=str(getattr(request.state, "request_id", None)),
        idempotency_key=idempotency_key,
        dataset_version=container.discovery.dataset_version(),
    )
    container.auth.record_audit_event(
        request_id=str(getattr(request.state, "request_id", "req")),
        actor_user_id=principal.user_id,
        action="workflow.create",
        resource_type="workflow",
        resource_id=created["workflow_id"],
        status_code=202,
    )
    return created


@router.get("/workflows")
def list_workflows(
    principal: WorkflowCreateDep,
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> dict[str, Any]:
    items = container.platform.list_workflows(principal, limit=limit)
    return {"items": items, "count": len(items)}


@router.get("/workflows/{workflow_id}")
def get_workflow(
    workflow_id: str,
    principal: WorkflowCreateDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.get_workflow(workflow_id, principal)


@router.get("/workflows/{workflow_id}/result")
def get_workflow_result(
    workflow_id: str,
    principal: WorkflowCreateDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.get_workflow_result(workflow_id, principal)


@router.get("/workflows/{workflow_id}/trace")
def get_workflow_trace(
    workflow_id: str,
    principal: WorkflowCreateDep,
    container: ContainerDep,
    after_seq: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    events = container.platform.get_workflow_events(workflow_id, principal, after_seq=after_seq)
    return {"workflow_id": workflow_id, "events": events, "count": len(events)}


@router.post("/workflows/{workflow_id}/cancel")
def cancel_workflow(
    workflow_id: str,
    principal: WorkflowCancelDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.cancel_workflow(workflow_id, principal)


@router.post("/workflows/{workflow_id}/resume")
def resume_workflow(
    workflow_id: str,
    principal: WorkflowCreateDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.resume_workflow(workflow_id, principal)


@router.post("/workflows/{workflow_id}/review")
def review_workflow(
    workflow_id: str,
    body: WorkflowReviewV1Request,
    principal: WorkflowReviewDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.review_workflow(
        workflow_id,
        decision=body.decision,
        note=body.note,
        acknowledged_limitations=body.acknowledged_limitations,
        actor=principal,
    )


@router.get("/workflows/{workflow_id}/events")
async def stream_workflow_events(
    workflow_id: str,
    request: Request,
    principal: WorkflowCreateDep,
    container: ContainerDep,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    max_wait_seconds: Annotated[float, Query(ge=0.2, le=30.0)] = 10.0,
) -> StreamingResponse:
    container.platform.get_workflow(workflow_id, principal)
    cursor = int(last_event_id) if last_event_id and last_event_id.isdigit() else 0

    async def _event_stream() -> AsyncIterator[str]:
        nonlocal cursor
        container.active_sse_connections += 1
        deadline = asyncio.get_running_loop().time() + max_wait_seconds
        try:
            while True:
                if await request.is_disconnected():
                    break
                events = await asyncio.to_thread(
                    container.platform.get_workflow_events,
                    workflow_id,
                    principal,
                    after_seq=cursor,
                )
                for ev in events:
                    cursor = int(ev["seq_id"])
                    payload = json.dumps(ev, default=str)
                    yield f"id: {cursor}\nevent: {ev['event_type']}\ndata: {payload}\n\n"
                wf_state = await asyncio.to_thread(
                    container.platform.get_workflow, workflow_id, principal
                )
                if (
                    wf_state["status"] in _TERMINAL_STATES
                    or wf_state["status"] == "WAITING_FOR_REVIEW"
                ):
                    break
                if asyncio.get_running_loop().time() >= deadline:
                    yield ": heartbeat\n\n"
                    break
                yield ": heartbeat\n\n"
                await asyncio.sleep(0.2)
        finally:
            container.active_sse_connections = max(0, container.active_sse_connections - 1)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/jobs")
def list_jobs(
    principal: WorkflowCreateDep,
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> dict[str, Any]:
    items = container.platform.list_jobs(principal, limit=limit)
    return {"items": items, "count": len(items)}


@router.get("/jobs/{job_id}")
def get_job(
    job_id: str,
    principal: WorkflowCreateDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.get_job(job_id, principal)


@router.post("/conversations", status_code=201)
def create_conversation(
    body: ConversationCreateRequest,
    principal: ConversationManageDep,
    _ai_provider: AiProviderDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.create_conversation(
        actor=principal,
        title=body.title,
        selected_team_id=body.selected_team_id,
        selected_player_id=body.selected_player_id,
        selected_map_id=body.selected_map_id,
    )


@router.get("/conversations")
def list_conversations(
    principal: ConversationManageDep,
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> dict[str, Any]:
    items = container.platform.list_conversations(principal, limit=limit)
    return {"items": items, "count": len(items)}


@router.delete("/conversations")
def clear_conversations(
    principal: ConversationManageDep,
    container: ContainerDep,
) -> dict[str, int]:
    """Delete all AI Coach conversations and messages owned by the signed-in user."""
    return {"deleted_count": container.platform.clear_conversations(principal)}


@router.get("/conversations/{conversation_id}")
def get_conversation(
    conversation_id: str,
    principal: ConversationManageDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.get_conversation(conversation_id, principal)


@router.patch("/conversations/{conversation_id}")
def patch_conversation(
    conversation_id: str,
    body: ConversationPatchRequest,
    principal: ConversationManageDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.update_conversation(
        conversation_id,
        principal,
        title=body.title,
        selected_team_id=body.selected_team_id,
        selected_map_id=body.selected_map_id,
    )


@router.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    principal: ConversationManageDep,
    container: ContainerDep,
) -> dict[str, Any]:
    container.platform.delete_conversation(conversation_id, principal)
    return {"deleted": True, "conversation_id": conversation_id}


@router.get("/conversations/{conversation_id}/messages")
def list_conversation_messages(
    conversation_id: str,
    principal: ConversationManageDep,
    container: ContainerDep,
) -> dict[str, Any]:
    msgs = container.platform.list_messages(conversation_id, principal)
    return {"conversation_id": conversation_id, "messages": msgs, "count": len(msgs)}


@router.post("/conversations/{conversation_id}/messages", status_code=202)
def post_conversation_message(
    conversation_id: str,
    body: ConversationMessageCreateRequest,
    request: Request,
    principal: ConversationManageDep,
    _ai_provider: AiProviderDep,
    container: ContainerDep,
) -> dict[str, Any]:
    conv = container.platform.get_conversation(conversation_id, principal)
    req = WorkflowRequest(
        query=body.content,
        team_id=body.team_id or conv.get("selected_team_id"),
        player_id=body.player_id or conv.get("selected_player_id"),
        map_id=body.map_id or conv.get("selected_map_id"),
        session_id=conversation_id,
    )
    queued = container.platform.enqueue_workflow(
        actor=principal,
        request=req,
        conversation_id=conversation_id,
        correlation_id=str(getattr(request.state, "request_id", None)),
        dataset_version=container.discovery.dataset_version(),
    )
    msg_id = container.platform.append_user_message(
        conversation_id=conversation_id,
        actor=principal,
        content=body.content,
        linked_workflow_id=queued["workflow_id"],
    )
    return {"conversation_id": conversation_id, "user_message_id": msg_id, "workflow": queued}


@router.post("/reports", status_code=201)
def create_report(
    body: ReportCreateRequest,
    principal: ReportCreateDep,
    container: ContainerDep,
) -> dict[str, Any]:
    tf = parse_filter_context(team_id=body.team_id, map_id=body.map_id)

    def _compute_rep() -> dict[str, Any]:
        eng = CorpusTacticalEngine(container.settings)
        try:
            return build_corpus_scouting_report(
                eng, tf, include_charts=False, include_predictions=False
            ).model_dump(mode="json")
        finally:
            eng.close()

    rep_dict = container.cached_dataset_value(
        "tactical_overview",
        params={
            "team_id": body.team_id,
            "map_id": body.map_id,
            "side": None,
            "patch": None,
            "last_series": None,
        },
        compute_fn=_compute_rep,
    )
    ov = rep_dict["team_overview"]
    sha = str(rep_dict["dataset_commit_sha"])
    md = (
        f"# {body.title}\n\n"
        f"- **Team:** {ov['team_name']} (`{body.team_id}`)\n"
        f"- **Dataset SHA:** `{sha}`\n"
        f"- **Rounds Won / Played:** "
        f"{ov['rounds_won']} / {ov['rounds_played']}\n\n"
        f"## Limitations\n" + "\n".join(f"- {lim}" for lim in rep_dict["limitations"])
    )
    evs = [f"dataset:{sha[:12]}"] + [
        str(s.get("series_id")) for s in ov.get("recent_series", []) if s.get("series_id")
    ]
    return container.platform.save_direct_report(
        actor=principal,
        title=body.title,
        report_type=body.report_type,
        team_id=body.team_id,
        map_id=body.map_id,
        dataset_version=sha,
        verification_status="VERIFIED",
        content=rep_dict,
        markdown_text=md,
        evidence_refs=evs,
    )


@router.get("/reports")
def list_reports(
    principal: ReportCreateDep,
    container: ContainerDep,
    q: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> dict[str, Any]:
    items = container.platform.list_reports(principal, search=q, limit=limit)
    return {"items": items, "count": len(items)}


@router.get("/reports/{report_id}")
def get_report(
    report_id: str,
    principal: ReportCreateDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.get_report(report_id, principal)


@router.patch("/reports/{report_id}")
def patch_report(
    report_id: str,
    body: ReportPatchRequest,
    principal: ReportCreateDep,
    container: ContainerDep,
) -> dict[str, Any]:
    return container.platform.update_report_title(report_id, principal, title=body.title)


@router.delete("/reports/{report_id}")
def delete_report(
    report_id: str,
    principal: ReportCreateDep,
    container: ContainerDep,
) -> dict[str, Any]:
    container.platform.delete_report(report_id, principal)
    return {"deleted": True, "report_id": report_id}


@router.get("/reports/{report_id}/evidence")
def get_report_evidence(
    report_id: str,
    principal: ReportCreateDep,
    container: ContainerDep,
) -> dict[str, Any]:
    items = container.platform.get_report_evidence(report_id, principal)
    return {"report_id": report_id, "evidence": items, "count": len(items)}


@router.get("/reports/{report_id}/export")
def export_report(
    report_id: str,
    principal: ReportExportDep,
    container: ContainerDep,
    fmt: Literal["json", "markdown", "csv"] = "markdown",
    filename: str | None = None,
) -> Response:
    rep = container.platform.get_report(report_id, principal)
    ext = "md" if fmt == "markdown" else fmt
    safe_name = sanitize_export_filename(
        filename or f"{report_id}_v{rep['current_version']}", ext=ext
    )
    if fmt == "json":
        body = json.dumps(rep, indent=2, default=str)
        media = "application/json"
    elif fmt == "markdown":
        body = str(rep.get("markdown_text") or f"# {rep['title']}\n")
        media = "text/markdown; charset=utf-8"
    else:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["report_id", "title", "dataset_version", "verification_status"])
        writer.writerow(
            [
                sanitize_csv_cell(rep["report_id"]),
                sanitize_csv_cell(rep["title"]),
                sanitize_csv_cell(rep["dataset_version"]),
                sanitize_csv_cell(rep["verification_status"]),
            ]
        )
        body = buf.getvalue()
        media = "text/csv; charset=utf-8"
    return Response(
        content=body,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


@router.get("/evidence/{evidence_id}")
def get_evidence(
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


@router.post("/evidence/batch")
def get_evidence_batch(
    body: BatchEvidenceRequest,
    principal: EvidenceReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    store = HybridRetrievalEngine(container.settings).store
    out: dict[str, list[dict[str, Any]]] = {}
    for eid in body.evidence_ids:
        out[eid] = [r.model_dump(mode="json") for r in store.get_evidence(eid)]
    return {"items": out}


@router.get("/metrics/{metric_id}")
def get_metric_definition(
    metric_id: str,
    principal: EvidenceReadDep,
    container: ContainerDep,
) -> dict[str, Any]:
    _ = principal
    res = AgentKnowledgeToolkit(container.settings).get_metric_definition(metric_id)
    if not res.get("matches"):
        raise StorageError(f"Metric definition `{metric_id}` not found.")
    return res
