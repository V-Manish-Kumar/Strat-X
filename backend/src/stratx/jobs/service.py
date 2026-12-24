"""Tasks 24-31: Durable background jobs, workflows, SSE events, conversations & reports."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from sqlalchemy import delete, func, select, update
from sqlalchemy.engine import CursorResult

from stratx.agents.schemas import WorkflowExecutionResult, WorkflowRequest
from stratx.agents.service import AgentOrchestrationService
from stratx.auth.service import AuthenticatedPrincipal, BackendDatabase
from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError, StorageError
from stratx.jobs.orm import (
    BackgroundJobORM,
    ConversationMessageORM,
    ConversationORM,
    IdempotencyRecordORM,
    ReportEvidenceORM,
    ReportORM,
    ReportVersionORM,
    WorkflowEventORM,
    WorkflowReviewORM,
    WorkflowRunORM,
)

TERMINAL_JOB_STATUSES = frozenset(
    {"SUCCEEDED", "PARTIALLY_SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT"}
)


def _ensure_owner(owner_user_id: str, actor: AuthenticatedPrincipal) -> None:
    if owner_user_id != actor.user_id and "admin" not in actor.roles:
        raise PermissionError("You do not have access to this resource.")


def _req_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


class PersistentPlatformService:
    """Backend persistence & durable job worker for Phase 9 workflows, SSE, chat & reports."""

    def __init__(
        self,
        settings: Settings,
        db: BackendDatabase,
        *,
        agent_service: AgentOrchestrationService | None = None,
        ai_keys: Any | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self._agent_service = agent_service
        self._ai_keys = ai_keys
        self._job_session_ids: dict[str, str] = {}
        self._agent_lock = threading.Lock()
        self._worker_stop = threading.Event()
        self._worker_thread: threading.Thread | None = None

    @property
    def agent_service(self) -> AgentOrchestrationService:
        if self._agent_service is None:
            with self._agent_lock:
                if self._agent_service is None:
                    self._agent_service = AgentOrchestrationService(self.settings)
        return self._agent_service

    # --- Embedded Background Worker Lifecycle (Task 25 & 26) ---

    def start_embedded_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._worker_stop.clear()
        self._worker_thread = threading.Thread(
            target=self.run_worker_loop,
            kwargs={"poll_interval": self.settings.api_worker_poll_interval_seconds},
            daemon=True,
            name="stratx-bg-worker",
        )
        self._worker_thread.start()

    def stop_embedded_worker(self, timeout: float = 3.0) -> None:
        self._worker_stop.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        self._worker_thread = None

    def run_worker_loop(
        self,
        *,
        poll_interval: float = 0.25,
        once: bool = False,
        worker_id: str | None = None,
    ) -> int:
        wid = worker_id or f"wrk_{uuid.uuid4().hex[:8]}"
        processed = 0
        while not self._worker_stop.is_set():
            did_work = self.process_one_job(worker_id=wid)
            if did_work:
                processed += 1
                if once:
                    continue
            else:
                if once:
                    break
                self._worker_stop.wait(timeout=poll_interval)
        return processed

    # --- Workflows & Background Jobs ---

    def check_idempotency(
        self,
        *,
        actor: AuthenticatedPrincipal,
        scope: str,
        idempotency_key: str | None,
        request_payload: dict[str, Any],
    ) -> tuple[int, dict[str, Any]] | None:
        if not idempotency_key:
            return None
        rhash = _req_hash(request_payload)
        with self.db.session() as db:
            rec = db.execute(
                select(IdempotencyRecordORM).where(
                    IdempotencyRecordORM.owner_user_id == actor.user_id,
                    IdempotencyRecordORM.scope == scope,
                    IdempotencyRecordORM.idempotency_key == idempotency_key,
                )
            ).scalar_one_or_none()
            if rec is None:
                return None
            if rec.request_hash != rhash:
                raise ValueError("Idempotency-Key reused with a different request payload.")
            return rec.status_code, json.loads(rec.response_json)

    def count_active_jobs_for_user(self, user_id: str) -> int:
        with self.db.session() as db:
            cnt = db.execute(
                select(func.count(BackgroundJobORM.job_id)).where(
                    BackgroundJobORM.owner_user_id == user_id,
                    BackgroundJobORM.status.in_(("QUEUED", "RUNNING")),
                )
            ).scalar_one()
            return int(cnt or 0)

    def enqueue_workflow(
        self,
        *,
        actor: AuthenticatedPrincipal,
        request: WorkflowRequest,
        conversation_id: str | None = None,
        correlation_id: str | None = None,
        idempotency_key: str | None = None,
        dataset_version: str = "unknown",
    ) -> dict[str, Any]:
        payload_dict = request.model_dump(mode="json")
        cached = self.check_idempotency(
            actor=actor,
            scope="workflow_create",
            idempotency_key=idempotency_key,
            request_payload=payload_dict,
        )
        if cached is not None:
            return cached[1]

        active_jobs = self.count_active_jobs_for_user(actor.user_id)
        if active_jobs >= self.settings.rate_limit_max_concurrent_jobs_per_user:
            raise OverflowError(
                f"Concurrent active job limit exceeded "
                f"({self.settings.rate_limit_max_concurrent_jobs_per_user})."
            )

        now = datetime.now(UTC)
        wf_id = f"wf_{uuid.uuid4().hex[:12]}"
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        wf_type = request.workflow_type or "auto"

        with self.db.session() as db:
            db.add(
                BackgroundJobORM(
                    job_id=job_id,
                    workflow_id=wf_id,
                    owner_user_id=actor.user_id,
                    job_type="agent_workflow",
                    status="QUEUED",
                    payload_json=json.dumps(payload_dict),
                    completed_steps=0,
                    total_steps=None,
                    retry_count=0,
                    max_retries=1,
                    correlation_id=correlation_id,
                    created_at=now,
                    updated_at=now,
                )
            )
            db.add(
                WorkflowRunORM(
                    workflow_id=wf_id,
                    job_id=job_id,
                    owner_user_id=actor.user_id,
                    conversation_id=conversation_id,
                    workflow_type=wf_type,
                    status="QUEUED",
                    human_review_status="PENDING_REVIEW"
                    if request.require_human_review
                    else "NOT_REQUIRED",
                    dataset_version=dataset_version,
                    request_json=json.dumps(payload_dict),
                    created_at=now,
                    updated_at=now,
                )
            )
            db.flush()
            self._add_event_in_tx(
                db,
                workflow_id=wf_id,
                event_type="workflow.queued",
                summary=f"Workflow queued cleanly for query: {request.query[:120]}",
                progress={"completed_steps": 0, "total_steps": None},
                result_ref=job_id,
            )
            resp = {
                "workflow_id": wf_id,
                "job_id": job_id,
                "status": "QUEUED",
                "workflow_type": wf_type,
                "created_at": now.isoformat(),
            }
            if actor.session_id:
                with self._agent_lock:
                    self._job_session_ids[job_id] = actor.session_id
            if idempotency_key:
                db.add(
                    IdempotencyRecordORM(
                        record_id=f"idem_{uuid.uuid4().hex[:12]}",
                        owner_user_id=actor.user_id,
                        scope="workflow_create",
                        idempotency_key=idempotency_key,
                        request_hash=_req_hash(payload_dict),
                        resource_id=wf_id,
                        status_code=202,
                        response_json=json.dumps(resp),
                        created_at=now,
                    )
                )
        return resp

    def _add_event_in_tx(
        self,
        db: Any,
        *,
        workflow_id: str,
        event_type: str,
        summary: str,
        agent_id: str | None = None,
        task_id: str | None = None,
        progress: dict[str, Any] | None = None,
        result_ref: str | None = None,
    ) -> None:
        db.add(
            WorkflowEventORM(
                event_id=f"evt_{uuid.uuid4().hex[:14]}",
                workflow_id=workflow_id,
                event_type=event_type,
                agent_id=agent_id,
                task_id=task_id,
                summary=summary[:500],
                progress_json=json.dumps(progress or {}),
                result_ref=result_ref,
                created_at=datetime.now(UTC),
            )
        )

    def recover_stale_jobs(self) -> int:
        """Recover crashed RUNNING jobs whose worker leases expired."""
        now = datetime.now(UTC)
        recovered = 0
        with self.db.session() as db:
            stale = (
                db.execute(
                    select(BackgroundJobORM).where(
                        BackgroundJobORM.status == "RUNNING",
                        BackgroundJobORM.lease_expires_at.is_not(None),
                        BackgroundJobORM.lease_expires_at < now,
                    )
                )
                .scalars()
                .all()
            )
            for job in stale:
                if job.retry_count < job.max_retries:
                    job.status = "QUEUED"
                    job.retry_count += 1
                    job.worker_id = None
                    job.lease_expires_at = None
                    job.error_category = "WORKER_LEASE_EXPIRED_RECOVERED"
                    job.updated_at = now
                    if job.workflow_id:
                        wf = db.get(WorkflowRunORM, job.workflow_id)
                        if wf is not None:
                            wf.status = "QUEUED"
                            wf.updated_at = now
                        self._add_event_in_tx(
                            db,
                            workflow_id=job.workflow_id,
                            event_type="workflow.queued",
                            summary=f"Recovered abandoned job for retry #{job.retry_count}.",
                        )
                else:
                    job.status = "FAILED"
                    job.error_category = "WORKER_LEASE_EXPIRED"
                    job.error_message = "Worker lease expired after max retries."
                    job.completed_at = now
                    job.updated_at = now
                    with self._agent_lock:
                        self._job_session_ids.pop(job.job_id, None)
                    if job.workflow_id:
                        wf = db.get(WorkflowRunORM, job.workflow_id)
                        if wf is not None:
                            wf.status = "FAILED"
                            wf.updated_at = now
                        self._add_event_in_tx(
                            db,
                            workflow_id=job.workflow_id,
                            event_type="workflow.failed",
                            summary="Workflow failed after worker crash recovery limit.",
                        )
                recovered += 1
        return recovered

    def process_one_job(self, *, worker_id: str) -> bool:
        """Atomically claim and execute one persistent background job."""
        self.recover_stale_jobs()
        now = datetime.now(UTC)
        lease_until = now + timedelta(seconds=300)
        claimed_job_id: str | None = None
        claimed_wf_id: str | None = None
        payload_json = "{}"
        owner_id = ""
        conv_id: str | None = None

        with self.db.session() as db:
            stmt = (
                select(BackgroundJobORM)
                .where(BackgroundJobORM.status == "QUEUED")
                .order_by(BackgroundJobORM.created_at.asc())
            )
            if self.db.dialect == "postgresql":
                stmt = stmt.with_for_update(skip_locked=True)
            job = db.execute(stmt.limit(1)).scalar_one_or_none()
            if job is None:
                return False
            res = db.execute(
                update(BackgroundJobORM)
                .where(
                    BackgroundJobORM.job_id == job.job_id,
                    BackgroundJobORM.status == "QUEUED",
                )
                .values(
                    status="RUNNING",
                    worker_id=worker_id,
                    lease_expires_at=lease_until,
                    started_at=job.started_at or now,
                    updated_at=now,
                )
            )
            if cast(CursorResult[Any], res).rowcount == 0:
                return False
            claimed_job_id = job.job_id
            claimed_wf_id = job.workflow_id
            payload_json = job.payload_json
            owner_id = job.owner_user_id
            if claimed_wf_id:
                wf = db.get(WorkflowRunORM, claimed_wf_id)
                if wf is not None:
                    wf.status = "RUNNING"
                    wf.updated_at = now
                    conv_id = wf.conversation_id
                self._add_event_in_tx(
                    db,
                    workflow_id=claimed_wf_id,
                    event_type="workflow.started",
                    summary=f"Worker `{worker_id}` claimed and started execution.",
                )

        if claimed_job_id is None or claimed_wf_id is None:
            return False

        # Execute Phase 8 orchestration synchronously on the worker thread
        t0 = time.perf_counter()
        try:
            req = WorkflowRequest.model_validate_json(payload_json)
            with self._agent_lock:
                sess_id = self._job_session_ids.pop(claimed_job_id, None)
            user_llm = (
                self._ai_keys.build_provider(
                    self.settings,
                    user_id=owner_id,
                    session_id=sess_id,
                )
                if self._ai_keys is not None and owner_id
                else None
            )
            if user_llm is not None:
                result = self.agent_service.run_workflow(req, llm_provider=user_llm)
            else:
                result = self.agent_service.run_workflow(req)
            self._finalize_workflow_success(
                job_id=claimed_job_id,
                workflow_id=claimed_wf_id,
                owner_user_id=owner_id,
                conversation_id=conv_id,
                result=result,
                elapsed=round(time.perf_counter() - t0, 3),
            )
        except Exception as exc:
            self._finalize_workflow_failure(
                job_id=claimed_job_id,
                workflow_id=claimed_wf_id,
                error_category=type(exc).__name__,
                error_message=str(exc),
                elapsed=round(time.perf_counter() - t0, 3),
            )
        return True

    def _finalize_workflow_success(
        self,
        *,
        job_id: str,
        workflow_id: str,
        owner_user_id: str,
        conversation_id: str | None,
        result: WorkflowExecutionResult,
        elapsed: float,
    ) -> None:
        now = datetime.now(UTC)
        with self.db.session() as db:
            job = db.get(BackgroundJobORM, job_id)
            wf = db.get(WorkflowRunORM, workflow_id)
            if job is None or wf is None:
                return

            # Honor mid-flight cancellation request cleanly
            if job.status in {"CANCELLATION_REQUESTED", "CANCELLED"}:
                job.status = "CANCELLED"
                job.completed_at = now
                job.updated_at = now
                wf.status = "CANCELLED"
                wf.updated_at = now
                self._add_event_in_tx(
                    db,
                    workflow_id=workflow_id,
                    event_type="workflow.cancelled",
                    summary="Workflow stopped per user cancellation request.",
                )
                return

            # Emit bounded Phase 8 execution traces cleanly as SSE events
            if result.plan is not None:
                self._add_event_in_tx(
                    db,
                    workflow_id=workflow_id,
                    event_type="plan.created",
                    agent_id="supervisor",
                    summary=result.plan.rationale,
                    progress={
                        "completed_steps": 1,
                        "total_steps": len(result.plan.tasks) + 1,
                    },
                )
            for t in result.tool_executions:
                self._add_event_in_tx(
                    db,
                    workflow_id=workflow_id,
                    event_type="tool.completed",
                    agent_id=t.agent_id,
                    task_id=t.task_id,
                    summary=f"{t.tool_name}: {t.status} ({t.duration_ms} ms)",
                )
            if result.verification is not None:
                self._add_event_in_tx(
                    db,
                    workflow_id=workflow_id,
                    event_type="verification.completed",
                    agent_id="evidence_agent",
                    summary=(
                        f"Verification={result.verification.overall_status} "
                        f"({result.verification.verified_count} verified, "
                        f"{result.verification.unsupported_count} unsupported)"
                    ),
                )

            saved_report_id: str | None = None
            if result.report is not None:
                saved_report_id = self._persist_report_in_tx(
                    db,
                    owner_user_id=owner_user_id,
                    workflow_id=workflow_id,
                    result=result,
                    now=now,
                )
                self._add_event_in_tx(
                    db,
                    workflow_id=workflow_id,
                    event_type="report.generated",
                    agent_id="report_agent",
                    summary=f"Generated verified report `{saved_report_id}`.",
                    result_ref=saved_report_id,
                )

            if conversation_id:
                conv = db.get(ConversationORM, conversation_id)
                if conv is not None:
                    summary_text = (
                        result.report.markdown_text
                        if result.report is not None and result.report.markdown_text
                        else "; ".join(f.interpretation for f in result.findings[:3])
                        or result.execution_status
                    )
                    ev_refs = (
                        list(result.report.evidence_references[:20])
                        if result.report is not None
                        else []
                    )
                    lims = list(result.limitations[:10])
                    db.add(
                        ConversationMessageORM(
                            message_id=f"msg_{uuid.uuid4().hex[:12]}",
                            conversation_id=conversation_id,
                            role="assistant",
                            content=summary_text[:12_000],
                            linked_workflow_id=workflow_id,
                            evidence_refs_json=json.dumps(ev_refs),
                            limitations_json=json.dumps(lims),
                            created_at=now,
                        )
                    )
                    conv.updated_at = now

            if result.execution_status == "WAITING_HUMAN_REVIEW":
                job_status = "WAITING_FOR_REVIEW"
                term_evt = "review.required"
            elif result.execution_status == "COMPLETED":
                job_status = "SUCCEEDED"
                term_evt = "workflow.completed"
            elif result.execution_status == "COMPLETED_PARTIAL":
                job_status = "PARTIALLY_SUCCEEDED"
                term_evt = "workflow.completed"
            elif any("duration" in r for r in result.budget_usage.exhausted_reasons):
                job_status = "TIMED_OUT"
                term_evt = "workflow.failed"
            else:
                job_status = "FAILED"
                term_evt = "workflow.failed"

            wf.workflow_type = result.workflow_type
            wf.status = job_status
            wf.human_review_status = result.human_review_status
            wf.dataset_version = result.dataset_version
            wf.result_json = result.model_dump_json()
            wf.report_id = saved_report_id
            wf.elapsed_seconds = elapsed
            wf.updated_at = now

            total_tasks = len(result.plan.tasks) if result.plan else len(result.completed_tasks)
            job.status = job_status
            job.completed_steps = len(result.completed_tasks)
            job.total_steps = max(total_tasks, len(result.completed_tasks))
            job.result_ref = saved_report_id or workflow_id
            job.completed_at = None if job_status == "WAITING_FOR_REVIEW" else now
            job.updated_at = now

            self._add_event_in_tx(
                db,
                workflow_id=workflow_id,
                event_type=term_evt,
                summary=f"Workflow finished with status `{job_status}` in {elapsed}s.",
                progress={"completed_steps": job.completed_steps, "total_steps": job.total_steps},
                result_ref=job.result_ref,
            )

    def _finalize_workflow_failure(
        self,
        *,
        job_id: str,
        workflow_id: str,
        error_category: str,
        error_message: str,
        elapsed: float,
    ) -> None:
        now = datetime.now(UTC)
        with self.db.session() as db:
            job = db.get(BackgroundJobORM, job_id)
            wf = db.get(WorkflowRunORM, workflow_id)
            if job is not None:
                job.status = "FAILED"
                job.error_category = error_category[:64]
                job.error_message = error_message[:1000]
                job.completed_at = now
                job.updated_at = now
            if wf is not None:
                wf.status = "FAILED"
                wf.elapsed_seconds = elapsed
                wf.updated_at = now
            self._add_event_in_tx(
                db,
                workflow_id=workflow_id,
                event_type="workflow.failed",
                summary=f"{error_category}: {error_message[:250]}",
            )

    def _persist_report_in_tx(
        self,
        db: Any,
        *,
        owner_user_id: str,
        workflow_id: str,
        result: WorkflowExecutionResult,
        now: datetime,
    ) -> str:
        assert result.report is not None
        rep = result.report
        rid = rep.report_id
        team_id = (
            str(rep.analysis_scope.get("team_id")) if rep.analysis_scope.get("team_id") else None
        )
        map_id = str(rep.analysis_scope.get("map_id")) if rep.analysis_scope.get("map_id") else None
        title = (
            rep.executive_summary.strip()[:120]
            or f"{rep.workflow_type.replace('_', ' ').title()} ({rid})"
        )
        ver_status = (
            result.verification.overall_status if result.verification is not None else "VERIFIED"
        )
        existing = db.get(ReportORM, rid)
        if existing is None:
            db.add(
                ReportORM(
                    report_id=rid,
                    owner_user_id=owner_user_id,
                    title=title,
                    report_type=rep.workflow_type,
                    team_id=team_id,
                    map_id=map_id,
                    dataset_version=result.dataset_version,
                    verification_status=ver_status,
                    current_version=1,
                    source_workflow_id=workflow_id,
                    created_at=now,
                    updated_at=now,
                )
            )
            db.flush()
            ver_num = 1
        else:
            ver_num = existing.current_version + 1
            existing.current_version = ver_num
            existing.updated_at = now

        db.add(
            ReportVersionORM(
                version_id=f"repv_{uuid.uuid4().hex[:12]}",
                report_id=rid,
                version=ver_num,
                dataset_version=result.dataset_version,
                filters_json=json.dumps({"team_id": team_id, "map_id": map_id}),
                model_versions_json=json.dumps(
                    [f.model_version for f in result.findings if f.model_version]
                ),
                content_json=rep.model_dump_json(),
                markdown_text=rep.markdown_text,
                created_at=now,
            )
        )
        for ev in rep.evidence_references[:50]:
            db.add(
                ReportEvidenceORM(
                    id=f"rev_{uuid.uuid4().hex[:14]}",
                    report_id=rid,
                    evidence_ref=str(ev)[:128],
                    source_category="VERIFIED_WORKFLOW_EVIDENCE",
                    summary=f"Referenced in {rid} v{ver_num}",
                )
            )
        return rid

    # --- Query & Ownership-Checked Operations ---

    def list_workflows(
        self, actor: AuthenticatedPrincipal, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self.db.session() as db:
            stmt = select(WorkflowRunORM).order_by(WorkflowRunORM.created_at.desc()).limit(limit)
            if "admin" not in actor.roles:
                stmt = stmt.where(WorkflowRunORM.owner_user_id == actor.user_id)
            rows = db.execute(stmt).scalars().all()
            return [
                {
                    "workflow_id": r.workflow_id,
                    "job_id": r.job_id,
                    "owner_user_id": r.owner_user_id,
                    "workflow_type": r.workflow_type,
                    "status": r.status,
                    "human_review_status": r.human_review_status,
                    "dataset_version": r.dataset_version,
                    "report_id": r.report_id,
                    "elapsed_seconds": r.elapsed_seconds,
                    "created_at": r.created_at.isoformat(),
                    "updated_at": r.updated_at.isoformat(),
                }
                for r in rows
            ]

    def get_workflow(self, workflow_id: str, actor: AuthenticatedPrincipal) -> dict[str, Any]:
        with self.db.session() as db:
            wf = db.get(WorkflowRunORM, workflow_id)
            if wf is None:
                raise StorageError(f"Workflow `{workflow_id}` not found.")
            _ensure_owner(wf.owner_user_id, actor)
            job = db.get(BackgroundJobORM, wf.job_id)
            return {
                "workflow_id": wf.workflow_id,
                "job_id": wf.job_id,
                "owner_user_id": wf.owner_user_id,
                "conversation_id": wf.conversation_id,
                "workflow_type": wf.workflow_type,
                "status": wf.status,
                "human_review_status": wf.human_review_status,
                "dataset_version": wf.dataset_version,
                "report_id": wf.report_id,
                "elapsed_seconds": wf.elapsed_seconds,
                "completed_steps": job.completed_steps if job else 0,
                "total_steps": job.total_steps if job else None,
                "created_at": wf.created_at.isoformat(),
                "updated_at": wf.updated_at.isoformat(),
            }

    def get_workflow_result(
        self, workflow_id: str, actor: AuthenticatedPrincipal
    ) -> dict[str, Any]:
        with self.db.session() as db:
            wf = db.get(WorkflowRunORM, workflow_id)
            if wf is None:
                raise StorageError(f"Workflow `{workflow_id}` not found.")
            _ensure_owner(wf.owner_user_id, actor)
            if not wf.result_json:
                return {"workflow_id": wf.workflow_id, "status": wf.status, "result": None}
            return {
                "workflow_id": wf.workflow_id,
                "status": wf.status,
                "result": json.loads(wf.result_json),
            }

    def get_workflow_events(
        self, workflow_id: str, actor: AuthenticatedPrincipal, *, after_seq: int = 0
    ) -> list[dict[str, Any]]:
        with self.db.session() as db:
            wf = db.get(WorkflowRunORM, workflow_id)
            if wf is None:
                raise StorageError(f"Workflow `{workflow_id}` not found.")
            _ensure_owner(wf.owner_user_id, actor)
            rows = (
                db.execute(
                    select(WorkflowEventORM)
                    .where(
                        WorkflowEventORM.workflow_id == workflow_id,
                        WorkflowEventORM.seq_id > after_seq,
                    )
                    .order_by(WorkflowEventORM.seq_id.asc())
                )
                .scalars()
                .all()
            )
            return [
                {
                    "seq_id": r.seq_id,
                    "event_id": r.event_id,
                    "workflow_id": r.workflow_id,
                    "event_type": r.event_type,
                    "agent_id": r.agent_id,
                    "task_id": r.task_id,
                    "summary": r.summary,
                    "progress": json.loads(r.progress_json),
                    "result_ref": r.result_ref,
                    "timestamp": r.created_at.isoformat(),
                }
                for r in rows
            ]

    def cancel_workflow(self, workflow_id: str, actor: AuthenticatedPrincipal) -> dict[str, Any]:
        now = datetime.now(UTC)
        with self.db.session() as db:
            wf = db.get(WorkflowRunORM, workflow_id)
            if wf is None:
                raise StorageError(f"Workflow `{workflow_id}` not found.")
            _ensure_owner(wf.owner_user_id, actor)
            if wf.status in TERMINAL_JOB_STATUSES:
                return {"workflow_id": workflow_id, "status": wf.status, "changed": False}
            job = db.get(BackgroundJobORM, wf.job_id)
            new_status = (
                "CANCELLED"
                if wf.status in {"QUEUED", "WAITING_FOR_REVIEW"}
                else "CANCELLATION_REQUESTED"
            )
            wf.status = new_status
            wf.updated_at = now
            if job is not None:
                job.status = new_status
                job.updated_at = now
                if new_status == "CANCELLED":
                    job.completed_at = now
                    with self._agent_lock:
                        self._job_session_ids.pop(job.job_id, None)
            self._add_event_in_tx(
                db,
                workflow_id=workflow_id,
                event_type="workflow.cancelled"
                if new_status == "CANCELLED"
                else "workflow.cancellation_requested",
                summary=f"Cancellation `{new_status}` requested by `{actor.username}`.",
            )
            return {"workflow_id": workflow_id, "status": new_status, "changed": True}

    def review_workflow(
        self,
        workflow_id: str,
        *,
        decision: str,
        note: str | None,
        acknowledged_limitations: bool,
        actor: AuthenticatedPrincipal,
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        with self.db.session() as db:
            wf = db.get(WorkflowRunORM, workflow_id)
            if wf is None:
                raise StorageError(f"Workflow `{workflow_id}` not found.")
            if not actor.has_permission("workflows:review") and "admin" not in actor.roles:
                raise PermissionError("Missing required permission `workflows:review`.")
            if wf.status != "WAITING_FOR_REVIEW":
                raise DataValidationError(
                    f"Workflow `{workflow_id}` is `{wf.status}`, not `WAITING_FOR_REVIEW`."
                )
            dec = decision.upper()
            db.add(
                WorkflowReviewORM(
                    review_id=f"rev_{uuid.uuid4().hex[:12]}",
                    workflow_id=workflow_id,
                    reviewer_user_id=actor.user_id,
                    decision=dec,
                    note=note,
                    acknowledged_limitations=acknowledged_limitations,
                    created_at=now,
                )
            )
            wf.human_review_status = dec
            wf.status = "SUCCEEDED" if dec in {"APPROVED", "ACKNOWLEDGED"} else "FAILED"
            wf.updated_at = now
            job = db.get(BackgroundJobORM, wf.job_id)
            if job is not None:
                job.status = wf.status
                job.completed_at = now
                job.updated_at = now
            self._add_event_in_tx(
                db,
                workflow_id=workflow_id,
                event_type="workflow.completed" if wf.status == "SUCCEEDED" else "workflow.failed",
                summary=f"Human review recorded: `{dec}` by `{actor.username}`.",
            )
            return {"workflow_id": workflow_id, "status": wf.status, "human_review_status": dec}

    def resume_workflow(self, workflow_id: str, actor: AuthenticatedPrincipal) -> dict[str, Any]:
        now = datetime.now(UTC)
        with self.db.session() as db:
            wf = db.get(WorkflowRunORM, workflow_id)
            if wf is None:
                raise StorageError(f"Workflow `{workflow_id}` not found.")
            _ensure_owner(wf.owner_user_id, actor)
            if wf.status in {"CANCELLED", "CANCELLATION_REQUESTED"}:
                raise DataValidationError(f"Cancelled workflow `{workflow_id}` cannot resume.")
            if wf.status in {"SUCCEEDED", "WAITING_FOR_REVIEW"}:
                return {"workflow_id": workflow_id, "status": wf.status, "requeued": False}
            wf.status = "QUEUED"
            wf.updated_at = now
            job = db.get(BackgroundJobORM, wf.job_id)
            if job is not None:
                job.status = "QUEUED"
                job.retry_count += 1
                job.updated_at = now
            self._add_event_in_tx(
                db,
                workflow_id=workflow_id,
                event_type="workflow.queued",
                summary=f"Workflow requeued for recovery by `{actor.username}`.",
            )
            return {"workflow_id": workflow_id, "status": "QUEUED", "requeued": True}

    def list_jobs(self, actor: AuthenticatedPrincipal, *, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.session() as db:
            stmt = (
                select(BackgroundJobORM).order_by(BackgroundJobORM.created_at.desc()).limit(limit)
            )
            if "admin" not in actor.roles:
                stmt = stmt.where(BackgroundJobORM.owner_user_id == actor.user_id)
            return [
                {
                    "job_id": j.job_id,
                    "workflow_id": j.workflow_id,
                    "owner_user_id": j.owner_user_id,
                    "job_type": j.job_type,
                    "status": j.status,
                    "completed_steps": j.completed_steps,
                    "total_steps": j.total_steps,
                    "retry_count": j.retry_count,
                    "result_ref": j.result_ref,
                    "created_at": j.created_at.isoformat(),
                    "updated_at": j.updated_at.isoformat(),
                }
                for j in db.execute(stmt).scalars().all()
            ]

    def get_job(self, job_id: str, actor: AuthenticatedPrincipal) -> dict[str, Any]:
        with self.db.session() as db:
            j = db.get(BackgroundJobORM, job_id)
            if j is None:
                raise StorageError(f"Job `{job_id}` not found.")
            _ensure_owner(j.owner_user_id, actor)
            return {
                "job_id": j.job_id,
                "workflow_id": j.workflow_id,
                "owner_user_id": j.owner_user_id,
                "job_type": j.job_type,
                "status": j.status,
                "completed_steps": j.completed_steps,
                "total_steps": j.total_steps,
                "retry_count": j.retry_count,
                "error_category": j.error_category,
                "error_message": j.error_message,
                "result_ref": j.result_ref,
                "correlation_id": j.correlation_id,
                "created_at": j.created_at.isoformat(),
                "started_at": j.started_at.isoformat() if j.started_at else None,
                "completed_at": j.completed_at.isoformat() if j.completed_at else None,
                "updated_at": j.updated_at.isoformat(),
            }

    # --- Conversations (Task 28) ---

    def create_conversation(
        self,
        *,
        actor: AuthenticatedPrincipal,
        title: str,
        selected_team_id: str | None = None,
        selected_player_id: str | None = None,
        selected_map_id: str | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        cid = f"conv_{uuid.uuid4().hex[:12]}"
        with self.db.session() as db:
            db.add(
                ConversationORM(
                    conversation_id=cid,
                    owner_user_id=actor.user_id,
                    title=title.strip()[:200] or "New Scouting Session",
                    selected_team_id=selected_team_id,
                    selected_player_id=selected_player_id,
                    selected_map_id=selected_map_id,
                    filters_json="{}",
                    created_at=now,
                    updated_at=now,
                )
            )
        return {
            "conversation_id": cid,
            "owner_user_id": actor.user_id,
            "title": title.strip()[:200] or "New Scouting Session",
            "selected_team_id": selected_team_id,
            "selected_player_id": selected_player_id,
            "selected_map_id": selected_map_id,
            "created_at": now.isoformat(),
        }

    def list_conversations(
        self, actor: AuthenticatedPrincipal, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self.db.session() as db:
            stmt = select(ConversationORM).order_by(ConversationORM.updated_at.desc()).limit(limit)
            if "admin" not in actor.roles:
                stmt = stmt.where(ConversationORM.owner_user_id == actor.user_id)
            return [
                {
                    "conversation_id": c.conversation_id,
                    "owner_user_id": c.owner_user_id,
                    "title": c.title,
                    "selected_team_id": c.selected_team_id,
                    "selected_player_id": c.selected_player_id,
                    "selected_map_id": c.selected_map_id,
                    "updated_at": c.updated_at.isoformat(),
                }
                for c in db.execute(stmt).scalars().all()
            ]

    def get_conversation(
        self, conversation_id: str, actor: AuthenticatedPrincipal
    ) -> dict[str, Any]:
        with self.db.session() as db:
            c = db.get(ConversationORM, conversation_id)
            if c is None:
                raise StorageError(f"Conversation `{conversation_id}` not found.")
            _ensure_owner(c.owner_user_id, actor)
            return {
                "conversation_id": c.conversation_id,
                "owner_user_id": c.owner_user_id,
                "title": c.title,
                "selected_team_id": c.selected_team_id,
                "selected_player_id": c.selected_player_id,
                "selected_map_id": c.selected_map_id,
                "filters": json.loads(c.filters_json),
                "created_at": c.created_at.isoformat(),
                "updated_at": c.updated_at.isoformat(),
            }

    def update_conversation(
        self,
        conversation_id: str,
        actor: AuthenticatedPrincipal,
        *,
        title: str | None = None,
        selected_team_id: str | None = None,
        selected_map_id: str | None = None,
    ) -> dict[str, Any]:
        with self.db.session() as db:
            c = db.get(ConversationORM, conversation_id)
            if c is None:
                raise StorageError(f"Conversation `{conversation_id}` not found.")
            _ensure_owner(c.owner_user_id, actor)
            if title is not None:
                c.title = title.strip()[:200]
            if selected_team_id is not None:
                c.selected_team_id = selected_team_id
            if selected_map_id is not None:
                c.selected_map_id = selected_map_id
            c.updated_at = datetime.now(UTC)
            return {
                "conversation_id": c.conversation_id,
                "title": c.title,
                "selected_team_id": c.selected_team_id,
                "selected_map_id": c.selected_map_id,
                "updated_at": c.updated_at.isoformat(),
            }

    def clear_conversations(self, actor: AuthenticatedPrincipal) -> int:
        """Clear only the caller's chats, including those outside the history page."""
        with self.db.session() as db:
            # Messages cascade with their conversation. Workflows and reports are independent.
            result = db.execute(
                delete(ConversationORM).where(ConversationORM.owner_user_id == actor.user_id)
            )
            return cast(CursorResult[Any], result).rowcount

    def delete_conversation(self, conversation_id: str, actor: AuthenticatedPrincipal) -> bool:
        with self.db.session() as db:
            c = db.get(ConversationORM, conversation_id)
            if c is None:
                raise StorageError(f"Conversation `{conversation_id}` not found.")
            _ensure_owner(c.owner_user_id, actor)
            db.delete(c)
        return True

    def list_messages(
        self, conversation_id: str, actor: AuthenticatedPrincipal
    ) -> list[dict[str, Any]]:
        with self.db.session() as db:
            c = db.get(ConversationORM, conversation_id)
            if c is None:
                raise StorageError(f"Conversation `{conversation_id}` not found.")
            _ensure_owner(c.owner_user_id, actor)
            msgs = (
                db.execute(
                    select(ConversationMessageORM)
                    .where(ConversationMessageORM.conversation_id == conversation_id)
                    .order_by(ConversationMessageORM.created_at.asc())
                )
                .scalars()
                .all()
            )
            return [
                {
                    "message_id": m.message_id,
                    "role": m.role,
                    "content": m.content,
                    "linked_workflow_id": m.linked_workflow_id,
                    "evidence_refs": json.loads(m.evidence_refs_json),
                    "limitations": json.loads(m.limitations_json),
                    "created_at": m.created_at.isoformat(),
                }
                for m in msgs
            ]

    def append_user_message(
        self,
        *,
        conversation_id: str,
        actor: AuthenticatedPrincipal,
        content: str,
        linked_workflow_id: str | None = None,
    ) -> str:
        now = datetime.now(UTC)
        mid = f"msg_{uuid.uuid4().hex[:12]}"
        with self.db.session() as db:
            c = db.get(ConversationORM, conversation_id)
            if c is None:
                raise StorageError(f"Conversation `{conversation_id}` not found.")
            _ensure_owner(c.owner_user_id, actor)
            db.add(
                ConversationMessageORM(
                    message_id=mid,
                    conversation_id=conversation_id,
                    role="user",
                    content=content.strip(),
                    linked_workflow_id=linked_workflow_id,
                    evidence_refs_json="[]",
                    limitations_json="[]",
                    created_at=now,
                )
            )
            c.updated_at = now
        return mid

    # --- Reports Management (Task 30 & 31) ---

    def save_direct_report(
        self,
        *,
        actor: AuthenticatedPrincipal,
        title: str,
        report_type: str,
        team_id: str | None,
        map_id: str | None,
        dataset_version: str,
        verification_status: str,
        content: dict[str, Any],
        markdown_text: str,
        evidence_refs: list[str],
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        rid = str(content.get("report_id") or f"rep_{uuid.uuid4().hex[:12]}")
        with self.db.session() as db:
            db.add(
                ReportORM(
                    report_id=rid,
                    owner_user_id=actor.user_id,
                    title=title[:256],
                    report_type=report_type,
                    team_id=team_id,
                    map_id=map_id,
                    dataset_version=dataset_version,
                    verification_status=verification_status,
                    current_version=1,
                    created_at=now,
                    updated_at=now,
                )
            )
            db.flush()
            db.add(
                ReportVersionORM(
                    version_id=f"repv_{uuid.uuid4().hex[:12]}",
                    report_id=rid,
                    version=1,
                    dataset_version=dataset_version,
                    filters_json=json.dumps({"team_id": team_id, "map_id": map_id}),
                    model_versions_json="[]",
                    content_json=json.dumps(content, default=str),
                    markdown_text=markdown_text,
                    created_at=now,
                )
            )
            for ev in evidence_refs[:50]:
                db.add(
                    ReportEvidenceORM(
                        id=f"rev_{uuid.uuid4().hex[:14]}",
                        report_id=rid,
                        evidence_ref=str(ev)[:128],
                        source_category="REPORT_EVIDENCE",
                        summary=f"Bound to `{rid}` v1",
                    )
                )
        return {"report_id": rid, "title": title, "version": 1, "created_at": now.isoformat()}

    def list_reports(
        self,
        actor: AuthenticatedPrincipal,
        *,
        search: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with self.db.session() as db:
            stmt = select(ReportORM).order_by(ReportORM.updated_at.desc()).limit(limit)
            if "admin" not in actor.roles:
                stmt = stmt.where(ReportORM.owner_user_id == actor.user_id)
            if search:
                stmt = stmt.where(ReportORM.title.ilike(f"%{search.strip()}%"))
            return [
                {
                    "report_id": r.report_id,
                    "owner_user_id": r.owner_user_id,
                    "title": r.title,
                    "report_type": r.report_type,
                    "team_id": r.team_id,
                    "map_id": r.map_id,
                    "dataset_version": r.dataset_version,
                    "verification_status": r.verification_status,
                    "current_version": r.current_version,
                    "created_at": r.created_at.isoformat(),
                    "updated_at": r.updated_at.isoformat(),
                }
                for r in db.execute(stmt).scalars().all()
            ]

    def get_report(self, report_id: str, actor: AuthenticatedPrincipal) -> dict[str, Any]:
        with self.db.session() as db:
            r = db.get(ReportORM, report_id)
            if r is None:
                raise StorageError(f"Report `{report_id}` not found.")
            _ensure_owner(r.owner_user_id, actor)
            ver = db.execute(
                select(ReportVersionORM).where(
                    ReportVersionORM.report_id == report_id,
                    ReportVersionORM.version == r.current_version,
                )
            ).scalar_one_or_none()
            return {
                "report_id": r.report_id,
                "owner_user_id": r.owner_user_id,
                "title": r.title,
                "report_type": r.report_type,
                "team_id": r.team_id,
                "map_id": r.map_id,
                "dataset_version": r.dataset_version,
                "verification_status": r.verification_status,
                "current_version": r.current_version,
                "content": json.loads(ver.content_json) if ver else {},
                "markdown_text": ver.markdown_text if ver else "",
                "created_at": r.created_at.isoformat(),
                "updated_at": r.updated_at.isoformat(),
            }

    def update_report_title(
        self, report_id: str, actor: AuthenticatedPrincipal, *, title: str
    ) -> dict[str, Any]:
        with self.db.session() as db:
            r = db.get(ReportORM, report_id)
            if r is None:
                raise StorageError(f"Report `{report_id}` not found.")
            _ensure_owner(r.owner_user_id, actor)
            r.title = title.strip()[:256]
            r.updated_at = datetime.now(UTC)
            return {
                "report_id": r.report_id,
                "title": r.title,
                "updated_at": r.updated_at.isoformat(),
            }

    def delete_report(self, report_id: str, actor: AuthenticatedPrincipal) -> bool:
        with self.db.session() as db:
            r = db.get(ReportORM, report_id)
            if r is None:
                raise StorageError(f"Report `{report_id}` not found.")
            _ensure_owner(r.owner_user_id, actor)
            db.delete(r)
        return True

    def get_report_evidence(
        self, report_id: str, actor: AuthenticatedPrincipal
    ) -> list[dict[str, Any]]:
        with self.db.session() as db:
            r = db.get(ReportORM, report_id)
            if r is None:
                raise StorageError(f"Report `{report_id}` not found.")
            _ensure_owner(r.owner_user_id, actor)
            rows = (
                db.execute(
                    select(ReportEvidenceORM).where(ReportEvidenceORM.report_id == report_id)
                )
                .scalars()
                .all()
            )
            return [
                {
                    "id": x.id,
                    "evidence_ref": x.evidence_ref,
                    "source_category": x.source_category,
                    "summary": x.summary,
                }
                for x in rows
            ]
