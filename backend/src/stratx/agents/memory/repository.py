"""Tasks 27, 28, 29 & 34: SQLite persistence for sessions, checkpoints, reviews & traces."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from stratx.agents.config import AgentPaths, resolve_agent_paths
from stratx.agents.schemas import (
    AgentSessionState,
    HumanReviewStatus,
    WorkflowCheckpoint,
    WorkflowTraceEvent,
)
from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError, StorageError


class AgentStateRepository:
    """Thread-safe local SQLite WAL store for Phase 8 sessions, checkpoints & traces."""

    def __init__(self, settings: Settings, *, paths: AgentPaths | None = None) -> None:
        self.settings = settings
        self.paths = paths or resolve_agent_paths(settings)
        self.paths.base_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.paths.sqlite_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_sessions (
                    session_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT
                );
                CREATE TABLE IF NOT EXISTS agent_workflow_checkpoints (
                    workflow_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    workflow_type TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    execution_status TEXT NOT NULL,
                    human_review_status TEXT NOT NULL,
                    checkpoint_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES agent_sessions(session_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS agent_execution_traces (
                    event_id TEXT PRIMARY KEY,
                    workflow_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    step_name TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    tool_name TEXT,
                    status TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_wf_session
                    ON agent_workflow_checkpoints(session_id);
                CREATE INDEX IF NOT EXISTS ix_trace_wf
                    ON agent_execution_traces(workflow_id);
                """
            )

    # --- Sessions (Task 27) ---

    def create_or_get_session(
        self,
        session_id: str | None = None,
        *,
        ttl_hours: int = 48,
    ) -> AgentSessionState:
        now = datetime.now(UTC)
        sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        existing = self.get_session(sid)
        if existing is not None:
            return existing
        sess = AgentSessionState(
            session_id=sid,
            created_at=now,
            updated_at=now,
            expires_at=now + timedelta(hours=ttl_hours),
        )
        self.save_session(sess)
        return sess

    def save_session(self, session: AgentSessionState) -> None:
        updated = session.model_copy(update={"updated_at": datetime.now(UTC)})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_sessions (
                    session_id, state_json, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at,
                    expires_at = excluded.expires_at
                """,
                (
                    updated.session_id,
                    updated.model_dump_json(),
                    updated.created_at.isoformat(),
                    updated.updated_at.isoformat(),
                    updated.expires_at.isoformat() if updated.expires_at else None,
                ),
            )

    def get_session(self, session_id: str) -> AgentSessionState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json, expires_at FROM agent_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        sess = AgentSessionState.model_validate_json(str(row["state_json"]))
        if sess.expires_at is not None and sess.expires_at <= datetime.now(UTC):
            self.delete_session(session_id)
            return None
        return sess

    def list_sessions(self, *, limit: int = 50) -> list[dict[str, Any]]:
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM agent_sessions WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (now_iso,),
            )
            rows = conn.execute(
                "SELECT session_id, state_json, updated_at, expires_at "
                "FROM agent_sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            st = AgentSessionState.model_validate_json(str(r["state_json"]))
            out.append(
                {
                    "session_id": st.session_id,
                    "selected_team_ids": st.selected_team_ids,
                    "selected_player_ids": st.selected_player_ids,
                    "selected_maps": st.selected_maps,
                    "query_count": len(st.previous_queries),
                    "workflow_count": len(st.workflow_ids),
                    "updated_at": str(r["updated_at"]),
                    "expires_at": str(r["expires_at"]) if r["expires_at"] else None,
                }
            )
        return out

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM agent_sessions WHERE session_id=?", (session_id,))
            conn.execute("DELETE FROM agent_execution_traces WHERE session_id=?", (session_id,))
            return cur.rowcount > 0

    # --- Checkpoints & Reviews (Tasks 28, 29) ---

    def save_checkpoint(self, cp: WorkflowCheckpoint) -> None:
        updated = cp.model_copy(update={"updated_at": datetime.now(UTC)})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_workflow_checkpoints (
                    workflow_id, session_id, workflow_type, dataset_version,
                    execution_status, human_review_status, checkpoint_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workflow_id) DO UPDATE SET
                    workflow_type = excluded.workflow_type,
                    dataset_version = excluded.dataset_version,
                    execution_status = excluded.execution_status,
                    human_review_status = excluded.human_review_status,
                    checkpoint_json = excluded.checkpoint_json,
                    updated_at = excluded.updated_at
                """,
                (
                    updated.workflow_id,
                    updated.session_id,
                    updated.workflow_type,
                    updated.dataset_version,
                    updated.execution_status,
                    updated.human_review_status,
                    updated.model_dump_json(),
                    updated.created_at.isoformat(),
                    updated.updated_at.isoformat(),
                ),
            )

    def get_checkpoint(
        self, workflow_id: str, *, expected_dataset_version: str | None = None
    ) -> WorkflowCheckpoint:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT checkpoint_json FROM agent_workflow_checkpoints WHERE workflow_id=?",
                (workflow_id,),
            ).fetchone()
        if row is None:
            raise StorageError(f"Workflow checkpoint not found: {workflow_id}")
        cp = WorkflowCheckpoint.model_validate_json(str(row["checkpoint_json"]))
        if (
            expected_dataset_version
            and cp.dataset_version != "unknown"
            and expected_dataset_version != "unknown"
            and cp.dataset_version != expected_dataset_version
        ):
            raise DataValidationError(
                f"Cannot resume workflow `{workflow_id}`: dataset version mismatch "
                f"({cp.dataset_version} != {expected_dataset_version})."
            )
        return cp

    def list_workflows(
        self, *, session_id: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    "SELECT workflow_id, session_id, workflow_type, execution_status, "
                    "human_review_status, dataset_version, updated_at "
                    "FROM agent_workflow_checkpoints WHERE session_id=? "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT workflow_id, session_id, workflow_type, execution_status, "
                    "human_review_status, dataset_version, updated_at "
                    "FROM agent_workflow_checkpoints ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def cancel_workflow(self, workflow_id: str) -> WorkflowCheckpoint:
        cp = self.get_checkpoint(workflow_id)
        if cp.execution_status in {"COMPLETED", "CANCELLED"}:
            return cp
        state_copy = dict(cp.state_json)
        state_copy["cancelled"] = True
        state_copy["execution_status"] = "CANCELLED"
        updated = cp.model_copy(
            update={
                "execution_status": "CANCELLED",
                "failure_reason": "Cancelled explicitly by operator/user.",
                "state_json": state_copy,
            }
        )
        self.save_checkpoint(updated)
        return updated

    def update_human_review(
        self,
        workflow_id: str,
        *,
        decision: HumanReviewStatus,
        note: str | None = None,
    ) -> WorkflowCheckpoint:
        cp = self.get_checkpoint(workflow_id)
        new_exec = cp.execution_status
        if decision in {"APPROVED", "CONTINUED_WITH_LIMITATIONS"}:
            new_exec = "COMPLETED"
        elif decision == "REJECTED":
            new_exec = "CANCELLED"
        elif decision == "REVISION_REQUESTED":
            new_exec = "RUNNING"
        state_copy = dict(cp.state_json)
        state_copy["human_approval_status"] = decision
        state_copy["execution_status"] = new_exec
        if note:
            notes = list(state_copy.get("user_constraints", {}).get("review_notes", []))
            notes.append(note)
            uc = dict(state_copy.get("user_constraints", {}))
            uc["review_notes"] = notes
            state_copy["user_constraints"] = uc
        updated = cp.model_copy(
            update={
                "human_review_status": decision,
                "execution_status": new_exec,
                "state_json": state_copy,
            }
        )
        self.save_checkpoint(updated)
        return updated

    # --- Execution Traces (Task 34) ---

    def save_traces(self, traces: list[WorkflowTraceEvent]) -> None:
        if not traces:
            return
        with self._connect() as conn:
            for ev in traces:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO agent_execution_traces (
                        event_id, workflow_id, session_id, step_name, agent_id,
                        tool_name, status, duration_ms, payload_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.event_id,
                        ev.workflow_id,
                        ev.session_id,
                        ev.step_name,
                        ev.agent_id,
                        ev.tool_name,
                        ev.status,
                        ev.duration_ms,
                        ev.model_dump_json(),
                        ev.timestamp.isoformat(),
                    ),
                )

    def get_traces(self, workflow_id: str) -> list[WorkflowTraceEvent]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM agent_execution_traces "
                "WHERE workflow_id=? ORDER BY created_at ASC, event_id ASC",
                (workflow_id,),
            ).fetchall()
        return [WorkflowTraceEvent.model_validate_json(str(r["payload_json"])) for r in rows]

    def health_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            sess_cnt = int(conn.execute("SELECT COUNT(*) FROM agent_sessions").fetchone()[0])
            wf_cnt = int(
                conn.execute("SELECT COUNT(*) FROM agent_workflow_checkpoints").fetchone()[0]
            )
            tr_cnt = int(conn.execute("SELECT COUNT(*) FROM agent_execution_traces").fetchone()[0])
            recent = conn.execute(
                "SELECT workflow_id, workflow_type, execution_status, "
                "human_review_status, updated_at "
                "FROM agent_workflow_checkpoints ORDER BY updated_at DESC LIMIT 8"
            ).fetchall()
        return {
            "scope": self.paths.scope,
            "sqlite_path": str(self.paths.sqlite_path),
            "sessions_count": sess_cnt,
            "workflows_count": wf_cnt,
            "traces_count": tr_cnt,
            "recent_workflows": [dict(r) for r in recent],
            "json_safe": json.dumps(len(recent)) is not None,
        }
