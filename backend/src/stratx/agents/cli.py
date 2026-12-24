"""Task 38 CLI interface under `stratx agents`."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stratx.agents.config import AGENT_REGISTRY, ExecutionBudget, assess_agent_readiness
from stratx.agents.evaluation.suite import evaluate_agent_workflows
from stratx.agents.orchestration.planner import SupervisorPlanner
from stratx.agents.schemas import WorkflowRequest, WorkflowType
from stratx.agents.service import AgentOrchestrationService
from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import ConfigurationError, StratXError
from stratx.knowledge.retrieval.query_parser import parse_and_resolve_query


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stratx agents",
        description="Run Phase 8 multi-agent scouting, strategy, verification & reports.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    r_p = sub.add_parser("readiness", help="assess multi-agent & tool readiness")
    r_p.add_argument("--json", action="store_true", dest="json_output")

    l_p = sub.add_parser("list", help="list registered specialist agents")
    l_p.add_argument("--json", action="store_true", dest="json_output")

    tp = sub.add_parser("tools", help="list or inspect registered agent tools")
    tsub = tp.add_subparsers(dest="tools_cmd", required=True)
    tl = tsub.add_parser("list", help="list all registered tools")
    tl.add_argument("--json", action="store_true", dest="json_output")
    ti = tsub.add_parser("inspect", help="inspect one tool schema and permissions")
    ti.add_argument("--tool", required=True)
    ti.add_argument("--json", action="store_true", dest="json_output")

    pl = sub.add_parser("plan", help="preview supervisor routing & validated execution DAG")
    pl.add_argument("--query", required=True)
    pl.add_argument("--team-id", default=None)
    pl.add_argument("--map", dest="map_id", default=None)
    pl.add_argument("--json", action="store_true", dest="json_output")

    def _add_scope(cmd_p: argparse.ArgumentParser, *, req_team: bool = False) -> None:
        cmd_p.add_argument("--team-id", required=req_team, default=None)
        cmd_p.add_argument("--opponent-id", default=None)
        cmd_p.add_argument("--player-id", default=None)
        cmd_p.add_argument("--map", dest="map_id", default=None)
        cmd_p.add_argument("--side", default=None)
        cmd_p.add_argument("--comp", action="append", default=[])
        cmd_p.add_argument("--session-id", default=None)
        cmd_p.add_argument("--human-review", action="store_true")
        cmd_p.add_argument("--no-predictions", action="store_true")
        cmd_p.add_argument("--short", action="store_true")
        cmd_p.add_argument("--max-tool-calls", type=int, default=28)
        cmd_p.add_argument("--json", action="store_true", dest="json_output")

    _add_scope(
        sub.add_parser("scout", help="run opponent tactical scouting workflow"), req_team=True
    )
    _add_scope(
        sub.add_parser("utility", help="run utility intelligence agent workflow"), req_team=True
    )

    op_p = sub.add_parser("operator", help="run Operator profiling agent workflow")
    op_p.add_argument("--player-id", default=None)
    op_p.add_argument("--team-id", default=None)
    op_p.add_argument("--map", dest="map_id", default=None)
    op_p.add_argument("--session-id", default=None)
    op_p.add_argument("--json", action="store_true", dest="json_output")

    cmp_p = sub.add_parser("compare", help="compare two teams or two players")
    cmp_p.add_argument("--team-a", default=None)
    cmp_p.add_argument("--team-b", default=None)
    cmp_p.add_argument("--player-a", default=None)
    cmp_p.add_argument("--player-b", default=None)
    cmp_p.add_argument("--map", dest="map_id", default=None)
    cmp_p.add_argument("--json", action="store_true", dest="json_output")

    _add_scope(sub.add_parser("strategy", help="generate counter-strategies"), req_team=True)
    _add_scope(sub.add_parser("prepare", help="run full match preparation workflow"), req_team=True)

    rep_p = sub.add_parser("report", help="generate coaching report")
    _add_scope(rep_p, req_team=True)
    rep_p.add_argument("--format", choices=["json", "markdown", "text"], default="markdown")
    rep_p.add_argument("--save", action="store_true")

    ask_p = sub.add_parser("ask", help="ask coaching question or multi-turn follow-up")
    ask_p.add_argument("--query", required=True)
    ask_p.add_argument("--team-id", default=None)
    ask_p.add_argument("--player-id", default=None)
    ask_p.add_argument("--map", dest="map_id", default=None)
    ask_p.add_argument("--session-id", default=None)
    ask_p.add_argument("--json", action="store_true", dest="json_output")

    sp = sub.add_parser("sessions", help="manage coaching conversation sessions")
    ssub = sp.add_subparsers(dest="sess_cmd", required=True)
    sl = ssub.add_parser("list", help="list active sessions")
    sl.add_argument("--json", action="store_true", dest="json_output")
    si = ssub.add_parser("inspect", help="inspect one session")
    si.add_argument("--session", required=True)
    si.add_argument("--json", action="store_true", dest="json_output")
    sd = ssub.add_parser("delete", help="delete one session")
    sd.add_argument("--session", required=True)
    sd.add_argument("--json", action="store_true", dest="json_output")

    wp = sub.add_parser("workflows", help="manage workflow checkpoints & execution")
    wsub = wp.add_subparsers(dest="wf_cmd", required=True)
    wl = wsub.add_parser("list", help="list recent workflows")
    wl.add_argument("--json", action="store_true", dest="json_output")
    for wop in ("inspect", "resume", "cancel"):
        wo = wsub.add_parser(wop, help=f"{wop} a workflow checkpoint")
        wo.add_argument("--workflow", required=True)
        wo.add_argument("--json", action="store_true", dest="json_output")

    rv = sub.add_parser("review", help="submit human review decision on paused workflow")
    rv.add_argument("--workflow", required=True)
    rv.add_argument(
        "--decision",
        required=True,
        choices=["APPROVED", "REJECTED", "REVISION_REQUESTED", "CONTINUED_WITH_LIMITATIONS"],
    )
    rv.add_argument("--note", default=None)
    rv.add_argument("--json", action="store_true", dest="json_output")

    ev = sub.add_parser("evaluate", help="run agentic scenario & baseline benchmark")
    ev.add_argument("--no-baseline", action="store_true")
    ev.add_argument("--json", action="store_true", dest="json_output")

    tr = sub.add_parser("trace", help="inspect workflow execution trace events")
    tr.add_argument("--workflow", required=True)
    tr.add_argument("--json", action="store_true", dest="json_output")

    hl = sub.add_parser("health", help="check agent persistence, graph & tool health")
    hl.add_argument("--json", action="store_true", dest="json_output")
    return p


def _budget_from_args(args: argparse.Namespace) -> ExecutionBudget:
    return ExecutionBudget(max_tool_calls=getattr(args, "max_tool_calls", 28))


def _run(args: argparse.Namespace, settings: Settings) -> Any:
    cmd = args.command
    if cmd == "readiness":
        return assess_agent_readiness(settings)
    if cmd == "list":
        return {"agents": [a.model_dump(mode="json") for a in AGENT_REGISTRY]}

    svc = AgentOrchestrationService(settings)
    if cmd == "tools":
        if args.tools_cmd == "list":
            return {"tools": [t.model_dump(mode="json") for t in svc.registry.list_tools()]}
        return svc.registry.get_spec(args.tool).model_dump(mode="json")

    if cmd == "plan":
        parsed = parse_and_resolve_query(settings, args.query).model_dump(mode="json")
        caps = assess_agent_readiness(settings)
        flt = parsed.get("filters", {})
        resolved = {
            "team_ids": flt.get("team_ids", []),
            "player_ids": flt.get("player_ids", []),
            "map_ids": flt.get("map_ids", []),
        }
        plan = SupervisorPlanner(svc.registry).build_plan(
            WorkflowRequest(query=args.query, team_id=args.team_id, map_id=args.map_id),
            resolved,
            caps,
        )
        return plan.model_dump(mode="json")

    if cmd == "scout":
        res = svc.run_workflow(
            WorkflowRequest(
                query=f"Opponent scouting report team {args.team_id}"
                + (f" on {args.map_id}" if args.map_id else ""),
                workflow_type="opponent_scouting",
                team_id=args.team_id,
                opponent_id=args.opponent_id,
                map_id=args.map_id,
                side=args.side,
                user_composition=args.comp,
                session_id=args.session_id,
                require_human_review=args.human_review,
                include_predictions=not args.no_predictions,
                short_report=args.short,
                budget=_budget_from_args(args),
            )
        )
        return res.model_dump(mode="json")

    if cmd == "utility":
        return svc.run_workflow(
            WorkflowRequest(
                query=f"Utility analysis for team {args.team_id}"
                + (f" on {args.map_id}" if args.map_id else ""),
                workflow_type="utility_analysis",
                team_id=args.team_id,
                map_id=args.map_id,
                side=args.side,
                session_id=args.session_id,
                budget=_budget_from_args(args),
            )
        ).model_dump(mode="json")

    if cmd == "operator":
        if not args.player_id and not args.team_id:
            raise ConfigurationError("Provide --player-id or --team-id for operator profiling.")
        return svc.run_workflow(
            WorkflowRequest(
                query=f"Operator profiling ({args.player_id or args.team_id})",
                workflow_type="operator_analysis",
                team_id=args.team_id,
                player_id=args.player_id,
                map_id=args.map_id,
                session_id=args.session_id,
            )
        ).model_dump(mode="json")

    if cmd == "compare":
        if args.team_a and args.team_b:
            return svc.run_workflow(
                WorkflowRequest(
                    query=f"Compare team {args.team_a} vs team {args.team_b}",
                    workflow_type="team_comparison",
                    team_id=args.team_a,
                    opponent_id=args.team_b,
                    map_id=args.map_id,
                )
            ).model_dump(mode="json")
        if args.player_a and args.player_b:
            return svc.run_workflow(
                WorkflowRequest(
                    query=f"Compare player {args.player_a} vs player {args.player_b}",
                    workflow_type="player_comparison",
                    player_id=args.player_a,
                    compare_player_id=args.player_b,
                    map_id=args.map_id,
                )
            ).model_dump(mode="json")
        raise ConfigurationError("Provide --team-a & --team-b OR --player-a & --player-b.")

    if cmd in {"strategy", "prepare", "report"}:
        wf_type: WorkflowType = "counter_strategy" if cmd == "strategy" else "full_coaching_report"
        res = svc.run_workflow(
            WorkflowRequest(
                query=f"Full match preparation & counter-strategies against team {args.team_id}"
                + (f" on {args.map_id}" if args.map_id else ""),
                workflow_type=wf_type,
                team_id=args.team_id,
                opponent_id=args.opponent_id,
                map_id=args.map_id,
                side=args.side,
                user_composition=args.comp,
                session_id=args.session_id,
                require_human_review=args.human_review,
                include_predictions=not args.no_predictions,
                short_report=args.short,
                budget=_budget_from_args(args),
            )
        )
        if cmd == "report" and args.save and res.report:
            svc.repository.paths.reports_dir.mkdir(parents=True, exist_ok=True)
            out_p: Path = svc.repository.paths.reports_dir / f"{res.report.report_id}.md"
            out_p.write_text(res.report.markdown_text, encoding="utf-8")
        if cmd == "report" and not args.json_output and res.report:
            return res.report.plain_text if args.format == "text" else res.report.markdown_text
        return res.model_dump(mode="json")

    if cmd == "ask":
        return svc.run_workflow(
            WorkflowRequest(
                query=args.query,
                team_id=args.team_id,
                player_id=args.player_id,
                map_id=args.map_id,
                session_id=args.session_id,
            )
        ).model_dump(mode="json")

    if cmd == "sessions":
        if args.sess_cmd == "list":
            return {"sessions": svc.repository.list_sessions()}
        if args.sess_cmd == "inspect":
            sess = svc.repository.get_session(args.session)
            if sess is None:
                raise StratXError(f"Session not found or expired: {args.session}")
            return sess.model_dump(mode="json")
        return {"deleted": svc.repository.delete_session(args.session), "session": args.session}

    if cmd == "workflows":
        if args.wf_cmd == "list":
            return {"workflows": svc.repository.list_workflows()}
        if args.wf_cmd == "inspect":
            return svc.repository.get_checkpoint(args.workflow).model_dump(mode="json")
        if args.wf_cmd == "resume":
            return svc.resume_workflow(args.workflow).model_dump(mode="json")
        return svc.cancel_workflow(args.workflow).model_dump(mode="json")

    if cmd == "review":
        return svc.submit_human_review(
            args.workflow, decision=args.decision, note=args.note
        ).model_dump(mode="json")

    if cmd == "evaluate":
        return evaluate_agent_workflows(
            settings,
            service=svc,
            include_baseline_comparison=not args.no_baseline,
        )

    if cmd == "trace":
        return {
            "workflow_id": args.workflow,
            "traces": [t.model_dump(mode="json") for t in svc.repository.get_traces(args.workflow)],
        }

    if cmd == "health":
        h = svc.repository.health_summary()
        h["registered_agents"] = len(AGENT_REGISTRY)
        h["registered_tools"] = len(svc.registry.list_tools())
        h["langgraph_compiled"] = True
        return h

    raise StratXError(f"Unsupported agents command: {cmd}")


def main(argv: Sequence[str] | None = None) -> int:
    """Execute `stratx agents ...` cleanly with standardized exit codes."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        result = _run(args, settings)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except StratXError as exc:
        if getattr(args, "json_output", False):
            print(json.dumps({"status": "error", "detail": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 3

    if isinstance(result, str):
        print(result)
    elif getattr(args, "json_output", False) or isinstance(result, dict):
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        print(result)
    return 0
