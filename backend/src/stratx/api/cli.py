"""Backend CLI commands: `stratx api {serve,worker,export-openapi,provision-user}`."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from stratx.auth.service import AuthService, build_backend_database
from stratx.core.config import load_settings
from stratx.jobs.service import PersistentPlatformService
from stratx.main import build_application


def main(argv: Sequence[str] | None = None) -> int:
    """Manage the STRAT-X FastAPI server, durable job worker & OpenAPI artifacts."""
    parser = argparse.ArgumentParser(prog="stratx api", description="Manage the STRAT-X backend.")
    sub = parser.add_subparsers(dest="action", required=True)

    p_srv = sub.add_parser("serve", help="Start Uvicorn HTTP server.")
    p_srv.add_argument("--host", default=None)
    p_srv.add_argument("--port", type=int, default=None)
    p_srv.add_argument("--reload", action="store_true")

    p_wrk = sub.add_parser("worker", help="Run persistent background job worker.")
    p_wrk.add_argument("--once", action="store_true", help="Drain queued jobs and exit cleanly.")
    p_wrk.add_argument("--poll-interval", type=float, default=0.25)

    p_oa = sub.add_parser("export-openapi", help="Export OpenAPI JSON specification.")
    p_oa.add_argument(
        "--output",
        default="docs/contracts/openapi.v1.json",
        help="Destination path for OpenAPI JSON schema.",
    )

    p_usr = sub.add_parser("provision-user", help="Provision a local RBAC user account.")
    p_usr.add_argument("--username", required=True)
    p_usr.add_argument("--password", default=None)
    p_usr.add_argument("--email", default=None)
    p_usr.add_argument("--role", default="coach", choices=["viewer", "analyst", "coach", "admin"])

    args = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    settings = load_settings()

    if args.action == "serve":
        host = str(args.host or settings.api_host)
        port = int(args.port or settings.api_port)
        if host not in {"127.0.0.1", "localhost", "::1"} and settings.environment != "production":
            print(
                "Refusing public host bind without STRATX_ENVIRONMENT=production "
                "and configured STRATX_AUTH_SECRET_KEY.",
                file=sys.stderr,
            )
            return 2
        import uvicorn

        uvicorn.run(
            "stratx.main:app",
            host=host,
            port=port,
            reload=bool(args.reload),
        )
        return 0

    if args.action == "worker":
        db = build_backend_database(settings)
        try:
            svc = PersistentPlatformService(settings, db)
            processed = svc.run_worker_loop(poll_interval=args.poll_interval, once=bool(args.once))
            print(json.dumps({"status": "ok", "jobs_processed": processed, "backend": db.dialect}))
            return 0
        finally:
            db.dispose()

    if args.action == "export-openapi":
        offline_cfg = settings.model_copy(
            update={"database_url": None, "api_enable_embedded_worker": False}
        )
        app_inst = build_application(settings=offline_cfg, enable_legacy_loopback_routes=True)
        try:
            spec = app_inst.openapi()
            out_path = settings.resolve_path(Path(args.output))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
            print(
                json.dumps(
                    {
                        "status": "exported",
                        "output": str(out_path),
                        "paths_count": len(spec.get("paths", {})),
                        "schemas_count": len(spec.get("components", {}).get("schemas", {})),
                    },
                    indent=2,
                )
            )
            return 0
        finally:
            app_inst.state.container.close()

    if args.action == "provision-user":
        pw = args.password or getpass.getpass("Password (>= 8 chars): ")
        db = build_backend_database(settings)
        try:
            auth = AuthService(settings, db)
            created = auth.register_user(
                username=args.username,
                password=pw,
                email=args.email,
                roles=(args.role,),
                allow_privileged_roles=True,
            )
            print(json.dumps(created, indent=2))
            return 0
        finally:
            db.dispose()

    return 2
