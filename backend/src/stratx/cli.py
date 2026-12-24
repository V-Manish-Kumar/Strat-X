"""Offline project verification command."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from stratx import __version__
from stratx.core.config import Settings, load_settings
from stratx.core.exceptions import ConfigurationError


@dataclass(frozen=True)
class DiagnosticReport:
    """Secret-free results from a local foundation check."""

    application_name: str
    application_version: str
    python_version: str
    environment: str
    configuration_valid: bool
    directories: dict[str, bool]
    optional_credentials: dict[str, bool]


def collect_diagnostics(
    settings: Settings,
    *,
    initialize_data: bool = False,
) -> DiagnosticReport:
    """Check local configuration, data directories, and optional credential presence."""
    if initialize_data:
        settings.initialize_data_directories()
    directories = {name: path.is_dir() for name, path in settings.data_directories.items()}
    credentials = {
        "GRID_API_KEY": settings.grid_api_key is not None,
        "DATABASE_URL": settings.database_url is not None,
        "LLM_API_KEY": settings.llm_api_key is not None,
        "OPENAI_API_KEY": settings.openai_api_key is not None,
        "GEMINI_API_KEY": settings.gemini_api_key is not None,
        "ANTHROPIC_API_KEY": settings.anthropic_api_key is not None,
        "GROK_API_KEY": settings.grok_api_key is not None,
        "OPENROUTER_API_KEY": settings.openrouter_api_key is not None,
        "OLLAMA_LOCAL": bool(settings.ollama_enabled and settings.ollama_model),
    }
    return DiagnosticReport(
        application_name=settings.application_name,
        application_version=settings.application_version,
        python_version=".".join(map(str, sys.version_info[:3])),
        environment=settings.environment,
        configuration_valid=True,
        directories=directories,
        optional_credentials=credentials,
    )


def _render_report(report: DiagnosticReport, *, json_output: bool) -> str:
    if json_output:
        return json.dumps(asdict(report), indent=2, sort_keys=True)

    directory_status = ", ".join(
        f"{name}={'available' if available else 'missing'}"
        for name, available in report.directories.items()
    )
    credential_status = ", ".join(
        f"{name}={'configured' if configured else 'not configured'}"
        for name, configured in report.optional_credentials.items()
    )
    return "\n".join(
        (
            f"Application: {report.application_name} {report.application_version}",
            f"Python: {report.python_version}",
            f"Environment: {report.environment}",
            f"Configuration: {'valid' if report.configuration_valid else 'invalid'}",
            f"Data directories: {directory_status}",
            f"Optional credentials: {credential_status}",
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline diagnostic and return a process exit code."""
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if arguments and arguments[0] == "grid":
        from stratx.ingestion.cli import main as grid_main

        return grid_main(arguments[1:])
    if arguments and arguments[0] == "stl":
        from stratx.ingestion.stl_dataset.cli import main as stl_main

        return stl_main(arguments[1:])
    if arguments and arguments[0] == "data":
        from stratx.preprocessing.cli import main as data_main

        return data_main(arguments[1:])
    if arguments and arguments[0] == "db":
        from stratx.database.cli import main as db_main

        return db_main(arguments[1:])
    if arguments and arguments[0] in {"synthetic", "dataset", "analytics", "features"}:
        from stratx.analytics.cli import main as analytics_main

        return analytics_main(arguments)
    if arguments and arguments[0] in {"ml", "models"}:
        from stratx.ml.cli import main as ml_main

        return ml_main(arguments)
    if arguments and arguments[0] == "intelligence":
        from stratx.intelligence.cli import main as intelligence_main

        return intelligence_main(arguments[1:])
    if arguments and arguments[0] == "scout":
        from stratx.intelligence.tactical.cli import main as scout_main

        return scout_main(arguments[1:])
    if arguments and arguments[0] in {"utility", "operator"}:
        from stratx.intelligence.specialized.cli import main as specialist_main

        return specialist_main(arguments)
    if arguments and arguments[0] == "knowledge":
        from stratx.knowledge.cli import main as knowledge_main

        return knowledge_main(arguments[1:])
    if arguments and arguments[0] == "agents":
        from stratx.agents.cli import main as agents_main

        return agents_main(arguments[1:])
    if arguments and arguments[0] == "api":
        from stratx.api.cli import main as api_main

        return api_main(arguments[1:])
    parser = argparse.ArgumentParser(description="Verify the local STRAT-X foundation.")
    parser.add_argument(
        "--init-data",
        action="store_true",
        help="create the standard data directories before checking them",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="print the secret-free diagnostic report as JSON",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"STRAT-X {__version__}",
    )
    args = parser.parse_args(arguments)

    try:
        report = collect_diagnostics(load_settings(), initialize_data=args.init_data)
    except ConfigurationError as exc:
        print(f"Configuration: invalid ({exc})", file=sys.stderr)
        return 1

    print(_render_report(report, json_output=args.json_output))
    return 0 if report.configuration_valid and all(report.directories.values()) else 1
