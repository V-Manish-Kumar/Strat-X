"""Atomic, secret-free collection checkpoints for resumable bounded runs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class CheckpointStore:
    """Persist series progress keyed by a canonical set of public collection parameters."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def checkpoint_path(self, parameters: dict[str, Any]) -> Path:
        """Return a deterministic checkpoint file path without embedding raw parameters."""
        key = json.dumps(parameters, sort_keys=True, separators=(",", ":")).encode()
        return self.directory / f"{hashlib.sha256(key).hexdigest()}.json"

    def read(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """Load a checkpoint, returning an empty state when none exists."""
        path = self.checkpoint_path(parameters)
        if not path.exists():
            return {"parameters": parameters, "series": {}}
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("parameters") != parameters:
            raise ValueError("Collection checkpoint is malformed or does not match its key")
        if not isinstance(value.get("series"), dict):
            raise ValueError("Collection checkpoint series state is malformed")
        return value

    def write(self, parameters: dict[str, Any], state: dict[str, Any]) -> None:
        """Atomically save checkpoint state without accepting any credential fields."""
        if any(
            "key" in str(name).casefold() or "secret" in str(name).casefold() for name in parameters
        ):
            raise ValueError("Checkpoint parameters must not contain credentials")
        path = self.checkpoint_path(parameters)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(
            {"parameters": parameters, "series": state}, sort_keys=True, indent=2
        ).encode()
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=path.parent, suffix=".part", delete=False
            ) as output:
                temporary = Path(output.name)
                output.write(content)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
