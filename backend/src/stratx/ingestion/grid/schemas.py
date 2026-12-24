"""Small envelopes for documented GRID responses; raw fields remain untransformed."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from stratx.ingestion.grid.errors import GridResponseError


@dataclass(frozen=True)
class Title:
    """GRID title identity as documented by the Central Data quickstart."""

    id: str
    name: str
    raw: dict[str, Any] = field(repr=False)


@dataclass(frozen=True)
class Tournament:
    """Tournament id and name from the documented Central Data query."""

    id: str
    name: str
    raw: dict[str, Any] = field(repr=False)


@dataclass(frozen=True)
class SeriesReference:
    """Series identity plus its documented schedule and participant fields."""

    id: str
    raw: dict[str, Any] = field(repr=False)


@dataclass(frozen=True)
class SeriesFile:
    """File-list metadata; the signed URL is deliberately hidden from repr."""

    id: str
    description: str
    status: str
    file_name: str
    download_url: str | None = field(repr=False)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def parse_nodes(value: Any, *, collection: str) -> list[dict[str, Any]]:
    """Extract documented GraphQL connection nodes without guessing response fields."""
    if not isinstance(value, dict) or not isinstance(value.get("edges"), list):
        raise GridResponseError(f"GRID {collection} response did not contain an edges list")
    nodes: list[dict[str, Any]] = []
    for edge in value["edges"]:
        if not isinstance(edge, dict) or not isinstance(edge.get("node"), dict):
            raise GridResponseError(f"GRID {collection} response contained an invalid edge")
        nodes.append(edge["node"])
    return nodes


def parse_title(value: Any) -> Title:
    """Validate the documented title identity fields."""
    if (
        not isinstance(value, dict)
        or value.get("id") is None
        or not isinstance(value.get("name"), str)
    ):
        raise GridResponseError("GRID title omitted its documented id or name")
    return Title(str(value["id"]), value["name"], value)


def parse_tournament(value: dict[str, Any]) -> Tournament:
    """Validate the documented tournament identity fields."""
    if value.get("id") is None or not isinstance(value.get("name"), str):
        raise GridResponseError("GRID tournament omitted its documented id or name")
    return Tournament(str(value["id"]), value["name"], value)


def parse_series(value: dict[str, Any]) -> SeriesReference:
    """Validate a series id without interpreting provider-specific optional fields."""
    if value.get("id") is None:
        raise GridResponseError("GRID series omitted its documented id")
    return SeriesReference(str(value["id"]), value)


def parse_file(value: Any) -> SeriesFile:
    """Validate the documented file-list fields and require a secure download URL."""
    required = ("id", "description", "status", "fileName")
    if not isinstance(value, dict) or any(value.get(key) is None for key in required):
        raise GridResponseError("GRID file entry omitted a documented metadata field")
    if not all(isinstance(value[key], str) for key in required):
        raise GridResponseError("GRID file metadata fields must be strings")
    url = value.get("fullURL")
    if url is not None and not isinstance(url, str):
        raise GridResponseError("GRID file URL must be a string when provided")
    if url:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise GridResponseError("GRID returned a file URL that is not secure HTTPS")
    elif value["status"].casefold() == "ready":
        raise GridResponseError("GRID ready file omitted its download URL")
    return SeriesFile(
        id=value["id"],
        description=value["description"],
        status=value["status"],
        file_name=value["fileName"],
        download_url=url,
        raw=value,
    )
