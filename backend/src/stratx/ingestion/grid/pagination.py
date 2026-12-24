"""Bounded Relay-style cursor pagination with duplicate and cursor-loop checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from stratx.ingestion.grid.errors import GridResponseError
from stratx.ingestion.grid.schemas import parse_nodes


def collect_connection(
    fetch_page: Callable[[int, str | None], Mapping[str, Any]],
    *,
    page_size: int,
    limit: int,
) -> list[dict[str, Any]]:
    """Fetch pages until complete, bounded by item limit and repeated-cursor detection."""
    if page_size < 1 or limit < 1:
        raise ValueError("page_size and limit must be positive")
    cursor: str | None = None
    seen_cursors: set[str] = set()
    seen_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    page_count = 0
    max_pages = max(10, limit * 10)
    while len(records) < limit:
        if page_count >= max_pages:
            raise GridResponseError("GRID pagination exceeded the configured safety page bound")
        page_count += 1
        page = fetch_page(min(page_size, limit - len(records)), cursor)
        nodes = parse_nodes(page, collection="connection")
        for node in nodes:
            if node.get("id") is None:
                raise GridResponseError("GRID paginated record omitted its id")
            record_id = str(node["id"])
            if record_id not in seen_ids:
                seen_ids.add(record_id)
                records.append(node)
                if len(records) >= limit:
                    break
        page_info = page.get("pageInfo")
        if not isinstance(page_info, dict):
            raise GridResponseError("GRID paginated response omitted pageInfo")
        if not page_info.get("hasNextPage"):
            break
        next_cursor = page_info.get("endCursor")
        if not isinstance(next_cursor, str) or not next_cursor:
            raise GridResponseError("GRID next page omitted a usable endCursor")
        if next_cursor in seen_cursors or next_cursor == cursor:
            raise GridResponseError("GRID pagination returned a repeated cursor")
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    return records
