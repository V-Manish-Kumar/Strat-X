"""Central Data operations explicitly shown in GRID hackathon documentation."""

from __future__ import annotations

import re
from typing import Any

from stratx.ingestion.grid.errors import GridResponseError
from stratx.ingestion.grid.pagination import collect_connection
from stratx.ingestion.grid.queries import (
    CENTRAL_DATA_INTROSPECTION_QUERY,
    SERIES_QUERY,
    TITLES_QUERY,
    TOURNAMENT_QUERY,
)
from stratx.ingestion.grid.schemas import (
    SeriesReference,
    Title,
    Tournament,
    parse_series,
    parse_title,
    parse_tournament,
)
from stratx.ingestion.grid.transport import GridTransport

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class CentralDataClient:
    """Query titles, tournaments, series metadata, and documented series pages."""

    def __init__(self, transport: GridTransport, endpoint: str) -> None:
        self._transport = transport
        self._endpoint = endpoint

    def titles(self) -> list[Title]:
        """List available titles using the documented `titles { id name }` selection."""
        result = self._transport.graphql(self._endpoint, TITLES_QUERY, service="central")
        data = (result.data or {}).get("titles")
        if not isinstance(data, list):
            raise GridResponseError("GRID titles response did not contain a list")
        return [parse_title(item) for item in data]

    def find_title(self, title_name: str) -> Title:
        """Find one title by a case-insensitive name match; never assume its identifier."""
        normalized = title_name.strip().casefold()
        if not normalized:
            raise ValueError("title_name must not be blank")
        matches = [title for title in self.titles() if title.name.casefold() == normalized]
        if len(matches) != 1:
            raise GridResponseError(
                f"GRID title lookup for {title_name!r} returned {len(matches)} exact matches"
            )
        return matches[0]

    def tournament(self, tournament_id: str) -> Tournament:
        """Retrieve a single tournament by its GRID identifier."""
        _validate_identifier(tournament_id)
        result = self._transport.graphql(
            self._endpoint,
            TOURNAMENT_QUERY,
            service="central",
            variables={"tournamentId": tournament_id},
        )
        value = (result.data or {}).get("tournament")
        if not isinstance(value, dict):
            raise GridResponseError("GRID tournament response omitted the requested tournament")
        return parse_tournament(value)

    def tournaments(
        self,
        title_id: str,
        *,
        name_contains: str | None = None,
        page_size: int = 50,
        limit: int = 50,
    ) -> list[Tournament]:
        """List paginated tournaments for a title, optionally filtered by substring match."""
        _validate_identifier(title_id)
        search = name_contains.strip() if name_contains is not None else None
        if name_contains is not None and not search:
            raise ValueError("name_contains must not be blank when provided")

        def fetch_page(first: int, after: str | None) -> dict[str, Any]:
            var_defs = ["$titleId: ID!", "$first: Int!"]
            filter_parts = ["title: { id: { in: [$titleId] } }"]
            variables: dict[str, Any] = {"titleId": title_id, "first": first}
            if search is not None:
                var_defs.append("$nameContains: String!")
                filter_parts.append("name: { contains: $nameContains }")
                variables["nameContains"] = search
            cursor_clause = ""
            if after is not None:
                var_defs.append("$after: String")
                cursor_clause = ", after: $after"
                variables["after"] = after
            query = f"""
            query Tournaments({", ".join(var_defs)}) {{
              tournaments(
                filter: {{ {", ".join(filter_parts)} }}
                first: $first{cursor_clause}
              ) {{
                totalCount
                edges {{ node {{ id name }} }}
                pageInfo {{ endCursor hasNextPage }}
              }}
            }}
            """
            result = self._transport.graphql(
                self._endpoint, query, service="central", variables=variables
            )
            connection = (result.data or {}).get("tournaments")
            if not isinstance(connection, dict):
                raise GridResponseError("GRID tournaments response did not contain a connection")
            return connection

        return [
            parse_tournament(node)
            for node in collect_connection(fetch_page, page_size=page_size, limit=limit)
        ]

    def series_for_tournament(
        self,
        tournament_id: str,
        *,
        page_size: int = 10,
        limit: int = 1,
        team_id: str | None = None,
        start_after: str | None = None,
        start_before: str | None = None,
    ) -> list[SeriesReference]:
        """Collect bounded series pages for a tournament with optional team/date filters."""
        _validate_identifier(tournament_id)
        return self._collect_series(
            tournament_id=tournament_id,
            team_id=team_id,
            start_after=start_after,
            start_before=start_before,
            page_size=page_size,
            limit=limit,
        )

    def series_for_team(
        self,
        team_id: str,
        *,
        title_id: str | None = None,
        page_size: int = 10,
        limit: int = 1,
        start_after: str | None = None,
        start_before: str | None = None,
    ) -> list[SeriesReference]:
        """Collect bounded series pages for a team with optional title/date filters."""
        _validate_identifier(team_id)
        return self._collect_series(
            title_id=title_id,
            team_id=team_id,
            start_after=start_after,
            start_before=start_before,
            page_size=page_size,
            limit=limit,
        )

    def _collect_series(
        self,
        *,
        title_id: str | None = None,
        tournament_id: str | None = None,
        team_id: str | None = None,
        start_after: str | None = None,
        start_before: str | None = None,
        page_size: int = 10,
        limit: int = 1,
    ) -> list[SeriesReference]:
        if title_id is not None:
            _validate_identifier(title_id)
        if tournament_id is not None:
            _validate_identifier(tournament_id)
        if team_id is not None:
            _validate_identifier(team_id)

        def fetch_page(first: int, after: str | None) -> dict[str, Any]:
            var_defs = ["$first: Int!"]
            filter_parts: list[str] = []
            variables: dict[str, Any] = {"first": first}
            if tournament_id is not None:
                var_defs.append("$tournamentIds: [ID!]")
                filter_parts.append(
                    "tournament: { id: { in: $tournamentIds }, includeChildren: { equals: true } }"
                )
                variables["tournamentIds"] = [tournament_id]
            if title_id is not None:
                var_defs.append("$titleIds: [ID!]")
                filter_parts.append("titleIds: { in: $titleIds }")
                variables["titleIds"] = [title_id]
            if team_id is not None:
                var_defs.append("$teamIds: [ID!]")
                filter_parts.append("teamIds: { in: $teamIds }")
                variables["teamIds"] = [team_id]
            date_parts: list[str] = []
            if start_after is not None:
                var_defs.append("$startAfter: String")
                date_parts.append("gte: $startAfter")
                variables["startAfter"] = start_after
            if start_before is not None:
                var_defs.append("$startBefore: String")
                date_parts.append("lte: $startBefore")
                variables["startBefore"] = start_before
            if date_parts:
                filter_parts.append(f"startTimeScheduled: {{ {', '.join(date_parts)} }}")
            cursor_clause = ""
            if after is not None:
                var_defs.append("$after: String")
                cursor_clause = ", after: $after"
                variables["after"] = after
            filter_clause = f"filter: {{ {', '.join(filter_parts)} }}" if filter_parts else ""
            query = f"""
            query AllSeries({", ".join(var_defs)}) {{
              allSeries(
                {filter_clause}
                orderBy: StartTimeScheduled
                first: $first{cursor_clause}
              ) {{
                totalCount
                edges {{
                  node {{
                    id
                    startTimeScheduled
                    teams {{ baseInfo {{ id name }} }}
                  }}
                }}
                pageInfo {{ endCursor hasNextPage }}
              }}
            }}
            """
            result = self._transport.graphql(
                self._endpoint, query, service="central", variables=variables
            )
            connection = (result.data or {}).get("allSeries")
            if not isinstance(connection, dict):
                raise GridResponseError("GRID allSeries response did not contain a connection")
            return connection

        return [
            parse_series(node)
            for node in collect_connection(fetch_page, page_size=page_size, limit=limit)
        ]

    def series(self, series_id: str) -> dict[str, Any]:
        """Return the provider's raw documented metadata selection for a series."""
        _validate_identifier(series_id)
        result = self._transport.graphql(
            self._endpoint,
            SERIES_QUERY,
            service="central",
            variables={"seriesId": series_id},
        )
        value = (result.data or {}).get("series")
        if not isinstance(value, dict):
            raise GridResponseError("GRID series response omitted the requested series")
        return value

    def introspect_type_names(self) -> list[str]:
        """Probe schema exposure, returning type names rather than full schema metadata."""
        result = self._transport.graphql(
            self._endpoint,
            CENTRAL_DATA_INTROSPECTION_QUERY,
            service="central",
        )
        schema = (result.data or {}).get("__schema")
        types = schema.get("types") if isinstance(schema, dict) else None
        if not isinstance(types, list):
            raise GridResponseError("GRID Central Data introspection omitted schema type names")
        return [
            item["name"]
            for item in types
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        ]


def _validate_identifier(value: str, *, numeric: bool = False) -> None:
    if not _SAFE_ID.fullmatch(value) or value in {".", ".."}:
        raise ValueError("GRID identifiers must be a single safe path/query segment")
    if numeric and not value.isdigit():
        raise ValueError("This documented GRID operation requires a numeric tournament identifier")
