"""Series State API operations confirmed by the GRID hackathon quickstart."""

from __future__ import annotations

from typing import Any

from stratx.ingestion.grid.central_data import _validate_identifier
from stratx.ingestion.grid.errors import GridResponseError
from stratx.ingestion.grid.queries import SERIES_STATE_INTROSPECTION_QUERY, SERIES_STATE_QUERY
from stratx.ingestion.grid.transport import GridTransport


class SeriesStateClient:
    """Retrieve series end-state data without deriving analytical interpretations."""

    def __init__(self, transport: GridTransport, endpoint: str) -> None:
        self._transport = transport
        self._endpoint = endpoint

    def get_series_state(self, series_id: str) -> dict[str, Any]:
        """Return the documented series state fields as provider data."""
        _validate_identifier(series_id)
        result = self._transport.graphql(
            self._endpoint,
            SERIES_STATE_QUERY,
            service="series_state",
            variables={"seriesId": series_id},
        )
        value = (result.data or {}).get("seriesState")
        if not isinstance(value, dict):
            raise GridResponseError("GRID seriesState response omitted the requested series")
        return value

    def introspect_type_names(self) -> list[str]:
        """Probe schema exposure, returning names only and no API response payload."""
        result = self._transport.graphql(
            self._endpoint,
            SERIES_STATE_INTROSPECTION_QUERY,
            service="series_state",
        )
        schema = (result.data or {}).get("__schema")
        types = schema.get("types") if isinstance(schema, dict) else None
        if not isinstance(types, list):
            raise GridResponseError("GRID Series State introspection omitted schema type names")
        return [
            str(item["name"])
            for item in types
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        ]
