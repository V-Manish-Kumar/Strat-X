"""Dependency-injected facade over the three documented GRID services."""

from __future__ import annotations

from stratx.core.config import Settings
from stratx.ingestion.grid.central_data import CentralDataClient
from stratx.ingestion.grid.file_download import FileDownloadClient
from stratx.ingestion.grid.series_state import SeriesStateClient
from stratx.ingestion.grid.transport import GridTransport


class GridClient:
    """Own the shared transport and expose API-specific clients."""

    def __init__(self, settings: Settings, *, transport: GridTransport | None = None) -> None:
        self.transport = transport or GridTransport(
            settings.grid_api_key,
            connect_timeout_seconds=settings.grid_connect_timeout_seconds,
            read_timeout_seconds=settings.grid_read_timeout_seconds,
            max_attempts=settings.grid_max_retry_attempts,
            backoff_seconds=settings.grid_retry_backoff_seconds,
            max_concurrent_requests=settings.grid_max_concurrent_requests,
            requests_per_minute={
                "central": settings.grid_central_requests_per_minute,
                "series_state": settings.grid_series_state_requests_per_minute,
                "files": settings.grid_file_requests_per_minute,
            },
        )
        self._owns_transport = transport is None
        self.central_data = CentralDataClient(self.transport, str(settings.grid_api_endpoint))
        self.series_state = SeriesStateClient(
            self.transport, str(settings.grid_series_state_endpoint)
        )
        self.file_download = FileDownloadClient(
            self.transport,
            str(settings.grid_file_download_endpoint),
            max_download_bytes=settings.grid_max_download_bytes,
        )

    def close(self) -> None:
        """Close the shared transport when this facade owns it."""
        if self._owns_transport:
            self.transport.close()

    def __enter__(self) -> GridClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
