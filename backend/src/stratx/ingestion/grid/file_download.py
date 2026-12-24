"""Documented GRID file-list and streamed download operations."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from stratx.ingestion.grid.central_data import _validate_identifier
from stratx.ingestion.grid.errors import GridResponseError
from stratx.ingestion.grid.schemas import SeriesFile, parse_file
from stratx.ingestion.grid.transport import GridTransport


class FileDownloadClient:
    """List files for a series and stream an authorized signed URL without credentials."""

    def __init__(self, transport: GridTransport, endpoint: str, *, max_download_bytes: int) -> None:
        self._transport = transport
        self._endpoint = endpoint.rstrip("/")
        self._max_download_bytes = max_download_bytes

    def list_files(self, series_id: str) -> list[SeriesFile]:
        """Return the documented file list; the endpoint requires File Download permission."""
        _validate_identifier(series_id)
        url = f"{self._endpoint}/file-download/list/{quote(series_id, safe='')}"
        body, _ = self._transport.request_json("GET", url, service="files")
        if not isinstance(body, dict) or not isinstance(body.get("files"), list):
            raise GridResponseError("GRID file list response did not contain a files list")
        return [parse_file(item) for item in body["files"]]

    def download(self, file: SeriesFile, target_temp_path: Path) -> tuple[int, str]:
        """Download one ready file to a caller-managed temporary path with size and SHA checks."""
        if file.status.casefold() != "ready" or not file.download_url:
            raise GridResponseError("GRID file is not ready for download")
        return self._transport.stream_download(
            file.download_url,
            target_temp_path,
            max_bytes=self._max_download_bytes,
        )
