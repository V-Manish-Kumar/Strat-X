"""Bounded, resumable historical GRID collection without analytical transformations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from stratx.core.config import Settings
from stratx.ingestion.grid.client import GridClient
from stratx.ingestion.grid.schemas import SeriesFile, SeriesReference
from stratx.ingestion.storage.checkpoint import CheckpointStore
from stratx.ingestion.storage.manifest import CollectionManifest, ManifestRecord
from stratx.ingestion.storage.raw_storage import RawStorage, sha256_file
from stratx.ingestion.validation.response_validator import validate_download


@dataclass
class CollectionSummary:
    """Actual result counts for one bounded run; no inferred metrics are included."""

    collection_run_id: str
    dry_run: bool
    title_id: str | None = None
    tournaments_discovered: int = 0
    series_discovered: int = 0
    series_complete: int = 0
    series_partial: int = 0
    series_failed: int = 0
    series_skipped: int = 0
    files_downloaded: int = 0
    files_skipped: int = 0
    bytes_downloaded: int = 0
    transport_metrics: dict[str, int] = field(default_factory=dict)
    formats: set[str] = field(default_factory=set)
    failures: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Convert to JSON-ready data with a stable sorted format list."""
        result = asdict(self)
        result["formats"] = sorted(self.formats)
        return result


class HistoricalCollectionPipeline:
    """Discover and collect one series or a deliberately small tournament batch."""

    def __init__(self, settings: Settings, client: GridClient) -> None:
        self.settings = settings
        self.client = client
        self.storage = RawStorage(
            settings.resolve_path(settings.grid_raw_data_dir),
            game_title=settings.grid_default_game_title,
        )
        self.checkpoints = CheckpointStore(
            settings.resolve_path(settings.grid_cache_dir) / "checkpoints"
        )

    def collect(
        self,
        *,
        series_id: str | None = None,
        tournament_id: str | None = None,
        team_id: str | None = None,
        start_after: str | None = None,
        start_before: str | None = None,
        limit: int | None = None,
        dry_run: bool = False,
    ) -> CollectionSummary:
        """Run bounded collection; dry-run reads metadata but never writes or downloads."""
        selected_modes = sum(value is not None for value in (series_id, tournament_id, team_id))
        if selected_modes != 1:
            raise ValueError("Select exactly one of series_id, tournament_id, or team_id")
        if series_id is not None and (start_after is not None or start_before is not None):
            raise ValueError("Date filters are only supported for tournament or team collection")
        effective_limit = self.settings.grid_default_collection_limit if limit is None else limit
        if not 1 <= effective_limit <= self.settings.grid_max_collection_limit:
            raise ValueError("Collection limit is outside the configured default/hard bounds")

        run_id = str(uuid4())
        summary = CollectionSummary(collection_run_id=run_id, dry_run=dry_run)
        title = self.client.central_data.find_title(self.settings.grid_default_game_title)
        summary.title_id = title.id
        if not dry_run:
            self.storage.write_catalog("titles", title.id, "metadata.json", title.raw)

        tournament_raw: dict[str, Any] | None = None
        if tournament_id is not None:
            selected = self.client.central_data.tournament(tournament_id)
            summary.tournaments_discovered = 1
            tournament_raw = selected.raw
            if not dry_run:
                self.storage.write_catalog(
                    "tournaments", selected.id, "metadata.json", selected.raw
                )
            series = self.client.central_data.series_for_tournament(
                selected.id,
                page_size=self.settings.grid_page_size,
                limit=effective_limit,
                start_after=start_after,
                start_before=start_before,
            )
            if not dry_run:
                self.storage.write_catalog(
                    "tournaments",
                    selected.id,
                    "series-discovery.json",
                    [item.raw for item in series],
                )
        elif team_id is not None:
            series = self.client.central_data.series_for_team(
                team_id,
                title_id=title.id,
                page_size=self.settings.grid_page_size,
                limit=effective_limit,
                start_after=start_after,
                start_before=start_before,
            )
        else:
            series = [SeriesReference(id=series_id or "", raw={})]

        summary.series_discovered = len(series)
        if not series:
            summary.transport_metrics = asdict(self.client.transport.stats)
            return summary

        parameters: dict[str, Any] = {
            "series_id": series_id,
            "tournament_id": tournament_id,
            "limit": effective_limit,
            "title": self.settings.grid_default_game_title.casefold(),
        }
        if team_id is not None:
            parameters["team_id"] = team_id
        if start_after is not None:
            parameters["start_after"] = start_after
        if start_before is not None:
            parameters["start_before"] = start_before
        checkpoint = self.checkpoints.read(parameters) if not dry_run else {"series": {}}
        manifest_path = (
            self.settings.resolve_path(self.settings.grid_raw_data_dir)
            / "manifests"
            / "collection.sqlite"
        )
        manifest = CollectionManifest(manifest_path) if not dry_run else None
        try:
            for reference in series:
                self._collect_series(
                    reference,
                    title_id=title.id,
                    tournament_id=tournament_id,
                    tournament_raw=tournament_raw,
                    collection_run_id=run_id,
                    checkpoint=checkpoint,
                    manifest=manifest,
                    dry_run=dry_run,
                    summary=summary,
                )
            if not dry_run:
                self.checkpoints.write(parameters, checkpoint.get("series", {}))
        finally:
            if manifest is not None:
                manifest.close()
        summary.transport_metrics = asdict(self.client.transport.stats)
        return summary

    def _collect_series(
        self,
        reference: SeriesReference,
        *,
        title_id: str,
        tournament_id: str | None,
        tournament_raw: dict[str, Any] | None,
        collection_run_id: str,
        checkpoint: dict[str, Any],
        manifest: CollectionManifest | None,
        dry_run: bool,
        summary: CollectionSummary,
    ) -> None:
        series_id = reference.id
        record_status = "failed"
        try:
            metadata = self.client.central_data.series(series_id)
            state = self.client.series_state.get_series_state(series_id)
            if not dry_run:
                self.storage.write_json(series_id, "metadata.json", metadata)
                self.storage.write_json(series_id, "series_state.json", state)
            discovered_tournament_id = tournament_id
            if discovered_tournament_id is None:
                tournament_value = metadata.get("tournament")
                if isinstance(tournament_value, dict) and tournament_value.get("id") is not None:
                    discovered_tournament_id = str(tournament_value["id"])
            if tournament_raw is None and discovered_tournament_id is not None:
                tournament_raw = {"id": discovered_tournament_id}

            files = self.client.file_download.list_files(series_id)
            if not files:
                record_status = "partial"
                summary.series_partial += 1
                self._record_series(manifest, series_id, collection_run_id, record_status)
                self._record_checkpoint(checkpoint, series_id, record_status, 0)
                return

            series_complete = True
            all_files_already_valid = not dry_run
            for file in files:
                suffix = _file_format(file.file_name)
                if suffix:
                    summary.formats.add(suffix)
                if file.status.casefold() != "ready" or not file.download_url:
                    series_complete = False
                    all_files_already_valid = False
                    self._record_file(
                        manifest,
                        file,
                        title_id,
                        discovered_tournament_id,
                        series_id,
                        collection_run_id,
                        status="skipped",
                        validation_status="not_available",
                    )
                    continue
                existing = manifest.find_file(series_id, file.id) if manifest is not None else None
                if existing is not None and _verified_existing(existing):
                    summary.files_skipped += 1
                    continue
                all_files_already_valid = False
                if dry_run:
                    summary.files_skipped += 1
                    series_complete = False
                    continue
                if manifest is not None:
                    self._record_file(
                        manifest,
                        file,
                        title_id,
                        discovered_tournament_id,
                        series_id,
                        collection_run_id,
                        status="downloading",
                        validation_status="pending",
                    )
                temp_path = self.storage.new_download_temp_path(series_id, file.file_name)
                try:
                    size, checksum = self.client.file_download.download(file, temp_path)
                    path, created = self.storage.finalize_download(
                        series_id, file.file_name, temp_path, checksum
                    )
                    validation_status = validate_download(
                        path,
                        max_extract_bytes=self.settings.grid_max_extract_bytes,
                        max_archive_entries=self.settings.grid_max_archive_entries,
                        max_json_bytes=self.settings.grid_max_json_validation_bytes,
                    )
                    if validation_status != "valid":
                        series_complete = False
                    self._record_file(
                        manifest,
                        file,
                        title_id,
                        discovered_tournament_id,
                        series_id,
                        collection_run_id,
                        status="downloaded",
                        validation_status=validation_status,
                        path=path,
                        size=size,
                        checksum=checksum,
                    )
                    if created:
                        summary.files_downloaded += 1
                        summary.bytes_downloaded += size
                    else:
                        summary.files_skipped += 1
                except Exception:
                    temp_path.unlink(missing_ok=True)
                    raise

            record_status = (
                "skipped"
                if series_complete and all_files_already_valid
                else "complete"
                if series_complete
                else "partial"
            )
            if record_status == "complete":
                summary.series_complete += 1
            elif record_status == "skipped":
                summary.series_skipped += 1
            else:
                summary.series_partial += 1
            self._record_series(manifest, series_id, collection_run_id, record_status)
            self._record_checkpoint(checkpoint, series_id, record_status, len(files))
        except Exception as exc:
            summary.series_failed += 1
            summary.failures.append(
                {
                    "series_id": series_id,
                    "error_type": type(exc).__name__,
                    "message": _safe_message(exc, self.settings.grid_api_key),
                }
            )
            if not dry_run:
                self._record_series(
                    manifest,
                    series_id,
                    collection_run_id,
                    record_status,
                    _safe_message(exc, self.settings.grid_api_key),
                )
                self._record_checkpoint(checkpoint, series_id, "failed", 0)

    @staticmethod
    def _record_series(
        manifest: CollectionManifest | None,
        series_id: str,
        collection_run_id: str,
        status: str,
        error: str | None = None,
    ) -> None:
        if manifest is not None:
            manifest.record_series_status(
                series_id=series_id,
                collection_run_id=collection_run_id,
                status=status,
                error=error,
            )

    @staticmethod
    def _record_checkpoint(
        checkpoint: dict[str, Any], series_id: str, status: str, files: int
    ) -> None:
        checkpoint.setdefault("series", {})[series_id] = {
            "status": status,
            "file_count": files,
            "updated_at": datetime.now(UTC).isoformat(),
        }

    @staticmethod
    def _record_file(
        manifest: CollectionManifest | None,
        file: SeriesFile,
        title_id: str,
        tournament_id: str | None,
        series_id: str,
        collection_run_id: str,
        *,
        status: str,
        validation_status: str,
        path: Path | None = None,
        size: int | None = None,
        checksum: str | None = None,
    ) -> None:
        if manifest is None:
            return
        manifest.record_file(
            ManifestRecord(
                provider="GRID",
                api_source="File Download API",
                game_title_id=title_id,
                tournament_id=tournament_id,
                series_id=series_id,
                provider_file_id=file.id,
                original_filename=file.file_name,
                local_path=str(path) if path is not None else None,
                file_format=_file_format(file.file_name),
                file_size=size,
                sha256=checksum,
                download_status=status,
                validation_status=validation_status,
                collection_run_id=collection_run_id,
            )
        )


def _file_format(file_name: str) -> str | None:
    name = file_name.casefold()
    if name.endswith(".jsonl.zip"):
        return "jsonl.zip"
    if name.endswith(".json"):
        return "json"
    suffix = Path(name).suffix.lstrip(".")
    return suffix or None


def _verified_existing(record: Any) -> bool:
    if record["download_status"] != "downloaded" or record["validation_status"] != "valid":
        return False
    path = Path(str(record["local_path"])) if record["local_path"] else None
    if path is None or not path.is_file() or not record["sha256"]:
        return False
    try:
        return sha256_file(path) == str(record["sha256"])
    except OSError:
        return False


def _safe_message(error: Exception, api_key: Any = None) -> str:
    message = " ".join(str(error).replace("\r", " ").replace("\n", " ").split())
    if api_key is not None:
        secret = api_key.get_secret_value()
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return message[:500]
