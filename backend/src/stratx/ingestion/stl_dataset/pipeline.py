"""Resumable local ingestion pipeline for the official Cloud9 STL starter dataset."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stratx.analytics.storage import DatasetStore
from stratx.core.config import Settings
from stratx.ingestion.stl_dataset.provider import StlGridDataProvider


@dataclass(frozen=True)
class StlIngestionReport:
    """Provenance and summary metrics for an official STL dataset ingestion run."""

    dataset_id: str
    source_label: str
    commit_sha: str | None
    series_processed: int
    valid_sessions: int
    invalid_sessions: int
    matches_processed: int
    rounds_processed: int
    combat_events_processed: int
    envelopes_processed: int
    events_processed: int
    ability_casts_total: int
    ability_casts_joined: int
    ability_casts_grid_only: int
    ability_casts_supplement_only: int
    ability_casts_excluded_rolled_back: int
    ability_casts_excluded_invalid_session: int
    ability_casts_excluded_unmatched_map: int
    ability_casts_unique_accepted: int
    weapon_observations: int
    quality_counts: dict[str, int] = field(default_factory=dict)
    precision_counts: dict[str, int] = field(default_factory=dict)
    unsupported_event_counts: dict[str, int] = field(default_factory=dict)
    anomalies: tuple[str, ...] = ()
    telemetry_artifact_path: str | None = None
    specialist_artifact_path: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class StlIngestionPipeline:
    """Ingest bounded official Cloud9 STL matches into content-addressed local storage."""

    def __init__(self, settings: Settings, *, store_dir: Path | None = None) -> None:
        self.settings = settings
        root = (
            store_dir.expanduser().resolve()
            if store_dir is not None
            else settings.resolve_path(settings.stl_processed_dir)
        )
        self.store_dir = root
        self.store = DatasetStore(root)

    def ingest(
        self,
        *,
        series_ids: tuple[str, ...] = (),
        event: str | None = None,
        team: str | None = None,
        start_after: str | None = None,
        start_before: str | None = None,
        map_name: str | None = None,
        require_supplement: bool = False,
        limit: int | None = None,
        dry_run: bool = False,
    ) -> StlIngestionReport | dict[str, Any]:
        """Stream, normalize, validate, and optionally persist official STL series."""
        effective_limit = self.settings.stl_default_collection_limit if limit is None else limit
        if not 1 <= effective_limit <= self.settings.stl_max_collection_limit:
            raise ValueError(
                f"STL limit must be between 1 and {self.settings.stl_max_collection_limit}"
            )
        dataset_dir = self.settings.resolve_path(self.settings.stl_data_dir)
        if dry_run:
            from stratx.ingestion.stl_dataset.catalog import StlCatalog

            catalog = StlCatalog.from_directory(dataset_dir)
            selected = catalog.discover_series(
                series_ids=series_ids,
                event=event,
                team=team,
                start_after=start_after,
                start_before=start_before,
                map_name=map_name,
                require_supplement=require_supplement,
                valid_only=True,
                limit=effective_limit,
            )
            return {
                "dry_run": True,
                "dataset_dir": str(catalog.root),
                "commit_sha": catalog.commit_sha,
                "selected_series_count": len(selected),
                "selected_series": [
                    {
                        "series_id": item.series_id,
                        "event": item.event,
                        "scheduled_start": item.scheduled_start.isoformat(),
                        "teams": item.teams,
                        "has_supplement": item.supplement_path is not None,
                    }
                    for item in selected
                ],
            }

        provider = StlGridDataProvider(
            dataset_dir,
            series_ids=series_ids,
            event=event,
            team=team,
            start_after=start_after,
            start_before=start_before,
            map_name=map_name,
            require_supplement=require_supplement,
            enable_ability_supplements=self.settings.stl_enable_ability_supplements,
            limit=effective_limit,
        )
        bundle = provider.load_bundle()
        ref = self.store.save_dataset(bundle.dataset)
        specialist = bundle.build_specialist_observations(dataset_id=ref.artifact_id)
        specialist_path = self.store_dir / "specialist" / f"{ref.artifact_id}.json"
        _write_json_atomically(specialist_path, specialist.model_dump(mode="json"))

        telemetry_path = self.store_dir / "telemetry" / f"{ref.artifact_id}.json"
        _write_json_atomically(
            telemetry_path,
            {
                "dataset_id": ref.artifact_id,
                "source_label": bundle.dataset.source_label.value,
                "dataset_commit_sha": bundle.dataset.provenance.dataset_commit_sha,
                "created_at": datetime.now(UTC).isoformat(),
                "casts": [item.model_dump(mode="json") for item in bundle.cast_telemetry],
            },
        )

        quality_counts: dict[str, int] = {}
        precision_counts: dict[str, int] = {}
        for supp in bundle.supplements:
            for k, v in supp.quality_counts.items():
                quality_counts[k] = quality_counts.get(k, 0) + v
            for k, v in supp.precision_counts.items():
                precision_counts[k] = precision_counts.get(k, 0) + v

        return StlIngestionReport(
            dataset_id=ref.artifact_id,
            source_label=bundle.dataset.source_label.value,
            commit_sha=bundle.dataset.provenance.dataset_commit_sha,
            series_processed=len(bundle.dataset.series),
            valid_sessions=sum(r.valid_sessions for r in bundle.reconstructed),
            invalid_sessions=sum(r.invalid_sessions for r in bundle.reconstructed),
            matches_processed=len(bundle.dataset.matches),
            rounds_processed=len(bundle.dataset.rounds),
            combat_events_processed=len(bundle.dataset.combat_events),
            envelopes_processed=sum(r.envelopes_processed for r in bundle.reconstructed),
            events_processed=sum(r.events_processed for r in bundle.reconstructed),
            ability_casts_total=sum(s.total_records for s in bundle.supplements),
            ability_casts_joined=sum(s.joined_grid_events for s in bundle.supplements),
            ability_casts_grid_only=sum(s.grid_only_casts for s in bundle.supplements),
            ability_casts_supplement_only=sum(s.supplement_only_casts for s in bundle.supplements),
            ability_casts_excluded_rolled_back=sum(
                s.excluded_rolled_back_casts for s in bundle.supplements
            ),
            ability_casts_excluded_invalid_session=sum(
                s.excluded_invalid_session_casts for s in bundle.supplements
            ),
            ability_casts_excluded_unmatched_map=sum(
                s.excluded_unmatched_map_casts for s in bundle.supplements
            ),
            ability_casts_unique_accepted=sum(
                s.total_unique_accepted_casts for s in bundle.supplements
            ),
            weapon_observations=len(bundle.weapon_observations),
            quality_counts=dict(sorted(quality_counts.items())),
            precision_counts=dict(sorted(precision_counts.items())),
            unsupported_event_counts=bundle.unsupported_event_counts,
            anomalies=bundle.anomalies,
            telemetry_artifact_path=str(telemetry_path),
            specialist_artifact_path=str(specialist_path),
        )


def _write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
