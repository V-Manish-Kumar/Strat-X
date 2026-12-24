"""Resumable, memory-bounded full-corpus STL GRID processing orchestrator."""

from __future__ import annotations

import ctypes
import os
import shutil
import time
import tracemalloc
import uuid
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stratx.core.config import Settings
from stratx.core.exceptions import StorageError
from stratx.ingestion.stl_dataset.ability_supplement import load_and_join_ability_supplement
from stratx.ingestion.stl_dataset.catalog import StlCatalog, StlSeriesIndexEntry
from stratx.ingestion.stl_dataset.event_parser import parse_series_feed
from stratx.processing.checkpoints import RunCheckpoint, save_run_checkpoint, utc_now_iso
from stratx.processing.manifest import (
    PROCESSING_VERSION,
    ProcessingManifestStore,
    ProcessingStatus,
    SeriesManifestRecord,
)
from stratx.processing.quality import QualityStatus, evaluate_series_quality
from stratx.storage.analytical.connection import (
    AnalyticalStorePaths,
    refresh_duckdb_views,
    resolve_analytical_paths,
)
from stratx.storage.analytical.parquet_writer import (
    ParquetBatchWriter,
    cleanup_stale_temp_files,
)
from stratx.storage.analytical.queries import AnalyticalQueryService
from stratx.storage.analytical.schema import (
    SCHEMA_VERSION,
    build_catalog_snapshot_tables,
    build_series_table_rows,
)
from stratx.storage.analytical.validation import (
    AnalyticalValidationReport,
    validate_analytical_store,
)

_WORKER_CATALOG: StlCatalog | None = None
_WORKER_COMMIT_SHA: str = "unknown"


def _init_worker(dataset_root_str: str, commit_sha: str) -> None:
    global _WORKER_CATALOG, _WORKER_COMMIT_SHA
    _WORKER_CATALOG = StlCatalog.from_directory(Path(dataset_root_str))
    _WORKER_COMMIT_SHA = commit_sha


@dataclass(frozen=True)
class _SeriesWorkerOutput:
    series_id: str
    success: bool
    started_at: str
    completed_at: str
    duration_seconds: float
    feed_sha256: str | None = None
    supplement_sha256: str | None = None
    valid_session_count: int = 0
    invalid_session_count: int = 0
    games_processed: int = 0
    rounds_processed: int = 0
    events_processed: int = 0
    ability_casts_processed: int = 0
    quality_status: str = QualityStatus.FAIL.value
    eligible_for_analytics: bool = False
    exclusion_reason: str | None = None
    failure_reason: str | None = None
    table_rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


def _process_entry(
    entry: StlSeriesIndexEntry,
    *,
    catalog: StlCatalog,
    commit_sha: str,
) -> _SeriesWorkerOutput:
    started_at = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()
    try:
        rec = parse_series_feed(entry, catalog=catalog, exclude_invalid_sessions=True)
        supp = load_and_join_ability_supplement(entry.supplement_path, rec)
        quality = evaluate_series_quality(entry, rec, supp, catalog=catalog)
        rows = build_series_table_rows(
            entry,
            rec,
            supp,
            quality,
            dataset_commit_sha=commit_sha,
            catalog=catalog,
        )
        duration = round(time.perf_counter() - t0, 4)
        return _SeriesWorkerOutput(
            series_id=entry.series_id,
            success=True,
            started_at=started_at,
            completed_at=datetime.now(UTC).isoformat(),
            duration_seconds=duration,
            feed_sha256=rec.feed_sha256,
            supplement_sha256=supp.supplement_sha256,
            valid_session_count=rec.valid_sessions,
            invalid_session_count=rec.invalid_sessions,
            games_processed=len(rec.matches),
            rounds_processed=len(rec.rounds),
            events_processed=len(rec.combat_events),
            ability_casts_processed=supp.total_unique_accepted_casts,
            quality_status=quality.overall_status.value,
            eligible_for_analytics=quality.eligible_for_analytics,
            exclusion_reason=quality.exclusion_reason,
            table_rows=rows,
        )
    except Exception as exc:
        duration = round(time.perf_counter() - t0, 4)
        return _SeriesWorkerOutput(
            series_id=entry.series_id,
            success=False,
            started_at=started_at,
            completed_at=datetime.now(UTC).isoformat(),
            duration_seconds=duration,
            failure_reason=f"{type(exc).__name__}: {exc}",
        )


def _process_series_id_worker(series_id: str) -> _SeriesWorkerOutput:
    if _WORKER_CATALOG is None:
        raise RuntimeError("Corpus worker was not initialized with a dataset catalog")
    entry = _WORKER_CATALOG.get_series(series_id)
    return _process_entry(entry, catalog=_WORKER_CATALOG, commit_sha=_WORKER_COMMIT_SHA)


def _current_process_rss_mb() -> float:
    """Measure total resident process memory in MiB on Windows or POSIX without extra deps."""
    if os.name == "nt":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            kernel32 = windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = kernel32.GetCurrentProcess()
            get_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None) or getattr(
                windll.psapi, "GetProcessMemoryInfo", None
            )
            if get_mem is not None:
                get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
                get_mem.restype = ctypes.c_int
                if get_mem(handle, ctypes.byref(counters), counters.cb):
                    return float(round(int(counters.PeakWorkingSetSize) / (1024 * 1024), 2))
    try:
        import importlib

        resource_mod = importlib.import_module("resource")
        usage = resource_mod.getrusage(resource_mod.RUSAGE_SELF)
        return float(round(float(usage.ru_maxrss) / 1024.0, 2))
    except Exception:
        return 0.0


@dataclass(frozen=True)
class CorpusRunOptions:
    """Configuration for a staged or full-corpus processing execution."""

    series_ids: tuple[str, ...] = ()
    limit: int | None = None
    all_eligible: bool = False
    resume: bool = True
    retry_failed: bool = False
    force: bool = False
    workers: int = 1
    batch_size: int = 10
    dry_run: bool = False
    track_memory: bool = True
    stage_label: str = "custom"


@dataclass(frozen=True)
class CorpusRunReport:
    """Execution metrics, resource measurements, and failure summary for one run."""

    run_id: str
    stage: str
    dataset_commit_sha: str
    target_count: int
    processed_count: int
    completed_count: int
    partial_count: int
    failed_count: int
    skipped_count: int
    excluded_count: int
    batches_written: int
    parquet_bytes_written: int
    duration_seconds: float
    peak_rss_mb: float
    peak_tracemalloc_mb: float
    events_per_second: float
    series_per_minute: float
    estimated_remaining_minutes: float | None
    interrupted: bool
    dry_run: bool
    failures: tuple[dict[str, str], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["failures"] = list(self.failures)
        return payload


@dataclass(frozen=True)
class CorpusReconciliationReport:
    """Full inventory reconciliation comparing raw catalog, manifest, and Parquet/DuckDB."""

    dataset_commit_sha: str
    catalog_series_count: int
    catalog_valid_session_series: int
    catalog_invalid_only_series: int
    manifest_summary: dict[str, Any]
    analytical_validation: AnalyticalValidationReport
    table_counts: dict[str, int]
    storage_inventory: dict[str, Any]
    reconciled: bool
    discrepancies: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset_commit_sha": self.dataset_commit_sha,
            "catalog_series_count": self.catalog_series_count,
            "catalog_valid_session_series": self.catalog_valid_session_series,
            "catalog_invalid_only_series": self.catalog_invalid_only_series,
            "manifest_summary": self.manifest_summary,
            "analytical_validation": self.analytical_validation.as_dict(),
            "table_counts": self.table_counts,
            "storage_inventory": self.storage_inventory,
            "reconciled": self.reconciled,
            "discrepancies": list(self.discrepancies),
        }


class CorpusProcessor:
    """Coordinates staged, checkpointed STL GRID corpus processing into Parquet + DuckDB."""

    def __init__(
        self,
        settings: Settings,
        *,
        catalog: StlCatalog | None = None,
        paths: AnalyticalStorePaths | None = None,
    ) -> None:
        self._settings = settings
        self._paths = paths or resolve_analytical_paths(settings)
        self._paths.ensure_directories()
        if catalog is not None:
            self._catalog = catalog
        else:
            dataset_dir = settings.resolve_path(settings.stl_data_dir)
            self._catalog = StlCatalog.from_directory(dataset_dir)
        self._manifest = ProcessingManifestStore(self._paths.manifest_db_path)
        self._writer = ParquetBatchWriter(
            self._paths,
            compression=settings.stl_parquet_compression,
        )

    @property
    def catalog(self) -> StlCatalog:
        return self._catalog

    @property
    def paths(self) -> AnalyticalStorePaths:
        return self._paths

    @property
    def manifest(self) -> ProcessingManifestStore:
        return self._manifest

    def _check_free_disk_space(self) -> None:
        free_bytes = shutil.disk_usage(self._paths.root).free
        required_bytes = int(self._settings.stl_min_free_disk_gb * (1024**3))
        if free_bytes < required_bytes:
            free_gb = round(free_bytes / (1024**3), 2)
            raise StorageError(
                f"Insufficient free disk space under {self._paths.root}: "
                f"{free_gb} GiB free < required {self._settings.stl_min_free_disk_gb} GiB"
            )

    def _select_entries(self, options: CorpusRunOptions) -> tuple[list[StlSeriesIndexEntry], int]:
        commit_sha = self._catalog.commit_sha or "unknown"
        if options.series_ids:
            selected: list[StlSeriesIndexEntry] = []
            skipped = 0
            for sid in options.series_ids:
                entry = self._catalog.get_series(sid)
                needed, _reason = self._manifest.needs_processing(
                    entry,
                    dataset_commit_sha=commit_sha,
                    retry_failed=options.retry_failed,
                    force=options.force,
                )
                if not options.resume or options.force or needed:
                    selected.append(entry)
                else:
                    skipped += 1
            return selected, skipped

        candidates: list[StlSeriesIndexEntry] = []
        skipped = 0
        for entry in self._catalog.series_entries:
            needed, _reason = self._manifest.needs_processing(
                entry,
                dataset_commit_sha=commit_sha,
                retry_failed=options.retry_failed,
                force=options.force,
            )
            if needed or not options.resume or options.force:
                # Invalid-only series are recorded in manifest during sync; skip feed parse unless
                # explicitly forced by series_id.
                if self._catalog.series_has_valid_session(entry.series_id):
                    candidates.append(entry)
                else:
                    skipped += 1
            else:
                skipped += 1

        if options.all_eligible or options.limit is None:
            return candidates, skipped
        limit = max(0, options.limit)
        return candidates[:limit], skipped

    def run(
        self,
        options: CorpusRunOptions,
        *,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> CorpusRunReport:
        """Process selected eligible series in bounded batches with atomic checkpoints."""
        run_id = uuid.uuid4().hex[:12]
        commit_sha = self._catalog.commit_sha or "unknown"
        started_iso = utc_now_iso()
        self._check_free_disk_space()
        cleanup_stale_temp_files(self._paths.parquet_dir)
        if options.resume:
            self._manifest.recover_stale_processing()
        self._manifest.sync_catalog_inventory(self._catalog, mark_invalid_only=True)

        targets, skipped_count = self._select_entries(options)
        if options.dry_run:
            return CorpusRunReport(
                run_id=run_id,
                stage=options.stage_label,
                dataset_commit_sha=commit_sha,
                target_count=len(targets),
                processed_count=0,
                completed_count=0,
                partial_count=0,
                failed_count=0,
                skipped_count=skipped_count,
                excluded_count=0,
                batches_written=0,
                parquet_bytes_written=0,
                duration_seconds=0.0,
                peak_rss_mb=_current_process_rss_mb(),
                peak_tracemalloc_mb=0.0,
                events_per_second=0.0,
                series_per_minute=0.0,
                estimated_remaining_minutes=None,
                interrupted=False,
                dry_run=True,
            )

        # Ensure metadata snapshot Parquet tables reflect current catalog before analytical batches.
        snapshot_marker = self._paths.parquet_dir / "dataset_snapshots" / "snapshot.parquet"
        parquet_bytes_written = 0
        if not snapshot_marker.is_file() or options.force:
            snapshot_tables = build_catalog_snapshot_tables(
                self._catalog,
                processing_version=PROCESSING_VERSION,
            )
            snapshot_res = self._writer.write_snapshot_tables(snapshot_tables)
            parquet_bytes_written += snapshot_res.bytes_written

        if options.track_memory:
            tracemalloc.start()
        t_start = time.perf_counter()
        completed_count = 0
        partial_count = 0
        failed_count = 0
        excluded_count = 0
        processed_count = 0
        total_events_in_run = 0
        batches_written = 0
        last_batch_id: int | None = None
        interrupted = False
        failures: list[dict[str, str]] = []

        batch_size = max(1, options.batch_size)
        workers = max(1, min(options.workers, 8))

        try:
            for batch_start in range(0, len(targets), batch_size):
                self._check_free_disk_space()
                batch_entries = targets[batch_start : batch_start + batch_size]
                batch_ids = [entry.series_id for entry in batch_entries]
                self._manifest.mark_processing(batch_ids, dataset_commit_sha=commit_sha)

                outputs: list[_SeriesWorkerOutput]
                if workers == 1 or len(batch_entries) == 1:
                    outputs = [
                        _process_entry(
                            entry,
                            catalog=self._catalog,
                            commit_sha=commit_sha,
                        )
                        for entry in batch_entries
                    ]
                else:
                    with ProcessPoolExecutor(
                        max_workers=workers,
                        initializer=_init_worker,
                        initargs=(str(self._catalog.root), commit_sha),
                    ) as pool:
                        outputs = list(pool.map(_process_series_id_worker, batch_ids))

                batch_id = self._writer.next_batch_id()
                merged_rows: dict[str, list[dict[str, Any]]] = {}
                eligible_outputs: list[_SeriesWorkerOutput] = []
                excluded_outputs: list[_SeriesWorkerOutput] = []
                failed_outputs: list[_SeriesWorkerOutput] = []

                for out in outputs:
                    if not out.success:
                        failed_outputs.append(out)
                        continue
                    if not out.eligible_for_analytics:
                        excluded_outputs.append(out)
                        # Record only quality_reports / quality_checks for newly excluded series.
                        for q_table in ("quality_reports", "quality_checks"):
                            merged_rows.setdefault(q_table, []).extend(
                                out.table_rows.get(q_table, [])
                            )
                    else:
                        eligible_outputs.append(out)
                        for table_name, rows in out.table_rows.items():
                            merged_rows.setdefault(table_name, []).extend(rows)

                written_files: tuple[str, ...] = ()
                if merged_rows:
                    write_res = self._writer.write_season_batch(merged_rows, batch_id=batch_id)
                    written_files = write_res.files_written
                    parquet_bytes_written += write_res.bytes_written
                    batches_written += 1
                    last_batch_id = batch_id

                manifest_updates: list[SeriesManifestRecord] = []
                for out in outputs:
                    prior = self._manifest.get_record(out.series_id)
                    prior_retries = prior.retry_count if prior is not None else 0
                    if not out.success:
                        status = ProcessingStatus.FAILED
                        failed_count += 1
                        failures.append(
                            {
                                "series_id": out.series_id,
                                "reason": out.failure_reason or "unknown_error",
                            }
                        )
                        manifest_updates.append(
                            SeriesManifestRecord(
                                series_id=out.series_id,
                                dataset_commit_sha=commit_sha,
                                source_file_sha256=out.feed_sha256,
                                supplement_sha256=out.supplement_sha256,
                                status=status,
                                processing_version=PROCESSING_VERSION,
                                schema_version=SCHEMA_VERSION,
                                started_at=out.started_at,
                                completed_at=out.completed_at,
                                duration_seconds=out.duration_seconds,
                                valid_session_count=0,
                                invalid_session_count=0,
                                games_processed=0,
                                rounds_processed=0,
                                events_processed=0,
                                ability_casts_processed=0,
                                batch_id=None,
                                parquet_files=(),
                                quality_status=QualityStatus.FAIL.value,
                                eligible_for_analytics=False,
                                exclusion_reason="processing_exception",
                                failure_reason=out.failure_reason,
                                retry_count=prior_retries + 1,
                            )
                        )
                    elif not out.eligible_for_analytics:
                        excluded_count += 1
                        manifest_updates.append(
                            SeriesManifestRecord(
                                series_id=out.series_id,
                                dataset_commit_sha=commit_sha,
                                source_file_sha256=out.feed_sha256,
                                supplement_sha256=out.supplement_sha256,
                                status=ProcessingStatus.INVALID,
                                processing_version=PROCESSING_VERSION,
                                schema_version=SCHEMA_VERSION,
                                started_at=out.started_at,
                                completed_at=out.completed_at,
                                duration_seconds=out.duration_seconds,
                                valid_session_count=out.valid_session_count,
                                invalid_session_count=out.invalid_session_count,
                                games_processed=out.games_processed,
                                rounds_processed=out.rounds_processed,
                                events_processed=out.events_processed,
                                ability_casts_processed=out.ability_casts_processed,
                                batch_id=last_batch_id,
                                parquet_files=written_files,
                                quality_status=out.quality_status,
                                eligible_for_analytics=False,
                                exclusion_reason=out.exclusion_reason,
                                failure_reason=None,
                                retry_count=prior_retries,
                            )
                        )
                    else:
                        completed_count += 1
                        total_events_in_run += out.events_processed
                        manifest_updates.append(
                            SeriesManifestRecord(
                                series_id=out.series_id,
                                dataset_commit_sha=commit_sha,
                                source_file_sha256=out.feed_sha256,
                                supplement_sha256=out.supplement_sha256,
                                status=ProcessingStatus.COMPLETED,
                                processing_version=PROCESSING_VERSION,
                                schema_version=SCHEMA_VERSION,
                                started_at=out.started_at,
                                completed_at=out.completed_at,
                                duration_seconds=out.duration_seconds,
                                valid_session_count=out.valid_session_count,
                                invalid_session_count=out.invalid_session_count,
                                games_processed=out.games_processed,
                                rounds_processed=out.rounds_processed,
                                events_processed=out.events_processed,
                                ability_casts_processed=out.ability_casts_processed,
                                batch_id=last_batch_id,
                                parquet_files=written_files,
                                quality_status=out.quality_status,
                                eligible_for_analytics=True,
                                exclusion_reason=None,
                                failure_reason=None,
                                retry_count=prior_retries,
                            )
                        )
                    processed_count += 1

                self._manifest.commit_batch_records(manifest_updates)
                if self._settings.stl_enable_checkpoints:
                    save_run_checkpoint(
                        self._paths.checkpoints_dir,
                        RunCheckpoint(
                            run_id=run_id,
                            stage=options.stage_label,
                            dataset_commit_sha=commit_sha,
                            processing_version=PROCESSING_VERSION,
                            schema_version=SCHEMA_VERSION,
                            started_at=started_iso,
                            updated_at=utc_now_iso(),
                            target_series_count=len(targets),
                            processed_in_run=processed_count,
                            completed_in_run=completed_count,
                            partial_in_run=partial_count,
                            failed_in_run=failed_count,
                            skipped_in_run=skipped_count,
                            excluded_in_run=excluded_count,
                            last_batch_id=last_batch_id,
                            interrupted=False,
                        ),
                    )
                if progress_callback is not None:
                    progress_callback(processed_count, len(targets), batch_ids[-1])
        except KeyboardInterrupt:
            interrupted = True
            self._manifest.recover_stale_processing()
            if self._settings.stl_enable_checkpoints:
                save_run_checkpoint(
                    self._paths.checkpoints_dir,
                    RunCheckpoint(
                        run_id=run_id,
                        stage=options.stage_label,
                        dataset_commit_sha=commit_sha,
                        processing_version=PROCESSING_VERSION,
                        schema_version=SCHEMA_VERSION,
                        started_at=started_iso,
                        updated_at=utc_now_iso(),
                        target_series_count=len(targets),
                        processed_in_run=processed_count,
                        completed_in_run=completed_count,
                        partial_in_run=partial_count,
                        failed_in_run=failed_count,
                        skipped_in_run=skipped_count,
                        excluded_in_run=excluded_count,
                        last_batch_id=last_batch_id,
                        interrupted=True,
                    ),
                )
        finally:
            if options.track_memory:
                _, peak_py_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            else:
                peak_py_bytes = 0
            refresh_duckdb_views(
                self._paths,
                memory_limit_mb=self._settings.stl_analytics_memory_limit_mb,
                threads=workers,
            )

        duration_seconds = round(max(time.perf_counter() - t_start, 0.001), 3)
        events_per_sec = round(total_events_in_run / duration_seconds, 2)
        series_per_min = (
            round((processed_count / duration_seconds) * 60.0, 2) if processed_count else 0.0
        )
        summary = self._manifest.status_summary()
        pending_remaining = summary["status_counts"].get(ProcessingStatus.PENDING.value, 0)
        est_remaining_min = (
            round(pending_remaining / series_per_min, 2)
            if series_per_min > 0 and pending_remaining > 0
            else 0.0
            if pending_remaining == 0
            else None
        )

        return CorpusRunReport(
            run_id=run_id,
            stage=options.stage_label,
            dataset_commit_sha=commit_sha,
            target_count=len(targets),
            processed_count=processed_count,
            completed_count=completed_count,
            partial_count=partial_count,
            failed_count=failed_count,
            skipped_count=skipped_count,
            excluded_count=excluded_count,
            batches_written=batches_written,
            parquet_bytes_written=parquet_bytes_written,
            duration_seconds=duration_seconds,
            peak_rss_mb=_current_process_rss_mb(),
            peak_tracemalloc_mb=round(peak_py_bytes / (1024 * 1024), 2),
            events_per_second=events_per_sec,
            series_per_minute=series_per_min,
            estimated_remaining_minutes=est_remaining_min,
            interrupted=interrupted,
            dry_run=False,
            failures=tuple(failures),
        )

    def reconcile(self) -> CorpusReconciliationReport:
        """Compare catalog inventory, SQLite manifest, and DuckDB/Parquet store."""
        commit_sha = self._catalog.commit_sha or "unknown"
        self._manifest.sync_catalog_inventory(self._catalog, mark_invalid_only=True)
        status = self._catalog.status(include_compressed_size=False)
        manifest_summary = self._manifest.status_summary()
        validation = validate_analytical_store(
            self._paths,
            memory_limit_mb=self._settings.stl_analytics_memory_limit_mb,
            threads=self._settings.stl_processing_workers,
        )
        queries = AnalyticalQueryService(
            self._paths,
            memory_limit_mb=self._settings.stl_analytics_memory_limit_mb,
            threads=self._settings.stl_processing_workers,
        )
        corpus_summary = queries.corpus_summary()
        table_counts: dict[str, int] = corpus_summary["table_counts"]

        discrepancies: list[str] = list(validation.errors)
        if manifest_summary["total_series"] != status.series_count:
            discrepancies.append(
                f"Manifest series count ({manifest_summary['total_series']}) != "
                f"catalog count ({status.series_count})"
            )
        pending_count = manifest_summary["status_counts"].get(ProcessingStatus.PENDING.value, 0)
        if pending_count > 0:
            discrepancies.append(f"{pending_count} eligible series remain PENDING")
        completed_count = manifest_summary["status_counts"].get(ProcessingStatus.COMPLETED.value, 0)
        if completed_count != table_counts.get("series", 0):
            discrepancies.append(
                f"Manifest COMPLETED series ({completed_count}) != "
                f"Parquet series rows ({table_counts.get('series', 0)})"
            )

        return CorpusReconciliationReport(
            dataset_commit_sha=commit_sha,
            catalog_series_count=status.series_count,
            catalog_valid_session_series=status.valid_series_count,
            catalog_invalid_only_series=status.invalid_only_series_count,
            manifest_summary=manifest_summary,
            analytical_validation=validation,
            table_counts=table_counts,
            storage_inventory=corpus_summary["storage"],
            reconciled=not discrepancies,
            discrepancies=tuple(discrepancies),
        )
