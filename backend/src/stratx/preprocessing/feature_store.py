"""Parquet & DuckDB feature store management under restricted analytical storage."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError, StorageError
from stratx.preprocessing.historical_features import (
    ATTRIBUTION_VERSION,
    FEATURE_SCHEMA_VERSION,
    build_point_in_time_feature_tables,
)
from stratx.storage.analytical.connection import (
    AnalyticalStorePaths,
    open_duckdb_connection,
    resolve_analytical_paths,
)

FEATURE_TABLES: dict[str, pa.Schema] = {
    "series_features": pa.schema(
        [
            ("series_id", pa.string()),
            ("tournament_id", pa.string()),
            ("team1_id", pa.string()),
            ("team2_id", pa.string()),
            ("best_of", pa.int64()),
            ("target_starts_at", pa.timestamp("us", tz="UTC")),
            ("target_ends_at", pa.timestamp("us", tz="UTC")),
            ("season", pa.int32()),
            ("target_team1_win", pa.int64()),
            ("team1_prior_series", pa.int64()),
            ("team2_prior_series", pa.int64()),
            ("team1_has_history", pa.bool_()),
            ("team2_has_history", pa.bool_()),
            ("team1_elo_before", pa.float64()),
            ("team2_elo_before", pa.float64()),
            ("diff_elo_before", pa.float64()),
            ("elo_expected_team1_win", pa.float64()),
            ("team1_hist_series_win_rate", pa.float64()),
            ("team2_hist_series_win_rate", pa.float64()),
            ("diff_hist_series_win_rate", pa.float64()),
            ("team1_last5_win_rate", pa.float64()),
            ("team2_last5_win_rate", pa.float64()),
            ("team1_last10_win_rate", pa.float64()),
            ("team2_last10_win_rate", pa.float64()),
            ("team1_last20_win_rate", pa.float64()),
            ("team2_last20_win_rate", pa.float64()),
            ("team1_hist_map_win_rate", pa.float64()),
            ("team2_hist_map_win_rate", pa.float64()),
            ("team1_hist_round_win_rate", pa.float64()),
            ("team2_hist_round_win_rate", pa.float64()),
            ("diff_hist_round_win_rate", pa.float64()),
            ("team1_hist_atk_win_rate", pa.float64()),
            ("team2_hist_atk_win_rate", pa.float64()),
            ("team1_hist_def_win_rate", pa.float64()),
            ("team2_hist_def_win_rate", pa.float64()),
            ("team1_hist_round_diff_per_game", pa.float64()),
            ("team2_hist_round_diff_per_game", pa.float64()),
            ("team1_hist_map_diff_per_series", pa.float64()),
            ("team2_hist_map_diff_per_series", pa.float64()),
            ("team1_opp_strength_elo", pa.float64()),
            ("team2_opp_strength_elo", pa.float64()),
            ("h2h_prior_series", pa.int64()),
            ("team1_h2h_win_rate", pa.float64()),
            ("team1_tourn_win_rate", pa.float64()),
            ("team2_tourn_win_rate", pa.float64()),
            ("team1_rest_hours", pa.float64()),
            ("team2_rest_hours", pa.float64()),
            ("team1_series_last30d", pa.int64()),
            ("team2_series_last30d", pa.int64()),
            ("team1_hist_roster_stability", pa.float64()),
            ("team2_hist_roster_stability", pa.float64()),
            ("team1_player_kd_avg", pa.float64()),
            ("team2_player_kd_avg", pa.float64()),
            ("team1_player_dpr_avg", pa.float64()),
            ("team2_player_dpr_avg", pa.float64()),
            ("team1_players_with_history_frac", pa.float64()),
            ("team2_players_with_history_frac", pa.float64()),
            ("team1_has_player_history", pa.bool_()),
            ("team2_has_player_history", pa.bool_()),
            ("team1_hist_pistol_win_rate", pa.float64()),
            ("team2_hist_pistol_win_rate", pa.float64()),
            ("team1_hist_overtime_win_rate", pa.float64()),
            ("team2_hist_overtime_win_rate", pa.float64()),
            ("team1_hist_fk_conversion_rate", pa.float64()),
            ("team2_hist_fk_conversion_rate", pa.float64()),
            ("team1_hist_fd_recovery_rate", pa.float64()),
            ("team2_hist_fd_recovery_rate", pa.float64()),
            ("team1_hist_post_plant_win_rate", pa.float64()),
            ("team2_hist_post_plant_win_rate", pa.float64()),
            ("team1_hist_traded_death_rate", pa.float64()),
            ("team2_hist_traded_death_rate", pa.float64()),
            ("team1_hist_avg_loadout", pa.float64()),
            ("team2_hist_avg_loadout", pa.float64()),
            ("team1_hist_full_buy_win_rate", pa.float64()),
            ("team2_hist_full_buy_win_rate", pa.float64()),
            ("team1_hist_casts_per_round", pa.float64()),
            ("team2_hist_casts_per_round", pa.float64()),
            ("team1_hist_op_kills_per_round", pa.float64()),
            ("team2_hist_op_kills_per_round", pa.float64()),
            ("team1_hist_op_poss_per_game", pa.float64()),
            ("team2_hist_op_poss_per_game", pa.float64()),
            ("team1_hist_warning_frac", pa.float64()),
            ("team2_hist_warning_frac", pa.float64()),
            ("team1_hist_low_rate_1hz_frac", pa.float64()),
            ("team2_hist_low_rate_1hz_frac", pa.float64()),
            ("team1_hist_unknown_weapon_frac", pa.float64()),
            ("team2_hist_unknown_weapon_frac", pa.float64()),
            ("attribution_version", pa.string()),
            ("feature_context", pa.string()),
            ("feature_schema_version", pa.string()),
            ("dataset_commit_sha", pa.string()),
            ("source_label", pa.string()),
        ]
    ),
    "map_features": pa.schema(
        [
            ("game_id", pa.string()),
            ("series_id", pa.string()),
            ("tournament_id", pa.string()),
            ("map_id", pa.string()),
            ("game_order", pa.int64()),
            ("patch", pa.string()),
            ("team1_id", pa.string()),
            ("team2_id", pa.string()),
            ("target_starts_at", pa.timestamp("us", tz="UTC")),
            ("season", pa.int32()),
            ("target_team1_win", pa.int64()),
            ("prev_maps_in_series_t1_wins", pa.int64()),
            ("prev_maps_in_series_t2_wins", pa.int64()),
            ("team1_elo_before", pa.float64()),
            ("team2_elo_before", pa.float64()),
            ("diff_elo_before", pa.float64()),
            ("team1_last5_win_rate", pa.float64()),
            ("team2_last5_win_rate", pa.float64()),
            ("team1_hist_round_win_rate", pa.float64()),
            ("team2_hist_round_win_rate", pa.float64()),
            ("team1_player_kd_avg", pa.float64()),
            ("team2_player_kd_avg", pa.float64()),
            ("team1_map_prior_games", pa.int64()),
            ("team1_map_win_rate", pa.float64()),
            ("team2_map_prior_games", pa.int64()),
            ("team2_map_win_rate", pa.float64()),
            ("team1_map_atk_win_rate", pa.float64()),
            ("team1_map_def_win_rate", pa.float64()),
            ("team2_map_atk_win_rate", pa.float64()),
            ("team2_map_def_win_rate", pa.float64()),
            ("h2h_map_prior_games", pa.int64()),
            ("team1_h2h_map_win_rate", pa.float64()),
            ("team1_patch_prior_games", pa.int64()),
            ("team1_patch_win_rate", pa.float64()),
            ("team2_patch_prior_games", pa.int64()),
            ("team2_patch_win_rate", pa.float64()),
            ("team1_comp_key", pa.string()),
            ("team2_comp_key", pa.string()),
            ("team1_comp_prior_games", pa.int64()),
            ("team1_comp_win_rate", pa.float64()),
            ("team2_comp_prior_games", pa.int64()),
            ("team2_comp_win_rate", pa.float64()),
            ("attribution_version", pa.string()),
            ("feature_context", pa.string()),
            ("feature_schema_version", pa.string()),
            ("dataset_commit_sha", pa.string()),
            ("source_label", pa.string()),
        ]
    ),
    "round_features": pa.schema(
        [
            ("round_id", pa.string()),
            ("series_id", pa.string()),
            ("game_id", pa.string()),
            ("map_id", pa.string()),
            ("round_number", pa.int64()),
            ("team1_id", pa.string()),
            ("team2_id", pa.string()),
            ("team1_side", pa.string()),
            ("is_pistol", pa.bool_()),
            ("is_overtime", pa.bool_()),
            ("team1_score_before", pa.int64()),
            ("team2_score_before", pa.int64()),
            ("score_diff_before", pa.int64()),
            ("prev_round_t1_won", pa.int64()),
            ("t1_win_streak", pa.int64()),
            ("prev_round_loadout_diff", pa.int64()),
            ("team1_elo_before", pa.float64()),
            ("team2_elo_before", pa.float64()),
            ("team1_hist_map_win_rate", pa.float64()),
            ("team2_hist_map_win_rate", pa.float64()),
            ("team1_hist_side_win_rate", pa.float64()),
            ("team2_hist_side_win_rate", pa.float64()),
            ("target_starts_at", pa.timestamp("us", tz="UTC")),
            ("season", pa.int32()),
            ("target_team1_round_win", pa.int64()),
            ("attribution_version", pa.string()),
            ("feature_context", pa.string()),
            ("feature_schema_version", pa.string()),
            ("dataset_commit_sha", pa.string()),
            ("source_label", pa.string()),
        ]
    ),
    "freeze_end_features": pa.schema(
        [
            ("round_id", pa.string()),
            ("series_id", pa.string()),
            ("game_id", pa.string()),
            ("map_id", pa.string()),
            ("round_number", pa.int64()),
            ("team1_id", pa.string()),
            ("team2_id", pa.string()),
            ("team1_side", pa.string()),
            ("is_pistol", pa.bool_()),
            ("is_overtime", pa.bool_()),
            ("team1_score_before", pa.int64()),
            ("team2_score_before", pa.int64()),
            ("score_diff_before", pa.int64()),
            ("prev_round_t1_won", pa.int64()),
            ("t1_win_streak", pa.int64()),
            ("team1_elo_before", pa.float64()),
            ("team2_elo_before", pa.float64()),
            ("team1_hist_map_win_rate", pa.float64()),
            ("team2_hist_map_win_rate", pa.float64()),
            ("team1_hist_side_win_rate", pa.float64()),
            ("team2_hist_side_win_rate", pa.float64()),
            ("team1_loadout_value", pa.int64()),
            ("team2_loadout_value", pa.int64()),
            ("loadout_diff", pa.int64()),
            ("team1_remaining_money", pa.int64()),
            ("team2_remaining_money", pa.int64()),
            ("money_diff", pa.int64()),
            ("team1_buy_category", pa.string()),
            ("team2_buy_category", pa.string()),
            ("economy_matchup_category", pa.string()),
            ("is_anti_eco_t1", pa.bool_()),
            ("is_anti_eco_t2", pa.bool_()),
            ("economy_missing_flag", pa.bool_()),
            ("team1_hist_econ_tier_win_rate", pa.float64()),
            ("team2_hist_econ_tier_win_rate", pa.float64()),
            ("target_starts_at", pa.timestamp("us", tz="UTC")),
            ("season", pa.int32()),
            ("target_team1_round_win", pa.int64()),
            ("attribution_version", pa.string()),
            ("feature_context", pa.string()),
            ("feature_schema_version", pa.string()),
            ("dataset_commit_sha", pa.string()),
            ("source_label", pa.string()),
        ]
    ),
    "utility_features": pa.schema(
        [
            ("feature_row_id", pa.string()),
            ("series_id", pa.string()),
            ("game_id", pa.string()),
            ("team_id", pa.string()),
            ("map_id", pa.string()),
            ("target_starts_at", pa.timestamp("us", tz="UTC")),
            ("season", pa.int32()),
            ("hist_utility_games", pa.int64()),
            ("hist_casts_per_round", pa.float64()),
            ("hist_low_rate_cast_fraction", pa.float64()),
            ("cast_origin_only", pa.bool_()),
            ("feature_context", pa.string()),
            ("feature_schema_version", pa.string()),
            ("dataset_commit_sha", pa.string()),
            ("source_label", pa.string()),
        ]
    ),
    "operator_features": pa.schema(
        [
            ("feature_row_id", pa.string()),
            ("series_id", pa.string()),
            ("game_id", pa.string()),
            ("team_id", pa.string()),
            ("map_id", pa.string()),
            ("target_starts_at", pa.timestamp("us", tz="UTC")),
            ("season", pa.int32()),
            ("hist_operator_games", pa.int64()),
            ("hist_confirmed_op_kills_per_round", pa.float64()),
            ("hist_confirmed_op_damage_per_round", pa.float64()),
            ("hist_op_possessions_per_game", pa.float64()),
            ("feature_context", pa.string()),
            ("feature_schema_version", pa.string()),
            ("dataset_commit_sha", pa.string()),
            ("source_label", pa.string()),
        ]
    ),
}

FEATURE_VIEW_MAP = {
    "series_features": "feat_series",
    "map_features": "feat_map",
    "round_features": "feat_round",
    "freeze_end_features": "feat_freeze_end",
    "utility_features": "feat_utility",
    "operator_features": "feat_operator",
}


@dataclass(frozen=True)
class FeatureStoreBuildReport:
    """Build metrics and file inventory for the restricted Parquet feature store."""

    built_at: str
    feature_schema_version: str
    dataset_commit_sha: str
    build_seconds: float
    row_counts: dict[str, int]
    parquet_bytes: dict[str, int]
    missing_history_series: int
    total_series_rows: int
    feature_dir: str
    attribution_version: str = ATTRIBUTION_VERSION
    artifact_sha256_by_table: dict[str, str] = field(default_factory=dict)
    split_manifest_sha256: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65_536):
            h.update(chunk)
    return h.hexdigest()


def _rows_to_table(name: str, rows: list[dict[str, Any]]) -> pa.Table:
    schema = FEATURE_TABLES[name]
    if not rows:
        return schema.empty_table()
    cols: dict[str, list[Any]] = {field.name: [] for field in schema}
    for row in rows:
        for field_spec in schema:
            cols[field_spec.name].append(row.get(field_spec.name))
    return pa.Table.from_arrays(
        [pa.array(cols[field_spec.name], type=field_spec.type) for field_spec in schema],
        schema=schema,
    )


def _atomic_write_parquet(table: pa.Table, target: Path, *, compression: str) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(
            table,
            str(tmp_path),
            compression=None if compression == "none" else compression,
            use_dictionary=True,
            write_statistics=True,
        )
        meta = pq.read_metadata(str(tmp_path))
        if meta.num_rows != table.num_rows:
            raise StorageError(f"Feature Parquet row mismatch for {target.name}")
        os.replace(tmp_path, target)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if isinstance(exc, StorageError):
            raise
        raise StorageError(f"Failed writing feature Parquet {target.name}") from exc
    return target.stat().st_size


class FeatureStoreManager:
    """Builds, persists, and exposes leakage-guarded historical feature datasets."""

    def __init__(
        self,
        settings: Settings,
        *,
        paths: AnalyticalStorePaths | None = None,
    ) -> None:
        self._settings = settings
        self._paths = paths or resolve_analytical_paths(settings)
        self._paths.ensure_directories()

    @property
    def paths(self) -> AnalyticalStorePaths:
        return self._paths

    @property
    def manifest_path(self) -> Path:
        return self._paths.features_dir / "feature_manifest.json"

    def build(self, *, dataset_commit_sha: str | None = None) -> FeatureStoreBuildReport:
        """Build all 6 chronological feature contexts and register DuckDB feature views."""
        t0 = time.perf_counter()
        resolved_commit = dataset_commit_sha or self._detect_snapshot_commit()
        tables = build_point_in_time_feature_tables(
            self._paths,
            dataset_commit_sha=resolved_commit,
            memory_limit_mb=self._settings.stl_analytics_memory_limit_mb,
            threads=self._settings.stl_processing_workers,
        )
        row_counts: dict[str, int] = {}
        parquet_bytes: dict[str, int] = {}
        checksums: dict[str, str] = {}
        for name, rows in tables.items():
            arrow_table = _rows_to_table(name, rows)
            target = self._paths.features_dir / name / "features.parquet"
            size = _atomic_write_parquet(
                arrow_table,
                target,
                compression=self._settings.stl_parquet_compression,
            )
            row_counts[name] = len(rows)
            parquet_bytes[name] = size
            checksums[name] = _sha256_file(target)

        self._register_feature_views()
        series_rows = tables["series_features"]
        missing_history_series = sum(
            1 for r in series_rows if not r["team1_has_history"] or not r["team2_has_history"]
        )
        split_file = self._paths.features_dir / "split_manifest.json"
        split_sha = _sha256_file(split_file) if split_file.is_file() else None
        report = FeatureStoreBuildReport(
            built_at=datetime.now(UTC).isoformat(),
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            dataset_commit_sha=resolved_commit,
            build_seconds=round(time.perf_counter() - t0, 3),
            row_counts=row_counts,
            parquet_bytes=parquet_bytes,
            missing_history_series=missing_history_series,
            total_series_rows=len(series_rows),
            feature_dir=str(self._paths.features_dir),
            attribution_version=ATTRIBUTION_VERSION,
            artifact_sha256_by_table=checksums,
            split_manifest_sha256=split_sha,
        )
        tmp_manifest = self._paths.features_dir / f".feature_manifest.json.tmp.{os.getpid()}"
        tmp_manifest.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
        os.replace(tmp_manifest, self.manifest_path)
        return report

    def load_table_rows(
        self,
        table_name: str,
        *,
        columns: list[str] | None = None,
        filters: list[tuple[str, str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Read any feature table chronologically while decoding UTC timestamps cleanly."""
        if table_name not in FEATURE_TABLES:
            raise DataValidationError(f"Unknown feature table: {table_name}")
        target = self._paths.features_dir / table_name / "features.parquet"
        if not target.is_file():
            return []
        table = pq.read_table(str(target), columns=columns, filters=filters)
        ts_cols: list[str] = []
        for idx, field_spec in enumerate(table.schema):
            if pa.types.is_timestamp(field_spec.type):
                ts_cols.append(field_spec.name)
                table = table.set_column(
                    idx,
                    field_spec.name,
                    table.column(idx).cast(pa.int64()),
                )
        rows: list[dict[str, Any]] = [dict(item) for item in table.to_pylist()]
        for row in rows:
            for col in ts_cols:
                val = row.get(col)
                if isinstance(val, int):
                    row[col] = datetime.fromtimestamp(val / 1_000_000.0, tz=UTC)
        return rows

    def load_table_row_by_id(
        self,
        table_name: str,
        id_column: str,
        target_id: str,
    ) -> dict[str, Any] | None:
        """Read a single feature row using Parquet predicate pushdown."""
        rows = self.load_table_rows(table_name, filters=[(id_column, "=", str(target_id))])
        if rows:
            return rows[0]
        return None

    def load_series_features(self) -> list[dict[str, Any]]:
        """Read pre-series feature rows ordered chronologically."""
        rows = self.load_table_rows("series_features")
        rows.sort(key=lambda r: (r["target_starts_at"], r["series_id"]))
        return rows

    def inventory(self) -> dict[str, Any]:
        """Return saved feature manifest and table sizes without exposing raw match payloads."""
        manifest = (
            json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest_path.is_file()
            else None
        )
        return {
            "feature_dir": str(self._paths.features_dir),
            "manifest": manifest,
        }

    def _detect_snapshot_commit(self) -> str:
        try:
            with open_duckdb_connection(
                self._paths,
                read_only=True,
                memory_limit_mb=self._settings.stl_analytics_memory_limit_mb,
                threads=self._settings.stl_processing_workers,
            ) as conn:
                row = conn.execute(
                    "SELECT dataset_commit_sha FROM dataset_snapshots LIMIT 1"
                ).fetchone()
                if row and row[0]:
                    return str(row[0])
        except Exception:
            pass
        return "unknown"

    def _register_feature_views(self) -> None:
        with open_duckdb_connection(
            self._paths,
            read_only=False,
            memory_limit_mb=self._settings.stl_analytics_memory_limit_mb,
            threads=self._settings.stl_processing_workers,
        ) as conn:
            for table_name, view_name in FEATURE_VIEW_MAP.items():
                parquet_file = self._paths.features_dir / table_name / "features.parquet"
                escaped = parquet_file.resolve().as_posix().replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_parquet('{escaped}')"
                )
