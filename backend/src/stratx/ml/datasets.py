"""Tasks 5-8: Reproducible ML dataset builders, manifests, validation, and temporal splits."""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from stratx.core.config import Settings
from stratx.core.exceptions import DataValidationError, StorageError
from stratx.ml.config import resolve_task_spec
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.preprocessing.historical_features import ATTRIBUTION_VERSION, FEATURE_SCHEMA_VERSION
from stratx.preprocessing.temporal_validation import load_chronological_splits
from stratx.storage.analytical.connection import (
    AnalyticalStorePaths,
    open_duckdb_connection,
    resolve_analytical_paths,
)

DATASET_TRANSFORMATION_VERSION = "6.0.0"

SUPPORTED_BUILD_TASKS: tuple[str, ...] = (
    "series-outcome",
    "map-outcome",
    "round-outcome",
    "freeze-end-outcome",
    "utility-pattern",
    "operator-tendency",
    "player-behavior",
    "team-behavior",
    "tactical-anomaly",
    "strategy-exploratory",
)


class DatasetManifest(BaseModel):
    """Provenance, schema, class distribution, and integrity manifest for a built ML dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: str
    dataset_version: str
    source_dataset_version: str
    feature_schema_version: str
    attribution_version: str
    transformation_version: str
    target_definition: str
    prediction_timestamp_boundary: str
    feature_definitions: tuple[str, ...]
    observation_count: int = Field(ge=0)
    unique_series_count: int = Field(ge=0)
    class_distribution: dict[str, Any] = Field(default_factory=dict)
    missing_value_statistics: dict[str, float] = Field(default_factory=dict)
    historical_date_range: dict[str, str | None] = Field(default_factory=dict)
    frozen_test_excluded: bool = False
    created_at: datetime
    parquet_filename: str
    dataset_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    limitations: tuple[str, ...] = ()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65_536):
            h.update(chunk)
    return h.hexdigest()


def _normalize_build_task(task: str) -> str:
    norm = task.strip().lower().replace("_", "-")
    aliases = {
        "series": "series-outcome",
        "match-outcome": "series-outcome",
        "map": "map-outcome",
        "round": "round-outcome",
        "economy": "freeze-end-outcome",
        "freeze-end": "freeze-end-outcome",
        "utility": "utility-pattern",
        "operator": "operator-tendency",
        "player": "player-behavior",
        "player-clustering": "player-behavior",
        "team": "team-behavior",
        "team-clustering": "team-behavior",
        "anomaly": "tactical-anomaly",
        "anomaly-detection": "tactical-anomaly",
        "strategy": "strategy-exploratory",
        "strategy-classification": "strategy-exploratory",
    }
    resolved = aliases.get(norm, norm)
    if resolved in {"site-prediction", "site", "plant-site"}:
        raise DataValidationError(
            "Dataset build blocked for `site-prediction`: "
            "GRID_STL_OFFICIAL omits A/B/C bombsite labels and polygons."
        )
    if resolved not in SUPPORTED_BUILD_TASKS:
        raise DataValidationError(
            f"Unsupported dataset build task `{task}`. Supported: {SUPPORTED_BUILD_TASKS}"
        )
    return resolved


def resolve_ml_datasets_dir(
    settings: Settings,
    *,
    paths: AnalyticalStorePaths | None = None,
    datasets_dir: Path | None = None,
) -> Path:
    if datasets_dir is not None:
        return datasets_dir.expanduser().resolve()
    resolved_paths = paths or resolve_analytical_paths(settings)
    return resolved_paths.root / "ml_datasets"


def build_ml_dataset(
    settings: Settings,
    *,
    task: str,
    paths: AnalyticalStorePaths | None = None,
    datasets_dir: Path | None = None,
    min_player_rounds: int = 120,
    min_team_series: int = 5,
) -> DatasetManifest:
    """Build and persist one versioned Parquet ML dataset with manifest and SHA-256."""
    norm_task = _normalize_build_task(task)
    resolved_paths = paths or resolve_analytical_paths(settings)
    out_root = resolve_ml_datasets_dir(settings, paths=resolved_paths, datasets_dir=datasets_dir)
    task_dir = out_root / norm_task
    task_dir.mkdir(parents=True, exist_ok=True)

    manager = FeatureStoreManager(settings, paths=resolved_paths)
    split_manifest = load_chronological_splits(resolved_paths.features_dir)
    dev_series_ids: set[str] | None = None
    if split_manifest is not None:
        dev_series_ids = set(split_manifest.train_series_ids) | set(
            split_manifest.validation_series_ids
        )

    if norm_task in {"series-outcome", "map-outcome", "round-outcome", "freeze-end-outcome"}:
        rows, target_def, boundary, feat_cols, frozen_excl, lims = _build_supervised_store_rows(
            manager, norm_task
        )
    elif norm_task == "utility-pattern":
        rows, target_def, boundary, feat_cols, frozen_excl, lims = _build_utility_pattern_rows(
            resolved_paths
        )
    elif norm_task == "operator-tendency":
        rows, target_def, boundary, feat_cols, frozen_excl, lims = _build_operator_tendency_rows(
            resolved_paths
        )
    elif norm_task == "player-behavior":
        rows, target_def, boundary, feat_cols, frozen_excl, lims = _build_player_behavior_rows(
            resolved_paths, dev_series_ids=dev_series_ids, min_rounds=min_player_rounds
        )
    elif norm_task == "team-behavior":
        rows, target_def, boundary, feat_cols, frozen_excl, lims = _build_team_behavior_rows(
            resolved_paths, dev_series_ids=dev_series_ids, min_series=min_team_series
        )
    elif norm_task == "tactical-anomaly":
        rows, target_def, boundary, feat_cols, frozen_excl, lims = _build_tactical_anomaly_rows(
            resolved_paths, split_manifest=split_manifest
        )
    else:
        rows, target_def, boundary, feat_cols, frozen_excl, lims = _build_strategy_exploratory_rows(
            resolved_paths, dev_series_ids=dev_series_ids
        )

    if not rows:
        raise DataValidationError(f"Zero eligible observations produced for task `{norm_task}`.")

    # Verify unique observation_id invariant
    obs_ids = [str(r["observation_id"]) for r in rows]
    if len(set(obs_ids)) != len(obs_ids):
        raise DataValidationError(f"Duplicate observation_id detected in `{norm_task}` builder.")

    dataset_commit = str(rows[0].get("dataset_version") or "unknown")
    ds_version = f"{DATASET_TRANSFORMATION_VERSION}+{dataset_commit[:12]}"
    for r in rows:
        r["dataset_version"] = ds_version
        r["feature_schema_version"] = FEATURE_SCHEMA_VERSION

    parquet_path = task_dir / "dataset.parquet"
    tmp_pq = task_dir / f".dataset.parquet.tmp.{os.getpid()}"
    try:
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, str(tmp_pq), compression="zstd", write_statistics=True)
        os.replace(tmp_pq, parquet_path)
    except Exception as exc:
        if tmp_pq.exists():
            tmp_pq.unlink(missing_ok=True)
        raise StorageError(f"Failed writing ML dataset Parquet for `{norm_task}`") from exc

    checksum = _sha256_file(parquet_path)
    unique_series = {str(r["series_id"]) for r in rows if r.get("series_id") is not None}
    ts_vals = [
        str(r["observation_timestamp"]) for r in rows if r.get("observation_timestamp") is not None
    ]

    missing_stats: dict[str, float] = {}
    n_obs = len(rows)
    for col in feat_cols:
        miss = sum(1 for r in rows if r.get(col) is None)
        if miss > 0:
            missing_stats[col] = round(miss / n_obs, 4)

    class_dist = _summarize_class_distribution(rows, norm_task)
    manifest = DatasetManifest(
        task=norm_task,
        dataset_version=ds_version,
        source_dataset_version=dataset_commit,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        attribution_version=ATTRIBUTION_VERSION,
        transformation_version=DATASET_TRANSFORMATION_VERSION,
        target_definition=target_def,
        prediction_timestamp_boundary=boundary,
        feature_definitions=tuple(feat_cols),
        observation_count=n_obs,
        unique_series_count=len(unique_series),
        class_distribution=class_dist,
        missing_value_statistics=missing_stats,
        historical_date_range={
            "min_timestamp": min(ts_vals) if ts_vals else None,
            "max_timestamp": max(ts_vals) if ts_vals else None,
        },
        frozen_test_excluded=frozen_excl,
        created_at=datetime.now(UTC),
        parquet_filename="dataset.parquet",
        dataset_checksum=checksum,
        limitations=tuple(lims),
    )
    man_path = task_dir / "manifest.json"
    tmp_man = task_dir / f".manifest.json.tmp.{os.getpid()}"
    tmp_man.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp_man, man_path)
    return manifest


def load_ml_dataset(
    settings: Settings,
    *,
    task: str,
    paths: AnalyticalStorePaths | None = None,
    datasets_dir: Path | None = None,
) -> tuple[DatasetManifest, list[dict[str, Any]]]:
    """Load and checksum-verify a built ML dataset."""
    norm_task = _normalize_build_task(task)
    root = resolve_ml_datasets_dir(settings, paths=paths, datasets_dir=datasets_dir)
    task_dir = root / norm_task
    man_path = task_dir / "manifest.json"
    if not man_path.is_file():
        raise DataValidationError(
            f"ML dataset `{norm_task}` not built yet; "
            f"run `stratx ml datasets build --task {norm_task}`."
        )
    manifest = DatasetManifest.model_validate_json(man_path.read_text(encoding="utf-8"))
    pq_path = task_dir / manifest.parquet_filename
    if not pq_path.is_file():
        raise DataValidationError(f"Missing Parquet file for `{norm_task}`: {pq_path}")
    actual_sha = _sha256_file(pq_path)
    if actual_sha != manifest.dataset_checksum:
        raise DataValidationError(
            f"Dataset checksum mismatch for `{norm_task}` "
            f"({actual_sha} != {manifest.dataset_checksum})."
        )
    rows = [dict(r) for r in pq.read_table(str(pq_path)).to_pylist()]
    return (manifest, rows)


def validate_ml_datasets(
    settings: Settings,
    *,
    paths: AnalyticalStorePaths | None = None,
    datasets_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate all built ML datasets under `ml_datasets`."""
    root = resolve_ml_datasets_dir(settings, paths=paths, datasets_dir=datasets_dir)
    if not root.is_dir():
        return {
            "valid": False,
            "datasets_checked": 0,
            "results": [],
            "reason": "No ml_datasets dir.",
        }

    results: list[dict[str, Any]] = []
    all_ok = True
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or not (sub / "manifest.json").is_file():
            continue
        task = sub.name
        try:
            manifest, rows = load_ml_dataset(settings, task=task, paths=paths, datasets_dir=root)
            obs_ids = [str(r.get("observation_id")) for r in rows]
            dup_count = len(obs_ids) - len(set(obs_ids))
            count_match = len(rows) == manifest.observation_count
            ok = dup_count == 0 and count_match and len(rows) > 0
            if not ok:
                all_ok = False
            results.append(
                {
                    "task": task,
                    "valid": ok,
                    "observation_count": len(rows),
                    "unique_series_count": manifest.unique_series_count,
                    "duplicate_observations": dup_count,
                    "checksum_verified": True,
                    "dataset_version": manifest.dataset_version,
                }
            )
        except Exception as exc:
            all_ok = False
            results.append({"task": task, "valid": False, "error": str(exc)})

    return {
        "valid": all_ok and len(results) > 0,
        "datasets_checked": len(results),
        "results": results,
    }


def _summarize_class_distribution(rows: list[dict[str, Any]], norm_task: str) -> dict[str, Any]:
    if norm_task in {"series-outcome", "map-outcome"}:
        vals = [int(r["target_team1_win"]) for r in rows if r.get("target_team1_win") is not None]
        return {"target_team1_win_1": vals.count(1), "target_team1_win_0": vals.count(0)}
    if norm_task in {"round-outcome", "freeze-end-outcome"}:
        vals = [
            int(r["target_team1_round_win"])
            for r in rows
            if r.get("target_team1_round_win") is not None
        ]
        return {"round_win_1": vals.count(1), "round_win_0": vals.count(0)}
    if norm_task == "utility-pattern":
        early = [int(r["target_early_cast_20s"]) for r in rows]
        counts = [int(r["target_cast_count"]) for r in rows]
        return {
            "early_cast_20s_1": early.count(1),
            "early_cast_20s_0": early.count(0),
            "mean_cast_count": round(float(np.mean(counts)), 4),
        }
    if norm_task == "operator-tendency":
        poss = [int(r["target_op_possession"]) for r in rows]
        kills = [int(r["target_op_kill"]) for r in rows]
        return {
            "op_possession_1": poss.count(1),
            "op_possession_0": poss.count(0),
            "op_kill_1": kills.count(1),
            "op_kill_0": kills.count(0),
        }
    return {"unsupervised_observations": len(rows)}


def _build_supervised_store_rows(
    manager: FeatureStoreManager,
    norm_task: str,
) -> tuple[list[dict[str, Any]], str, str, list[str], bool, list[str]]:
    table_map = {
        "series-outcome": ("series_features", "series_id", "PRE_SERIES", "target_team1_win"),
        "map-outcome": ("map_features", "game_id", "PRE_MAP", "target_team1_win"),
        "round-outcome": ("round_features", "round_id", "PRE_ROUND", "target_team1_round_win"),
        "freeze-end-outcome": (
            "freeze_end_features",
            "round_id",
            "FREEZE_END",
            "target_team1_round_win",
        ),
    }
    table_name, id_col, horizon, target_col = table_map[norm_task]
    raw_rows = manager.load_table_rows(table_name)
    spec = resolve_task_spec(norm_task)
    out: list[dict[str, Any]] = []
    excluded_meta = {
        "feature_row_id",
        "series_id",
        "game_id",
        "round_id",
        "tournament_id",
        "team1_id",
        "team2_id",
        "target_starts_at",
        "target_ends_at",
        "season",
        "target_team1_win",
        "target_team1_round_win",
        "attribution_version",
        "feature_context",
        "feature_schema_version",
        "dataset_commit_sha",
        "source_label",
    }
    feat_cols = [c for c in raw_rows[0] if c not in excluded_meta] if raw_rows else []
    for r in raw_rows:
        ts = r.get("target_starts_at")
        ts_str = ts.isoformat() if isinstance(ts, datetime) else str(ts)
        row_copy = dict(r)
        for k, v in list(row_copy.items()):
            if isinstance(v, datetime):
                row_copy[k] = v.isoformat()
        row_copy["observation_id"] = f"{norm_task}:{r[id_col]}"
        row_copy["observation_timestamp"] = ts_str
        row_copy["prediction_timestamp"] = ts_str
        row_copy["prediction_horizon"] = horizon
        row_copy["dataset_version"] = str(r.get("dataset_commit_sha") or "unknown")
        row_copy["evidence_references"] = f"series:{r['series_id']};id:{r[id_col]}"
        out.append(row_copy)

    return (
        out,
        target_col,
        spec.prediction_timestamp,
        feat_cols,
        False,
        list(spec.known_limitations),
    )


def _build_utility_pattern_rows(
    paths: AnalyticalStorePaths,
) -> tuple[list[dict[str, Any]], str, str, list[str], bool, list[str]]:
    """Build strictly causal pre-round team-round utility activation & count rows."""
    with open_duckdb_connection(paths, read_only=True) as conn:
        raw_rows = conn.execute(
            """
            WITH cast_round AS (
                SELECT
                    ac.round_id,
                    ac.team_id,
                    COUNT(*) AS cast_count,
                    SUM(
                        CASE
                            WHEN r.started_at IS NOT NULL
                             AND EXTRACT(EPOCH FROM (ac.occurred_at - r.started_at)) <= 20.0
                            THEN 1 ELSE 0
                        END
                    ) AS early_casts_20s
                FROM ability_casts ac
                INNER JOIN rounds r ON r.round_id = ac.round_id
                WHERE ac.session_valid = TRUE
                GROUP BY ac.round_id, ac.team_id
            )
            SELECT
                tr.series_id,
                tr.game_id,
                tr.round_id,
                tr.team_id,
                tr.opponent_team_id,
                g.map_id,
                tr.side,
                tr.round_number,
                tr.is_pistol,
                (tr.round_number > 24) AS is_overtime,
                CAST(COALESCE(s.starts_at, s.scheduled_start) AS VARCHAR) AS series_start,
                CAST(COALESCE(s.ends_at, s.starts_at, s.scheduled_start) AS VARCHAR) AS series_end,
                CAST(tr.started_at AS VARCHAR) AS round_start,
                s.dataset_commit_sha,
                s.source_label,
                COALESCE(cr.cast_count, 0) AS target_cast_count,
                CASE WHEN COALESCE(cr.early_casts_20s, 0) > 0 THEN 1 ELSE 0 END
                    AS target_early_cast_20s
            FROM team_round_performance tr
            INNER JOIN games g ON g.game_id = tr.game_id
            INNER JOIN series s ON s.series_id = tr.series_id
            INNER JOIN quality_reports q ON q.series_id = tr.series_id
            LEFT JOIN cast_round cr ON cr.round_id = tr.round_id AND cr.team_id = tr.team_id
            WHERE q.eligible_for_analytics = TRUE
              AND tr.session_valid = TRUE
              AND s.session_valid = TRUE
            ORDER BY COALESCE(s.starts_at, s.scheduled_start) ASC, tr.series_id ASC,
                     tr.game_id ASC, tr.round_number ASC, tr.team_id ASC
            """
        ).fetchall()

    # Replay strictly point-in-time historical cast averages (< series_start) + causal round lags.
    series_meta: dict[str, tuple[str, str]] = {}
    by_series_team: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    ordered_series: list[tuple[str, str, str]] = []
    seen_s: set[str] = set()
    for r in raw_rows:
        sid = str(r[0])
        tid = str(r[3])
        s_start = str(r[10] or "")
        s_end = str(r[11] or s_start)
        if sid not in seen_s:
            seen_s.add(sid)
            ordered_series.append((s_start, sid, s_end))
            series_meta[sid] = (s_start, s_end)
        by_series_team[(sid, tid)].append(
            {
                "series_id": sid,
                "game_id": str(r[1]),
                "round_id": str(r[2]),
                "team_id": tid,
                "opponent_team_id": str(r[4]),
                "map_id": str(r[5]),
                "side": str(r[6]),
                "round_number": int(r[7]),
                "is_pistol": bool(r[8]),
                "is_overtime": bool(r[9]),
                "series_start": s_start,
                "round_start": str(r[12] or s_start),
                "dataset_commit_sha": str(r[13] or "unknown"),
                "source_label": str(r[14] or "GRID_STL_OFFICIAL"),
                "target_cast_count": int(r[15]),
                "target_early_cast_20s": int(r[16]),
            }
        )

    ordered_series.sort(key=lambda x: (x[0], x[1]))
    team_casts_hist: dict[str, list[int]] = defaultdict(list)  # [rounds, casts, early]
    team_map_hist: dict[tuple[str, str], list[int]] = defaultdict(list)
    pending_flushes: list[tuple[str, str, list[dict[str, Any]]]] = []
    # Map (sid, tid) -> snapshot before series
    team_ids_by_series: dict[str, set[str]] = defaultdict(set)
    for sid, tid in by_series_team:
        team_ids_by_series[sid].add(tid)

    out_rows: list[dict[str, Any]] = []
    for s_start, sid, s_end in ordered_series:
        # Flush only series whose effective end strictly precedes s_start
        still_pending: list[tuple[str, str, list[dict[str, Any]]]] = []
        for p_end, p_tid, p_items in pending_flushes:
            if p_end < s_start:
                st = team_casts_hist[p_tid]
                if not st:
                    st.extend([0, 0, 0])
                st[0] += len(p_items)
                st[1] += sum(it["target_cast_count"] for it in p_items)
                st[2] += sum(it["target_early_cast_20s"] for it in p_items)
                for it in p_items:
                    mst = team_map_hist[(p_tid, it["map_id"])]
                    if not mst:
                        mst.extend([0, 0])
                    mst[0] += 1
                    mst[1] += it["target_cast_count"]
            else:
                still_pending.append((p_end, p_tid, p_items))
        pending_flushes = still_pending

        for tid in sorted(team_ids_by_series[sid]):
            items = by_series_team[(sid, tid)]
            st_hist = team_casts_hist.get(tid)
            hist_rounds = st_hist[0] if st_hist else 0
            hist_cpr = round(st_hist[1] / st_hist[0], 4) if st_hist and st_hist[0] > 0 else None
            hist_early = round(st_hist[2] / st_hist[0], 4) if st_hist and st_hist[0] > 0 else None

            by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for it in items:
                by_game[it["game_id"]].append(it)

            for _gid, g_items in sorted(by_game.items()):
                g_items.sort(key=lambda x: x["round_number"])
                prev_casts: int | None = None
                prev_early: int | None = None
                for it in g_items:
                    mst_hist = team_map_hist.get((tid, it["map_id"]))
                    hist_map_cpr = (
                        round(mst_hist[1] / mst_hist[0], 4)
                        if mst_hist and mst_hist[0] > 0
                        else None
                    )
                    out_rows.append(
                        {
                            "observation_id": f"utility:{it['round_id']}:{tid}",
                            "series_id": sid,
                            "game_id": it["game_id"],
                            "round_id": it["round_id"],
                            "team_id": tid,
                            "opponent_team_id": it["opponent_team_id"],
                            "map_id": it["map_id"],
                            "side": it["side"],
                            "round_number": it["round_number"],
                            "is_pistol": it["is_pistol"],
                            "is_overtime": it["is_overtime"],
                            "hist_utility_rounds": hist_rounds,
                            "hist_casts_per_round": hist_cpr,
                            "hist_early_cast_20s_rate": hist_early,
                            "hist_map_casts_per_round": hist_map_cpr,
                            "prev_round_cast_count": prev_casts,
                            "prev_round_early_cast_20s": prev_early,
                            "target_cast_count": it["target_cast_count"],
                            "target_early_cast_20s": it["target_early_cast_20s"],
                            "observation_timestamp": it["round_start"],
                            "prediction_timestamp": it["series_start"],
                            "prediction_horizon": "PRE_ROUND",
                            "dataset_version": it["dataset_commit_sha"],
                            "source_label": it["source_label"],
                            "evidence_references": f"series:{sid};round:{it['round_id']}",
                        }
                    )
                    prev_casts = it["target_cast_count"]
                    prev_early = it["target_early_cast_20s"]

            pending_flushes.append((s_end, tid, items))

    feat_cols = [
        "map_id",
        "side",
        "round_number",
        "is_pistol",
        "is_overtime",
        "hist_utility_rounds",
        "hist_casts_per_round",
        "hist_early_cast_20s_rate",
        "hist_map_casts_per_round",
        "prev_round_cast_count",
        "prev_round_early_cast_20s",
    ]
    return (
        out_rows,
        "target_early_cast_20s (binary) & target_cast_count (integer count)",
        "Strictly at round start (PRE_ROUND); series history < start, round lag < round_num.",
        feat_cols,
        False,
        [
            "Cast-origin and timing counts only; landing coordinates are unavailable (0 rows).",
            "Rounds without early casts are non-activation rather than zero-second timing.",
        ],
    )


def _build_operator_tendency_rows(
    paths: AnalyticalStorePaths,
) -> tuple[list[dict[str, Any]], str, str, list[str], bool, list[str]]:
    """Build causal team-round Operator POSSESSION (PRE_ROUND) & KILL (FREEZE_END) rows."""
    with open_duckdb_connection(paths, read_only=True) as conn:
        raw_rows = conn.execute(
            """
            WITH op_round AS (
                SELECT
                    wo.round_id,
                    wo.team_id,
                    MAX(CASE WHEN wo.kind = 'POSSESSION' THEN 1 ELSE 0 END) AS has_poss,
                    MAX(CASE WHEN wo.kind = 'KILL' THEN 1 ELSE 0 END) AS has_kill
                FROM weapon_observations wo
                WHERE wo.session_valid = TRUE AND LOWER(wo.weapon_id) = 'operator'
                GROUP BY wo.round_id, wo.team_id
            ),
            econ_round AS (
                SELECT round_id, team_id, MAX(credits_spent) AS loadout_value
                FROM economy_events
                WHERE session_valid = TRUE
                GROUP BY round_id, team_id
            )
            SELECT
                tr.series_id,
                tr.game_id,
                tr.round_id,
                tr.team_id,
                tr.opponent_team_id,
                g.map_id,
                tr.side,
                tr.round_number,
                tr.is_pistol,
                (tr.round_number > 24) AS is_overtime,
                CAST(COALESCE(s.starts_at, s.scheduled_start) AS VARCHAR) AS series_start,
                CAST(COALESCE(s.ends_at, s.starts_at, s.scheduled_start) AS VARCHAR) AS series_end,
                CAST(tr.started_at AS VARCHAR) AS round_start,
                s.dataset_commit_sha,
                s.source_label,
                er.loadout_value,
                COALESCE(opr.has_poss, 0) AS target_op_possession,
                COALESCE(opr.has_kill, 0) AS target_op_kill
            FROM team_round_performance tr
            INNER JOIN games g ON g.game_id = tr.game_id
            INNER JOIN series s ON s.series_id = tr.series_id
            INNER JOIN quality_reports q ON q.series_id = tr.series_id
            LEFT JOIN op_round opr ON opr.round_id = tr.round_id AND opr.team_id = tr.team_id
            LEFT JOIN econ_round er ON er.round_id = tr.round_id AND er.team_id = tr.team_id
            WHERE q.eligible_for_analytics = TRUE
              AND tr.session_valid = TRUE
              AND s.session_valid = TRUE
            ORDER BY COALESCE(s.starts_at, s.scheduled_start) ASC, tr.series_id ASC,
                     tr.game_id ASC, tr.round_number ASC, tr.team_id ASC
            """
        ).fetchall()

    by_series_team: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    ordered_series: list[tuple[str, str, str]] = []
    seen_s: set[str] = set()
    team_ids_by_series: dict[str, set[str]] = defaultdict(set)
    for r in raw_rows:
        sid = str(r[0])
        tid = str(r[3])
        s_start = str(r[10] or "")
        s_end = str(r[11] or s_start)
        if sid not in seen_s:
            seen_s.add(sid)
            ordered_series.append((s_start, sid, s_end))
        team_ids_by_series[sid].add(tid)
        by_series_team[(sid, tid)].append(
            {
                "series_id": sid,
                "game_id": str(r[1]),
                "round_id": str(r[2]),
                "team_id": tid,
                "opponent_team_id": str(r[4]),
                "map_id": str(r[5]),
                "side": str(r[6]),
                "round_number": int(r[7]),
                "is_pistol": bool(r[8]),
                "is_overtime": bool(r[9]),
                "series_start": s_start,
                "round_start": str(r[12] or s_start),
                "dataset_commit_sha": str(r[13] or "unknown"),
                "source_label": str(r[14] or "GRID_STL_OFFICIAL"),
                "team_loadout_value": int(r[15]) if r[15] is not None else None,
                "target_op_possession": int(r[16]),
                "target_op_kill": int(r[17]),
            }
        )

    ordered_series.sort(key=lambda x: (x[0], x[1]))
    team_op_hist: dict[str, list[int]] = defaultdict(list)  # [rounds, poss, kills]
    team_map_op_hist: dict[tuple[str, str], list[int]] = defaultdict(list)
    pending_flushes: list[tuple[str, str, list[dict[str, Any]]]] = []
    out_rows: list[dict[str, Any]] = []

    for s_start, sid, s_end in ordered_series:
        still_pending: list[tuple[str, str, list[dict[str, Any]]]] = []
        for p_end, p_tid, p_items in pending_flushes:
            if p_end < s_start:
                st = team_op_hist[p_tid]
                if not st:
                    st.extend([0, 0, 0])
                st[0] += len(p_items)
                st[1] += sum(it["target_op_possession"] for it in p_items)
                st[2] += sum(it["target_op_kill"] for it in p_items)
                for it in p_items:
                    mst = team_map_op_hist[(p_tid, it["map_id"])]
                    if not mst:
                        mst.extend([0, 0])
                    mst[0] += 1
                    mst[1] += it["target_op_possession"]
            else:
                still_pending.append((p_end, p_tid, p_items))
        pending_flushes = still_pending

        for tid in sorted(team_ids_by_series[sid]):
            items = by_series_team[(sid, tid)]
            st_op = team_op_hist.get(tid)
            hist_rounds = st_op[0] if st_op else 0
            hist_poss = round(st_op[1] / st_op[0], 4) if st_op and st_op[0] > 0 else None
            hist_kill = round(st_op[2] / st_op[0], 4) if st_op and st_op[0] > 0 else None

            by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for it in items:
                by_game[it["game_id"]].append(it)

            for _gid, g_items in sorted(by_game.items()):
                g_items.sort(key=lambda x: x["round_number"])
                prev_poss: int | None = None
                prev_loadout: int | None = None
                for it in g_items:
                    mst_op = team_map_op_hist.get((tid, it["map_id"]))
                    hist_map_poss = (
                        round(mst_op[1] / mst_op[0], 4) if mst_op and mst_op[0] > 0 else None
                    )
                    out_rows.append(
                        {
                            "observation_id": f"operator:{it['round_id']}:{tid}",
                            "series_id": sid,
                            "game_id": it["game_id"],
                            "round_id": it["round_id"],
                            "team_id": tid,
                            "opponent_team_id": it["opponent_team_id"],
                            "map_id": it["map_id"],
                            "side": it["side"],
                            "round_number": it["round_number"],
                            "is_pistol": it["is_pistol"],
                            "is_overtime": it["is_overtime"],
                            "hist_op_rounds": hist_rounds,
                            "hist_op_possession_rate": hist_poss,
                            "hist_op_kill_rate": hist_kill,
                            "hist_map_op_possession_rate": hist_map_poss,
                            "prev_round_op_possession": prev_poss,
                            "prev_round_loadout_value": prev_loadout,
                            "team_loadout_value": it["team_loadout_value"],
                            "target_op_possession": it["target_op_possession"],
                            "target_op_kill": it["target_op_kill"],
                            "observation_timestamp": it["round_start"],
                            "prediction_timestamp": it["series_start"],
                            "prediction_horizon": "PRE_ROUND_OR_FREEZE_END",
                            "dataset_version": it["dataset_commit_sha"],
                            "source_label": it["source_label"],
                            "evidence_references": f"series:{sid};round:{it['round_id']}",
                        }
                    )
                    prev_poss = it["target_op_possession"]
                    prev_loadout = it["team_loadout_value"]

            pending_flushes.append((s_end, tid, items))

    feat_cols = [
        "map_id",
        "side",
        "round_number",
        "is_pistol",
        "is_overtime",
        "hist_op_rounds",
        "hist_op_possession_rate",
        "hist_op_kill_rate",
        "hist_map_op_possession_rate",
        "prev_round_op_possession",
        "prev_round_loadout_value",
        "team_loadout_value",
    ]
    return (
        out_rows,
        "target_op_possession (PRE_ROUND) & target_op_kill (FREEZE_END)",
        "PRE_ROUND excludes loadout_value; FREEZE_END includes loadout_value & possession.",
        feat_cols,
        False,
        [
            "Only freeze-time POSSESSION and KILL/DAMAGE exist; 0 FIRE/PURCHASE/EQUIP rows.",
            "Unknown weapon kills are strictly separated and never attributed to Operator.",
        ],
    )


def _build_player_behavior_rows(
    paths: AnalyticalStorePaths,
    *,
    dev_series_ids: set[str] | None,
    min_rounds: int,
) -> tuple[list[dict[str, Any]], str, str, list[str], bool, list[str]]:
    """Build development-split player behavioral feature matrix (excluding frozen test)."""
    with open_duckdb_connection(paths, read_only=True) as conn:
        perf_rows = conn.execute(
            """
            SELECT
                pp.player_id,
                COALESCE(MAX(p.name), pp.player_id) AS player_name,
                pp.series_id,
                pp.game_id,
                pp.team_id,
                pp.agent_id,
                pp.rounds_played,
                pp.kills,
                pp.deaths,
                pp.assists,
                pp.damage,
                CAST(COALESCE(s.starts_at, s.scheduled_start) AS VARCHAR) AS series_start,
                s.dataset_commit_sha
            FROM player_performances pp
            INNER JOIN series s ON s.series_id = pp.series_id
            INNER JOIN quality_reports q ON q.series_id = pp.series_id
            LEFT JOIN players p ON p.player_id = pp.player_id
            WHERE q.eligible_for_analytics = TRUE AND pp.session_valid = TRUE
            GROUP BY pp.player_id, pp.series_id, pp.game_id, pp.team_id, pp.agent_id,
                     pp.rounds_played, pp.kills, pp.deaths, pp.assists, pp.damage,
                     s.starts_at, s.scheduled_start, s.dataset_commit_sha
            """
        ).fetchall()

        op_rows = conn.execute(
            """
            SELECT wo.player_id, wo.series_id, wo.kind, COUNT(*) AS cnt
            FROM weapon_observations wo
            INNER JOIN quality_reports q ON q.series_id = wo.series_id
            WHERE q.eligible_for_analytics = TRUE
              AND wo.session_valid = TRUE
              AND LOWER(wo.weapon_id) = 'operator'
            GROUP BY wo.player_id, wo.series_id, wo.kind
            """
        ).fetchall()

        cast_rows = conn.execute(
            """
            SELECT
                ac.player_id,
                ac.series_id,
                COUNT(*) AS cast_cnt,
                SUM(
                    CASE
                        WHEN r.started_at IS NOT NULL
                         AND EXTRACT(EPOCH FROM (ac.occurred_at - r.started_at)) <= 20.0
                        THEN 1 ELSE 0
                    END
                ) AS early_cnt,
                STDDEV_POP(CASE WHEN ac.within_map_bounds AND NOT ac.low_rate_1hz THEN ac.pos_x END)
                    AS std_x,
                STDDEV_POP(CASE WHEN ac.within_map_bounds AND NOT ac.low_rate_1hz THEN ac.pos_y END)
                    AS std_y
            FROM ability_casts ac
            INNER JOIN rounds r ON r.round_id = ac.round_id
            INNER JOIN quality_reports q ON q.series_id = ac.series_id
            WHERE q.eligible_for_analytics = TRUE AND ac.session_valid = TRUE
            GROUP BY ac.player_id, ac.series_id
            """
        ).fetchall()

        fk_rows = conn.execute(
            """
            WITH first_k AS (
                SELECT
                    ce.series_id,
                    ce.round_id,
                    ce.actor_player_id,
                    ce.target_player_id,
                    ROW_NUMBER() OVER (
                        PARTITION BY ce.round_id ORDER BY ce.occurred_at ASC, ce.sequence ASC
                    ) AS rn
                FROM combat_events ce
                INNER JOIN quality_reports q ON q.series_id = ce.series_id
                WHERE q.eligible_for_analytics = TRUE
                  AND ce.session_valid = TRUE
                  AND ce.event_type = 'KILL'
            )
            SELECT series_id, actor_player_id, target_player_id
            FROM first_k
            WHERE rn = 1
            """
        ).fetchall()

    # Filter strictly to dev series if split_manifest exists
    def _keep(sid: str) -> bool:
        return dev_series_ids is None or sid in dev_series_ids

    p_agg: dict[str, dict[str, Any]] = {}
    commit_sha = "unknown"
    for r in perf_rows:
        pid, pname, sid, gid, tid, agent, rps, k, d, a, dmg, s_start, sha = r
        sid_s = str(sid)
        if not _keep(sid_s):
            continue
        commit_sha = str(sha or commit_sha)
        entry = p_agg.setdefault(
            str(pid),
            {
                "player_name": str(pname),
                "series_ids": set(),
                "game_ids": set(),
                "team_ids": set(),
                "agents": set(),
                "rounds": 0,
                "kills": 0,
                "deaths": 0,
                "assists": 0,
                "damage": 0.0,
                "op_kills": 0,
                "op_poss": 0,
                "casts": 0,
                "early_casts": 0,
                "spreads": [],
                "opening_kills": 0,
                "opening_deaths": 0,
                "timestamps": [],
            },
        )
        entry["series_ids"].add(sid_s)
        entry["game_ids"].add(str(gid))
        entry["team_ids"].add(str(tid))
        if agent:
            entry["agents"].add(str(agent))
        entry["rounds"] += int(rps or 0)
        entry["kills"] += int(k or 0)
        entry["deaths"] += int(d or 0)
        entry["assists"] += int(a or 0)
        entry["damage"] += float(dmg or 0.0)
        if s_start:
            entry["timestamps"].append(str(s_start))

    for pid, sid, kind, cnt in op_rows:
        if not _keep(str(sid)) or str(pid) not in p_agg:
            continue
        if str(kind) == "KILL":
            p_agg[str(pid)]["op_kills"] += int(cnt)
        elif str(kind) == "POSSESSION":
            p_agg[str(pid)]["op_poss"] += int(cnt)

    for pid, sid, c_cnt, e_cnt, sx, sy in cast_rows:
        if not _keep(str(sid)) or str(pid) not in p_agg:
            continue
        p_agg[str(pid)]["casts"] += int(c_cnt or 0)
        p_agg[str(pid)]["early_casts"] += int(e_cnt or 0)
        if sx is not None and sy is not None:
            p_agg[str(pid)]["spreads"].append(float(np.hypot(float(sx), float(sy))))

    for sid, actor, target in fk_rows:
        if not _keep(str(sid)):
            continue
        if str(actor) in p_agg:
            p_agg[str(actor)]["opening_kills"] += 1
        if str(target) in p_agg:
            p_agg[str(target)]["opening_deaths"] += 1

    out: list[dict[str, Any]] = []
    for pid, st in sorted(p_agg.items()):
        rounds = st["rounds"]
        if rounds < min_rounds:
            continue
        n_games = max(1, len(st["game_ids"]))
        casts = st["casts"]
        early_share = round(st["early_casts"] / casts, 4) if casts > 0 else 0.0
        fk_tot = st["opening_kills"] + st["opening_deaths"]
        out.append(
            {
                "observation_id": f"player-behavior:{pid}",
                "series_id": sorted(st["series_ids"])[0],
                "player_id": pid,
                "player_name": st["player_name"],
                "series_count": len(st["series_ids"]),
                "games_count": len(st["game_ids"]),
                "rounds_played": rounds,
                "kills_per_round": round(st["kills"] / rounds, 4),
                "deaths_per_round": round(st["deaths"] / rounds, 4),
                "kd_ratio": round(st["kills"] / max(1, st["deaths"]), 4),
                "assists_per_round": round(st["assists"] / rounds, 4),
                "damage_per_round": round(st["damage"] / rounds, 2),
                "opening_engagement_rate": round(fk_tot / rounds, 4),
                "opening_kill_share": round(st["opening_kills"] / max(1, fk_tot), 4),
                "op_kills_per_round": round(st["op_kills"] / rounds, 4),
                "op_possessions_per_game": round(st["op_poss"] / n_games, 4),
                "casts_per_round": round(casts / rounds, 4),
                "early_cast_20s_share": early_share,
                "distinct_agents": len(st["agents"]),
                "spatial_cast_spread_cm": (
                    round(float(np.mean(st["spreads"])), 1) if st["spreads"] else None
                ),
                "observation_timestamp": max(st["timestamps"]) if st["timestamps"] else None,
                "dataset_version": commit_sha,
                "evidence_references": f"player:{pid};series_count:{len(st['series_ids'])}",
            }
        )

    feat_cols = [
        "kills_per_round",
        "deaths_per_round",
        "kd_ratio",
        "assists_per_round",
        "damage_per_round",
        "opening_engagement_rate",
        "opening_kill_share",
        "op_kills_per_round",
        "op_possessions_per_game",
        "casts_per_round",
        "early_cast_20s_share",
        "distinct_agents",
        "spatial_cast_spread_cm",
    ]
    return (
        out,
        "Unsupervised player behavioral feature matrix",
        "Aggregated strictly over development split (train + validation); frozen test excluded.",
        feat_cols,
        dev_series_ids is not None,
        [
            f"Filtered to players with >= {min_rounds} rounds in development series.",
            "Descriptive behavioral profiles only; not permanent player identity.",
        ],
    )


def _build_team_behavior_rows(
    paths: AnalyticalStorePaths,
    *,
    dev_series_ids: set[str] | None,
    min_series: int,
) -> tuple[list[dict[str, Any]], str, str, list[str], bool, list[str]]:
    """Build development-split team tactical behavioral matrix (excluding frozen test)."""
    with open_duckdb_connection(paths, read_only=True) as conn:
        tr_rows = conn.execute(
            """
            SELECT
                tr.team_id,
                COALESCE(MAX(tm.name), tr.team_id) AS team_name,
                tr.series_id,
                tr.game_id,
                tr.round_id,
                tr.side,
                tr.won,
                tr.end_condition,
                EXTRACT(EPOCH FROM (tr.ended_at - tr.started_at)) AS dur_s,
                CAST(COALESCE(s.starts_at, s.scheduled_start) AS VARCHAR) AS series_start,
                s.dataset_commit_sha
            FROM team_round_performance tr
            INNER JOIN series s ON s.series_id = tr.series_id
            INNER JOIN quality_reports q ON q.series_id = tr.series_id
            LEFT JOIN teams tm ON tm.team_id = tr.team_id
            WHERE q.eligible_for_analytics = TRUE AND tr.session_valid = TRUE
            GROUP BY tr.team_id, tr.series_id, tr.game_id, tr.round_id, tr.side, tr.won,
                     tr.end_condition, tr.ended_at, tr.started_at,
                     s.starts_at, s.scheduled_start, s.dataset_commit_sha
            """
        ).fetchall()
        econ_rows = conn.execute(
            """
            SELECT ee.team_id, ee.series_id, ee.credits_spent
            FROM economy_events ee
            INNER JOIN quality_reports q ON q.series_id = ee.series_id
            WHERE q.eligible_for_analytics = TRUE AND ee.session_valid = TRUE
            """
        ).fetchall()
        cast_rows = conn.execute(
            """
            SELECT ac.team_id, ac.series_id, COUNT(*) AS cnt
            FROM ability_casts ac
            INNER JOIN quality_reports q ON q.series_id = ac.series_id
            WHERE q.eligible_for_analytics = TRUE AND ac.session_valid = TRUE
            GROUP BY ac.team_id, ac.series_id
            """
        ).fetchall()
        op_rows = conn.execute(
            """
            SELECT wo.team_id, wo.series_id, wo.kind, COUNT(*) AS cnt
            FROM weapon_observations wo
            INNER JOIN quality_reports q ON q.series_id = wo.series_id
            WHERE q.eligible_for_analytics = TRUE
              AND wo.session_valid = TRUE
              AND LOWER(wo.weapon_id) = 'operator'
            GROUP BY wo.team_id, wo.series_id, wo.kind
            """
        ).fetchall()

    def _keep(sid: str) -> bool:
        return dev_series_ids is None or sid in dev_series_ids

    t_agg: dict[str, dict[str, Any]] = {}
    commit_sha = "unknown"
    for r in tr_rows:
        tid, tname, sid, gid, _rid, side, won, end_c, dur_s, s_start, sha = r
        sid_s = str(sid)
        if not _keep(sid_s):
            continue
        commit_sha = str(sha or commit_sha)
        entry = t_agg.setdefault(
            str(tid),
            {
                "team_name": str(tname),
                "series_ids": set(),
                "game_ids": set(),
                "rounds": 0,
                "atk_rounds": 0,
                "atk_wins": 0,
                "def_rounds": 0,
                "def_wins": 0,
                "detonations": 0,
                "defuses": 0,
                "durations": [],
                "loadouts": [],
                "full_buy": 0,
                "eco": 0,
                "casts": 0,
                "op_kills": 0,
                "op_poss": 0,
                "timestamps": [],
            },
        )
        entry["series_ids"].add(sid_s)
        entry["game_ids"].add(str(gid))
        entry["rounds"] += 1
        if str(side) == "ATTACK":
            entry["atk_rounds"] += 1
            if won:
                entry["atk_wins"] += 1
        else:
            entry["def_rounds"] += 1
            if won:
                entry["def_wins"] += 1
        if str(end_c) == "SPIKE_DETONATION":
            entry["detonations"] += 1
        elif str(end_c) == "SPIKE_DEFUSE":
            entry["defuses"] += 1
        if dur_s is not None and 0 < float(dur_s) < 300:
            entry["durations"].append(float(dur_s))
        if s_start:
            entry["timestamps"].append(str(s_start))

    for tid, sid, spent in econ_rows:
        if not _keep(str(sid)) or str(tid) not in t_agg or spent is None:
            continue
        val = int(spent)
        t_agg[str(tid)]["loadouts"].append(val)
        if val >= 20_000:
            t_agg[str(tid)]["full_buy"] += 1
        elif val < 7_500:
            t_agg[str(tid)]["eco"] += 1

    for tid, sid, cnt in cast_rows:
        if not _keep(str(sid)) or str(tid) not in t_agg:
            continue
        t_agg[str(tid)]["casts"] += int(cnt or 0)

    for tid, sid, kind, cnt in op_rows:
        if not _keep(str(sid)) or str(tid) not in t_agg:
            continue
        if str(kind) == "KILL":
            t_agg[str(tid)]["op_kills"] += int(cnt or 0)
        elif str(kind) == "POSSESSION":
            t_agg[str(tid)]["op_poss"] += int(cnt or 0)

    out: list[dict[str, Any]] = []
    for tid, st in sorted(t_agg.items()):
        if len(st["series_ids"]) < min_series or st["rounds"] == 0:
            continue
        n_r = st["rounds"]
        n_econ = max(1, len(st["loadouts"]))
        out.append(
            {
                "observation_id": f"team-behavior:{tid}",
                "series_id": sorted(st["series_ids"])[0],
                "team_id": tid,
                "team_name": st["team_name"],
                "series_count": len(st["series_ids"]),
                "games_count": len(st["game_ids"]),
                "rounds_played": n_r,
                "atk_win_rate": round(st["atk_wins"] / max(1, st["atk_rounds"]), 4),
                "def_win_rate": round(st["def_wins"] / max(1, st["def_rounds"]), 4),
                "mean_round_duration_s": (
                    round(float(np.mean(st["durations"])), 2) if st["durations"] else None
                ),
                "spike_detonation_share": round(st["detonations"] / n_r, 4),
                "spike_defuse_share": round(st["defuses"] / n_r, 4),
                "avg_loadout_value": (
                    round(float(np.mean(st["loadouts"])), 1) if st["loadouts"] else None
                ),
                "full_buy_rate": round(st["full_buy"] / n_econ, 4),
                "eco_rate": round(st["eco"] / n_econ, 4),
                "casts_per_round": round(st["casts"] / n_r, 4),
                "op_possession_rate": round(st["op_poss"] / n_r, 4),
                "op_kills_per_round": round(st["op_kills"] / n_r, 4),
                "observation_timestamp": max(st["timestamps"]) if st["timestamps"] else None,
                "dataset_version": commit_sha,
                "evidence_references": f"team:{tid};series_count:{len(st['series_ids'])}",
            }
        )

    feat_cols = [
        "atk_win_rate",
        "def_win_rate",
        "mean_round_duration_s",
        "spike_detonation_share",
        "spike_defuse_share",
        "avg_loadout_value",
        "full_buy_rate",
        "eco_rate",
        "casts_per_round",
        "op_possession_rate",
        "op_kills_per_round",
    ]
    return (
        out,
        "Unsupervised team tactical behavioral matrix",
        "Aggregated strictly over development split (train + validation); frozen test excluded.",
        feat_cols,
        dev_series_ids is not None,
        [
            f"Filtered to teams with >= {min_series} series in development split.",
            "Experimental clustering only; map pool distribution varies by team.",
        ],
    )


def _build_tactical_anomaly_rows(
    paths: AnalyticalStorePaths,
    *,
    split_manifest: Any,
) -> tuple[list[dict[str, Any]], str, str, list[str], bool, list[str]]:
    """Build team-game anomaly detection dataset strictly over train and validation splits."""
    train_sids = set(split_manifest.train_series_ids) if split_manifest else set()
    val_sids = set(split_manifest.validation_series_ids) if split_manifest else set()
    with open_duckdb_connection(paths, read_only=True) as conn:
        rows = conn.execute(
            """
            WITH econ_agg AS (
                SELECT game_id, team_id, AVG(credits_spent) AS avg_loadout
                FROM economy_events
                WHERE session_valid = TRUE AND credits_spent IS NOT NULL
                GROUP BY game_id, team_id
            ),
            cast_agg AS (
                SELECT game_id, team_id, COUNT(*) AS cast_count
                FROM ability_casts
                WHERE session_valid = TRUE
                GROUP BY game_id, team_id
            ),
            op_agg AS (
                SELECT
                    game_id,
                    team_id,
                    SUM(CASE WHEN kind = 'KILL' THEN 1 ELSE 0 END) AS op_kills,
                    SUM(CASE WHEN kind = 'POSSESSION' THEN 1 ELSE 0 END) AS op_poss
                FROM weapon_observations
                WHERE session_valid = TRUE AND LOWER(weapon_id) = 'operator'
                GROUP BY game_id, team_id
            )
            SELECT
                g.series_id,
                g.game_id,
                g.map_id,
                tr.team_id,
                COALESCE(MAX(tm.name), tr.team_id) AS team_name,
                CAST(COALESCE(g.starts_at, s.starts_at, s.scheduled_start) AS VARCHAR) AS g_start,
                s.dataset_commit_sha,
                COUNT(*) AS rounds_played,
                AVG(COALESCE(ea.avg_loadout, 0.0)) AS avg_loadout,
                CAST(MAX(COALESCE(ca.cast_count, 0)) AS DOUBLE) / GREATEST(COUNT(*), 1)
                    AS casts_per_round,
                MAX(COALESCE(oa.op_kills, 0)) AS op_kills,
                MAX(COALESCE(oa.op_poss, 0)) AS op_possessions,
                AVG(CASE WHEN tr.won THEN 1.0 ELSE 0.0 END) AS round_win_rate,
                AVG(
                    CASE
                        WHEN tr.ended_at IS NOT NULL AND tr.started_at IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (tr.ended_at - tr.started_at))
                        ELSE NULL
                    END
                ) AS mean_round_duration_s,
                AVG(CASE WHEN tr.end_condition = 'SPIKE_DETONATION' THEN 1.0 ELSE 0.0 END)
                    AS spike_detonation_rate
            FROM games g
            INNER JOIN series s ON s.series_id = g.series_id
            INNER JOIN quality_reports q ON q.series_id = g.series_id
            INNER JOIN team_round_performance tr ON tr.game_id = g.game_id
            LEFT JOIN teams tm ON tm.team_id = tr.team_id
            LEFT JOIN econ_agg ea ON ea.game_id = g.game_id AND ea.team_id = tr.team_id
            LEFT JOIN cast_agg ca ON ca.game_id = g.game_id AND ca.team_id = tr.team_id
            LEFT JOIN op_agg oa ON oa.game_id = g.game_id AND oa.team_id = tr.team_id
            WHERE q.eligible_for_analytics = TRUE AND g.session_valid = TRUE
            GROUP BY g.series_id, g.game_id, g.map_id, tr.team_id,
                     g.starts_at, s.starts_at, s.scheduled_start, s.dataset_commit_sha
            ORDER BY g_start ASC, g.series_id ASC, g.game_id ASC, tr.team_id ASC
            """
        ).fetchall()

    out: list[dict[str, Any]] = []
    for r in rows:
        sid = str(r[0])
        if split_manifest is not None and sid not in train_sids and sid not in val_sids:
            continue
        partition = "train" if (not train_sids or sid in train_sids) else "validation"
        out.append(
            {
                "observation_id": f"anomaly:{r[1]}:{r[3]}",
                "series_id": sid,
                "game_id": str(r[1]),
                "map_id": str(r[2]),
                "team_id": str(r[3]),
                "team_name": str(r[4]),
                "partition": partition,
                "rounds_played": int(r[7]),
                "avg_loadout": round(float(r[8]), 2),
                "casts_per_round": round(float(r[9]), 4),
                "op_kills": int(r[10]),
                "op_possessions": int(r[11]),
                "round_win_rate": round(float(r[12]), 4),
                "mean_round_duration_s": round(float(r[13]), 2) if r[13] is not None else 60.0,
                "spike_detonation_rate": round(float(r[14]), 4),
                "observation_timestamp": str(r[5] or ""),
                "dataset_version": str(r[6] or "unknown"),
                "evidence_references": f"series:{sid};game:{r[1]}",
            }
        )

    feat_cols = [
        "avg_loadout",
        "casts_per_round",
        "op_kills",
        "op_possessions",
        "round_win_rate",
        "mean_round_duration_s",
        "spike_detonation_rate",
    ]
    return (
        out,
        "Unsupervised team-game behavioral deviation score",
        "Train partition sets baseline; validation/target evaluated against train.",
        feat_cols,
        split_manifest is not None,
        [
            "Frozen test series excluded.",
            "Outliers show statistical deviation from baselines, not tactical intent.",
        ],
    )


def _build_strategy_exploratory_rows(
    paths: AnalyticalStorePaths,
    *,
    dev_series_ids: set[str] | None,
) -> tuple[list[dict[str, Any]], str, str, list[str], bool, list[str]]:
    """Build post-round descriptive pacing vectors for exploratory behavioral grouping ONLY."""
    with open_duckdb_connection(paths, read_only=True) as conn:
        rows = conn.execute(
            """
            WITH cast_r AS (
                SELECT
                    ac.round_id,
                    ac.team_id,
                    COUNT(*) AS casts,
                    SUM(
                        CASE
                            WHEN r.started_at IS NOT NULL
                             AND EXTRACT(EPOCH FROM (ac.occurred_at - r.started_at)) <= 20.0
                            THEN 1 ELSE 0
                        END
                    ) AS early_casts
                FROM ability_casts ac
                INNER JOIN rounds r ON r.round_id = ac.round_id
                WHERE ac.session_valid = TRUE
                GROUP BY ac.round_id, ac.team_id
            )
            SELECT
                tr.series_id,
                tr.game_id,
                tr.round_id,
                tr.team_id,
                g.map_id,
                tr.side,
                tr.won,
                tr.end_condition,
                EXTRACT(EPOCH FROM (tr.ended_at - tr.started_at)) AS round_duration_s,
                COALESCE(cr.casts, 0) AS cast_count,
                COALESCE(cr.early_casts, 0) AS early_cast_count,
                CAST(tr.started_at AS VARCHAR) AS round_start,
                s.dataset_commit_sha
            FROM team_round_performance tr
            INNER JOIN games g ON g.game_id = tr.game_id
            INNER JOIN series s ON s.series_id = tr.series_id
            INNER JOIN quality_reports q ON q.series_id = tr.series_id
            LEFT JOIN cast_r cr ON cr.round_id = tr.round_id AND cr.team_id = tr.team_id
            WHERE q.eligible_for_analytics = TRUE AND tr.session_valid = TRUE
            ORDER BY tr.series_id ASC, tr.game_id ASC, tr.round_number ASC, tr.team_id ASC
            """
        ).fetchall()

    out: list[dict[str, Any]] = []
    for r in rows:
        sid = str(r[0])
        if dev_series_ids is not None and sid not in dev_series_ids:
            continue
        dur = float(r[8]) if r[8] is not None else 60.0
        dur = max(1.0, min(dur, 240.0))
        ec = str(r[7])
        out.append(
            {
                "observation_id": f"strategy-exp:{r[2]}:{r[3]}",
                "series_id": sid,
                "game_id": str(r[1]),
                "round_id": str(r[2]),
                "team_id": str(r[3]),
                "map_id": str(r[4]),
                "side": str(r[5]),
                "won": int(bool(r[6])),
                "round_duration_s": round(dur, 2),
                "cast_count": int(r[9]),
                "early_cast_count": int(r[10]),
                "is_detonation": int(ec == "SPIKE_DETONATION"),
                "is_defuse": int(ec == "SPIKE_DEFUSE"),
                "is_elimination": int(ec == "ELIMINATION"),
                "observation_timestamp": str(r[11] or ""),
                "dataset_version": str(r[12] or "unknown"),
                "evidence_references": f"series:{sid};round:{r[2]}",
            }
        )

    feat_cols = [
        "round_duration_s",
        "cast_count",
        "early_cast_count",
        "is_detonation",
        "is_defuse",
        "is_elimination",
    ]
    return (
        out,
        "Exploratory post-round pacing & execution grouping (UNLABELLED)",
        "POST_ROUND_DESCRIPTIVE only; never use to predict same-round outcome.",
        feat_cols,
        dev_series_ids is not None,
        [
            "No expert-labelled strategy tags exist in STL; unsupervised grouping only.",
            "Frozen test series excluded.",
        ],
    )


def walk_forward_series_splits(
    rows: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    n_folds: int = 4,
    mode: str = "expanding",
    window_series: int = 120,
    min_train_series: int = 60,
) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]]:
    """Build chronological series-grouped expanding or rolling walk-forward folds."""
    ordered_series: list[str] = []
    seen: set[str] = set()
    by_series: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        sid = str(r["series_id"])
        by_series[sid].append(r)
        if sid not in seen:
            seen.add(sid)
            ordered_series.append(sid)

    n_s = len(ordered_series)
    eff_min = min(min_train_series, max(6, n_s // 3))
    if n_s <= eff_min + 2:
        raise DataValidationError(f"Too few series ({n_s}) for walk-forward splitting.")

    remaining = n_s - eff_min
    eff_folds = max(2, min(n_folds, remaining // 3 or 2))
    step = max(1, remaining // eff_folds)

    folds: list[tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]] = []
    for k in range(eff_folds):
        cut = eff_min + k * step
        nxt = n_s if k == eff_folds - 1 else min(n_s, cut + step)
        if cut >= n_s or cut >= nxt:
            break
        start_idx = max(0, cut - window_series) if mode == "rolling" else 0
        tr_sids = ordered_series[start_idx:cut]
        ev_sids = ordered_series[cut:nxt]
        tr_rows = [r for s in tr_sids for r in by_series[s]]
        ev_rows = [r for s in ev_sids for r in by_series[s]]
        if tr_rows and ev_rows:
            folds.append(
                (
                    tr_rows,
                    ev_rows,
                    {
                        "fold": k + 1,
                        "mode": mode,
                        "train_series": len(tr_sids),
                        "eval_series": len(ev_sids),
                        "train_rows": len(tr_rows),
                        "eval_rows": len(ev_rows),
                    },
                )
            )
    return folds
