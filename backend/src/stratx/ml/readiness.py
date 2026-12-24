"""Task 1: Comprehensive Machine Learning Readiness Assessment (STL Corpus & JSON Store)."""

from __future__ import annotations

from typing import Any

from stratx.analytics.storage import DatasetStore
from stratx.core.config import Settings
from stratx.ml.config import PREDICTION_TASK_SPECS, ReadinessStatus
from stratx.preprocessing.feature_store import FeatureStoreManager
from stratx.preprocessing.temporal_validation import load_chronological_splits
from stratx.storage.analytical.connection import (
    AnalyticalStorePaths,
    open_duckdb_connection,
    resolve_analytical_paths,
)


def assess_corpus_ml_readiness(
    settings: Settings,
    *,
    paths: AnalyticalStorePaths | None = None,
    json_store_dir: Any = None,
) -> dict[str, Any]:
    """Assess real-corpus STL DuckDB/Parquet & local JSON readiness across all ML tasks."""
    resolved_paths = paths or resolve_analytical_paths(settings)
    manager = FeatureStoreManager(settings, paths=resolved_paths)
    store = DatasetStore(json_store_dir or settings.resolve_path("data/processed/analytics"))

    corpus_summary = _inspect_duckdb_corpus(resolved_paths)
    feature_inventory = manager.inventory()
    split_manifest = load_chronological_splits(resolved_paths.features_dir)

    missingness_by_table = _inspect_feature_missingness(manager)
    task_readiness = _classify_task_readiness(
        corpus_summary=corpus_summary,
        feature_manifest=feature_inventory.get("manifest"),
        split_manifest=split_manifest,
    )

    from stratx.ml.cli import _dataset_readiness

    json_readiness = _dataset_readiness(store)

    return {
        "assessment_scope": "CORPUS_AND_LOCAL_STORE",
        "corpus_available": corpus_summary["available"],
        "corpus_inventory": corpus_summary,
        "feature_store": {
            "feature_dir": feature_inventory.get("feature_dir"),
            "manifest": feature_inventory.get("manifest"),
            "missing_value_distributions": missingness_by_table,
            "chronological_splits": split_manifest.as_dict() if split_manifest else None,
        },
        "data_governance": {
            "grid_stl_official": {
                "classification": "HACKATHON_ONLY_GRID_STL_OFFICIAL",
                "local_training_permitted": True,
                "local_evaluation_permitted": True,
                "derived_features_permitted": True,
                "local_artifact_storage_permitted": True,
                "public_redistribution_permitted": False,
                "post_hackathon_use_permitted": False,
            },
            "grid_verified_live_api": {
                "classification": "BLOCKED_BY_DATA_USAGE_RESTRICTIONS",
                "file_download_status": "403_FORBIDDEN",
                "training_permitted": False,
            },
        },
        "task_readiness": task_readiness,
        "json_snapshot_store": json_readiness,
    }


def _inspect_duckdb_corpus(paths: AnalyticalStorePaths) -> dict[str, Any]:
    """Query exact empirical counts, distributions, and telemetry coverage from DuckDB."""
    if not paths.duckdb_path.is_file() or not (paths.parquet_dir / "series").is_dir():
        return {
            "available": False,
            "reason": f"Analytical DuckDB/Parquet store not found at {paths.duckdb_path}.",
        }

    with open_duckdb_connection(paths, read_only=True) as conn:
        snap = conn.execute(
            """
            SELECT dataset_commit_sha, source_label, series_count,
                   valid_series_count, invalid_only_series_count
            FROM dataset_snapshots
            LIMIT 1
            """
        ).fetchone()
        s_row = conn.execute(
            """
            SELECT
                COUNT(*) AS analytical_series,
                COUNT(DISTINCT tournament_id) AS tournaments,
                CAST(MIN(COALESCE(starts_at, scheduled_start)) AS VARCHAR) AS min_start,
                CAST(MAX(COALESCE(starts_at, scheduled_start)) AS VARCHAR) AS max_start,
                SUM(CASE WHEN winner_team_id = team1_id THEN 1 ELSE 0 END) AS t1_wins,
                SUM(CASE WHEN winner_team_id = team2_id THEN 1 ELSE 0 END) AS t2_wins
            FROM series s
            INNER JOIN quality_reports q ON q.series_id = s.series_id
            WHERE q.eligible_for_analytics = TRUE AND s.session_valid = TRUE
            """
        ).fetchone()
        g_row = conn.execute(
            """
            SELECT
                COUNT(*) AS games,
                COUNT(DISTINCT g.map_id) AS maps,
                COUNT(DISTINCT g.patch) AS patches,
                SUM(CASE WHEN g.winner_team_id = g.team1_id THEN 1 ELSE 0 END) AS t1_wins
            FROM games g
            INNER JOIN quality_reports q ON q.series_id = g.series_id
            WHERE q.eligible_for_analytics = TRUE AND g.session_valid = TRUE
            """
        ).fetchone()
        r_row = conn.execute(
            """
            SELECT
                COUNT(*) AS rounds,
                SUM(CASE WHEN r.winner_team_id = r.team1_id THEN 1 ELSE 0 END) AS t1_wins,
                SUM(CASE WHEN r.end_condition = 'SPIKE_DEFUSE' THEN 1 ELSE 0 END) AS defuses,
                SUM(CASE WHEN r.end_condition = 'SPIKE_DETONATION' THEN 1 ELSE 0 END) AS dets,
                SUM(CASE WHEN r.end_condition = 'ELIMINATION' THEN 1 ELSE 0 END) AS elims,
                SUM(CASE WHEN r.end_condition = 'TIME' THEN 1 ELSE 0 END) AS timeouts
            FROM rounds r
            INNER JOIN quality_reports q ON q.series_id = r.series_id
            WHERE q.eligible_for_analytics = TRUE AND r.session_valid = TRUE
            """
        ).fetchone()
        teams_cnt = conn.execute("SELECT COUNT(*) FROM teams").fetchone()
        players_cnt = conn.execute("SELECT COUNT(*) FROM players").fetchone()
        active_teams_row = conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT tr.team_id, COUNT(DISTINCT tr.series_id) AS sc
                FROM team_round_performance tr
                INNER JOIN quality_reports q ON q.series_id = tr.series_id
                WHERE q.eligible_for_analytics = TRUE AND tr.session_valid = TRUE
                GROUP BY tr.team_id
                HAVING COUNT(DISTINCT tr.series_id) >= 5
            )
            """
        ).fetchone()
        active_players_row = conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT pp.player_id, SUM(pp.rounds_played) AS rp
                FROM player_performances pp
                INNER JOIN quality_reports q ON q.series_id = pp.series_id
                WHERE q.eligible_for_analytics = TRUE AND pp.session_valid = TRUE
                GROUP BY pp.player_id
                HAVING SUM(pp.rounds_played) >= 120
            )
            """
        ).fetchone()
        cast_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_casts,
                SUM(CASE WHEN within_map_bounds THEN 1 ELSE 0 END) AS in_bounds,
                SUM(CASE WHEN low_rate_1hz THEN 1 ELSE 0 END) AS low_1hz
            FROM ability_casts ac
            INNER JOIN quality_reports q ON q.series_id = ac.series_id
            WHERE q.eligible_for_analytics = TRUE AND ac.session_valid = TRUE
            """
        ).fetchone()
        op_rows = conn.execute(
            """
            SELECT
                wo.kind,
                COUNT(*) AS cnt,
                SUM(CASE WHEN wo.pos_x IS NOT NULL THEN 1 ELSE 0 END) AS with_coords
            FROM weapon_observations wo
            INNER JOIN quality_reports q ON q.series_id = wo.series_id
            WHERE q.eligible_for_analytics = TRUE
              AND wo.session_valid = TRUE
              AND LOWER(wo.weapon_id) = 'operator'
            GROUP BY wo.kind
            """
        ).fetchall()
        map_rows = conn.execute(
            """
            SELECT g.map_id, COUNT(*) AS games
            FROM games g
            INNER JOIN quality_reports q ON q.series_id = g.series_id
            WHERE q.eligible_for_analytics = TRUE AND g.session_valid = TRUE
            GROUP BY g.map_id
            ORDER BY games DESC
            """
        ).fetchall()
        patch_rows = conn.execute(
            """
            SELECT g.patch, COUNT(*) AS games
            FROM games g
            INNER JOIN quality_reports q ON q.series_id = g.series_id
            WHERE q.eligible_for_analytics = TRUE AND g.session_valid = TRUE
            GROUP BY g.patch
            ORDER BY games DESC
            """
        ).fetchall()

    n_series = int(s_row[0]) if s_row else 0
    n_games = int(g_row[0]) if g_row else 0
    n_rounds = int(r_row[0]) if r_row else 0
    op_by_kind = {str(r[0]): {"count": int(r[1]), "with_coords": int(r[2])} for r in op_rows}

    return {
        "available": True,
        "dataset_commit_sha": str(snap[0]) if snap else "unknown",
        "source_label": str(snap[1]) if snap else "GRID_STL_OFFICIAL",
        "reconciled_catalog_series": int(snap[2]) if snap else n_series,
        "analytical_series_count": n_series,
        "quarantined_invalid_series_count": int(snap[4]) if snap else 0,
        "game_count": n_games,
        "completed_round_count": n_rounds,
        "effective_sample_size_note": (
            f"{n_rounds} rounds occur inside {n_series} series "
            f"(~{round(n_rounds / max(1, n_series), 1)} rounds/series); rounds within a series "
            "are dependent and must use series-grouped splits."
        ),
        "unique_teams": int(teams_cnt[0]) if teams_cnt else 0,
        "teams_with_ge_5_series": int(active_teams_row[0]) if active_teams_row else 0,
        "unique_players": int(players_cnt[0]) if players_cnt else 0,
        "players_with_ge_120_rounds": int(active_players_row[0]) if active_players_row else 0,
        "tournament_count": int(s_row[1]) if s_row else 0,
        "date_coverage": {
            "first_series_start": s_row[2] if s_row else None,
            "last_series_start": s_row[3] if s_row else None,
        },
        "map_coverage": {
            "distinct_maps": int(g_row[1]) if g_row else 0,
            "games_by_map": {str(r[0]): int(r[1]) for r in map_rows},
        },
        "patch_coverage": {
            "distinct_patches": int(g_row[2]) if g_row else 0,
            "top_patches": {str(r[0]): int(r[1]) for r in patch_rows[:10]},
        },
        "class_distributions": {
            "series_target_team1_win": {
                "team1_win": int(s_row[4] or 0) if s_row else 0,
                "team2_win": int(s_row[5] or 0) if s_row else 0,
            },
            "map_target_team1_win": {
                "team1_win": int(g_row[3] or 0) if g_row else 0,
                "team2_win": n_games - int(g_row[3] or 0) if g_row else 0,
            },
            "round_target_team1_win": {
                "team1_win": int(r_row[1] or 0) if r_row else 0,
                "team2_win": n_rounds - int(r_row[1] or 0) if r_row else 0,
            },
            "round_end_conditions": {
                "SPIKE_DEFUSE": int(r_row[2] or 0) if r_row else 0,
                "SPIKE_DETONATION": int(r_row[3] or 0) if r_row else 0,
                "ELIMINATION": int(r_row[4] or 0) if r_row else 0,
                "TIME": int(r_row[5] or 0) if r_row else 0,
            },
        },
        "telemetry_coverage": {
            "ability_casts_total": int(cast_row[0] or 0) if cast_row else 0,
            "ability_casts_in_bounds": int(cast_row[1] or 0) if cast_row else 0,
            "ability_casts_low_rate_1hz": int(cast_row[2] or 0) if cast_row else 0,
            "ability_landing_coords_available": 0,
            "operator_observations_by_kind": op_by_kind,
            "operator_fire_purchase_equip_rows": 0,
            "bombsite_abc_labels_available": 0,
            "expert_strategy_labels_available": 0,
        },
    }


def _inspect_feature_missingness(manager: FeatureStoreManager) -> dict[str, Any]:
    """Summarize missing-value fractions for key feature tables."""
    out: dict[str, Any] = {}
    for table_name in ("series_features", "map_features", "round_features", "freeze_end_features"):
        rows = manager.load_table_rows(table_name)
        if not rows:
            out[table_name] = {"row_count": 0, "columns_with_missing": {}}
            continue
        n = len(rows)
        cols_missing: dict[str, float] = {}
        for col in rows[0]:
            miss = sum(1 for r in rows if r.get(col) is None)
            if miss > 0:
                cols_missing[col] = round(miss / n, 4)
        out[table_name] = {
            "row_count": n,
            "columns_with_missing_count": len(cols_missing),
            "columns_with_missing": dict(
                sorted(cols_missing.items(), key=lambda kv: kv[1], reverse=True)[:15]
            ),
        }
    return out


def _classify_task_readiness(
    *,
    corpus_summary: dict[str, Any],
    feature_manifest: dict[str, Any] | None,
    split_manifest: Any,
) -> dict[str, dict[str, Any]]:
    """Produce rigorous readiness classification for every Phase 6 task."""
    available = bool(corpus_summary.get("available"))
    n_series = int(corpus_summary.get("analytical_series_count", 0))
    n_games = int(corpus_summary.get("game_count", 0))
    n_rounds = int(corpus_summary.get("completed_round_count", 0))
    n_teams = int(corpus_summary.get("teams_with_ge_5_series", 0))
    n_players = int(corpus_summary.get("players_with_ge_120_rounds", 0))
    has_features = feature_manifest is not None and split_manifest is not None

    results: dict[str, dict[str, Any]] = {}
    for task_id, spec in PREDICTION_TASK_SPECS.items():
        status: ReadinessStatus = spec.readiness_classification
        blockers: list[str] = []
        sample_info: dict[str, Any] = {}
        if not available:
            if spec.supported:
                status = "REQUIRES_ADDITIONAL_DATA"
            blockers.append("Analytical DuckDB/Parquet store not populated locally.")
        else:
            if task_id in {"series_outcome", "map_outcome", "round_outcome", "freeze_end_outcome"}:
                if not has_features:
                    status = "REQUIRES_IMPROVED_FEATURE_QUALITY"
                    blockers.append("Feature Store / split_manifest.json not built.")
                else:
                    status = "READY_FOR_TRAINING"
                    sample_info = {
                        "series": n_series,
                        "games": n_games,
                        "rounds": n_rounds,
                        "note": (
                            "Phase 4.2 frozen 123-series test split already evaluated once; "
                            "use dev-only CV/walk-forward for additional experimentation."
                        ),
                    }
            elif task_id == "site_prediction":
                status = "UNSUPPORTED_BY_AVAILABLE_DATA"
                blockers.append("0 A/B/C bombsite labels or site polygons in STL feeds.")
            elif task_id == "strategy_classification":
                status = "REQUIRES_VERIFIED_TARGET_LABELS"
                blockers.append(
                    "No expert-labelled round strategy tags; exploratory behavioural grouping only."
                )
            elif task_id == "player_clustering":
                status = "READY_FOR_TRAINING" if n_players >= 30 else "REQUIRES_ADDITIONAL_DATA"
                sample_info = {"eligible_players_ge_120_rounds": n_players}
            elif task_id == "team_clustering":
                status = (
                    "SUITABLE_FOR_EXPERIMENTAL_TRAINING_ONLY"
                    if n_teams >= 15
                    else "REQUIRES_ADDITIONAL_DATA"
                )
                sample_info = {"eligible_teams_ge_5_series": n_teams}
                blockers.append(
                    "Modest team sample size across heterogeneous maps/patches; experimental only."
                )
            elif task_id == "utility_pattern":
                status = (
                    "SUITABLE_FOR_EXPERIMENTAL_TRAINING_ONLY"
                    if n_rounds >= 500
                    else "REQUIRES_ADDITIONAL_DATA"
                )
                sample_info = {
                    "ability_casts": corpus_summary["telemetry_coverage"]["ability_casts_total"],
                    "landing_coords": 0,
                }
                blockers.append(
                    "Cast counts & early-phase timing supported; landing coords UNSUPPORTED (0)."
                )
            elif task_id == "operator_tendency":
                op_kinds = corpus_summary["telemetry_coverage"]["operator_observations_by_kind"]
                status = (
                    "SUITABLE_FOR_EXPERIMENTAL_TRAINING_ONLY"
                    if n_rounds >= 500 and op_kinds
                    else "REQUIRES_ADDITIONAL_DATA"
                )
                sample_info = {"operator_observations": op_kinds}
                blockers.append(
                    "Only freeze-time POSSESSION and KILL/DAMAGE exist; 0 FIRE/PURCHASE/EQUIP "
                    "rows and 0 kill/damage coordinates."
                )
            elif task_id == "anomaly_detection":
                status = "READY_FOR_TRAINING" if n_games >= 50 else "REQUIRES_ADDITIONAL_DATA"
                sample_info = {"eligible_games": n_games}
                blockers.append("Unsupervised only; no ground-truth anomaly labels for P/R.")

        results[task_id] = {
            "task_id": task_id,
            "context_boundary": spec.context_boundary,
            "readiness_status": status,
            "supported": spec.supported,
            "sample_info": sample_info,
            "blockers_and_caveats": blockers,
            "baseline_model": spec.baseline_model,
        }

    results["in_round_snapshot"] = {
        "task_id": "in_round_snapshot",
        "context_boundary": "HISTORICAL_IN_ROUND",
        "readiness_status": "UNSUPPORTED_BY_AVAILABLE_DATA",
        "supported": False,
        "sample_info": {},
        "blockers_and_caveats": ["STL sparse event feeds lack uniform mid-round state snapshots."],
        "baseline_model": "N/A",
    }
    results["grid_verified_live_api"] = {
        "task_id": "grid_verified_live_api",
        "context_boundary": "PRE_MATCH",
        "readiness_status": "BLOCKED_BY_DATA_USAGE_RESTRICTIONS",
        "supported": False,
        "sample_info": {},
        "blockers_and_caveats": [
            "Live GRID File Download API returns HTTP 403 Forbidden; training rights unverified."
        ],
        "baseline_model": "N/A",
    }
    return results
